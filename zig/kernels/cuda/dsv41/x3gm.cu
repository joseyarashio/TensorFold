// x3gm for the p20 DeepSeek-V4.1 engine (TF_DS_X3GM): the routed experts' prefill GEMMs as one mma chain over
// ascending k from +0.0 for every output (no K split folds), with the plan kernel and the slot combine.
// Device code copied verbatim from MiaAI-Lab tf-patched 48e1dc43 (ashhart 83b5b7f1 + patches 0001-0110):
//   exl3_block/x3gm.cu (gm_kernel's helpers, Args, tile table, rot), exl3_block/x3gm2.cuh (gm2_kernel, v2),
//   exl3_block/x3gm3.cu (gm3_kernel, v3), exl3_block/x3gm_plan.cu (plan_kernel), and the primitives they use from
//   exl3_block/experts_grouped.cuh (cb_pair, Fmt, LaneMap), exl3_decode.cuh (mma16816, fwht128), common/qmm_frag.cuh
//   and common/cp_async.cuh. No FP8, no GU2. Only combine_kernel is ours (down_combine_kernel's slot chain).
// After ExLlamaV3, MIT, Copyright (c) 2025 Turboderp; DeepSeek integration by @jayleaton; x3gm by ashhart/MiaAI-Lab.

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

// -- common/cp_async.cuh, common/qmm_frag.cuh (the pieces x3gm uses) ------------------------------------------
namespace tf_common {
__device__ __forceinline__ uint32_t smem(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16z(void* dst, const void* src, bool read) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem(dst)), "l"(src), "r"(read ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
}  // namespace tf_common

namespace qmm_frag {
using tf_common::smem;
__device__ __forceinline__ void ldmatrix4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem(p)));
}
__device__ __forceinline__ void ldmatrix2(uint32_t (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(smem(p)));
}
__device__ __forceinline__ void mma_f16_v(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
}  // namespace qmm_frag

// -- exl3_decode.cuh (mma16816, fwht128) ---------------------------------------------------------------------
namespace tf_exl3 {
// mma.m16n8k16, fp16 inputs, fp32 accumulators: d += a @ b.
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    qmm_frag::mma_f16_v(d, a, b);
}

// Unscaled Walsh-Hadamard transform of 128 fp32 values, 4 a lane, in a fixed butterfly order (multiply by 1/sqrt(128)).
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    }
}

constexpr float HAD_SCALE = 0.08838834764831845f;   // 1 / sqrt(128)
}  // namespace tf_exl3

// -- exl3_block/experts_grouped.cuh (cb_pair, Fmt, LaneMap) ---------------------------------------------------
namespace tf_exl3x {
// Two codebook values (CB 0 3inst, 1 mcg, 2 mul1) as a half2, bit-identical to ExLlamaV3's decode_3inst_2<cb>.
template <int CB>
__device__ __forceinline__ uint32_t cb_pair(uint32_t s0, uint32_t s1) {
    if constexpr (CB == 2) {
        const uint32_t x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
        const uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
        const uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
        const uint32_t hv = __byte_perm(sum0, sum1, 0x5410);
        half2 h = *reinterpret_cast<const half2*>(&hv);
        half2 r = __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
        return *reinterpret_cast<uint32_t*>(&r);
    } else {
        uint32_t x0, x1;
        if constexpr (CB == 1) {
            x0 = s0 * 0xCBAC1FEDu;
            x1 = s1 * 0xCBAC1FEDu;
        } else {
            x0 = s0 * 89226354u + 64248484u;
            x1 = s1 * 89226354u + 64248484u;
        }
        x0 = (x0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        x1 = (x1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        uint32_t lo = __byte_perm(x0, x1, 0x5410);
        uint32_t hi = __byte_perm(x0, x1, 0x7632);
        half2 r = __hadd2(*reinterpret_cast<half2*>(&lo), *reinterpret_cast<half2*>(&hi));
        return *reinterpret_cast<uint32_t*>(&r);
    }
}

// K2 half-bits a value: a tile is 4 * K2 words; a lane's eight windows fall in NG runs of GV within two words.
template <int K2>
struct Fmt {
    static constexpr int TW = 4 * K2;
    static constexpr int LW = (TW + 31) / 32;
    // windows sharing one 64-bit merge (tested for every K2)
    static constexpr int GV = (K2 >= 13) ? 2 : ((K2 == 7 || (K2 >= 9 && K2 <= 12) || K2 == 16) ? 4 : 8);
    static constexpr int NG = 8 / GV;
    __host__ __device__ static constexpr int end(int p) { return (p >> 1) * K2 + ((p & 1) ? K2 : (K2 >> 1)); }
    // right shift of window j of a run (run starts at an even position) relative to the run's last window
    __host__ __device__ static constexpr int off(int j) { return end(GV - 1) - end(j); }
};

template <int K2>
struct LaneMap {
    int hi[Fmt<K2>::NG], lo[Fmt<K2>::NG], sh[Fmt<K2>::NG];
    __device__ __forceinline__ explicit LaneMap(int lane) {
        constexpr int TW = Fmt<K2>::TW, GV = Fmt<K2>::GV;
#pragma unroll
        for (int g = 0; g < Fmt<K2>::NG; ++g) {
            const int last_end = Fmt<K2>::end(8 * lane + g * GV + GV - 1) + 128 * K2;
            const int hr = (last_end - 1) >> 5;
            hi[g] = hr % TW;
            lo[g] = (hr + TW - 1) % TW;
            sh[g] = (hr + 1) * 32 - last_end;
        }
    }
};

using tf_exl3::mma16816;
}  // namespace tf_exl3x

// -- exl3_block/x3gm.cu ---------------------------------------------------------------------------------------
namespace dsv41_x3gm {

using tf_exl3x::cb_pair;
using tf_exl3x::Fmt;
using tf_exl3x::LaneMap;
using tf_exl3x::mma16816;

constexpr float HAD = 0.08838834764831845f;          // 1 / sqrt(128)
constexpr int NB = 8;                                 // column tiles an item: 128 columns, one Hadamard block
constexpr int MUL1 = 2;

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool ok) { tf_common::cp16z(smem, gmem, ok); }
using tf_common::cp_commit;
using tf_common::cp_wait;
using qmm_frag::ldmatrix4;

// the 16-byte chunk c of member row r in a stage (CPR chunks a row): 8 rows of an ldmatrix phase in 8 bank groups
template <int CPR>
__device__ __forceinline__ int swz(int r, int c) {
    static_assert(CPR == 8 || CPR == 4, "rows of 64 or 32 halves");
    return CPR == 8 ? (c ^ (r & 7)) : (c ^ ((r >> 1) & 3));
}

// A 16x16 W_q tile from shared words as the A fragment of W^T: upstream decode_tile, registers reordered
template <int K2>
__device__ __forceinline__ void decode_a(const uint32_t* tile, const LaneMap<K2>& m, uint32_t (&a)[4]) {
    constexpr int GV = Fmt<K2>::GV, NG = Fmt<K2>::NG;
    uint32_t st[8];
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const uint32_t whi = tile[m.hi[g]], wlo = tile[m.lo[g]];
        const uint64_t mm = ((((uint64_t)wlo) << 32) | whi) >> m.sh[g];
#pragma unroll
        for (int j = 0; j < GV; ++j) st[g * GV + j] = (uint32_t)(mm >> Fmt<K2>::off(j)) & 0xffffu;
    }
    a[0] = cb_pair<MUL1>(st[0], st[1]);      // b0[0]: k 2t, 2t+1 of column g      -> A row g,     k 2t..
    a[1] = cb_pair<MUL1>(st[4], st[5]);      // b1[0]: k 2t, 2t+1 of column g + 8  -> A row g + 8, k 2t..
    a[2] = cb_pair<MUL1>(st[2], st[3]);      // b0[1]: k 2t+8, 2t+9 of column g    -> A row g,     k 2t+8..
    a[3] = cb_pair<MUL1>(st[6], st[7]);      // b1[1]                              -> A row g + 8, k 2t+8..
}

template <int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR>
struct Cfg {
    static constexpr int BM = NG * 8, WPM = NB / MTL, W = MATS * WPM, THREADS = W * 32;
    static constexpr int CPR = KS * 2, LDA = KS * 16, TW = 4 * K2;
    static constexpr int LDE = 132, ER = NGR * 8, ROUNDS = NG / NGR;
    static constexpr size_t A_BYTES = (size_t)XM * BM * LDA * sizeof(half);
    static constexpr size_t W_BYTES = (size_t)MATS * KS * NB * TW * sizeof(uint32_t);
    static constexpr size_t STAGE = A_BYTES + W_BYTES;
    static constexpr size_t RING = (size_t)NSA * STAGE;
    static constexpr size_t EPI = (size_t)MATS * ER * LDE * sizeof(float);
    static constexpr size_t SMEM = RING > EPI ? RING : EPI;
    // CTAs an SM the registers are capped for: 2 when two rings fit, <= 8 warps, <= 64 accumulators a lane; else 1
    static constexpr int MINB = 2 * (SMEM + 1536) <= 102400 && THREADS <= 256 && MTL * NG <= 16 ? 2 : 1;
    static_assert(NG % 2 == 0 && NG % NGR == 0 && NGR % 2 == 0 && NB % MTL == 0, "tiling");
    static_assert(A_BYTES % 16 == 0 && (TW * 4) % 16 == 0, "16-byte stages");
    static_assert(XM == 1 || XM == MATS, "one shared input or one a matrix");
};

struct Args {
    const half* x0;           // [P, K] rows of matrix 0 (gate / down input)
    const half* x1;           // [P, K] rows of matrix 1 (up) when XM == 2
    const uint32_t* t0;       // [E, K/16, N/16, 4 K2] trellis words, stacked (when tp0 is null)
    const uint32_t* t1;
    const int64_t* tp0;       // [E] expert e's words [K/16, N/16, 4 K2] (a ragged stack), or null
    const int64_t* tp1;
    const int* k2e;           // [E] each expert's K2 (gm2_kernel; the launch's width table)
    const int* order;         // pair indices by expert (stable: rows ascending)
    const int* pe;            // pass -> expert
    const int* poff;          // pass -> first index into order
    const int* pcnt;          // pass -> members (<= BM)
    const int* npass;         // [1] passes in all
    int* ticket;              // [1] zeroed, or null (static stride)
    const half* sv0;          // gate/up: svh_g [E, N]; down: svh_d [E, N]
    const half* sv1;          // svh_u [E, N]
    const half* sd;           // suh_d [E, N]
    half* xd;                 // gate/up out [P, N]
    float* y;                 // down out [P, N]
    int K, N;
    float limit;
};


// Tile table (MTL, NG, KS, NSA, NGR), mirrored by the host tile lists (a test parses these lines); 2.. = 4K tiles
#define GM_GU0 2, 8, 4, 3, 4
#define GM_GU1 2, 8, 2, 4, 4
#define GM_GU2 1, 16, 2, 4, 4
#define GM_GU3 1, 16, 4, 3, 4
#define GM_GU4 2, 16, 2, 3, 4
#define GM_GU5 2, 8, 2, 6, 4
#define GM_DN0 2, 8, 4, 4, 8
#define GM_DN1 1, 8, 4, 4, 8
#define GM_DN2 1, 16, 4, 4, 8
#define GM_DN3 1, 16, 2, 6, 8
#define GM_DN4 2, 16, 4, 3, 16
#define GM_NGU 6
#define GM_NDN 5

// -- exl3_block/x3gm2.cuh (v2: gm2_kernel) ---------------------------------------------------------------------
using qmm_frag::ldmatrix2;

// The K loop of one item with N8 active n8 member groups (acc[l][0 .. N8 - 1]; the rest stay 0.0, never stored)
template <int N8, int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR, typename LoadFn>
__device__ __forceinline__ void kloop2(float (&acc)[MTL][NG][4], const unsigned char* smem, int S, int xmat, int mat,
                                       int slice, int lr, int lc, const LaneMap<K2>& map, LoadFn&& load_stage) {
    using C = Cfg<MATS, XM, K2, MTL, NG, KS, NSA, NGR>;
    constexpr int BM = C::BM, LDA = C::LDA, CPR = C::CPR, TW = C::TW, PAIRS = N8 / 2;
#pragma unroll
    for (int s = 0; s < NSA - 1; ++s) {
        if (s < S) load_stage(s);
        cp_commit();
    }
    cp_wait<NSA - 2>();
    __syncthreads();
    for (int s = 0; s < S; ++s) {
        if (s + NSA - 1 < S) load_stage(s + NSA - 1);
        cp_commit();
        const unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
        const half* A = reinterpret_cast<const half*>(st) + (size_t)xmat * BM * LDA;
        const uint32_t* Wd = reinterpret_cast<const uint32_t*>(st + C::A_BYTES) + (size_t)mat * KS * NB * TW +
                             slice * MTL * TW;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
            uint32_t af[MTL][4];
#pragma unroll
            for (int l = 0; l < MTL; ++l) decode_a<K2>(Wd + (kk * NB + l) * TW, map, af[l]);
            const int chunk = swz<CPR>(lr, kk * 2 + lc);
#pragma unroll
            for (int np = 0; np < PAIRS; ++np) {
                uint32_t b[4];
                ldmatrix4(b, A + (16 * np + lr) * LDA + chunk * 8);
                const uint32_t b01[2] = {b[0], b[1]}, b23[2] = {b[2], b[3]};
#pragma unroll
                for (int l = 0; l < MTL; ++l) {
                    mma16816(acc[l][2 * np], af[l], b01);
                    mma16816(acc[l][2 * np + 1], af[l], b23);
                }
            }
            if constexpr ((N8 & 1) != 0) {                // members 16 PAIRS .. + 7 (x2: lanes 0-15's addresses)
                uint32_t b[2];
                ldmatrix2(b, A + (16 * PAIRS + lr) * LDA + chunk * 8);
#pragma unroll
                for (int l = 0; l < MTL; ++l) mma16816(acc[l][2 * PAIRS], af[l], b);
            }
        }
        cp_wait<NSA - 2>();
        __syncthreads();
    }
}

// One item (pass x 128-column block) at width K2, rows_sh filled by the caller; otherwise gm_kernel's body
template <int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR>
__device__ __forceinline__ void gm2_item(const Args& a, unsigned char* smem, const int* rows_sh, int e, int cnt,
                                         int nb) {
    using C = Cfg<MATS, XM, K2, MTL, NG, KS, NSA, NGR>;
    constexpr int THREADS = C::THREADS, BM = C::BM, LDA = C::LDA, LDE = C::LDE, ER = C::ER, CPR = C::CPR,
                  TW = C::TW, W = C::W;
    constexpr int ACH = XM * BM * CPR, WCH = MATS * KS * NB * K2;    // 16-byte chunks a stage: member rows, words
    constexpr int APT = (ACH + THREADS - 1) / THREADS, WPT = (WCH + THREADS - 1) / THREADS;
    float* ep = reinterpret_cast<float*>(smem);               // [MATS][ER][LDE] after the K loop (aliases the ring)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int mat = warp / C::WPM, slice = warp % C::WPM;
    const int xmat = XM == 1 ? 0 : mat;
    const int g = lane >> 2, t = lane & 3;
    const int K = a.K, N = a.N, KT = K >> 4, NTILES = N >> 4, S = KT / KS;
    const size_t se = (size_t)KT * NTILES * TW;
    const int lr = (lane & 7) + ((lane >> 4) << 3), lc = (lane >> 3) & 1;
    const LaneMap<K2> map(lane);
    const uint32_t* te0 = a.tp0 ? reinterpret_cast<const uint32_t*>(a.tp0[e]) : a.t0 + (size_t)e * se;
    const uint32_t* te1 = a.tp1 ? reinterpret_cast<const uint32_t*>(a.tp1[e]) : a.t1 + (size_t)e * se;
    const int cnt16 = (cnt + 15) & ~15;                       // rows past it are never read

    // this thread's chunks: row chunk element offset at k 0 (-1: none, -2: zero fill), word chunk offset at stage 0
    int a_src[APT], w_src[WPT];
#pragma unroll
    for (int j = 0; j < APT; ++j) {
        const int i = threadIdx.x + j * THREADS, r = (i / CPR) % BM, c = i % CPR;
        int v = -1;
        if (i < ACH && r < cnt16) v = rows_sh[r] < 0 ? -2 : rows_sh[r] * K + c * 8;
        a_src[j] = v;
    }
#pragma unroll
    for (int j = 0; j < WPT; ++j) {
        const int i = threadIdx.x + j * THREADS, q = i % K2, n = (i / K2) % NB, kk = (i / (K2 * NB)) % KS;
        w_src[j] = (kk * NTILES + nb * NB + n) * TW + q * 4;
    }
    auto load_stage = [&](int s) {
        unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
        half* ra = reinterpret_cast<half*>(st);
        uint32_t* rw = reinterpret_cast<uint32_t*>(st + C::A_BYTES);
        const int k0 = s * KS * 16;
#pragma unroll
        for (int j = 0; j < APT; ++j) {
            const int i = threadIdx.x + j * THREADS, v = a_src[j];
            if (v != -1) {
                const int m = i / (BM * CPR), r = (i / CPR) % BM, c = i % CPR;
                cp_async16(ra + ((size_t)m * BM + r) * LDA + swz<CPR>(r, c) * 8, (m ? a.x1 : a.x0) + (v < 0 ? 0 : v + k0),
                           v >= 0);
            }
        }
        const size_t ws = (size_t)s * KS * NTILES * TW;
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int i = threadIdx.x + j * THREADS;
            if (WCH % THREADS == 0 || i < WCH) {
                const int q = i % K2, n = (i / K2) % NB, kk = (i / (K2 * NB)) % KS, m = i / (K2 * NB * KS);
                cp_async16(rw + ((m * KS + kk) * NB + n) * TW + q * 4, (m ? te1 : te0) + ws + w_src[j], true);
            }
        }
    };

    float acc[MTL][NG][4];
#pragma unroll
    for (int l = 0; l < MTL; ++l)
#pragma unroll
        for (int n = 0; n < NG; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[l][n][c] = 0.f;

    static_assert(NG <= 16 && NG % 2 == 0, "n8 groups");
    const int n8 = (cnt + 7) >> 3;                            // >= 1 (a pass has members)
#define GM2_K(G) kloop2<G, MATS, XM, K2, MTL, NG, KS, NSA, NGR>(acc, smem, S, xmat, mat, slice, lr, lc, map, load_stage)
    switch (n8 <= 8 ? n8 : (n8 + 1) & ~1) {                   // 1..8, then even counts (NG 16)
        case 1: GM2_K(1); break;
        case 2: GM2_K(2); break;
        case 3: GM2_K(3); break;
        case 4: GM2_K(4); break;
        case 5: if constexpr (NG >= 6) GM2_K(5); break;
        case 6: if constexpr (NG >= 6) GM2_K(6); break;
        case 7: if constexpr (NG >= 8) GM2_K(7); break;
        case 8: if constexpr (NG >= 8) GM2_K(8); break;
        case 10: if constexpr (NG >= 10) GM2_K(10); break;
        case 12: if constexpr (NG >= 12) GM2_K(12); break;
        case 14: if constexpr (NG >= 14) GM2_K(14); break;
        default: if constexpr (NG >= 16) GM2_K(16); break;
    }
#undef GM2_K

    // epilogue: gm_kernel's
#pragma unroll
    for (int rd = 0; rd < C::ROUNDS; ++rd) {
        if (rd) __syncthreads();
        if (ER * rd < cnt) {
#pragma unroll
            for (int n = 0; n < NGR; ++n) {
                const int ng = rd * NGR + n;
                float* E = ep + ((size_t)mat * ER + 8 * n + 2 * t) * LDE + slice * 16 * MTL + g;
#pragma unroll
                for (int l = 0; l < MTL; ++l) {
                    E[l * 16] = acc[l][ng][0];
                    E[LDE + l * 16] = acc[l][ng][1];
                    E[l * 16 + 8] = acc[l][ng][2];
                    E[LDE + l * 16 + 8] = acc[l][ng][3];
                }
            }
        }
        __syncthreads();
        for (int r = warp; r < ER && ER * rd + r < cnt; r += W) {
            const int row = rows_sh[ER * rd + r];
            const int c0 = 4 * lane;
            const size_t col = (size_t)e * N + nb * 128 + c0;
            float v[4];
            *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(ep + (size_t)r * LDE + c0);
            tf_exl3::fwht128(v, lane);
            if constexpr (MATS == 2) {
                float u[4];
                *reinterpret_cast<float4*>(u) = *reinterpret_cast<const float4*>(ep + ((size_t)ER + r) * LDE + c0);
                tf_exl3::fwht128(u, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {                 // upstream gateup_epilogue, ACT_F32
                    const float gg = fminf(v[j] * HAD * __half2float(a.sv0[col + j]), a.limit);
                    const float uu = fminf(fmaxf(u[j] * HAD * __half2float(a.sv1[col + j]), -a.limit), a.limit);
                    const float act = gg / (1.f + expf(-gg)) * uu;
                    v[j] = act * __half2float(a.sd[col + j]);
                }
                tf_exl3::fwht128(v, lane);
                half2* o = reinterpret_cast<half2*>(a.xd + (size_t)row * N + nb * 128 + c0);
                o[0] = __halves2half2(__float2half_rn(v[0] * HAD), __float2half_rn(v[1] * HAD));
                o[1] = __halves2half2(__float2half_rn(v[2] * HAD), __float2half_rn(v[3] * HAD));
            } else {
                float4 o;                                     // upstream down_epilogue
                o.x = v[0] * HAD * __half2float(a.sv0[col + 0]);
                o.y = v[1] * HAD * __half2float(a.sv0[col + 1]);
                o.z = v[2] * HAD * __half2float(a.sv0[col + 2]);
                o.w = v[3] * HAD * __half2float(a.sv0[col + 3]);
                *reinterpret_cast<float4*>(a.y + (size_t)row * N + nb * 128 + c0) = o;
            }
        }
    }
}

// The widths a v2 launch dispatches and, per width, the ring depth (cut where it would cost a second CTA an SM)
#define GM2_WIDTHS(X) X(3) X(4) X(5) X(6) X(7) X(8) X(10)
constexpr int GM2_NWIDTHS = 7;
template <int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR>
struct Ring2 {
    static constexpr bool fits2(int n) {
        return 2 * (Cfg<MATS, XM, K2, MTL, NG, KS, 2, NGR>::STAGE * (size_t)n + 1536) <= 102400;
    }
    static constexpr int cut(int n) { return n <= 2 || fits2(n) ? n : cut(n - 1); }
    static constexpr int value = Cfg<MATS, XM, 4, MTL, NG, KS, NSA, NGR>::MINB == 2 ? cut(NSA) : NSA;
};
template <int MATS, int XM, int MTL, int NG, int KS, int NSA, int NGR>
struct Smem2 {
#define GM2_SM(K) Cfg<MATS, XM, K, MTL, NG, KS, Ring2<MATS, XM, K, MTL, NG, KS, NSA, NGR>::value, NGR>::SMEM,
    static constexpr size_t list[GM2_NWIDTHS] = {GM2_WIDTHS(GM2_SM)};
#undef GM2_SM
    static constexpr size_t max_from(int i) {
        return i == GM2_NWIDTHS ? 0 : (list[i] > max_from(i + 1) ? list[i] : max_from(i + 1));
    }
    static constexpr size_t SMEM = max_from(0);
    static constexpr int THREADS = Cfg<MATS, XM, 4, MTL, NG, KS, NSA, NGR>::THREADS;
    static constexpr int MINB = 2 * (SMEM + 1536) <= 102400 && THREADS <= 256 && MTL * NG <= 16 ? 2 : 1;
};

// One v2 launch over the passes of every width (uniform stack: one width; ragged: each expert its own, a.k2e)
template <int MATS, int XM, int MTL, int NG, int KS, int NSA, int NGR>
__global__ void __launch_bounds__(Smem2<MATS, XM, MTL, NG, KS, NSA, NGR>::THREADS,
                                  Smem2<MATS, XM, MTL, NG, KS, NSA, NGR>::MINB) gm2_kernel(const Args a) {
    constexpr int BM = NG * 8, THREADS = Smem2<MATS, XM, MTL, NG, KS, NSA, NGR>::THREADS;
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ int rows_sh[BM];
    __shared__ int item_sh;
    const int NBLK = a.N >> 7, total = a.npass[0] * NBLK;
    int next = blockIdx.x;
    for (;;) {
        __syncthreads();                                      // the last item is done with rows_sh and shared memory
        if (threadIdx.x == 0) item_sh = a.ticket ? atomicAdd(a.ticket, 1) : next;
        next += gridDim.x;
        __syncthreads();
        const int item = item_sh;
        if (item >= total) break;
        const int tt = item / NBLK, nb = item % NBLK;
        const int e = a.pe[tt], off = a.poff[tt], cnt = a.pcnt[tt];
        for (int i = threadIdx.x; i < BM; i += THREADS) rows_sh[i] = i < cnt ? a.order[off + i] : -1;
        __syncthreads();
        switch (a.k2e[e]) {                                   // block-uniform
#define GM2_CASE(K)                                                                                                   \
    case K:                                                                                                           \
        gm2_item<MATS, XM, K, MTL, NG, KS, Ring2<MATS, XM, K, MTL, NG, KS, NSA, NGR>::value, NGR>(a, smem, rows_sh, e, \
                                                                                                  cnt, nb);           \
        break;
            GM2_WIDTHS(GM2_CASE)
#undef GM2_CASE
            default: break;                                   // never: the host checks every width is in K2S
        }
    }
}


// -- exl3_block/x3gm3.cu (v3: gm3_kernel) ----------------------------------------------------------------------

// The 16-bit state at bit `OFF` of a 32-bit run.
template <int OFF>
__device__ __forceinline__ uint32_t window(uint32_t mm) {
    if constexpr (OFF == 0) return mm & 0xffffu;
    else if constexpr (OFF == 8) return __byte_perm(mm, 0u, 0x4421);
    else if constexpr (OFF == 16) return mm >> 16;
    else return (mm >> OFF) & 0xffffu;
}

template <int K2, int G, int J>
__device__ __forceinline__ void windows32(uint32_t mm, uint32_t (&st)[8]) {
    if constexpr (J < Fmt<K2>::GV) {
        st[G * Fmt<K2>::GV + J] = window<Fmt<K2>::off(J)>(mm);
        windows32<K2, G, J + 1>(mm, st);
    }
}

// decode_a's A fragment (same states), read from 32 bits when a run's highest window ends within them
template <int K2>
__device__ __forceinline__ void decode_a3(const uint32_t* tile, const LaneMap<K2>& m, uint32_t (&a)[4]) {
    constexpr int GV = Fmt<K2>::GV, NG = Fmt<K2>::NG, SPAN = Fmt<K2>::off(0) + 16;
    uint32_t st[8];
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const uint32_t whi = tile[m.hi[g]], wlo = tile[m.lo[g]];
        if constexpr (SPAN <= 32) {
            const uint32_t mm = __funnelshift_r(whi, wlo, m.sh[g]);   // low 32 bits of (wlo:whi) >> sh, sh 0..31
            if (g == 0) windows32<K2, 0, 0>(mm, st);
            else if (g == 1) windows32<K2, 1, 0>(mm, st);
        } else {
            const uint64_t mm = ((((uint64_t)wlo) << 32) | whi) >> m.sh[g];
#pragma unroll
            for (int j = 0; j < GV; ++j) st[g * GV + j] = (uint32_t)(mm >> Fmt<K2>::off(j)) & 0xffffu;
        }
    }
    a[0] = cb_pair<MUL1>(st[0], st[1]);
    a[1] = cb_pair<MUL1>(st[4], st[5]);
    a[2] = cb_pair<MUL1>(st[2], st[3]);
    a[3] = cb_pair<MUL1>(st[6], st[7]);
}

template <int K2, int LEAN>
__device__ __forceinline__ void decode3(const uint32_t* tile, const LaneMap<K2>& m, uint32_t (&a)[4]) {
    if constexpr (LEAN) decode_a3<K2>(tile, m, a);
    else decode_a<K2>(tile, m, a);
}

// kloop2 with LEAN's decode and `side(s)` after the barrier that opens stage s (stages 0 .. S - 1)
template <int N8, int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR, int LEAN, typename LoadFn,
          typename SideFn>
__device__ __forceinline__ void kloop3(float (&acc)[MTL][NG][4], const unsigned char* smem, int S, int xmat, int mat,
                                       int slice, int lr, int lc, const LaneMap<K2>& map, LoadFn&& load_stage,
                                       SideFn&& side) {
    using C = Cfg<MATS, XM, K2, MTL, NG, KS, NSA, NGR>;
    constexpr int BM = C::BM, LDA = C::LDA, CPR = C::CPR, TW = C::TW, PAIRS = N8 / 2;
#pragma unroll
    for (int s = 0; s < NSA - 1; ++s) {
        if (s < S) load_stage(s);
        cp_commit();
    }
    cp_wait<NSA - 2>();
    __syncthreads();
    for (int s = 0; s < S; ++s) {
        side(s);
        if (s + NSA - 1 < S) load_stage(s + NSA - 1);
        cp_commit();
        const unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
        const half* A = reinterpret_cast<const half*>(st) + (size_t)xmat * BM * LDA;
        const uint32_t* Wd = reinterpret_cast<const uint32_t*>(st + C::A_BYTES) + (size_t)mat * KS * NB * TW +
                             slice * MTL * TW;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
            uint32_t af[MTL][4];
#pragma unroll
            for (int l = 0; l < MTL; ++l) decode3<K2, LEAN>(Wd + (kk * NB + l) * TW, map, af[l]);
            const int chunk = swz<CPR>(lr, kk * 2 + lc);
#pragma unroll
            for (int np = 0; np < PAIRS; ++np) {
                uint32_t b[4];
                ldmatrix4(b, A + (16 * np + lr) * LDA + chunk * 8);
                const uint32_t b01[2] = {b[0], b[1]}, b23[2] = {b[2], b[3]};
#pragma unroll
                for (int l = 0; l < MTL; ++l) {
                    mma16816(acc[l][2 * np], af[l], b01);
                    mma16816(acc[l][2 * np + 1], af[l], b23);
                }
            }
            if constexpr ((N8 & 1) != 0) {
                uint32_t b[2];
                ldmatrix2(b, A + (16 * PAIRS + lr) * LDA + chunk * 8);
#pragma unroll
                for (int l = 0; l < MTL; ++l) mma16816(acc[l][2 * PAIRS], af[l], b);
            }
        }
        cp_wait<NSA - 2>();
        __syncthreads();
    }
}

// gm2_item at LEAN's decode, `side` run inside its k loop
template <int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR, int LEAN, typename SideFn>
__device__ __forceinline__ void gm3_item(const Args& a, unsigned char* smem, const int* rows_sh, int e, int cnt,
                                         int nb, SideFn&& side) {
    using C = Cfg<MATS, XM, K2, MTL, NG, KS, NSA, NGR>;
    constexpr int THREADS = C::THREADS, BM = C::BM, LDA = C::LDA, LDE = C::LDE, ER = C::ER, CPR = C::CPR,
                  TW = C::TW, W = C::W;
    constexpr int ACH = XM * BM * CPR, WCH = MATS * KS * NB * K2;
    constexpr int APT = (ACH + THREADS - 1) / THREADS, WPT = (WCH + THREADS - 1) / THREADS;
    float* ep = reinterpret_cast<float*>(smem);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int mat = warp / C::WPM, slice = warp % C::WPM;
    const int xmat = XM == 1 ? 0 : mat;
    const int g = lane >> 2, t = lane & 3;
    const int K = a.K, N = a.N, KT = K >> 4, NTILES = N >> 4, S = KT / KS;
    const size_t se = (size_t)KT * NTILES * TW;
    const int lr = (lane & 7) + ((lane >> 4) << 3), lc = (lane >> 3) & 1;
    const LaneMap<K2> map(lane);
    const uint32_t* te0 = a.tp0 ? reinterpret_cast<const uint32_t*>(a.tp0[e]) : a.t0 + (size_t)e * se;
    const uint32_t* te1 = a.tp1 ? reinterpret_cast<const uint32_t*>(a.tp1[e]) : a.t1 + (size_t)e * se;
    const int cnt16 = (cnt + 15) & ~15;

    int a_src[APT], w_src[WPT];
#pragma unroll
    for (int j = 0; j < APT; ++j) {
        const int i = threadIdx.x + j * THREADS, r = (i / CPR) % BM, c = i % CPR;
        int v = -1;
        if (i < ACH && r < cnt16) v = rows_sh[r] < 0 ? -2 : rows_sh[r] * K + c * 8;
        a_src[j] = v;
    }
#pragma unroll
    for (int j = 0; j < WPT; ++j) {
        const int i = threadIdx.x + j * THREADS, q = i % K2, n = (i / K2) % NB, kk = (i / (K2 * NB)) % KS;
        w_src[j] = (kk * NTILES + nb * NB + n) * TW + q * 4;
    }
    auto load_stage = [&](int s) {
        unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
        half* ra = reinterpret_cast<half*>(st);
        uint32_t* rw = reinterpret_cast<uint32_t*>(st + C::A_BYTES);
        const int k0 = s * KS * 16;
#pragma unroll
        for (int j = 0; j < APT; ++j) {
            const int i = threadIdx.x + j * THREADS, v = a_src[j];
            if (v != -1) {
                const int m = i / (BM * CPR), r = (i / CPR) % BM, c = i % CPR;
                cp_async16(ra + ((size_t)m * BM + r) * LDA + swz<CPR>(r, c) * 8, (m ? a.x1 : a.x0) + (v < 0 ? 0 : v + k0),
                           v >= 0);
            }
        }
        const size_t ws = (size_t)s * KS * NTILES * TW;
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int i = threadIdx.x + j * THREADS;
            if (WCH % THREADS == 0 || i < WCH) {
                const int q = i % K2, n = (i / K2) % NB, kk = (i / (K2 * NB)) % KS, m = i / (K2 * NB * KS);
                cp_async16(rw + ((m * KS + kk) * NB + n) * TW + q * 4, (m ? te1 : te0) + ws + w_src[j], true);
            }
        }
    };

    float acc[MTL][NG][4];
#pragma unroll
    for (int l = 0; l < MTL; ++l)
#pragma unroll
        for (int n = 0; n < NG; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[l][n][c] = 0.f;

    const int n8 = (cnt + 7) >> 3;
#define GM3_K(G)                                                                                                     \
    kloop3<G, MATS, XM, K2, MTL, NG, KS, NSA, NGR, LEAN>(acc, smem, S, xmat, mat, slice, lr, lc, map, load_stage, side)
    switch (n8 <= 8 ? n8 : (n8 + 1) & ~1) {
        case 1: GM3_K(1); break;
        case 2: GM3_K(2); break;
        case 3: GM3_K(3); break;
        case 4: GM3_K(4); break;
        case 5: if constexpr (NG >= 6) GM3_K(5); break;
        case 6: if constexpr (NG >= 6) GM3_K(6); break;
        case 7: if constexpr (NG >= 8) GM3_K(7); break;
        case 8: if constexpr (NG >= 8) GM3_K(8); break;
        case 10: if constexpr (NG >= 10) GM3_K(10); break;
        case 12: if constexpr (NG >= 12) GM3_K(12); break;
        case 14: if constexpr (NG >= 14) GM3_K(14); break;
        default: if constexpr (NG >= 16) GM3_K(16); break;
    }
#undef GM3_K

    // epilogue: gm_kernel's
#pragma unroll
    for (int rd = 0; rd < C::ROUNDS; ++rd) {
        if (rd) __syncthreads();
        if (ER * rd < cnt) {
#pragma unroll
            for (int n = 0; n < NGR; ++n) {
                const int ng = rd * NGR + n;
                float* E = ep + ((size_t)mat * ER + 8 * n + 2 * t) * LDE + slice * 16 * MTL + g;
#pragma unroll
                for (int l = 0; l < MTL; ++l) {
                    E[l * 16] = acc[l][ng][0];
                    E[LDE + l * 16] = acc[l][ng][1];
                    E[l * 16 + 8] = acc[l][ng][2];
                    E[LDE + l * 16 + 8] = acc[l][ng][3];
                }
            }
        }
        __syncthreads();
        for (int r = warp; r < ER && ER * rd + r < cnt; r += W) {
            const int row = rows_sh[ER * rd + r];
            const int c0 = 4 * lane;
            const size_t col = (size_t)e * N + nb * 128 + c0;
            float v[4];
            *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(ep + (size_t)r * LDE + c0);
            tf_exl3::fwht128(v, lane);
            if constexpr (MATS == 2) {
                float u[4];
                *reinterpret_cast<float4*>(u) = *reinterpret_cast<const float4*>(ep + ((size_t)ER + r) * LDE + c0);
                tf_exl3::fwht128(u, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gg = fminf(v[j] * HAD * __half2float(a.sv0[col + j]), a.limit);
                    const float uu = fminf(fmaxf(u[j] * HAD * __half2float(a.sv1[col + j]), -a.limit), a.limit);
                    const float act = gg / (1.f + expf(-gg)) * uu;
                    v[j] = act * __half2float(a.sd[col + j]);
                }
                tf_exl3::fwht128(v, lane);
                half2* o = reinterpret_cast<half2*>(a.xd + (size_t)row * N + nb * 128 + c0);
                o[0] = __halves2half2(__float2half_rn(v[0] * HAD), __float2half_rn(v[1] * HAD));
                o[1] = __halves2half2(__float2half_rn(v[2] * HAD), __float2half_rn(v[3] * HAD));
            } else {
                float4 o;
                o.x = v[0] * HAD * __half2float(a.sv0[col + 0]);
                o.y = v[1] * HAD * __half2float(a.sv0[col + 1]);
                o.z = v[2] * HAD * __half2float(a.sv0[col + 2]);
                o.w = v[3] * HAD * __half2float(a.sv0[col + 3]);
                *reinterpret_cast<float4*>(a.y + (size_t)row * N + nb * 128 + c0) = o;
            }
        }
    }
}

__device__ __forceinline__ int ld_relaxed(const int* p) {
    int v;
    asm volatile("ld.global.relaxed.gpu.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

// One v3 launch over the passes of every width (gm2_kernel's), the next item claimed and read during this one
template <int MATS, int XM, int MTL, int NG, int KS, int NSA, int NGR, int LEAN>
__global__ void __launch_bounds__(Smem2<MATS, XM, MTL, NG, KS, NSA, NGR>::THREADS,
                                  Smem2<MATS, XM, MTL, NG, KS, NSA, NGR>::MINB) gm3_kernel(const Args a) {
    constexpr int BM = NG * 8, THREADS = Smem2<MATS, XM, MTL, NG, KS, NSA, NGR>::THREADS, AHEAD = 5;
    constexpr int RPT = (BM + THREADS - 1) / THREADS;          // member rows a thread reads ahead
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ int rows_sh[2][BM];
    __shared__ int meta_sh[2][4];                               // item, expert, first index, members
    const int NBLK = a.N >> 7, total = a.npass[0] * NBLK;
    int next = blockIdx.x;
    // the first item, claimed and read as gm2_kernel does
    if (threadIdx.x == 0) {
        const int item = a.ticket ? atomicAdd(a.ticket, 1) : next;
        meta_sh[0][0] = item;
        if (item < total) {
            const int tt = item / NBLK;
            meta_sh[0][1] = a.pe[tt];
            meta_sh[0][2] = a.poff[tt];
            meta_sh[0][3] = a.pcnt[tt];
        }
    }
    next += gridDim.x;
    __syncthreads();
    if (meta_sh[0][0] < total)
        for (int i = threadIdx.x; i < BM; i += THREADS) rows_sh[0][i] = i < meta_sh[0][3] ? a.order[meta_sh[0][2] + i] : -1;
    int cur = 0;
    for (;;) {
        __syncthreads();                                        // this item's rows and meta are written
        const int item = meta_sh[cur][0];
        if (item >= total) break;
        const int nb = item % NBLK, e = meta_sh[cur][1], cnt = meta_sh[cur][3];
        const int nx = cur ^ 1;
        // the next item, one dependent step a stage: claim; pass entry; publish; member rows; publish
        int claim = 0, pe_v = 0, off_v = 0, cnt_v = 0, rows_v[RPT];
        auto side = [&](int s) {
            if (s == 0) {
                if (threadIdx.x == 0) claim = a.ticket ? atomicAdd(a.ticket, 1) : next;
                next += gridDim.x;
            } else if (s == 1) {
                if (threadIdx.x == 0 && claim < total) {
                    const int tt = claim / NBLK;
                    pe_v = ld_relaxed(a.pe + tt);
                    off_v = ld_relaxed(a.poff + tt);
                    cnt_v = ld_relaxed(a.pcnt + tt);
                }
            } else if (s == 2) {
                if (threadIdx.x == 0) {
                    meta_sh[nx][0] = claim;
                    meta_sh[nx][1] = pe_v;
                    meta_sh[nx][2] = off_v;
                    meta_sh[nx][3] = cnt_v;
                }
            } else if (s == 3) {
                const bool live = meta_sh[nx][0] < total;
                const int o = meta_sh[nx][2], c = meta_sh[nx][3];
#pragma unroll
                for (int j = 0; j < RPT; ++j) {
                    const int i = threadIdx.x + j * THREADS;
                    rows_v[j] = live && i < BM && i < c ? ld_relaxed(a.order + o + i) : -1;
                }
            } else if (s == 4) {
#pragma unroll
                for (int j = 0; j < RPT; ++j) {
                    const int i = threadIdx.x + j * THREADS;
                    if (i < BM) rows_sh[nx][i] = rows_v[j];
                }
            }
        };
        switch (a.k2e[e]) {                                     // block-uniform
#define GM3_CASE(K)                                                                                                   \
    case K:                                                                                                           \
        gm3_item<MATS, XM, K, MTL, NG, KS, Ring2<MATS, XM, K, MTL, NG, KS, NSA, NGR>::value, NGR, LEAN>(             \
            a, smem, rows_sh[cur], e, cnt, nb, side);                                                                 \
        break;
            GM2_WIDTHS(GM3_CASE)
#undef GM3_CASE
            default: break;
        }
        // a k loop shorter than AHEAD stages: the rest of the steps now, a barrier between each
        const int S = (a.K >> 4) / KS;
        for (int s = S; s < AHEAD; ++s) {
            __syncthreads();
            side(s);
        }
        cur = nx;
    }
}


// -- exl3_block/x3gm.cu (rot_kernel) -------------------------------------------------------------------------
// Rotated routed inputs: out_m[p] = fp16((x[p / slots] * suh_m[e]) H / sqrt 128), upstream rot_in's arithmetic
template <typename TIN> __device__ __forceinline__ float to_f(TIN v);
template <> __device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ float to_f<half>(half v) { return __half2float(v); }

template <typename TIN, int MATS>
__global__ void __launch_bounds__(256) rot_kernel(const TIN* __restrict__ x, int x_stride, const int* __restrict__ pick,
                                                  const half* __restrict__ suh0, const half* __restrict__ suh1,
                                                  half* __restrict__ out0, half* __restrict__ out1, int K, int slots,
                                                  int items) {
    const int item = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (item >= items) return;                                // warp-uniform
    const int KB = K >> 7, p = item / KB, blk = item % KB, lane = threadIdx.x & 31;
    const int e = pick[p];
    const TIN* xr = x + (size_t)(p / slots) * x_stride + blk * 128 + 4 * lane;
    float xv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) xv[j] = to_f<TIN>(xr[j]);
#pragma unroll
    for (int m = 0; m < MATS; ++m) {
        const half* suh = (m ? suh1 : suh0) + (size_t)e * K + blk * 128 + 4 * lane;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = xv[j] * __half2float(suh[j]);
        tf_exl3::fwht128(v, lane);
        half* o = (m ? out1 : out0) + (size_t)p * K + blk * 128 + 4 * lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD);
    }
}

// -- ours: the slots' combine after x3gm's down (down_combine_kernel's chain, the epilogue already in y) ----------
// out[r][d] = sum over slots q in order of fmaf(wts[r][q], y[r * slots + q][d], acc), acc from +0.0; a slot whose pick
// is not an expert adds fmaf(w, 0, acc), as down_combine_kernel with store_y 0 does.
__global__ void __launch_bounds__(128) combine_kernel(const float* __restrict__ y, const int* __restrict__ pick,
                                                      const float* __restrict__ wts, float* __restrict__ out, int D,
                                                      int slots, int E) {
    const int r = blockIdx.x;
    const int d = blockIdx.y * 128 + threadIdx.x;
    if (d >= D) return;
    float acc = 0.f;
    for (int q = 0; q < slots; ++q) {
        const int p = r * slots + q;
        const int e = pick[p];
        const float u = (e >= 0 && e < E) ? y[(size_t)p * D + d] : 0.f;
        acc = fmaf(wts[p], u, acc);
    }
    out[(size_t)r * D + d] = acc;
}

}  // namespace dsv41_x3gm

// -- exl3_block/x3gm_plan.cu ----------------------------------------------------------------------------------
namespace dsv41_x3gm_plan {

constexpr int NT = 512, NW = NT / 32, EMAX = 512;   // E <= 511: the routers take <= 512 experts (GE_MAX)

__global__ void __launch_bounds__(NT) plan_kernel(const int* __restrict__ pick, int P, int E, int bm,
                                                  int* __restrict__ order, int* __restrict__ pe,
                                                  int* __restrict__ poff, int* __restrict__ pcnt,
                                                  int* __restrict__ npass) {
    __shared__ int cnt[EMAX + 1];        // counts of values 0..E, then (scatter) the moving bases
    __shared__ int pend[EMAX];           // inclusive scan of passes an expert
    __shared__ int wc[NW][EMAX + 1];     // a chunk's per-warp counts of each value (scatter)
    __shared__ int scan_tmp[NT];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, V = E + 1;

    for (int v = tid; v < V; v += NT) cnt[v] = 0;
    __syncthreads();
    for (int i = tid; i < P; i += NT) atomicAdd(&cnt[pick[i]], 1);    // counts: order-free
    __syncthreads();

    // exclusive scans: bases of values 0..E and pend over the first E; V <= NT * 2, two elements a thread
    auto block_scan = [&](int x) {       // inclusive scan of one value a thread
        scan_tmp[tid] = x;
        __syncthreads();
        for (int o = 1; o < NT; o <<= 1) {
            const int y = tid >= o ? scan_tmp[tid - o] : 0;
            __syncthreads();
            scan_tmp[tid] += y;
            __syncthreads();
        }
        const int r = scan_tmp[tid];
        __syncthreads();
        return r;
    };
    int c0 = 2 * tid < V ? cnt[2 * tid] : 0, c1 = 2 * tid + 1 < V ? cnt[2 * tid + 1] : 0;
    const int b_end = block_scan(c0 + c1);                    // inclusive over pairs of values
    const int n0 = 2 * tid < E ? (c0 + bm - 1) / bm : 0, n1 = 2 * tid + 1 < E ? (c1 + bm - 1) / bm : 0;
    const int p_end = block_scan(n0 + n1);
    __syncthreads();
    if (2 * tid < V) cnt[2 * tid] = b_end - c0 - c1;           // base of value 2 tid
    if (2 * tid + 1 < V) cnt[2 * tid + 1] = b_end - c1;
    if (2 * tid < E) pend[2 * tid] = p_end - n1;
    if (2 * tid + 1 < E) pend[2 * tid + 1] = p_end;
    __syncthreads();

    // pass tables (counts recomputed from the bases: base[v + 1] - base[v], base[E + 1] = P)
    const int tmax = P / bm + E + 1;
    const int npe_last = E > 0 ? pend[E - 1] : 0;
    for (int t = tid; t < tmax; t += NT) {
        int lo = 0, hi = E;                                    // searchsorted(pend, t, right): first pend > t
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (pend[mid] <= t) lo = mid + 1; else hi = mid;
        }
        const int e = lo < E - 1 ? lo : E - 1;
        const int ce = (e + 1 < V ? cnt[e + 1] : P) - cnt[e];
        const int npe_e = (ce + bm - 1) / bm;
        const long long j = (long long)t - (pend[e] - npe_e);
        long long o = (long long)cnt[e] + j * bm;
        const long long cap = P - 1 > 0 ? P - 1 : 0;
        if (o > cap) o = cap;
        long long c = (long long)ce - j * bm;
        c = c < 0 ? 0 : (c > bm ? bm : c);
        pe[t] = e;
        poff[t] = (int)o;
        pcnt[t] = (int)c;
    }
    if (tid == 0) npass[0] = npe_last;
    __syncthreads();

    // stable scatter, NT pairs a chunk in index order
    for (int base = 0; base < P; base += NT) {
        for (int i = tid; i < NW * V; i += NT) (&wc[0][0])[(i / V) * (EMAX + 1) + i % V] = 0;
        __syncthreads();
        const int i = base + tid;
        const bool live = i < P;
        const int v = live ? pick[i] : -1;
        const unsigned same = __match_any_sync(0xffffffffu, v);
        const int before = __popc(same & ((1u << lane) - 1u));  // equal values in earlier lanes of the warp
        if (live && before == 0) wc[warp][v] = __popc(same);     // the warp's count of v, by its first lane
        __syncthreads();
        if (live) {
            int slot = cnt[v] + before;
            for (int w = 0; w < warp; ++w) slot += wc[w][v];
            order[slot] = i;
        }
        __syncthreads();
        for (int u = tid; u < V; u += NT) {                       // the bases move past this chunk's pairs
            int s = 0;
            for (int w = 0; w < NW; ++w) s += wc[w][u];
            cnt[u] += s;
        }
        __syncthreads();
    }
}

}  // namespace dsv41_x3gm_plan

// Instances the engine launches (exl3_x3gm.zig): v2 at GU1 (two rotated inputs) / GU0 (one) and DN0; v3 at
// v3_default's variants (gate/up two inputs: 1, one input: 4; down: 9) and v2's tiles without claim-ahead (0, 6).
template __global__ void dsv41_x3gm::gm2_kernel<2, 2, GM_GU1>(const dsv41_x3gm::Args);
template __global__ void dsv41_x3gm::gm2_kernel<2, 1, GM_GU0>(const dsv41_x3gm::Args);
template __global__ void dsv41_x3gm::gm2_kernel<1, 1, GM_DN0>(const dsv41_x3gm::Args);
#define DSV41_X3GM3(MATS, XM, MTL, NG, KS, NSA, NGR, LEAN) \
    template __global__ void dsv41_x3gm::gm3_kernel<MATS, XM, MTL, NG, KS, NSA, NGR, LEAN>(const dsv41_x3gm::Args);
DSV41_X3GM3(2, 2, 2, 8, 2, 4, 4, 1)
DSV41_X3GM3(2, 1, 2, 8, 4, 3, 4, 1)
DSV41_X3GM3(1, 1, 1, 8, 4, 4, 8, 1)
// the rotated inputs (x3gm.cu's DSV41_X3GM_ROT, bf16 rows, gate and up)
template __global__ void dsv41_x3gm::rot_kernel<__nv_bfloat16, 2>(const __nv_bfloat16* __restrict__, int,
    const int* __restrict__, const half* __restrict__, const half* __restrict__, half* __restrict__,
    half* __restrict__, int, int, int);
