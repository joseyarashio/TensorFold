# TF_DS_X3GM: ashhart / MiaAI-Lab x3gm in the p20 dsv41 engine (Round 3, Track B)

Branch `p21-x3gm` (from `dgx-spark-tp2-p20-thinksplit` @ 0d2b0be1b4). Status: **GPU-validated and SERVING since 2026-12-19 04:54 (TF_DS_X3GM=1 on both ranks; round 3 KEEP, tag v2b2-p22-x3gm).**
Results: dgx-spark-tp2-recipes `benchmarks/results/round3_x3gm_20261219/VERDICT.md`. S1: layers 0/18/23 cos >= 0.999999996, bad 0,
deterministic, v3 x1.05-1.15 at 2,048 rows (mtp.0 has bad > 0 but never runs x3gm when serving). S2: moe 245.7 -> 207.1 ms/1K,
total +9.2% (50K) / +10.8% (100K), token_sha = ctl. S3: cold prefill +10.3-13.3% (32K-100K), 30-q 28/30 same misses.

## What it is
- `TF_DS_X3GM` unset / `""` / `0`: loads nothing and prompt.moe calls `exl3_experts.prompt` exactly as p20 does.
  `1` or `3`: x3gm v3 (`gm3_kernel`: claim-ahead plus LEAN decode; Mia's default `GM_V2=1 GM_V3=1`). `2`: x3gm v2 (`gm2_kernel`).
  Any other value: model open fails with `BadX3gmMode`.
- Each prompt chunk (rows >= 64) on TP2 runs `rot` (bf16 rows -> fp16 rotated gate/up inputs), then `plan_kernel` (stable order by
  expert, 64-member passes), one gate/up launch, one down launch (every pass, every width in one launch, persistent CTAs,
  ticket-claimed items), and `combine_kernel` (the slots' `fmaf` chain in slot order, as `down_combine_kernel`).
  The shared expert takes the last slot of the same launches, as in p20.
- The kernels are taken verbatim from tf-patched 48e1dc43: `x3gm.cu` (helpers, Args, tile table, rot), `x3gm2.cuh` (v2),
  `x3gm3.cu` (v3), `x3gm_plan.cu`, plus `cb_pair` / `Fmt` / `LaneMap` (experts_grouped.cuh), `mma16816` / `fwht128`
  (exl3_decode.cuh) and the cp.async / ldmatrix / mma PTX (common/). The only new kernel is `combine_kernel`.
  No FP8 (patch 0111), no GU2, no PF_4K.
- Fallback to the p20 path for each layer: widths outside K2S {3,4,5,6,7,8,10}, an expert whose gate and up widths differ,
  the 2D split (world 4), E >= 512, D or I not a multiple of 128, more than 32 slots.
  The nixlab 1214 pack (routed K2 6, layers 18-22 K2 4, shared K2 10/8, MTP K2 8) is fully covered.
- Weight layout: no change. weights.zig keeps expert trellises as the rank cache stores them ([K/16, N/16, 4 K2] int32 words,
  packed expert after expert, int64 pointer tables). Only dense linears are re-laid into strips (weights.zig:144-151).
  That is x3gm's ragged "tables" mode (`tp0` / `tp1`), the same one Mia's engine uses. Per-expert widths come from the
  existing int32 k2 tables.
- Memory: x3gm's rows reuse the served prompt scratch (rotated xg/xu and y in `xs.z`, Xd in `xs.xg`), placed after
  `TF_DS_PROMPT_ALIAS`. The only new allocation is the plan tables (~0.1 MiB per chunk buffer). The x3gm fatbin adds ~6 MB
  to the binary; the module loads only when the env is on.

## Exactness
- Not bit-identical to p20. The served `grouped_mma` folds 4 K splits for gate/up and `grouped_rows` sums down's K chains
  in another order; x3gm runs one ascending-k mma chain per output. The products are the same (same rotated fp16 inputs,
  same trellis decode) and every epilogue rounding is the same (fwht128, HAD, svh/suh, ACT_F32 SwiGLU, fp16 Xd, fp32 y).
  So this is an fp32 summation reordering: allowed by Johnny's rule only after the needles and the 30-question bank pass.
- Both ranks must use the same `TF_DS_X3GM` value. A mismatch does not hang, but it mixes summation orders.
- x3gm is run-to-run deterministic by design: a fixed chain per output, and the ticket only decides which CTA runs an item.
  The harness checks this.

## Files
- `zig/kernels/cuda/dsv41/x3gm.cu`: the device code (compiled with the torch flags, `-O3`, sm_121).
- `zig/src/families/dsv41/exl3_x3gm.zig`: modes, shapes, symbols, Args, plan on the host, fallback rule, launches, 8 unit tests.
- `prompt.zig` (Engine.x3, Chunk.x3s, x3Scratch, moe dispatch), `model.zig` (load and log), `weights.zig`
  (k2 width sets, gu_same, loadLayerExperts), `cuda/kernels.zig` and `build/cuda.zig` (fatbin `dsv41_x3gm`, steps
  `tf-dsv41-lanes` and `tf-dsv41-x3gm-check`).
- `zig/src/families/dsv41/x3gm_check_main.zig`: the GPU parity + speed harness.
- `zig/tests/dsv41/x3gm/run_x3gm_check.sh`, `run_x3gm_prof.sh`: the GPU runs below.

## Build (CPU only; done; commands as run)
```
# the fatbin set: a COPY of prod's plus x3gm (never touch TensorFold-dsv41-zig/fatbins)
cp -a ~/TensorFold-dsv41-zig/fatbins ~/TensorFold-dsv41-zig/fatbins.x3gm
systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=1G nice -n 19 /usr/local/cuda/bin/nvcc -fatbin \
  -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ \
  --expt-relaxed-constexpr -std=c++20 -O3 -diag-suppress 177 -gencode=arch=compute_121,code=sm_121 \
  -o ~/TensorFold-dsv41-zig/fatbins.x3gm/dsv41_x3gm.fatbin zig/kernels/cuda/dsv41/x3gm.cu          # ~40 s, nvcc 13.0.88
# rank0 server + rank1 lanes + harness
S="systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=1G nice -n 19"
$S zig build tf-dsv41-lanes tf-dsv41-x3gm-check -j1 -Doptimize=fast -Dfatbins=$HOME/TensorFold-dsv41-zig/fatbins.x3gm -p $HOME/TensorFold-dsv41-zig/out.p21x3gm   # 48 s, 1.28 GiB RSS
$S zig build native -j1 -Doptimize=fast -Dfatbins=$HOME/TensorFold-dsv41-zig/fatbins.x3gm -p $HOME/TensorFold-dsv41-zig/out.p21x3gm                               # 79 s, 3.17 GiB RSS (at the cap)
# control rank1 lanes from unmodified p20 + the round-2 log patch (commit 1a4e1c52de), git archive copy
git archive 1a4e1c52de | tar -x -C ~/.cache/x3gm-control-src
(cd ~/.cache/x3gm-control-src && $S zig build tf-dsv41-lanes -j1 -Doptimize=fast -Dfatbins=$HOME/TensorFold-dsv41-zig/fatbins -p $HOME/TensorFold-dsv41-zig/out.p20lanes)   # 34 s
rsync -a out.p21x3gm/{bin,native} 10.100.184.1:~/TensorFold-dsv41-zig/out.p21x3gm/ ; rsync -a out.p20lanes/bin 10.100.184.1:~/TensorFold-dsv41-zig/out.p20lanes/
```

## Artifacts (built from 8f2f60b009; sha256)
- `out.p21x3gm/native/bin/tensorfold-native` fafc2eaeb27eb992a4251769651a2166c394ab5e38544f66795b47521a9bf31c
- `out.p21x3gm/bin/tf-dsv41-lanes` 8b94e00871f5f1fab4312d1564e078106850193de0335c747188a7136198c63e (also on Node2)
- `out.p21x3gm/bin/tf-dsv41-x3gm-check` 2f96ff357b6fc23c621072107fa9c177b4f664066066c4237f7943b3dd71a2d7
- `out.p20lanes/bin/tf-dsv41-lanes` (control, 1a4e1c52de) ad61f6b59ac9e71d7a4330c23f018a9aa99172afedcac8446ed246c0024c304e (also on Node2)
- `fatbins.x3gm/dsv41_x3gm.fatbin` 0d28fa210f2a9abc6ec3142c88f28ca8fcff723ae5c38f889a61d321264c0a4f (the other 21 are prod's, md5-identical)
- Rebuilding from the same commit gives other hashes because embedded paths and build ids differ; use these hashes to identify the binaries, not to check reproducibility.

## CPU tests (done)
- lanes 57/57, engine_api 46/46, server 162/163 (known `late_system_test`).
- dsv41 module (all 7 x3gm tests pass; per-test results otherwise identical to unmodified p20, which also has 2
  NotADecodeWindow failures and a SEGV in `lanes.test.a prompt with images does not cut in ...`):
```
echo 'pub const with_kernels: bool = false;' > /tmp/kopts.zig; Z=zig/src
zig test -lc [--test-filter x3gm] --dep cuda --dep lanes --dep core --dep fabric -Mroot=$Z/families/dsv41/dsv41.zig \
 --dep kernel_options --dep stagger -Mcuda=$Z/cuda/root.zig -Mkernel_options=/tmp/kopts.zig -Mstagger=$Z/core/stagger.zig \
 --dep grammar -Mlanes=$Z/core/lanes/lanes.zig -Mgrammar=$Z/core/grammar/grammar.zig \
 --dep tokenizer -Mcore=$Z/core/root.zig -Mtokenizer=$Z/core/tokenizer/tokenizer.zig -Mfabric=$Z/fabric/fabric.zig
```

## GPU step 1: kernel parity + speed (one GPU, rank-0 weights, prod stopped on Node1)
```
docker stop dsv41-rank0           # (or the whole pair for step 2)
zig/tests/dsv41/x3gm/run_x3gm_check.sh ~/.cache/x3gm-prof/results/check.jsonl
#  = tf-dsv41-x3gm-check MODEL CACHE KIT --rank 0 --layers 0,18,23 --rows 512,2048,4096 --reps 5 --mtp 1
#  inside tensorfold-glm53:v0.6.0; layer 0: routed K2 6 + shared K2 10; 18: K2 4 + 8; 23: K2 6 + 8; mtp.0: K2 8 (4 slots)
~/start-dsv41.sh                  # restore; check /health, md5 of /proc/<pid>/exe, 1-token chat via :8889
```
Each (layer, rows) prints the served ms, then x3gm v2 / v3: `ms`, `speedup`, `max_abs`, `max_rel`, `cos`, `bad`
(|d| > 1e-3 + 1e-2|ref|), `exact_frac`, `nonfinite`, `deterministic`. Gate to go on: every case finite, cos >= 0.9999,
deterministic (exit 0). Synthetic inputs: N(0, 0.5) bf16 rows; 6 distinct routed experts per row plus the shared
expert (weight 1). Memory: a layer's experts (~1.5 GiB) plus scratch at 4096 rows (~1.2 GiB).
K2 values the checkpoint does not have (3, 5, 7) are not exercised; v2/v3 dispatch them through the same templated item.

## GPU step 2: end-to-end cold prefill A/B (both ranks, prod stopped on both nodes)
Requests: round 2's cold nonce prompts in `~/.cache/round2-profile/req/` (`p50k_x2.json`, `p100k_x2.json`: 2 x 49,859 and
2 x 99,973 tokens, max_tokens 1). Their nonces are fixed, so the token_sha values are comparable between arms (lanes has no prompt cache).
```
ssh 10.100.184.1 docker stop dsv41-rank1; docker stop dsv41-rank0
B=zig/tests/dsv41/x3gm/run_x3gm_prof.sh
$B p50k  ~/.cache/round2-profile/req/p50k_x2.json  ctl      # control: p20 lanes, no x3gm
$B p50k  ~/.cache/round2-profile/req/p50k_x2.json  x3gm0    # new binary, env 0: must match ctl's token_sha
$B p50k  ~/.cache/round2-profile/req/p50k_x2.json  x3gm     # TF_DS_X3GM=1 (v3)
$B p50k  ~/.cache/round2-profile/req/p50k_x2.json  x3gm2    # TF_DS_X3GM=2 (v2), optional
$B p100k ~/.cache/round2-profile/req/p100k_x2.json ctl
$B p100k ~/.cache/round2-profile/req/p100k_x2.json x3gm
$B p50k  ~/.cache/round2-profile/req/p50k_x2.json  x3gm nsys   # optional kernel table (run nsys stats inside the image)
PROFILE=0 $B needles ~/.cache/x3gm-prof/req/needles.json x3gm   # requests that DECODE: --profile 2 dies at the first decode step
~/start-dsv41.sh   # restore; verify md5 rank0 f0bf180b... rank1 19b96878..., 1-token chat, proxy, watchdog
```
Logs: `~/.cache/x3gm-prof/results/raw/<tag>_<arm>_rank{0,1}.log`. Compare the `prefill_phases_total_ms` "moe" phase and
`seconds` per request against round 2 (moe 245 ms/1K, total 469 ms/1K). Analyze with round 2's `analyze.py` after
pointing `R` at the new raw dir and renaming the runs (it reads `<tag>_rank{0,1}.log`). About 15-20 minutes of downtime.
Expect x3gm token_sha to differ from ctl (the reordering) while x3gm0 equals ctl.

## GPU step 3 (only if steps 1-2 are positive): quality gate and serve A/B
Rank0 binary `out.p21x3gm/native/bin/tensorfold-native`. Rank1 uses `out.p21x3gm/bin/tf-dsv41-lanes` (rank1 also runs prompt
chunks, so it must be the same build and env). Set `TF_DS_X3GM=1` in both rank scripts' docker env. Run the
p20-engine-patching.md round procedure, but expect the exactness hard-stop to fire (token_sha changes by design). Replace
it with: needles + the 30-question bank (same failing IDs = no quality change) + the decode gate. Keep only if positive.

## Remaining work / estimates
- Step 1 + step 2: ~30 min of downtime, no code. If v3 is slower than served at 2,048 rows, try v2 (env 2) before tuning.
- If positive and lossless: GU2 (128-member gate/up passes, `gm2_kernel<2,2,GM_GU2>`, needs 4,096-row chunks to fill)
  is a ~1 day follow-up once bertholomus' 4096-row passes are ported.
- Not done: draft.zig's EXACT_ROWS+ drafter path still uses the served experts (it never sees 2,048-row chunks). The
  4-node 2D split ignores the env.
