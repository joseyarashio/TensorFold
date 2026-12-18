//! TF_DS_X3GM: a prompt chunk's routed experts (and the shared one, the last slot) through ashhart / MiaAI-Lab's x3gm
//! (kernels/cuda/dsv41/x3gm.cu): rot, plan, one gate / up launch and one down launch over every pass (gm2_kernel v2 or
//! gm3_kernel v3: each output one mma chain over ascending k from +0.0, the 64-member passes a plan gives each
//! expert), then the slots' combine. Unset or 0: exl3_experts.prompt, the served path, untouched.
//!
//! Not the served bits: the served grouped_mma folds 4 K splits (gate / up) and grouped_rows sums its K chains in
//! another order, so x3gm's sums are a different fp32 reordering of the same products. Lossless by Johnny's rule only
//! after needles and the 30-question bank. Every input (the rotated rows, the trellises, the scales) and every
//! epilogue rounding (fwht128, HAD, the svh / suh scales, ACT_F32 SwiGLU, fp16 Xd) is the served path's.
//!
//! Layout: weights.zig keeps each expert's trellis as the rank cache holds it ([K/16, N/16, 4 K2] int32 words, packed
//! expert after expert, the pointer tables int64) and only the dense linears in strips, which is x3gm's ragged stack
//! ("tables": tp0 / tp1 per expert) as Mia's engine reads it. The per-expert widths are weights' k2 tables (int32 [E]).
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");
const exl3_experts = @import("exl3_experts.zig");

/// x3gm.K2S: the widths gm2_kernel / gm3_kernel dispatch (GM2_WIDTHS).
pub const k2s = [_]u32{ 3, 4, 5, 6, 7, 8, 10 };
/// k2s as bits (bit K2).
pub const k2_mask: u32 = blk: {
    var m: u32 = 0;
    for (k2s) |w| m |= @as(u32, 1) << w;
    break :blk m;
};
/// Members a pass of every tile the engine launches (NG 8): x3gm.BM.
pub const bm: usize = 64;
/// Tile tables (MTL, NG, KS, NSA, NGR), x3gm.cu's GM_GU0 / GM_GU1 / GM_DN0.
pub const gu0 = [5]u32{ 2, 8, 4, 3, 4 };
pub const gu1 = [5]u32{ 2, 8, 2, 4, 4 };
pub const dn0 = [5]u32{ 2, 8, 4, 4, 8 };
/// sm_121's opt-in dynamic shared memory a CTA.
pub const smem_max: usize = 101376;
/// plan_kernel's limit (EMAX 512, E <= 511).
pub const plan_max_experts = 512;

pub const Mode = enum(u8) {
    off = 0,
    v2 = 2,
    v3 = 3,
};

/// TF_DS_X3GM: unset, "" or "0" off (the served path); "1" or "3" v3 (Mia's default, GM_V2=1 GM_V3=1); "2" v2.
pub fn parseMode(v: ?[]const u8) !Mode {
    const s = std.mem.trim(u8, v orelse return .off, " \t\r\n");
    if (s.len == 0 or std.mem.eql(u8, s, "0")) return .off;
    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "3")) return .v3;
    if (std.mem.eql(u8, s, "2")) return .v2;
    return error.BadX3gmMode;
}

pub fn modeEnv() !Mode {
    return parseMode(if (std.c.getenv("TF_DS_X3GM")) |v| std.mem.span(v) else null);
}

/// x3gm.cu Cfg<MATS, XM, K2, tile>: threads and dynamic shared memory of one width's instance.
pub const Shape = struct {
    threads: u32,
    smem: u32,

    pub fn of(mats: u32, xm: u32, k2: u32, t: [5]u32) Shape {
        const mtl, const ng, const ks, const nsa, const ngr = t;
        const rows = ng * 8;
        const w = mats * (8 / mtl);
        const a_bytes: usize = @as(usize, xm) * rows * (ks * 16) * 2;
        const w_bytes: usize = @as(usize, mats) * ks * 8 * (4 * k2) * 4;
        const ring = nsa * (a_bytes + w_bytes);
        const epi: usize = @as(usize, mats) * (ngr * 8) * 132 * 4;
        return .{ .threads = w * 32, .smem = @intCast(@max(ring, epi)) };
    }
};

/// x3gm2.cuh Smem2<MATS, XM, tile>: the widest width's shared memory, each width's ring cut (Ring2) to keep two CTAs
/// an SM when K2 4's instance gets two (MINB 2).
pub fn gm2Shape(mats: u32, xm: u32, t: [5]u32) Shape {
    const mtl, const ng, const ks, const nsa, const ngr = t;
    const four = Shape.of(mats, xm, 4, t);
    const two_ctas = 2 * (@as(usize, four.smem) + 1536) <= 102400 and four.threads <= 256 and mtl * ng <= 16;
    var smem: u32 = 0;
    for (k2s) |k2| {
        const stage: usize = @as(usize, xm) * (ng * 8) * (ks * 16) * 2 + @as(usize, mats) * ks * 8 * (4 * k2) * 4;
        var ring: u32 = nsa;
        if (two_ctas) {
            while (ring > 2 and 2 * (stage * ring + 1536) > 102400) ring -= 1;
        }
        smem = @max(smem, Shape.of(mats, xm, k2, .{ mtl, ng, ks, ring, ngr }).smem);
    }
    return .{ .threads = four.threads, .smem = smem };
}

/// x3gm v3's variants the fatbin holds (exl3_x3gm.zig and x3gm.cu's instance list agree): v3_default's.
pub const V3 = struct { mats: u32, xm: u32, t: [5]u32, lean: u32 };
pub const v3_gu2 = V3{ .mats = 2, .xm = 2, .t = .{ 2, 8, 2, 4, 4 }, .lean = 1 }; // Mia v3_default.gu[1]
pub const v3_gu1 = V3{ .mats = 2, .xm = 1, .t = .{ 2, 8, 4, 3, 4 }, .lean = 1 }; // v3_default.gu[0]
pub const v3_dn = V3{ .mats = 1, .xm = 1, .t = .{ 1, 8, 4, 4, 8 }, .lean = 1 }; // v3_default.dn (variant 9)

pub fn gm3Symbol(comptime v: V3) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN10dsv41_x3gm10gm3_kernelILi{d}ELi{d}ELi{d}ELi{d}ELi{d}ELi{d}ELi{d}ELi{d}EEEvNS_4ArgsE", .{ v.mats, v.xm, v.t[0], v.t[1], v.t[2], v.t[3], v.t[4], v.lean });
}

pub fn gm2Symbol(comptime mats: u32, comptime xm: u32, comptime t: [5]u32) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN10dsv41_x3gm10gm2_kernelILi{d}ELi{d}ELi{d}ELi{d}ELi{d}ELi{d}ELi{d}EEEvNS_4ArgsE", .{ mats, xm, t[0], t[1], t[2], t[3], t[4] });
}

pub const rot_symbol = "_ZN10dsv41_x3gm10rot_kernelI13__nv_bfloat16Li2EEEvPKT_iPKiPK6__halfS9_PS7_SA_iii";
pub const plan_symbol = "_ZN15dsv41_x3gm_plan11plan_kernelEPKiiiiPiS2_S2_S2_S2_";
pub const combine_symbol = "_ZN10dsv41_x3gm14combine_kernelEPKfPKiS1_Pfiii";

/// x3gm.cu's Args, passed by value.
pub const Args = extern struct {
    x0: u64 = 0,
    x1: u64 = 0,
    t0: u64 = 0,
    t1: u64 = 0,
    tp0: u64 = 0,
    tp1: u64 = 0,
    k2e: u64 = 0, // int32 [E] each expert's K2
    order: u64 = 0,
    pe: u64 = 0,
    poff: u64 = 0,
    pcnt: u64 = 0,
    npass: u64 = 0,
    ticket: u64 = 0,
    sv0: u64 = 0,
    sv1: u64 = 0,
    sd: u64 = 0,
    xd: u64 = 0,
    y: u64 = 0,
    K: c_int = 0,
    N: c_int = 0,
    limit: f32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Args) == 160 and @offsetOf(Args, "k2e") == 48 and @offsetOf(Args, "K") == 144 and @offsetOf(Args, "limit") == 152);
}

/// x3gm.plan's table length: P / bm + E + 1 passes at most.
pub fn planPasses(pairs: usize, experts: usize, members: usize) usize {
    return pairs / members + experts + 1;
}

/// plan_kernel on the host, the same integers (the unit tests' reference; the GPU harness compares the device's):
/// order = stable argsort(pick); pass t -> expert pe[t], first index poff[t], members pcnt[t] (<= members); npass.
/// Every pick must be in [0, E].  (E is the experts the passes cover; the value E itself is an unrouted slot.)
pub fn planHost(pick: []const i32, E: usize, members: usize, order: []i32, pe: []i32, poff: []i32, pcnt: []i32) !usize {
    const P = pick.len;
    if (order.len < P) return error.Shape;
    const V = E + 1;
    var cnt: [plan_max_experts + 1]usize = @splat(0);
    if (E < 1 or E >= plan_max_experts) return error.Shape;
    for (pick) |v| {
        if (v < 0 or v > E) return error.BadPick;
        cnt[@intCast(v)] += 1;
    }
    var base: [plan_max_experts + 1]usize = undefined;
    var acc: usize = 0;
    for (0..V) |v| {
        base[v] = acc;
        acc += cnt[v];
    }
    // the passes: expert after expert, ceil(cnt / members) each
    var t: usize = 0;
    const tmax = planPasses(P, E, members);
    for (0..E) |e| {
        var j: usize = 0;
        while (j * members < cnt[e]) : (j += 1) {
            if (t >= tmax or t >= pe.len) return error.Shape;
            pe[t] = @intCast(e);
            poff[t] = @intCast(base[e] + j * members);
            pcnt[t] = @intCast(@min(members, cnt[e] - j * members));
            t += 1;
        }
    }
    // the stable scatter
    var at = base;
    for (pick, 0..) |v, i| {
        const u: usize = @intCast(v);
        order[at[u]] = @intCast(i);
        at[u] += 1;
    }
    return t;
}

pub const Kernels = struct {
    module: cuda.Module,
    rot: cuda.Function,
    plan: cuda.Function,
    combine: cuda.Function,
    gu2: Gm, // v2 gate / up, two rotated inputs (GU1)
    dn2: Gm, // v2 down (DN0)
    gu3: Gm, // v3 gate / up, two inputs (v3_default.gu[1])
    dn3: Gm, // v3 down (v3_default.dn)
    sms: u32,

    pub const Gm = struct { f: cuda.Function, threads: u32, smem: u32, per_sm: u32 };

    pub fn load(d: *const cuda.Driver, image: []const u8, sms: u32, optin: u32) !Kernels {
        var m = try cuda.Module.load(d, image);
        errdefer m.unload();
        return .{
            .module = m,
            .rot = try m.function(rot_symbol),
            .plan = try m.function(plan_symbol),
            .combine = try m.function(combine_symbol),
            .gu2 = try resolve(m, gm2Symbol(2, 2, gu1), gm2Shape(2, 2, gu1), optin),
            .dn2 = try resolve(m, gm2Symbol(1, 1, dn0), gm2Shape(1, 1, dn0), optin),
            .gu3 = try resolve(m, gm3Symbol(v3_gu2), gm2Shape(v3_gu2.mats, v3_gu2.xm, v3_gu2.t), optin),
            .dn3 = try resolve(m, gm3Symbol(v3_dn), gm2Shape(v3_dn.mats, v3_dn.xm, v3_dn.t), optin),
            .sms = sms,
        };
    }

    /// Whether `mode`'s gate / up and down instances got at least one CTA an SM (else the served path runs).
    pub fn fits(k: *const Kernels, mode: Mode) bool {
        return switch (mode) {
            .off => false,
            .v2 => k.gu2.per_sm > 0 and k.dn2.per_sm > 0,
            .v3 => k.gu3.per_sm > 0 and k.dn3.per_sm > 0,
        };
    }

    pub fn unload(k: *Kernels) void {
        k.module.unload();
        k.* = undefined;
    }
};

/// x3gm.cu launch<>'s first call: the shared memory attribute, then the CTAs an SM it allows (0: it does not fit).
fn resolve(m: cuda.Module, name: [:0]const u8, s: Shape, optin: u32) !Kernels.Gm {
    const f = try m.function(name);
    const static: u32 = @intCast(try f.attribute(.shared_size_bytes));
    if (static > optin or s.smem > optin - static) {
        std.log.warn("x3gm: {s} needs {d} + {d} B shared > {d}: not launched", .{ name, static, s.smem, optin });
        return .{ .f = f, .threads = s.threads, .smem = s.smem, .per_sm = 0 };
    }
    try f.allowDynamicShared(s.smem);
    return .{ .f = f, .threads = s.threads, .smem = s.smem, .per_sm = try f.occupancy(s.threads, s.smem) };
}

/// A chunk's x3gm buffers (device addresses the caller allocated with sizes()).
pub const Scratch = struct {
    rows: usize,
    slots: usize,
    xg: u64, // fp16 [rows * slots, D]
    xu: u64, // fp16 [rows * slots, D]
    xd: u64, // fp16 [rows * slots, I]
    y: u64, // fp32 [rows * slots, D]
    order: u64, // int32 [rows * slots]
    pe: u64, // int32 [planPasses]
    poff: u64,
    pcnt: u64,
    npass: u64, // int32 [1]
    ticket: u64, // int32 [2]: gate / up's, down's (zeroed before each launch)
};

/// Why a layer's experts cannot take x3gm (null: they can): the caller falls back to exl3_experts.prompt.
pub fn unsupported(ex: weights.Experts, slots: usize, r: usize, sc_rows: usize) ?[]const u8 {
    if (r == 0 or r > sc_rows) return "rows";
    if (ex.count < 1 or ex.count >= plan_max_experts) return "experts";
    if (slots > 32) return "slots";
    if (ex.dims % 128 != 0 or ex.width % 128 != 0) return "shape";
    if (ex.down_k != ex.width or ex.down_n != ex.dims) return "2d";
    // every width one gm2 / gm3 dispatches (an expert's gate and up at one width: the gate / up launch reads
    // gate_k2 for both, as Mia's plan.zig refuses w1 / w3 of different widths)
    if (ex.k2_set_gu == 0 or ex.k2_set_d == 0) return "k2";
    if ((ex.k2_set_gu | ex.k2_set_d) & ~k2_mask != 0) return "k2";
    if (!ex.gu_same) return "k2";
    // K in whole stages of every launched tile: gate / up K = D (KS 2 or 4), down K = I (KS 4)
    if ((ex.dims / 16) % 4 != 0 or (ex.width / 16) % 4 != 0) return "k";
    return null;
}

fn launch(f: cuda.Function, s: cuda.Stream, grid: [3]usize, block: usize, shared: usize, args: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = @intCast(block) }, .shared = @intCast(shared) }, s, args);
}

fn i32a(a: *cuda.Args, v: usize) void {
    a.add(@as(c_int, @intCast(v)));
}

fn gm(k: *const Kernels, g: Kernels.Gm, s: cuda.Stream, args: Args) !void {
    if (g.per_sm == 0) return error.Unsupported;
    var a: cuda.Args = .{};
    a.add(args);
    try launch(g.f, s, .{ k.sms * g.per_sm, 1, 1 }, g.threads, g.smem, &a);
}

/// routed(x, pick, wts, ...) on a prompt chunk through x3gm: out fp32 [R, D] = each row's slots' expert outputs
/// weighted by wts, summed in slot order (as exl3_experts.prompt's down_combine). x bf16 [R, D] (row stride
/// x_stride), pick int32 / wts fp32 [R, slots]. Seven launches on `s`: rot, plan, ticket zero, gate / up, down, combine.
pub fn prompt(k: *const Kernels, mode: Mode, s: cuda.Stream, ex: weights.Experts, sc: Scratch, x: u64, x_stride: usize, pick: u64, wts: u64, out: u64, r: usize, limit: f32) !void {
    std.debug.assert(mode != .off);
    if (unsupported(ex, sc.slots, r, sc.rows)) |_| return error.UnsupportedShape;
    const d: usize = ex.dims;
    const i: usize = ex.width;
    const e: usize = ex.count;
    const slots = sc.slots;
    const p = r * slots;

    // rot: xg / xu [P, D] = fp16((x[p / slots] * suh[e]) H / sqrt 128), every pair (every pick is an expert)
    var a: cuda.Args = .{};
    a.add(x);
    i32a(&a, x_stride);
    for ([_]u64{ pick, ex.suh_g, ex.suh_u, sc.xg, sc.xu }) |v| a.add(v);
    const items = p * (d / 128);
    for ([_]usize{ d, slots, items }) |v| i32a(&a, v);
    try launch(k.rot, s, .{ (items + 7) / 8, 1, 1 }, 256, 0, &a);

    // plan: one stable order of every pair by expert, 64-member passes (gate / up and down share it)
    a = .{};
    a.add(pick);
    for ([_]usize{ p, e, bm }) |v| i32a(&a, v);
    for ([_]u64{ sc.order, sc.pe, sc.poff, sc.pcnt, sc.npass }) |v| a.add(v);
    try launch(k.plan, s, .{ 1, 1, 1 }, 512, 0, &a);
    try s.d.check(s.d.api.cuMemsetD32Async(sc.ticket, 0, 2, s.handle), "cuMemsetD32Async");

    const tab = Args{ .order = sc.order, .pe = sc.pe, .poff = sc.poff, .pcnt = sc.pcnt, .npass = sc.npass };
    var gu = tab;
    gu.x0 = sc.xg;
    gu.x1 = sc.xu;
    gu.tp0 = ex.gate_ptr;
    gu.tp1 = ex.up_ptr;
    gu.k2e = ex.gate_k2;
    gu.ticket = sc.ticket;
    gu.sv0 = ex.svh_g;
    gu.sv1 = ex.svh_u;
    gu.sd = ex.suh_d;
    gu.xd = sc.xd;
    gu.K = @intCast(d);
    gu.N = @intCast(i);
    gu.limit = limit;
    try gm(k, if (mode == .v3) k.gu3 else k.gu2, s, gu);

    var dn = tab;
    dn.x0 = sc.xd;
    dn.x1 = sc.xd;
    dn.tp0 = ex.down_ptr;
    dn.tp1 = ex.down_ptr;
    dn.k2e = ex.down_k2;
    dn.ticket = sc.ticket + 4;
    dn.sv0 = ex.svh_d;
    dn.y = sc.y;
    dn.K = @intCast(i);
    dn.N = @intCast(d);
    try gm(k, if (mode == .v3) k.dn3 else k.dn2, s, dn);

    a = .{};
    for ([_]u64{ sc.y, pick, wts, out }) |v| a.add(v);
    for ([_]usize{ d, slots, e }) |v| i32a(&a, v);
    try launch(k.combine, s, .{ r, (d + 127) / 128, 1 }, 128, 0, &a);
}

test "TF_DS_X3GM modes: unset and 0 are the served path" {
    try std.testing.expectEqual(Mode.off, try parseMode(null));
    try std.testing.expectEqual(Mode.off, try parseMode(""));
    try std.testing.expectEqual(Mode.off, try parseMode("0"));
    try std.testing.expectEqual(Mode.v3, try parseMode("1"));
    try std.testing.expectEqual(Mode.v3, try parseMode(" 3\n"));
    try std.testing.expectEqual(Mode.v2, try parseMode("2"));
    try std.testing.expectError(error.BadX3gmMode, parseMode("yes"));
}

test "x3gm shapes as Mia's tuner: v2 GU1 / DN0, v3 variants, every width fits sm_121" {
    // G6 gate/up GU0 at K2 6, one input (exl3_block_exl3.zig's test): 3 x (64 x 64 x 2 + 2 x 4 x 8 x 24 x 4)
    const s = Shape.of(2, 1, 6, gu0);
    try std.testing.expectEqual(@as(u32, 256), s.threads);
    try std.testing.expectEqual(@as(u32, 3 * (64 * 64 * 2 + 2 * 4 * 8 * 24 * 4)), s.smem);
    const g0 = gm2Shape(2, 1, gu0);
    try std.testing.expectEqual(@as(u32, 256), g0.threads);
    try std.testing.expect(2 * (@as(usize, g0.smem) + 1536) <= 102400);
    for ([_]Shape{ gm2Shape(2, 2, gu1), gm2Shape(1, 1, dn0), gm2Shape(v3_gu2.mats, v3_gu2.xm, v3_gu2.t), gm2Shape(v3_dn.mats, v3_dn.xm, v3_dn.t) }) |x| {
        try std.testing.expect(x.smem > 0 and x.smem + 4 * 64 + 4 <= smem_max);
        try std.testing.expect(x.threads <= 1024);
    }
    // threads: MATS x (8 / MTL) warps: v2 gate / up 2 x 4, v2 down 1 x 4, v3 down (MTL 1) 1 x 8
    try std.testing.expectEqual(@as(u32, 256), gm2Shape(2, 2, gu1).threads);
    try std.testing.expectEqual(@as(u32, 128), gm2Shape(1, 1, dn0).threads);
    try std.testing.expectEqual(@as(u32, 256), gm2Shape(v3_dn.mats, v3_dn.xm, v3_dn.t).threads);
}

test "x3gm symbols are the instances x3gm.cu builds" {
    try std.testing.expectEqualStrings("_ZN10dsv41_x3gm10gm2_kernelILi2ELi2ELi2ELi8ELi2ELi4ELi4EEEvNS_4ArgsE", gm2Symbol(2, 2, gu1));
    try std.testing.expectEqualStrings("_ZN10dsv41_x3gm10gm2_kernelILi1ELi1ELi2ELi8ELi4ELi4ELi8EEEvNS_4ArgsE", gm2Symbol(1, 1, dn0));
    try std.testing.expectEqualStrings("_ZN10dsv41_x3gm10gm3_kernelILi2ELi2ELi2ELi8ELi2ELi4ELi4ELi1EEEvNS_4ArgsE", gm3Symbol(v3_gu2));
    try std.testing.expectEqualStrings("_ZN10dsv41_x3gm10gm3_kernelILi1ELi1ELi1ELi8ELi4ELi4ELi8ELi1EEEvNS_4ArgsE", gm3Symbol(v3_dn));
}

/// plan_kernel's integers, checked: a pass a (expert, 64 members), members in index order, nothing lost.
fn checkPlan(pick: []const i32, E: usize, members: usize) !void {
    const a = std.testing.allocator;
    const P = pick.len;
    const tmax = planPasses(P, E, members);
    const order = try a.alloc(i32, P);
    defer a.free(order);
    const pe = try a.alloc(i32, tmax);
    defer a.free(pe);
    const poff = try a.alloc(i32, tmax);
    defer a.free(poff);
    const pcnt = try a.alloc(i32, tmax);
    defer a.free(pcnt);
    const n = try planHost(pick, E, members, order, pe, poff, pcnt);
    try std.testing.expect(n <= tmax);
    // order is a permutation, sorted by pick, stable
    const seen = try a.alloc(bool, P);
    defer a.free(seen);
    @memset(seen, false);
    for (order, 0..) |o, j| {
        const u: usize = @intCast(o);
        try std.testing.expect(!seen[u]);
        seen[u] = true;
        if (j > 0) {
            const prev: usize = @intCast(order[j - 1]);
            try std.testing.expect(pick[prev] < pick[u] or (pick[prev] == pick[u] and prev < u));
        }
    }
    // the passes cover every routed pair exactly once, each within one expert and at most `members`
    var covered: usize = 0;
    for (0..n) |t| {
        try std.testing.expect(pcnt[t] >= 1 and pcnt[t] <= members);
        const e = pe[t];
        for (0..@intCast(pcnt[t])) |m| try std.testing.expectEqual(e, pick[@intCast(order[@as(usize, @intCast(poff[t])) + m])]);
        if (t > 0) try std.testing.expect(pe[t - 1] < e or (pe[t - 1] == e and poff[t - 1] + pcnt[t - 1] == poff[t]));
        covered += @intCast(pcnt[t]);
    }
    var routed: usize = 0;
    for (pick) |v| routed += @intFromBool(v < E);
    try std.testing.expectEqual(routed, covered);
}

test "x3gm plan: a TP2 chunk (2,048 rows x 7 slots, 385 experts), skewed, tiny and unrouted slots" {
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const rnd = prng.random();
    const a = std.testing.allocator;
    for ([_]usize{ 64, 512, 2048, 4096 }) |rows| {
        const pick = try a.alloc(i32, rows * 7);
        defer a.free(pick);
        for (0..rows) |r| {
            for (0..6) |q| pick[r * 7 + q] = @intCast(rnd.uintLessThan(u32, 384));
            pick[r * 7 + 6] = 384; // the shared expert, the last slot
        }
        try checkPlan(pick, 385, bm);
        // the shared expert's passes: ceil(rows / 64)
        var order: [4096 * 7]i32 = undefined;
        var pe: [4096 * 7 / 64 + 386]i32 = undefined;
        var poff: [pe.len]i32 = undefined;
        var pcnt: [pe.len]i32 = undefined;
        const n = try planHost(pick, 385, bm, order[0..pick.len], &pe, &poff, &pcnt);
        var shared: usize = 0;
        for (pe[0..n]) |e| shared += @intFromBool(e == 384);
        try std.testing.expectEqual((rows + 63) / 64, shared);
    }
    // every pair on one expert; one pair; a slot routed nowhere (pick == E) is left out of the passes
    var one: [300]i32 = @splat(5);
    try checkPlan(&one, 385, bm);
    var single = [_]i32{0};
    try checkPlan(&single, 385, bm);
    var some = [_]i32{ 3, 385, 3, 1, 385, 0 };
    try checkPlan(&some, 385, bm);
    var bad = [_]i32{ 3, 386 };
    var o: [2]i32 = undefined;
    var t: [8]i32 = undefined;
    try std.testing.expectError(error.BadPick, planHost(&bad, 385, bm, &o, &t, &t, &t));
}

test "x3gm plan: members a pass at 2,048 rows (~32 an expert: half-empty 64-member passes)" {
    // the round-2 profile's premise, in numbers: 2,048 x 6 routed pairs over 384 experts
    try std.testing.expectEqual(@as(usize, 2048 * 7 / 64 + 385 + 1), planPasses(2048 * 7, 385, bm));
    try std.testing.expectEqual(@as(usize, 32), 2048 * 6 / 384);
}

test "x3gm fallback: shapes, 2D nodes and widths" {
    // the nixlab 1214 pack: routed K2 6 (layers 18-22: 4), shared 10 or 8
    const bit = struct {
        fn of(ws: []const u32) u32 {
            var m: u32 = 0;
            for (ws) |w| m |= @as(u32, 1) << @intCast(w);
            return m;
        }
    }.of;
    var ex: weights.Experts = .{ .trellis = 0, .gate_ptr = 0, .up_ptr = 0, .down_ptr = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .count = 385, .dims = 5120, .width = 1152, .down_k = 1152, .down_n = 5120, .k2_gu = .{ 6, 10 }, .k2_d = .{ 6, 10 }, .k2_set_gu = bit(&.{ 6, 10 }), .k2_set_d = bit(&.{ 6, 10 }), .gu_same = true };
    try std.testing.expect(unsupported(ex, 7, 2048, 2048) == null);
    for ([_][]const u32{ &.{ 4, 8 }, &.{4}, &.{ 6, 8 }, &.{ 3, 10 }, &.{ 3, 4, 5, 6, 7, 8, 10 } }) |w| {
        ex.k2_set_gu = bit(w);
        ex.k2_set_d = bit(w);
        try std.testing.expect(unsupported(ex, 7, 2048, 2048) == null);
    }
    // a width the kernels do not dispatch (9 lies inside the 8..10 range but is not in K2S), or 2, 12, 16
    for ([_][]const u32{ &.{ 8, 9, 10 }, &.{ 2, 6 }, &.{ 6, 12 }, &.{16} }) |w| {
        ex.k2_set_gu = bit(w);
        try std.testing.expectEqualStrings("k2", unsupported(ex, 7, 2048, 2048).?);
    }
    ex.k2_set_gu = bit(&.{ 6, 10 });
    ex.gu_same = false;
    try std.testing.expectEqualStrings("k2", unsupported(ex, 7, 2048, 2048).?);
    ex.gu_same = true;
    ex.k2_set_d = 0;
    try std.testing.expectEqualStrings("k2", unsupported(ex, 7, 2048, 2048).?);
    ex.k2_set_d = bit(&.{ 6, 10 });
    try std.testing.expectEqualStrings("rows", unsupported(ex, 7, 2049, 2048).?);
    var two = ex;
    two.down_n = 2560;
    try std.testing.expectEqualStrings("2d", unsupported(two, 7, 2048, 2048).?);
    var wide = ex;
    wide.count = 512;
    try std.testing.expectEqualStrings("experts", unsupported(wide, 7, 2048, 2048).?);
}

test "x3gm over the served scratch (prompt.x3Scratch): xg + xu and y fit z, Xd fits xg, at every chunk size" {
    // a TP2 rank's layer (D 5120, I 1152, 385 experts, 7 slots) and an MTP block (129 experts, 4 slots)
    for ([_][3]usize{ .{ 385, 7, 1152 }, .{ 129, 4, 1152 } }) |c| for ([_]usize{ 64, 2048, 4096 }) |rows| {
        const sz = exl3_experts.Scratch.sizes(rows, c[1], 5120, c[2], c[0]);
        const p = rows * c[1];
        try std.testing.expect(2 * (2 * p * 5120) <= sz[3]); // xg, xu fp16 [P, D] in z
        try std.testing.expect(4 * p * 5120 <= sz[3]); // y fp32 [P, D] in z
        try std.testing.expect(2 * p * c[2] <= sz[0]); // Xd fp16 [P, I] in xg
    };
}
