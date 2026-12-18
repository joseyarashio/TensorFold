//! tf-dsv41-x3gm-check MODEL_DIR CACHE_DIR KIT_DIR [--rank R] [--layers 0,18,23] [--rows 512,2048,4096] [--reps 5]
//!   [--seed S] [--mtp 1]: TF_DS_X3GM's parity and speed on one GPU, no NCCL, no other rank.
//! For each layer: that layer's real experts of rank R (the rank cache, as weights.load lays them out: routed K2 6,
//! layers 18-22 K2 4, the shared expert K2 10 / 8; --mtp 1 adds mtp.0's K2 8 experts), synthetic bf16 rows (normal,
//! the scale of the MoE input) and a synthetic routing (top-6 distinct experts a row, softmax-like weights, the shared
//! expert in the last slot with weight 1, as tri_norm.route leaves it); then at each row count the served path
//! (exl3_experts.prompt: grouped_mma + grouped_rows) and x3gm v2 / v3 (exl3_x3gm.prompt) on the same inputs, buffers
//! laid out as prompt.Chunk lays them (x3gm's over the served scratch). Prints one JSON line a (layer, rows, mode):
//! max abs / rel error against the served output, cosine, bad count (|d| > 1e-3 + 1e-2 |ref|), non-finite count,
//! mean ms of `reps` timed runs (cuEvent) after a warm-up, and whether a second x3gm run gives the same bits.
//! Exit 0 when every case is finite, cos >= 0.9999 and x3gm is run-to-run deterministic; 1 otherwise.
const std = @import("std");
const cuda = @import("cuda");
const dsv41 = @import("dsv41");
const exl3_experts = dsv41.exl3_experts;
const x3gm = dsv41.exl3_x3gm;
const prompt = dsv41.prompt;

const usage = "usage: tf-dsv41-x3gm-check MODEL_DIR CACHE_DIR KIT_DIR [--rank R] [--layers 0,18,23] [--rows 512,2048,4096] [--reps 5] [--seed S] [--mtp 1]\n";

fn list(a: std.mem.Allocator, text: []const u8) ![]usize {
    var out: std.ArrayList(usize) = .empty;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |t| try out.append(a, try std.fmt.parseInt(usize, std.mem.trim(u8, t, " "), 10));
    return out.items;
}

fn f2bf(v: f32) u16 {
    const b: u32 = @bitCast(v);
    const r = b + 0x7fff + ((b >> 16) & 1);
    return @intCast(r >> 16);
}

const Bufs = struct {
    xs: exl3_experts.Scratch,
    x3: x3gm.Scratch,
    x: u64,
    pick: u64,
    wts: u64,
    out: u64,
};

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 4) {
        std.debug.print("{s}", .{usage});
        return 2;
    }
    var rank: u32 = 0;
    var layers: []usize = try list(a, "0,18,23");
    var rows_list: []usize = try list(a, "512,2048,4096");
    var reps: usize = 5;
    var seed: u64 = 1214;
    var mtp = false;
    var i: usize = 4;
    while (i + 1 < args.len) : (i += 2) {
        const k = args[i];
        const v = args[i + 1];
        if (std.mem.eql(u8, k, "--rank")) rank = try std.fmt.parseInt(u32, v, 10) else if (std.mem.eql(u8, k, "--layers")) layers = try list(a, v) else if (std.mem.eql(u8, k, "--rows")) rows_list = try list(a, v) else if (std.mem.eql(u8, k, "--reps")) reps = try std.fmt.parseInt(usize, v, 10) else if (std.mem.eql(u8, k, "--seed")) seed = try std.fmt.parseInt(u64, v, 10) else if (std.mem.eql(u8, k, "--mtp")) mtp = std.mem.eql(u8, v, "1") else {
            std.debug.print("{s}", .{usage});
            return 2;
        }
    }
    const cfg = try dsv41.Config.read(a, io, args[1]);
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    const d = &driver;
    var stream = try cuda.Stream.init(d, true);
    defer stream.deinit();
    const s = stream;

    // kernels: the served experts' cubins (the kit's), x3gm's fatbin (embedded)
    const kit = args[3];
    const exb = try std.Io.Dir.cwd().readFileAllocOptions(io, try std.fs.path.join(a, &.{ kit, "cubins", "experts.cubin" }), a, .limited(1 << 28), .@"16", null);
    const exc = try std.Io.Dir.cwd().readFileAllocOptions(io, try std.fs.path.join(a, &.{ kit, "cubins", "experts_cb.cubin" }), a, .limited(1 << 28), .@"16", null);
    var exk = try exl3_experts.Kernels.load(d, exb, exc, dsv41.exl3_linear.codebook_mul1);
    defer exk.unload();
    if (!cuda.kernels.available) return error.NoKernelImages;
    const sms: u32 = @intCast(try ctx.attribute(.multiprocessor_count));
    const optin: u32 = @intCast(try ctx.attribute(.max_shared_memory_per_block_optin));
    var xk = try x3gm.Kernels.load(d, cuda.kernels.dsv41_x3gm, sms, optin);
    defer xk.unload();

    var out_buf: [8192]u8 = undefined;
    var ow = std.Io.File.stdout().writer(io, &out_buf);
    const w = &ow.interface;
    try w.print("{{\"sms\": {d}, \"optin\": {d}, \"per_sm\": {{\"gu2\": {d}, \"dn2\": {d}, \"gu3\": {d}, \"dn3\": {d}}}}}\n", .{ sms, optin, xk.gu2.per_sm, xk.dn2.per_sm, xk.gu3.per_sm, xk.dn3.per_sm });
    try w.flush();

    // the rank cache
    var dir = try std.Io.Dir.cwd().openDir(io, args[2], .{ .iterate = true });
    defer dir.close(io);
    const name = try dsv41.rank_cache.find(a, io, dir, rank, 2);
    var ix = try dsv41.rank_cache.open(init.gpa, io, dir, name);
    defer ix.deinit();
    var file = try dir.openFile(io, name, .{});
    defer file.close(io);
    const src: dsv41.weights.Source = .{ .cache = .{ .file = file, .index = &ix, .io = io } };
    const split: dsv41.plan.Split = .{ .rank = rank, .world = 2 };

    var max_rows: usize = 0;
    for (rows_list) |r| max_rows = @max(max_rows, r);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var all_ok = true;

    const Case = struct { prefix: []const u8, experts: usize, slots: usize };
    var cases: std.ArrayList(Case) = .empty;
    for (layers) |l| try cases.append(a, .{ .prefix = try std.fmt.allocPrint(a, "layers.{d}", .{l}), .experts = cfg.experts, .slots = cfg.top_k + 1 });
    if (mtp) try cases.append(a, .{ .prefix = "mtp.0", .experts = cfg.draft_experts, .slots = cfg.draft_top_k + 1 });

    for (cases.items) |cs| {
        var wts: dsv41.weights.Weights = .{ .gpa = init.gpa };
        defer wts.deinit();
        const ex = try dsv41.weights.loadLayerExperts(init.gpa, d, src, cfg, split, &wts, cs.prefix, cs.experts);
        const D: usize = ex.dims;
        const I: usize = ex.width;
        const E: usize = ex.count;
        const sl = cs.slots;
        const why = x3gm.unsupported(ex, sl, max_rows, max_rows);
        try w.print("{{\"layer\": \"{s}\", \"experts\": {d}, \"D\": {d}, \"I\": {d}, \"k2_gu\": [{d}, {d}], \"k2_d\": [{d}, {d}], \"k2_set_gu\": {d}, \"k2_set_d\": {d}, \"x3gm\": \"{s}\"}}\n", .{ cs.prefix, E, D, I, ex.k2_gu[0], ex.k2_gu[1], ex.k2_d[0], ex.k2_d[1], ex.k2_set_gu, ex.k2_set_d, why orelse "ok" });
        try w.flush();
        if (why != null) {
            all_ok = false;
            continue;
        }

        // buffers at max_rows, the served scratch as Chunk.init fills it, x3gm's over it (prompt.x3Scratch)
        var arena = try prompt.Arena.init(d, 0);
        defer arena.deinit();
        const sz = exl3_experts.Scratch.sizes(max_rows, sl, D, I, E);
        var b: Bufs = undefined;
        b.xs.rows = max_rows;
        b.xs.slots = sl;
        inline for (.{ "xg", "xu", "xd", "z", "no_y", "ids", "count", "counts", "members", "work_gu", "work_d" }, 0..) |f, j| @field(b.xs, f) = try arena.take(sz[j]);
        for ([_]u64{ b.xs.xg, b.xs.xu, b.xs.xd, b.xs.z, b.xs.no_y, b.xs.ids, b.xs.count, b.xs.counts }, sz[0..8]) |p, n| try d.check(d.api.cuMemsetD8Async(p, 0, n, s.handle), "memset");
        try d.check(d.api.cuMemsetD32Async(b.xs.members, 0xffffffff, sz[8] / 4, s.handle), "memset");
        b.x3 = try prompt.x3Scratch(&arena, b.xs, max_rows, sl, ex);
        b.x = try arena.take(max_rows * D * 2);
        b.pick = try arena.take(max_rows * sl * 4);
        b.wts = try arena.take(max_rows * sl * 4);
        b.out = try arena.take(max_rows * D * 4);

        // inputs: rows ~ N(0, 0.5) in bf16 (an RMS-normed MoE input times its weight), routing as above
        const hx = try a.alloc(u16, max_rows * D);
        for (hx) |*v| v.* = f2bf(@floatCast(rnd.floatNorm(f64) * 0.5));
        const hp = try a.alloc(i32, max_rows * sl);
        const hw = try a.alloc(f32, max_rows * sl);
        for (0..max_rows) |r| {
            var sum: f32 = 0;
            for (0..sl - 1) |q| {
                var e: i32 = undefined;
                pick: while (true) {
                    e = @intCast(rnd.uintLessThan(u32, @intCast(E - 1)));
                    for (0..q) |qq| if (hp[r * sl + qq] == e) continue :pick;
                    break;
                }
                hp[r * sl + q] = e;
                hw[r * sl + q] = 0.05 + rnd.float(f32);
                sum += hw[r * sl + q];
            }
            for (0..sl - 1) |q| hw[r * sl + q] = hw[r * sl + q] / sum * 1.5; // routed_scaling-like
            hp[r * sl + sl - 1] = @intCast(E - 1);
            hw[r * sl + sl - 1] = 1.0;
        }
        try d.check(d.api.cuMemcpyHtoDAsync_v2(b.x, hx.ptr, hx.len * 2, s.handle), "h2d");
        try d.check(d.api.cuMemcpyHtoDAsync_v2(b.pick, hp.ptr, hp.len * 4, s.handle), "h2d");
        try d.check(d.api.cuMemcpyHtoDAsync_v2(b.wts, hw.ptr, hw.len * 4, s.handle), "h2d");
        try s.synchronize();

        const ref = try a.alloc(f32, max_rows * D);
        const got = try a.alloc(f32, max_rows * D);
        const again = try a.alloc(f32, max_rows * D);
        var e0 = try cuda.Event.init(d, true);
        defer e0.deinit();
        var e1 = try cuda.Event.init(d, true);
        defer e1.deinit();

        for (rows_list) |r| {
            const Run = struct {
                fn go(mode: x3gm.Mode, k: *const exl3_experts.Kernels, xk_: *const x3gm.Kernels, st: cuda.Stream, ex_: dsv41.weights.Experts, bb: Bufs, rr: usize, D_: usize, lim: f32) !void {
                    if (mode == .off) return exl3_experts.prompt(k, st, ex_, bb.xs, bb.x, D_, bb.pick, bb.wts, bb.out, rr, lim);
                    return x3gm.prompt(xk_, mode, st, ex_, bb.x3, bb.x, D_, bb.pick, bb.wts, bb.out, rr, lim);
                }
            };
            var served_ms: f64 = 0;
            for ([_]x3gm.Mode{ .off, .v2, .v3 }) |mode| {
                // warm-up (and the bits), timed reps, then one more for determinism
                try Run.go(mode, &exk, &xk, s, ex, b, r, D, cfg.swiglu_limit);
                try s.synchronize();
                const dst = if (mode == .off) ref else got;
                try d.check(d.api.cuMemcpyDtoH_v2(dst.ptr, b.out, r * D * 4), "d2h");
                try e0.record(s);
                for (0..reps) |_| try Run.go(mode, &exk, &xk, s, ex, b, r, D, cfg.swiglu_limit);
                try e1.record(s);
                try e1.synchronize();
                const ms = @as(f64, try cuda.Event.elapsedMs(e0, e1)) / @as(f64, @floatFromInt(@max(reps, 1)));
                try d.check(d.api.cuMemcpyDtoH_v2(again.ptr, b.out, r * D * 4), "d2h");
                if (mode == .off) {
                    served_ms = ms;
                    const same = std.mem.eql(u8, std.mem.sliceAsBytes(ref[0 .. r * D]), std.mem.sliceAsBytes(again[0 .. r * D]));
                    try w.print("{{\"layer\": \"{s}\", \"rows\": {d}, \"mode\": \"served\", \"ms\": {d:.3}, \"deterministic\": {}}}\n", .{ cs.prefix, r, ms, same });
                    try w.flush();
                    continue;
                }
                var max_abs: f64 = 0;
                var max_rel: f64 = 0;
                var dot: f64 = 0;
                var na: f64 = 0;
                var nb: f64 = 0;
                var bad: usize = 0;
                var nonfinite: usize = 0;
                var exact: usize = 0;
                for (ref[0 .. r * D], got[0 .. r * D]) |x, y| {
                    if (!std.math.isFinite(y)) {
                        nonfinite += 1;
                        continue;
                    }
                    const xd: f64 = x;
                    const yd: f64 = y;
                    const diff = @abs(xd - yd);
                    max_abs = @max(max_abs, diff);
                    max_rel = @max(max_rel, diff / @max(@abs(xd), 1e-6));
                    if (diff > 1e-3 + 1e-2 * @abs(xd)) bad += 1;
                    if (x == y) exact += 1;
                    dot += xd * yd;
                    na += xd * xd;
                    nb += yd * yd;
                }
                const cos = dot / @max(@sqrt(na * nb), 1e-30);
                const same = std.mem.eql(u8, std.mem.sliceAsBytes(got[0 .. r * D]), std.mem.sliceAsBytes(again[0 .. r * D]));
                const ok = nonfinite == 0 and cos >= 0.9999 and same;
                all_ok = all_ok and ok;
                try w.print("{{\"layer\": \"{s}\", \"rows\": {d}, \"mode\": \"x3gm_v{d}\", \"ms\": {d:.3}, \"speedup\": {d:.3}, \"max_abs\": {e:.3}, \"max_rel\": {e:.3}, \"cos\": {d:.9}, \"bad\": {d}, \"exact_frac\": {d:.4}, \"nonfinite\": {d}, \"deterministic\": {}, \"ok\": {}}}\n", .{ cs.prefix, r, @intFromEnum(mode), ms, served_ms / @max(ms, 1e-9), max_abs, max_rel, cos, bad, @as(f64, @floatFromInt(exact)) / @as(f64, @floatFromInt(r * D)), nonfinite, same, ok });
                try w.flush();
            }
        }
    }
    try w.print("{{\"all_ok\": {}}}\n", .{all_ok});
    try w.flush();
    return if (all_ok) 0 else 1;
}
