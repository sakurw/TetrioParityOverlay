// pilot-mc-la: pilot-mc's real-board play (PilotMc.cs, variant "mc": real replay start board, unrestricted
// moves, AbstractFull) with the 1-ply greedy policy replaced by depth-d expectimax over i.i.d. piece draws
// (hold T-or-not, same move rules as PlayWith). Leaves = exact pilot5 iid value of the abstracted real board
// (layers-iid5/layers.f32, 0 off-model), a finished target = 1. d=0 reproduces the greedy policy.
// Every game uses its own seed (bid, n, game), so all depths see the same piece sequence (paired comparison).
// d=2 prunes: the root keeps its top K1 options by the d=1 value, and inside each d=2 chance node only the top
// K2 options by the leaf value are expanded to d=1 (any pruning still yields a valid policy, i.e. a lower bound).
//
// Command (needs the one-line dispatch shown in PilotMcLookaheadCommand)
//   EdgeVerify pilot-mc-la <layersDir> <trans.bin> <boards.jsonl> <out.json> <maxN> <boards> <games> <threads> <depths 0,1,2> <K1> <K2>
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;

internal static class PilotMcLookaheadCommand
{
    // Program.cs dispatch (not added to the repo file): if (args[0] == "pilot-mc-la") { PilotMcLookaheadCommand.Run(args); return; }
    // (a [ModuleInitializer] hook deadlocked once Parallel.ForEach started, so it is not used.)
    public static void Run(string[] a) =>
        Pilot.McLookahead(a[1], a[2], a[3], a[4], int.Parse(a[5]), int.Parse(a[6]), int.Parse(a[7]), int.Parse(a[8]),
            a[9].Split(',').Select(int.Parse).ToArray(), int.Parse(a[10]), int.Parse(a[11]));
}

internal static partial class Pilot
{
    private sealed class LaCtx
    {
        public required Dictionary<long, int> Index;
        public required float[][] Layers; // [n] (1..maxN), Idx(s, h, hold)
        public int K1, K2;
        public readonly Dictionary<(ulong, ulong, int, int, int), float> Memo = new();
        public long Evals;
    }

    private readonly record struct LaOpt(ushort[] After, int Hold, bool Spin);

    public static void McLookahead(string layersDir, string transPath, string boardsPath, string outPath, int maxN,
        int boardsLimit, int games, int threads, int[] depths, int k1, int k2)
    {
        UseFast = true;
        var clock = Stopwatch.StartNew();
        // shapes only (trans.bin = count, count x int64 keys, then transitions)
        var index = new Dictionary<long, int>();
        using (var reader = new BinaryReader(File.OpenRead(transPath)))
        {
            var count = reader.ReadInt32();
            for (var i = 0; i < count; i++) index[reader.ReadInt64()] = i;
        }
        var meta = JsonNode.Parse(File.ReadAllText(Path.Combine(layersDir, "meta.json")))!;
        var size = meta["size"]!.GetValue<long>();
        if (meta["shapes"]!.GetValue<int>() != index.Count || size != (long)index.Count * Heights * 2 || meta["mode"]!.GetValue<string>() != "iid")
            throw new InvalidDataException("layers dir does not match trans.bin / iid");
        var layers = new float[maxN + 1][];
        using (var fs = File.OpenRead(Path.Combine(layersDir, "layers.f32")))
        {
            for (var n = 1; n <= maxN; n++)
            {
                layers[n] = new float[size];
                fs.ReadExactly(System.Runtime.InteropServices.MemoryMarshal.AsBytes(layers[n].AsSpan()));
                Console.WriteLine($"P{n} all-values mean={layers[n].Average(v => (double)v):F5}");
            }
        }
        Console.WriteLine($"loaded shapes={index.Count} layers={maxN} ({clock.Elapsed.TotalSeconds:F0}s)");

        var starts = new List<(int Bid, ushort[] Rows, int Shape, int H)>();
        var seen = 0; var inRange = 0;
        foreach (var line in File.ReadLines(boardsPath))
        {
            var item = JsonNode.Parse(line)!;
            if (item["split"]!.GetValue<string>() != "test") continue;
            seen++;
            var rows = item["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            var key = AbstractFull(rows, out var min);
            if (!index.TryGetValue(key, out var shape) || min >= Heights) continue;
            inRange++;
            if (starts.Count < boardsLimit) starts.Add((item["bid"]!.GetValue<int>(), rows, shape, min));
        }
        Console.WriteLine($"test boards={seen} inRange={inRange} used={starts.Count} games/board={games} depths={string.Join(",", depths)} K1={k1} K2={k2} threads={threads}");

        // wins[board, n, depthIdx]
        var wins = new int[starts.Count, maxN + 1, depths.Length];
        var secs = new double[depths.Length];
        var evals = new long[depths.Length];
        var work = new List<(int B, int N)>();
        for (var n = maxN; n >= 1; n--) for (var b = 0; b < starts.Count; b++) work.Add((b, n));
        for (var di = 0; di < depths.Length; di++)
        {
            var d = depths[di];
            var sw = Stopwatch.StartNew();
            long ev = 0; var done = 0;
            Parallel.ForEach(work, new ParallelOptions { MaxDegreeOfParallelism = threads },
                () => new LaCtx { Index = index, Layers = layers, K1 = k1, K2 = k2 },
                (w, _, ctx) =>
                {
                    var start = starts[w.B];
                    var s = 0;
                    for (var game = 0; game < games; game++)
                    {
                        var rng = new Random(HashCode.Combine(start.Bid, w.N, game, 20261214));
                        ctx.Memo.Clear();
                        if (PlayLookahead(ctx, start.Rows, w.N, rng, d)) s++;
                    }
                    wins[w.B, w.N, di] = s;
                    var c = Interlocked.Increment(ref done);
                    if (c % 100 == 0) Console.WriteLine($"  d={d} {c}/{work.Count} items {sw.Elapsed.TotalSeconds:F0}s");
                    return ctx;
                },
                ctx => Interlocked.Add(ref ev, ctx.Evals));
            secs[di] = sw.Elapsed.TotalSeconds; evals[di] = ev;
            Console.WriteLine($"d={d} done {secs[di]:F0}s leafEvals={ev}");
        }

        var summary = new JsonObject
        {
            ["layers"] = layersDir, ["trans"] = transPath, ["abstraction"] = "AbstractFull", ["generator"] = "FastReach",
            ["test_boards"] = seen, ["test_boards_in_range"] = inRange, ["boards"] = starts.Count, ["games_per_board"] = games,
            ["depths"] = new JsonArray(depths.Select(x => (JsonNode)x).ToArray()), ["K1"] = k1, ["K2"] = k2,
            ["seconds_per_depth"] = new JsonArray(secs.Select(x => (JsonNode)Math.Round(x, 1)).ToArray()),
            ["leaf_evals_per_depth"] = new JsonArray(evals.Select(x => (JsonNode)x).ToArray()),
        };
        for (var n = 1; n <= maxN; n++)
        {
            var dp = starts.Select(st => (double)layers[n][Idx(st.Shape, st.H, 0)]).ToArray();
            var o = new JsonObject { ["mean_dp"] = Math.Round(dp.Average(), 4) };
            var line = $"P{n}: dp={dp.Average():F4}";
            var baseRates = Enumerable.Range(0, starts.Count).Select(b => wins[b, n, 0] / (double)games).ToArray();
            for (var di = 0; di < depths.Length; di++)
            {
                var r = Enumerable.Range(0, starts.Count).Select(b => wins[b, n, di] / (double)games).ToArray();
                var total = starts.Count * games;
                var k = Enumerable.Range(0, starts.Count).Sum(b => wins[b, n, di]);
                var (lo, hi) = Wilson(k, total);
                var (mean, half) = MeanHalf(r);
                var (dMean, dHalf) = MeanHalf(r.Zip(baseRates, (a, b) => a - b).ToArray());
                var (pMean, pHalf) = MeanHalf(r.Zip(dp, (a, b) => a - b).ToArray());
                o[$"d{depths[di]}"] = new JsonObject
                {
                    ["rate"] = Math.Round(mean, 4), ["successes"] = k, ["games"] = total,
                    ["wilson95"] = new JsonArray(Math.Round(lo, 4), Math.Round(hi, 4)),
                    ["board_cluster95_half"] = Math.Round(half, 4),
                    [$"minus_d{depths[0]}"] = Math.Round(dMean, 4), [$"minus_d{depths[0]}_ci95_half"] = Math.Round(dHalf, 4),
                    ["minus_dp"] = Math.Round(pMean, 4), ["minus_dp_ci95_half"] = Math.Round(pHalf, 4),
                };
                line += $" | d{depths[di]}={mean:F4} wilson[{lo:F4},{hi:F4}] cl±{half:F4} vs d{depths[0]} {dMean:+0.0000;-0.0000}±{dHalf:F4}";
            }
            summary[$"P{n}"] = o;
            Console.WriteLine(line);
        }
        var per = new JsonArray();
        for (var b = 0; b < starts.Count; b++)
        {
            var row = new JsonObject { ["bid"] = starts[b].Bid, ["H"] = starts[b].H };
            for (var n = 1; n <= maxN; n++)
            {
                row[$"P{n}_dp"] = Math.Round(layers[n][Idx(starts[b].Shape, starts[b].H, 0)], 5);
                for (var di = 0; di < depths.Length; di++) row[$"P{n}_d{depths[di]}"] = wins[b, n, di];
            }
            per.Add(row);
        }
        summary["per_board"] = per;
        summary["total_seconds"] = clock.Elapsed.TotalSeconds;
        File.WriteAllText(outPath, summary.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"done {clock.Elapsed.TotalSeconds:F0}s");
    }

    private static (double Mean, double Half) MeanHalf(double[] x)
    {
        var m = x.Average();
        var sd = Math.Sqrt(x.Select(v => (v - m) * (v - m)).Sum() / Math.Max(1, x.Length - 1));
        return (m, 1.96 * sd / Math.Sqrt(x.Length));
    }

    /// <summary>All legal decisions for piece p (same rules as PlayWith.Consider plus the hold-T option).</summary>
    private static List<LaOpt> LaOptions(ushort[] rows, int hold, int p)
    {
        var list = new List<LaOpt>();
        void Add(int piece, int holdAfter)
        {
            foreach (var move in FastReach.Moves(rows, piece).ToList())
            {
                if (move.MaxY >= Ceiling) continue;
                var spin = move.Kind != 0;
                if (piece == TIndex && !spin) continue;
                list.Add(new LaOpt(move.After, holdAfter, spin));
            }
        }
        if (p != TIndex)
        {
            Add(p, hold);
            if (hold == 1) Add(TIndex, 0);
        }
        else
        {
            Add(TIndex, hold);
            if (hold == 0) list.Add(new LaOpt(rows, 1, false));
        }
        return list;
    }

    private static float LaLeaf(LaCtx c, ushort[] rows, int hold, int need)
    {
        if (need <= 0) return 1f;
        c.Evals++;
        var key = AbstractFull(rows, out var min);
        return c.Index.TryGetValue(key, out var s) && min < Heights ? c.Layers[need][Idx(s, min, hold)] : 0f;
    }

    private static (ulong, ulong) LaHash(ushort[] rows)
    {
        ulong h1 = 1469598103934665603UL, h2 = 0x9E3779B97F4A7C15UL;
        for (var i = 0; i < rows.Length; i++)
        {
            h1 = (h1 ^ rows[i]) * 1099511628211UL;
            h2 = (h2 + rows[i] + 1) * 0xBF58476D1CE4E5B9UL; h2 ^= h2 >> 31;
        }
        return (h1, h2);
    }

    /// <summary>Depth-k expectimax value of (rows, hold, need) before the next piece is drawn.</summary>
    private static float LaValue(LaCtx c, ushort[] rows, int hold, int need, int k)
    {
        if (need <= 0) return 1f;
        if (k == 0) return LaLeaf(c, rows, hold, need);
        var (h1, h2) = LaHash(rows);
        var mk = (h1, h2, hold, need, k);
        if (c.Memo.TryGetValue(mk, out var cached)) return cached;
        var sum = 0.0;
        for (var p = 0; p < 7; p++)
        {
            var opts = LaOptions(rows, hold, p);
            var best = 0f;
            if (k == 1)
            {
                foreach (var o in opts)
                {
                    var v = LaLeaf(c, o.After, o.Hold, need - (o.Spin ? 1 : 0));
                    if (v > best) best = v;
                }
            }
            else
            {
                // prune: expand only the top K2 options by the leaf value to depth k-1
                var scored = opts.Select(o => (o, v: LaLeaf(c, o.After, o.Hold, need - (o.Spin ? 1 : 0))))
                    .OrderByDescending(t => t.v).Take(c.K2);
                foreach (var (o, v0) in scored)
                {
                    var v = v0 >= 1f ? 1f : LaValue(c, o.After, o.Hold, need - (o.Spin ? 1 : 0), k - 1);
                    if (v > best) best = v;
                    if (best >= 1f) break;
                }
            }
            sum += best;
        }
        var r = (float)(sum / 7);
        if (c.Memo.Count > 4_000_000) c.Memo.Clear();
        c.Memo[mk] = r;
        return r;
    }

    private static bool PlayLookahead(LaCtx c, ushort[] start, int target, Random rng, int depth)
    {
        var rows = (ushort[])start.Clone();
        var holdT = 0;
        var achieved = 0;
        for (var step = 0; step < 300; step++)
        {
            var p = rng.Next(7);
            var need = target - achieved;
            var opts = LaOptions(rows, holdT, p);
            if (opts.Count == 0) return false;
            LaOpt chosen;
            var finishing = opts.FirstOrDefault(o => o.Spin && need - 1 <= 0);
            if (finishing.After is not null) chosen = finishing;
            else if (depth == 0)
            {
                // greedy: first strict maximum, as PlayWith
                var bestV = -1f; chosen = opts[0];
                foreach (var o in opts)
                {
                    var v = LaLeaf(c, o.After, o.Hold, need - (o.Spin ? 1 : 0));
                    if (v > bestV) { bestV = v; chosen = o; }
                }
            }
            else
            {
                var scored = opts.Select(o => (o, v: LaValue(c, o.After, o.Hold, need - (o.Spin ? 1 : 0), 1))).ToList();
                if (depth >= 2)
                {
                    var top = scored.OrderByDescending(t => t.v).Take(c.K1).ToList();
                    scored = top.Select(t => (t.o, v: LaValue(c, t.o.After, t.o.Hold, need - (t.o.Spin ? 1 : 0), depth))).ToList();
                }
                var bestV = -1f; chosen = scored[0].o;
                foreach (var (o, v) in scored) if (v > bestV) { bestV = v; chosen = o; }
            }
            rows = chosen.After;
            holdT = chosen.Hold;
            if (chosen.Spin) achieved++;
            if (achieved >= target) return true;
        }
        return false;
    }
}
