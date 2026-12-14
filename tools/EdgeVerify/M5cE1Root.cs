// E1 root value in C# (docs/DISPLAY_PLAN_20261215.md D1; research doc §10.10c 2026-12-15 "E1").
//
// Command
//   m5c-e1root key=value ...
//     weights=<dir> states=<e1-states.bin> outdir=<dir> [configs=8:1,8:3] [net=fp32|int8|both] [threads=8]
//     [k0=on|off] [group=all|real] [idle=3] [probe=<start index>]
//     <states> = benchmarks/e1_csharp_root_check.py export output: int32 S, then per start ushort rows[20], sbyte hold,
//     short bag0 (includes the current piece), sbyte win[6] (current piece + next 5), byte group (0 real, 1 pool_high,
//     2 pool_easy). Writes cs-{net}-b{B}d{d}.f32 (float32 [S, 5]) and cs-{net}-b{B}d{d}.json (latency per root, all
//     five P_n of a root in one timed call), and with k0=on cs-k0display.f32 / cs-k0display.json: the existing
//     m5c-search display (Query: queue = current + next 4, k = 0, beam 64, chance top 3, fp32) on the same roots.
//     System CPU load (GetSystemTimes, all processes) is sampled every 250 ms during each run and for `idle` seconds
//     before the first run. probe=i (diagnostic) prints, for start i, Query (beam 64, chance 3, k = 0) with queue
//     lengths 1..6 next to this search at depth 0..5, and writes nothing.
//
// Search = the root value of benchmarks/e1_root_value_vs_mc.py root_value() (policy m5c_mc_lookahead_deep.decide),
// one independent search per target n = 1..5 (run in lockstep so the move generation and the net batches are shared):
//   level k = 0..d draws the known piece win[k]; children of a frontier state (Pilot.Expand order, the drawn piece
//   only): play win[k] (hold unchanged); hold empty: win[k] to hold, board unchanged; hold != win[k]: play the held
//   piece, win[k] to hold. crem = rem - (T-spin ? 1 : 0). Score = 1 if crem <= 0, else net P_crem(child rows, child
//   hold, bag after draws 0..k). Root value = max score at the deepest level that has a child (dead root = 0); a level
//   with crem <= 0 stops the search (value 1). Beam to the next level: children sorted by score descending (stable,
//   Expand order on ties), a child equal to the previous one in that order (same score, rows, hold, crem) dropped,
//   first B kept, in that order. Net values are cached per root by exact (rows, hold, bag): values unchanged.
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;

static partial class M5cRuntime
{
    sealed class E1Stats
    {
        public double TotalMs, MoveMs, NetMs;
        public long NetEvals, MoveCalls, Children;
    }

    readonly record struct E1Node(Key Board, int Hold, int Rem);

    /// <summary>E1 root value P_1..P_5 (b{beam}d{depth}); win[0] is the current piece, bag0 contains it.</summary>
    static float[] E1Query(INet net, ushort[] rows, int hold, int bag0, int[] win, int depth, int beam, int threads, ParallelOptions po, E1Stats? st)
    {
        var total = Stopwatch.StartNew();
        double moveMs = 0, netMs = 0;
        long evals = 0, moveCalls = 0, children = 0;
        var after = new int[depth + 1];
        var bag = bag0;
        for (var k = 0; k <= depth; k++)
        {
            var p = win[k];
            if ((bag >> p & 1) == 0) throw new InvalidDataException("window piece not in the bag");
            var rest = bag & ~(1 << p);
            bag = rest == 0 ? 127 : rest;
            after[k] = bag;
        }
        var moves = new Dictionary<(Key, int), (Key Board, bool Spin)[]>();
        var netv = new Dictionary<Key, int>();
        var netVals = new List<float>();
        var val = new float[MAXN];
        var done = new bool[MAXN];
        var front = new List<E1Node>[MAXN];
        var root = Key.Make(rows, 0, 0);
        for (var n = 0; n < MAXN; n++) front[n] = [new E1Node(root, hold, n + 1)];
        var ch = new List<E1Node>[MAXN];
        for (var n = 0; n < MAXN; n++) ch[n] = new List<E1Node>();
        for (var k = 0; k <= depth; k++)
        {
            var p = win[k];
            // move generation, shared over n
            var tm = Stopwatch.StartNew();
            var reqs = new List<(Key, int)>();
            var reqSet = new HashSet<(Key, int)>();
            for (var n = 0; n < MAXN; n++)
                foreach (var f in front[n])
                {
                    if (!moves.ContainsKey((f.Board, p)) && reqSet.Add((f.Board, p))) reqs.Add((f.Board, p));
                    if (f.Hold != HOLD_EMPTY && f.Hold != p && !moves.ContainsKey((f.Board, f.Hold)) && reqSet.Add((f.Board, f.Hold))) reqs.Add((f.Board, f.Hold));
                }
            var res = new (Key, bool)[reqs.Count][];
            if (reqs.Count > 0)
                Parallel.For(0, reqs.Count, po, () => new ushort[40], (i, _, rb) =>
                {
                    reqs[i].Item1.Rows(rb);
                    var list = Pilot.FullBoardMoves(rb, reqs[i].Item2);
                    var arr = new (Key, bool)[list.Count];
                    for (var m = 0; m < list.Count; m++) arr[m] = (Key.Make(list[m].After, 0, 0), list[m].Kind != 0);
                    res[i] = arr;
                    return rb;
                }, _ => { });
            for (var i = 0; i < reqs.Count; i++) moves[reqs[i]] = res[i];
            moveCalls += reqs.Count;
            // children (Pilot.Expand order for the single drawn piece p)
            for (var n = 0; n < MAXN; n++)
            {
                var c = ch[n];
                c.Clear();
                foreach (var f in front[n])
                {
                    foreach (var (b, spin) in moves[(f.Board, p)]) c.Add(new E1Node(b, f.Hold, f.Rem - (spin ? 1 : 0)));
                    if (f.Hold == HOLD_EMPTY) c.Add(new E1Node(f.Board, p, f.Rem));
                    else if (f.Hold != p)
                        foreach (var (b, spin) in moves[(f.Board, f.Hold)]) c.Add(new E1Node(b, p, f.Rem - (spin ? 1 : 0)));
                }
                children += c.Count;
            }
            moveMs += tm.Elapsed.TotalMilliseconds;
            // net values of the children that need one (crem > 0), one batch over all n
            var tn = Stopwatch.StartNew();
            var miss = new List<Key>();
            for (var n = 0; n < MAXN; n++)
                foreach (var c in ch[n])
                {
                    if (c.Rem <= 0) continue;
                    var key = c.Board.With(c.Hold, after[k]);
                    ref var id = ref CollectionsMarshal.GetValueRefOrAddDefault(netv, key, out var exists);
                    if (!exists) { id = netVals.Count / MAXN; netVals.AddRange(new float[MAXN]); miss.Add(key); }
                }
            if (miss.Count > 0)
            {
                var outv = new float[miss.Count * MAXN];
                EvalKeys(net, miss, outv, threads, po);
                var b0 = netVals.Count - miss.Count * MAXN;
                for (var i = 0; i < outv.Length; i++) netVals[b0 + i] = outv[i];
                evals += miss.Count;
            }
            netMs += tn.Elapsed.TotalMilliseconds;
            // per n: value, stop, beam
            for (var n = 0; n < MAXN; n++)
            {
                if (done[n]) { front[n] = []; continue; }
                var c = ch[n];
                if (c.Count == 0) { front[n] = []; continue; }
                var score = new float[c.Count];
                var best = float.NegativeInfinity;
                var hit = false;
                for (var i = 0; i < c.Count; i++)
                {
                    if (c[i].Rem <= 0) { score[i] = 1f; hit = true; }
                    else score[i] = netVals[netv[c[i].Board.With(c[i].Hold, after[k])] * MAXN + c[i].Rem - 1];
                    if (score[i] > best) best = score[i];
                }
                val[n] = best;
                if (hit) done[n] = true;
                if (k == depth || done[n]) { front[n] = []; continue; }
                var idx = new int[c.Count];
                for (var i = 0; i < idx.Length; i++) idx[i] = i;
                Array.Sort(idx, (a, b) => score[a] != score[b] ? score[b].CompareTo(score[a]) : a.CompareTo(b));
                var next = new List<E1Node>(beam);
                for (var r = 0; r < idx.Length && next.Count < beam; r++)
                {
                    var i = idx[r];
                    if (r > 0)
                    {
                        var j = idx[r - 1];
                        if (score[i] == score[j] && c[i] == c[j]) continue;
                    }
                    next.Add(c[i]);
                }
                front[n] = next;
            }
        }
        if (st is not null)
        {
            st.TotalMs = total.Elapsed.TotalMilliseconds; st.MoveMs = moveMs; st.NetMs = netMs;
            st.NetEvals = evals; st.MoveCalls = moveCalls; st.Children = children;
        }
        return val;
    }

    // ---------- system CPU load (all processes) ----------
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool GetSystemTimes(out long idle, out long kernel, out long user);

    sealed class CpuSampler : IDisposable
    {
        readonly List<double> samples = new();
        readonly Thread thread;
        volatile bool stop;
        readonly long i0, k0, u0;

        public CpuSampler(int periodMs = 250)
        {
            GetSystemTimes(out i0, out k0, out u0);
            thread = new Thread(() =>
            {
                GetSystemTimes(out var pi, out var pk, out var pu);
                while (!stop)
                {
                    Thread.Sleep(periodMs);
                    GetSystemTimes(out var i, out var k, out var u);
                    var tot = (k - pk) + (u - pu);
                    if (tot > 0) lock (samples) samples.Add(100.0 * (tot - (i - pi)) / tot);
                    (pi, pk, pu) = (i, k, u);
                }
            }) { IsBackground = true, Priority = ThreadPriority.BelowNormal };
            thread.Start();
        }

        public JsonObject Result()
        {
            GetSystemTimes(out var i, out var k, out var u);
            var tot = (k - k0) + (u - u0);
            double[] s;
            lock (samples) s = samples.OrderBy(v => v).ToArray();
            return new JsonObject
            {
                ["mean_pct"] = tot > 0 ? Math.Round(100.0 * (tot - (i - i0)) / tot, 1) : null,
                ["median_pct"] = s.Length > 0 ? Math.Round(s[s.Length / 2], 1) : null,
                ["p10_pct"] = s.Length > 0 ? Math.Round(s[(int)(0.1 * (s.Length - 1))], 1) : null,
                ["p90_pct"] = s.Length > 0 ? Math.Round(s[(int)(0.9 * (s.Length - 1))], 1) : null,
                ["samples"] = s.Length, ["logical_processors"] = Environment.ProcessorCount,
            };
        }

        public void Dispose() { stop = true; thread.Join(); }
    }

    static JsonObject LatSumm(IEnumerable<double> xs)
    {
        var a = xs.OrderBy(v => v).ToArray();
        double Q(double q) => a.Length == 0 ? 0 : a[Math.Min(a.Length - 1, (int)Math.Floor(q * (a.Length - 1) + 0.5))];
        return new JsonObject
        {
            ["n"] = a.Length, ["median"] = Math.Round(Q(0.5), 2), ["p95"] = Math.Round(Q(0.95), 2), ["p99"] = Math.Round(Q(0.99), 2),
            ["max"] = Math.Round(a.Length == 0 ? 0 : a[^1], 2), ["mean"] = Math.Round(a.Length == 0 ? 0 : a.Average(), 2),
        };
    }

    public static void E1Root(string[] args)
    {
        var o = args.Skip(1).Select(a => a.Split('=', 2)).ToDictionary(a => a[0], a => a[1]);
        string Get(string k, string d) => o.TryGetValue(k, out var v) ? v : d;
        var threads = Math.Clamp(int.Parse(Get("threads", "8")), 1, 8);
        var outdir = Get("outdir", ".");
        Directory.CreateDirectory(outdir);
        var configs = Get("configs", "8:1,8:3").Split(',', StringSplitOptions.RemoveEmptyEntries)
            .Select(s => s.Split(':')).Select(a => (Beam: int.Parse(a[0]), Depth: int.Parse(a[1]))).ToArray();
        var netSel = Get("net", "both");
        var groupSel = Get("group", "all");
        var f = Mlp.Load(Get("weights", ""));
        var nets = new List<(string Name, INet Net)>();
        if (netSel is "fp32" or "both") nets.Add(("fp32", f));
        if (netSel is "int8" or "both") nets.Add(("int8", new MlpQ(f)));
        // states
        var data = File.ReadAllBytes(Get("states", ""));
        var S = BitConverter.ToInt32(data, 0);
        const int RB = 40 + 1 + 2 + 6 + 1;
        if (data.Length != 4 + S * RB) throw new InvalidDataException("states length");
        var roots = new List<(ushort[] Rows, int Hold, int Bag, int[] Win, int Group)>();
        for (var i = 0; i < S; i++)
        {
            var s = data.AsSpan(4 + i * RB, RB);
            var rows = new ushort[40];
            for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(s.Slice(y * 2, 2));
            int hold = (sbyte)s[40], bag = BitConverter.ToInt16(s.Slice(41, 2));
            var win = new int[6];
            for (var j = 0; j < 6; j++) win[j] = (sbyte)s[43 + j];
            if (hold is < 0 or > 7 || bag is < 1 or > 127 || win.Any(p => p is < 0 or > 6)) throw new InvalidDataException($"state {i}");
            roots.Add((rows, hold, bag, win, s[49]));
        }
        if (o.TryGetValue("probe", out var probeS))
        {
            // diagnostic: one start, Query (beam 64, chance 3, k = 0) with queue lengths 1..6 vs E1Query depth 0..5
            var r = roots[int.Parse(probeS)];
            Console.WriteLine($"probe {probeS}: hold={r.Hold} bag={r.Bag} win={string.Join(",", r.Win)}");
            for (var q = 1; q <= 6; q++)
            {
                var a = Query(f, r.Rows, r.Hold, r.Bag, r.Win.Take(q).ToArray(), 0, 64, 3, threads, null, null);
                var b = E1Query(f, r.Rows, r.Hold, r.Bag, r.Win, q - 1, 8, threads, new ParallelOptions { MaxDegreeOfParallelism = threads }, null);
                Console.WriteLine($"  queue {q}: Query b64 {string.Join(" ", a.Select(v => v.ToString("F3")))} | E1 b8d{q - 1} {string.Join(" ", b.Select(v => v.ToString("F3")))}");
            }
            return;
        }
        var active = Enumerable.Range(0, S).Where(i => groupSel == "all" || roots[i].Group == 0).ToArray();
        Console.WriteLine($"m5c-e1root states={S} timed={active.Length} configs={string.Join(",", configs.Select(c => $"b{c.Beam}d{c.Depth}"))} nets={string.Join(",", nets.Select(n => n.Name))} threads={threads} vnni={System.Runtime.Intrinsics.X86.AvxVnni.IsSupported}");
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        JsonObject idle;
        using (var cs = new CpuSampler()) { Thread.Sleep(int.Parse(Get("idle", "3")) * 1000); idle = cs.Result(); }
        Console.WriteLine($"cpu load before the runs (other processes): {idle.ToJsonString()}");
        // warm-up (JIT, thread pool)
        foreach (var (_, net) in nets)
            for (var i = 0; i < 5; i++) E1Query(net, roots[i].Rows, roots[i].Hold, roots[i].Bag, roots[i].Win, 3, 8, threads, po, null);
        foreach (var (name, net) in nets)
            foreach (var (beam, depth) in configs)
            {
                var tag = $"{name}-b{beam}d{depth}";
                var vals = new float[S * MAXN];
                var stats = new E1Stats[S];
                var w = Stopwatch.StartNew();
                JsonObject load;
                using (var cs = new CpuSampler())
                {
                    foreach (var i in active)
                    {
                        var r = roots[i];
                        var st = new E1Stats();
                        E1Query(net, r.Rows, r.Hold, r.Bag, r.Win, depth, beam, threads, po, st).CopyTo(vals.AsSpan(i * MAXN, MAXN));
                        stats[i] = st;
                    }
                    load = cs.Result();
                }
                File.WriteAllBytes(Path.Combine(outdir, $"cs-{tag}.f32"), MemoryMarshal.AsBytes(vals.AsSpan()).ToArray());
                var real = active.Where(i => roots[i].Group == 0).ToArray();
                var js = new JsonObject
                {
                    ["net"] = name, ["beam"] = beam, ["depth"] = depth, ["threads"] = threads, ["roots_timed"] = active.Length,
                    ["timing_unit"] = "ms per root, one call computing P_1..P_5 (5 searches in lockstep)",
                    ["total_ms_all"] = LatSumm(active.Select(i => stats[i].TotalMs)),
                    ["total_ms_real"] = LatSumm(real.Select(i => stats[i].TotalMs)),
                    ["move_ms_all"] = LatSumm(active.Select(i => stats[i].MoveMs)),
                    ["net_ms_all"] = LatSumm(active.Select(i => stats[i].NetMs)),
                    ["net_evals_all"] = LatSumm(active.Select(i => (double)stats[i].NetEvals)),
                    ["move_calls_all"] = LatSumm(active.Select(i => (double)stats[i].MoveCalls)),
                    ["children_all"] = LatSumm(active.Select(i => (double)stats[i].Children)),
                    ["wall_s"] = Math.Round(w.Elapsed.TotalSeconds, 2), ["cpu_load_during"] = load, ["cpu_load_before_runs"] = idle.DeepClone(),
                };
                File.WriteAllText(Path.Combine(outdir, $"cs-{tag}.json"), js.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
                Console.WriteLine($"{tag} total_ms(all) {js["total_ms_all"]!.ToJsonString()} real {js["total_ms_real"]!.ToJsonString()} net_evals {js["net_evals_all"]!.ToJsonString()} load {load.ToJsonString()}");
            }
        if (Get("k0", "on") == "on")
        {
            var vals = new float[S * MAXN];
            var stats = new List<Stats>();
            JsonObject load;
            using (var cs = new CpuSampler())
            {
                foreach (var i in active)
                {
                    var r = roots[i];
                    var st = new Stats();
                    Query(f, r.Rows, r.Hold, r.Bag, r.Win.Take(QUEUE).ToArray(), 0, 64, 3, threads, st, null).CopyTo(vals.AsSpan(i * MAXN, MAXN));
                    stats.Add(st);
                }
                load = cs.Result();
            }
            File.WriteAllBytes(Path.Combine(outdir, "cs-k0display.f32"), MemoryMarshal.AsBytes(vals.AsSpan()).ToArray());
            var js = new JsonObject
            {
                ["definition"] = "m5c-search Query, queue = current + next 4, k = 0, beam 64, chance top 3, fp32",
                ["latency"] = Summ(stats), ["cpu_load_during"] = load,
            };
            File.WriteAllText(Path.Combine(outdir, "cs-k0display.json"), js.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"k0display {js["latency"]!["total_ms"]!.ToJsonString()} load {load.ToJsonString()}");
        }
    }
}
