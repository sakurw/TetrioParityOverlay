// Runtime search on the 7-bag world (B4: bag remainder 127 x full hold 8), with search variant B as an option.
// Usage: EdgeVerify runtime-search-bag <layers dir> <weights dirs> <samples> <threads>
//   <layers dir>   : EdgeVerify export-layers output, bag mode (results/m2/layers-bag; layers.f32 = exact P_1..P_max_n)
//   <weights dirs> : one or more benchmarks/dump_mlp_weights.py outputs of display_accuracy_bag.py models, separated
//                    by ';' (more than one = ensemble, mean of the sigmoids as display_accuracy_bag.net_value)
// The iid command runtime-search (RuntimeSearch.cs) is unchanged: its world has hold "T-or-not" (2 values), no empty
// hold and no bag, so variant B does not exist there. This file is a separate bag-world search with both variants:
//   A) every move consumes one ply, including "hold the drawn piece into an empty hold" (display_accuracy_bag.search_value)
//   B) a hold-into-empty move does not consume a ply (bag_search_variants.search_adv): the child is searched with the
//      same number of remaining placements. After it the hold is non-empty, and no move empties the hold, so it happens
//      at most once on a path and the recursion terminates.
// Rules as display_accuracy_bag.expand(): for a drawn piece p in the bag, place p; if the hold is empty, hold p;
// else if hold != p, play the held piece and hold p. A T is only placed as a T-spin. A T-spin steps n down (P_0 = 1),
// dead ends value 0, the drawn piece is weighted by its bag probability.
// Query: root + known queue (max only), then k chance plies, then the leaves (exact or MLP, deduplicated per query).
// Nodes are keyed by (state, off) per placement level, off = 1 if a hold-into-empty happened on the path (B only):
// the piece stream index is then placements + off, which decides whether the next piece is known or a chance event.
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using System.Text.Json.Nodes;

static class RuntimeSearchBag
{
    const int HT = 20, NH = 8, NB = 127, CEIL = 20, TI = 5, HOLD_EMPTY = 7, QUEUE = 6;
    const int NF = 10 + 9 + 10 + HT + 1 + NH + 7 + 1; // 66, display_accuracy_bag.features()
    static int MAXN;

    public static void Run(string layersDir, string weightsDirs, int samples, int threads)
    {
        threads = Math.Clamp(threads, 1, 8);
        var sw = Stopwatch.StartNew();
        var g = Graph.Load(layersDir);
        var nets = weightsDirs.Split(';', StringSplitOptions.RemoveEmptyEntries).Select(Mlp.Load).ToArray();
        var outDir = weightsDirs.Split(';')[0];
        Console.WriteLine($"loaded {sw.Elapsed.TotalSeconds:F0}s shapes={g.S} transitions={g.Next.Length} max_n={MAXN} nets={nets.Length} mlp={string.Join("-", nets[0].Out)} fma={Fma.IsSupported}");
        var result = new JsonObject { ["threads"] = threads, ["samples"] = samples, ["layers"] = layersDir, ["weights"] = weightsDirs };

        // ---- state sets: test shapes only (display_accuracy_bag TEST_SHAPE), uniform hold-empty / other, replay ----
        var rng = new Random(12345);
        var testShapes = Enumerable.Range(0, g.S).Where(g.IsTestShape).ToArray();
        int Uniform(bool holdEmpty)
        {
            var hold = holdEmpty ? HOLD_EMPTY : rng.Next(NH - 1);
            return MakeIdx(testShapes[rng.Next(testShapes.Length)], rng.Next(HT), hold, rng.Next(NB));
        }
        var uEmpty = Enumerable.Range(0, samples).Select(_ => Uniform(true)).ToArray();
        var uOther = Enumerable.Range(0, samples).Select(_ => Uniform(false)).ToArray();
        var replay = ReplayStates(g, layersDir, rng);
        var rEmpty = replay.Where(i => Split(i).hold == HOLD_EMPTY).Take(samples).ToArray();
        var rOther = replay.Where(i => Split(i).hold != HOLD_EMPTY).Take(samples).ToArray();
        Console.WriteLine($"test shapes={testShapes.Length} replay test-shape states={replay.Length} (hold empty {replay.Count(i => Split(i).hold == HOLD_EMPTY)})");

        // ---- check 1: exact leaves, no queue: k-ply value == exact value (A and B) ----
        var check = new JsonObject();
        var exactRoots = uEmpty.Take(150).Concat(uOther.Take(50)).Concat(rEmpty.Take(150)).Concat(rOther.Take(50)).ToArray();
        foreach (var b in new[] { false, true })
        for (var k = 1; k <= 3; k++)
        {
            var roots = k == 3 ? exactRoots.Where((_, i) => i % 4 == 0).ToArray() : exactRoots;
            var maxDiff = 0.0;
            var w = Stopwatch.StartNew();
            foreach (var r in roots)
            {
                var v = Query(g, null, r, [], k, b, 1, null);
                for (var n = 0; n < MAXN; n++) maxDiff = Math.Max(maxDiff, Math.Abs(v[n] - g.Exact[(long)n * g.Size + r]));
            }
            check[$"{(b ? "B" : "A")}_exact_leaves_noqueue_k{k}"] = new JsonObject { ["roots"] = roots.Length, ["max_abs_diff"] = maxDiff };
            Console.WriteLine($"check {(b ? "B" : "A")} exact leaves k={k} roots={roots.Length} max|diff|={maxDiff:E2} {w.Elapsed.TotalSeconds:F1}s");
        }
        // ---- check 2: known queue of length 1: bag-weighted mean over the first piece == exact (exercises the
        // known-piece / chance boundary after a hold-into-empty in B). Length 2: mean >= exact (information). ----
        foreach (var b in new[] { false, true })
        foreach (var (L, kMax) in new[] { (1, 2), (2, 1) })
        for (var k = 0; k <= kMax; k++)
        {
            double maxDiff = 0, minSigned = double.MaxValue;
            foreach (var r in exactRoots.Where((_, i) => i % 5 == 0))
            {
                var mean = new double[MAXN];
                foreach (var (queue, prob) in Queues(Split(r).b, L))
                {
                    var v = Query(g, null, r, queue, k, b, 1, null);
                    for (var n = 0; n < MAXN; n++) mean[n] += prob * v[n];
                }
                for (var n = 0; n < MAXN; n++)
                {
                    var d = mean[n] - g.Exact[(long)n * g.Size + r];
                    maxDiff = Math.Max(maxDiff, Math.Abs(d));
                    minSigned = Math.Min(minSigned, d);
                }
            }
            var key = $"{(b ? "B" : "A")}_exact_leaves_queue{L}_k{k}_mean_over_queues";
            check[key] = new JsonObject { ["roots"] = exactRoots.Length / 5, ["max_abs_diff"] = maxDiff, ["min_signed_diff"] = minSigned };
            Console.WriteLine($"check {key} max|diff|={maxDiff:E2} min signed={minSigned:E2}");
        }
        // ---- check 3: termination guard (B never expands a hold-into-empty from a node with off = 1) is an exception
        // inside Query; the counters below show how many same-level hold nodes B created ----
        result["checks"] = check;

        // ---- display mismatch, no queue, k = 0..2, A vs B, single net and ensemble ----
        var acc = new JsonObject();
        var sets = new (string name, int[] idx)[] { ("uniform_hold_empty", uEmpty), ("uniform_hold_other", uOther), ("replay_hold_empty", rEmpty), ("replay_hold_other", rOther) };
        var netSets = nets.Length > 1 ? new[] { ("mlp", nets[..1]), ($"ens{nets.Length}", nets) } : new[] { ("mlp", nets) };
        foreach (var (netName, ns) in netSets)
        foreach (var (setName, idx) in sets)
        for (var k = 0; k <= 2; k++)
        foreach (var b in k == 0 ? new[] { false } : new[] { false, true })
        {
            var mis = new int[MAXN];
            var nz = new int[MAXN];
            double mae1 = 0;
            var w = Stopwatch.StartNew();
            foreach (var r in idx)
            {
                var v = Query(g, ns, r, [], k, b, threads, null);
                for (var n = 0; n < MAXN; n++)
                {
                    var t = g.Exact[(long)n * g.Size + r];
                    if (Disp(t) < 1) continue;
                    nz[n]++;
                    if (Disp(v[n]) != Disp(t)) mis[n]++;
                }
                mae1 += Math.Abs(v[0] - g.Exact[r]);
            }
            var key = $"{netName}/{setName}/k{k}/{(k == 0 ? "leaf" : b ? "B" : "A")}";
            var row = new JsonObject { ["states"] = idx.Length, ["P1_mae"] = Math.Round(mae1 / idx.Length, 5), ["sec"] = Math.Round(w.Elapsed.TotalSeconds, 1) };
            for (var n = 0; n < Math.Min(2, MAXN); n++)
            {
                row[$"P{n + 1}_nz"] = nz[n];
                row[$"P{n + 1}_mismatch_pct_true_ge_0.01"] = nz[n] == 0 ? null : Math.Round(100.0 * mis[n] / nz[n], 2);
            }
            acc[key] = row;
            Console.WriteLine($"{key} {row.ToJsonString()}");
            File.WriteAllText(Path.Combine(outDir, "runtime-search-bag.json"), new JsonObject { ["partial_accuracy"] = acc.DeepClone() }.ToJsonString());
        }
        result["display_mismatch"] = acc;

        // ---- latency, single net, roots = replay states (hold-empty and other), no queue and a bag-consistent queue of 6 ----
        var lat = new JsonObject();
        var latRoots = rEmpty.Take(Math.Min(samples, 300)).Concat(rOther.Take(Math.Min(samples, 300))).ToArray();
        var queues = latRoots.Select((r, i) => SampleQueue(Split(r).b, new Random(1000 + i))).ToArray();
        foreach (var withQueue in new[] { false, true })
        for (var k = 1; k <= 2; k++)
        foreach (var b in new[] { false, true })
        {
            var stats = new List<Stats>();
            var w = Stopwatch.StartNew();
            for (var i = 0; i < latRoots.Length; i++)
            {
                var st = new Stats { HoldEmpty = Split(latRoots[i]).hold == HOLD_EMPTY };
                Query(g, nets[..1], latRoots[i], withQueue ? queues[i] : [], k, b, threads, st);
                stats.Add(st);
                if (w.Elapsed.TotalSeconds > 600) break;
            }
            var key = $"{(withQueue ? "queue6" : "noqueue")}_k{k}_{(b ? "B" : "A")}_t{threads}";
            lat[key] = new JsonObject
            {
                ["all"] = Summ(stats), ["hold_empty"] = Summ(stats.Where(s => s.HoldEmpty).ToList()),
                ["hold_other"] = Summ(stats.Where(s => !s.HoldEmpty).ToList()),
            };
            Console.WriteLine($"{key} {lat[key]!["all"]!.ToJsonString()}");
            Console.WriteLine($"  hold_empty {lat[key]!["hold_empty"]!.ToJsonString()}");
        }
        result["latency"] = lat;
        var outPath = Path.Combine(outDir, "runtime-search-bag.json");
        File.WriteAllText(outPath, result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"wrote {outPath} total {sw.Elapsed.TotalSeconds:F0}s");
    }

    static double Disp(double a) => Math.Floor(a * 100 + 0.5);

    static int MakeIdx(int s, int h, int hold, int b) => ((s * HT + h) * NH + hold) * NB + b;

    static (int s, int h, int hold, int b) Split(int i)
    {
        var b = i % NB;
        var r = i / NB;
        var hold = r % NH;
        r /= NH;
        return (r / HT, r % HT, hold, b);
    }

    // bag tables: state b = remaining set - 1
    static readonly float[] Prob = new float[NB * 7];
    static readonly int[] BNext = new int[NB * 7];

    static RuntimeSearchBag()
    {
        for (var st = 1; st < 128; st++)
        for (var p = 0; p < 7; p++)
        {
            var i = (st - 1) * 7 + p;
            if ((st >> p & 1) == 0) { BNext[i] = -1; continue; }
            Prob[i] = 1f / BitOperations.PopCount((uint)st);
            var rest = st & ~(1 << p);
            BNext[i] = (rest != 0 ? rest : 127) - 1;
        }
    }

    static IEnumerable<(int[] queue, double prob)> Queues(int b, int len)
    {
        if (len == 0) { yield return ([], 1.0); yield break; }
        for (var p = 0; p < 7; p++)
        {
            if (BNext[b * 7 + p] < 0) continue;
            foreach (var (rest, pr) in Queues(BNext[b * 7 + p], len - 1))
                yield return ([p, .. rest], Prob[b * 7 + p] * pr);
        }
    }

    static int[] SampleQueue(int b, Random r)
    {
        var q = new int[QUEUE];
        for (var j = 0; j < QUEUE; j++)
        {
            var ps = Enumerable.Range(0, 7).Where(p => BNext[b * 7 + p] >= 0).ToArray();
            q[j] = ps[r.Next(ps.Length)];
            b = BNext[b * 7 + q[j]];
        }
        return q;
    }

    sealed class Stats
    {
        public bool HoldEmpty;
        public double ExpandMs, LeafMs, BackupMs, TotalMs, TreeLeaves;
        public long Leaves, Nodes, Edges, HoldNodes;
    }

    static JsonObject Summ(List<Stats> s)
    {
        static double Q(IEnumerable<double> x, double q)
        {
            var a = x.OrderBy(v => v).ToArray();
            return a.Length == 0 ? 0 : a[Math.Min(a.Length - 1, (int)Math.Floor(q * (a.Length - 1) + 0.5))];
        }
        JsonObject Row(Func<Stats, double> f, int digits) => new()
        {
            ["median"] = Math.Round(Q(s.Select(f), 0.5), digits), ["p95"] = Math.Round(Q(s.Select(f), 0.95), digits),
            ["max"] = Math.Round(s.Count == 0 ? 0 : s.Max(f), digits),
        };
        return new JsonObject
        {
            ["n"] = s.Count,
            ["total_ms"] = Row(x => x.TotalMs, 3), ["expand_ms"] = Row(x => x.ExpandMs, 3), ["mlp_ms"] = Row(x => x.LeafMs, 3),
            ["backup_ms"] = Row(x => x.BackupMs, 3), ["leaves_distinct"] = Row(x => x.Leaves, 0), ["leaves_tree"] = Row(x => x.TreeLeaves, 0),
            ["nodes"] = Row(x => x.Nodes, 0), ["edges"] = Row(x => x.Edges, 0), ["hold_into_empty_nodes"] = Row(x => x.HoldNodes, 0),
            ["no_leaf_share"] = Math.Round(s.Count == 0 ? 0 : s.Count(x => x.Leaves == 0) / (double)s.Count, 3),
        };
    }

    // ---------- search ----------
    // Edge kinds: 0 = placement to the next level, 1 = T-spin placement to the next level, 2 = hold-into-empty
    // (B: node of the same level with off = 1; A: node of the next level, no spin).
    sealed class Level
    {
        public List<int> States = new(), Off = new();
        public Dictionary<int, int> Map = new();
        public List<int> NodeGroupStart = new();      // per node: first group (+ final sentinel)
        public List<int> GroupEdgeStart = new();      // per group: first edge (+ final sentinel)
        public List<float> GroupWeight = new();
        public List<int> EdgeTarget = new();
        public List<byte> EdgeKind = new();

        public int Get(int state, int off)
        {
            ref var id = ref CollectionsMarshal.GetValueRefOrAddDefault(Map, state * 2 + off, out var exists);
            if (!exists) { id = States.Count; States.Add(state); Off.Add(off); }
            return id;
        }
    }

    /// <summary>Value P_1..P_max_n of root with a known queue (max only) then k chance plies; leaves exact (nets null) or MLP mean.</summary>
    static float[] Query(Graph g, Mlp[]? nets, int root, int[] queue, int k, bool variantB, int threads, Stats? st)
    {
        var total = Stopwatch.StartNew();
        var plies = queue.Length + k;
        var levels = new List<Level>();
        var cur = new Level();
        cur.Get(root, 0);
        long edges = 0, nodes = 0, holdNodes = 0;
        var raw = new List<(int child, bool spin)>(64);
        for (var d = 0; d < plies; d++)
        {
            var next = new Level();
            for (var u = 0; u < cur.States.Count; u++) // B appends same-level nodes while iterating
            {
                cur.NodeGroupStart.Add(cur.GroupWeight.Count);
                var state = cur.States[u];
                var off = cur.Off[u];
                var (s, h, hold, b) = Split(state);
                if (off == 1 && hold == HOLD_EMPTY) throw new InvalidOperationException("hold empty after a hold-into-empty");
                var stream = d + off;
                for (var p = 0; p < 7; p++)
                {
                    float wgt;
                    if (stream < queue.Length)
                    {
                        if (p != queue[stream]) continue;
                        wgt = 1f;
                    }
                    else wgt = Prob[b * 7 + p];
                    var bn = BNext[b * 7 + p];
                    if (bn < 0)
                    {
                        if (stream < queue.Length) throw new InvalidDataException("queue piece not in the bag");
                        continue;
                    }
                    cur.GroupWeight.Add(wgt);
                    cur.GroupEdgeStart.Add(cur.EdgeTarget.Count);
                    raw.Clear();
                    g.Add(s, h, p, hold, bn, raw);
                    if (hold != HOLD_EMPTY && hold != p) g.Add(s, h, hold, p, bn, raw);
                    foreach (var (c, spin) in raw)
                    {
                        cur.EdgeTarget.Add(next.Get(c, off));
                        cur.EdgeKind.Add((byte)(spin ? 1 : 0));
                    }
                    if (hold == HOLD_EMPTY)
                    {
                        var c = MakeIdx(s, h, p, bn);
                        if (variantB)
                        {
                            var before = cur.States.Count;
                            cur.EdgeTarget.Add(cur.Get(c, 1));
                            if (cur.States.Count > before) holdNodes++;
                        }
                        else cur.EdgeTarget.Add(next.Get(c, off));
                        cur.EdgeKind.Add(2);
                    }
                }
            }
            cur.NodeGroupStart.Add(cur.GroupWeight.Count);
            cur.GroupEdgeStart.Add(cur.EdgeTarget.Count);
            edges += cur.EdgeTarget.Count;
            nodes += cur.States.Count;
            levels.Add(cur);
            cur = next;
        }
        var expandMs = total.Elapsed.TotalMilliseconds;
        // leaves: deduplicate by state (off does not matter at a leaf)
        var t1 = Stopwatch.StartNew();
        var leafMap = new Dictionary<int, int>();
        var leafOf = new int[cur.States.Count];
        var leafStates = new List<int>();
        for (var i = 0; i < cur.States.Count; i++)
        {
            ref var id = ref CollectionsMarshal.GetValueRefOrAddDefault(leafMap, cur.States[i], out var exists);
            if (!exists) { id = leafStates.Count; leafStates.Add(cur.States[i]); }
            leafOf[i] = id;
        }
        var lv0 = new float[Math.Max(1, leafStates.Count) * MAXN];
        if (nets is null)
        {
            for (var i = 0; i < leafStates.Count; i++)
            for (var n = 0; n < MAXN; n++) lv0[i * MAXN + n] = g.Exact[(long)n * g.Size + leafStates[i]];
        }
        else if (leafStates.Count > 0)
        {
            var arr = leafStates.ToArray();
            var tmp = new float[arr.Length * MAXN];
            foreach (var net in nets)
            {
                net.Evaluate(g, arr, arr.Length, tmp, threads);
                for (var i = 0; i < tmp.Length; i++) lv0[i] += tmp[i] / nets.Length;
            }
        }
        var v = new float[Math.Max(1, cur.States.Count) * MAXN];
        for (var i = 0; i < cur.States.Count; i++) lv0.AsSpan(leafOf[i] * MAXN, MAXN).CopyTo(v.AsSpan(i * MAXN, MAXN));
        var leafMs = t1.Elapsed.TotalMilliseconds;
        // backup
        var t2 = Stopwatch.StartNew();
        double[]? cnt = st is null ? null : Enumerable.Repeat(1.0, Math.Max(1, cur.States.Count)).ToArray();
        for (var li = levels.Count - 1; li >= 0; li--)
        {
            var lv = levels[li];
            var count = lv.States.Count;
            var nv = new float[Math.Max(1, count) * MAXN];
            var ncnt = cnt is null ? null : new double[count];
            var cv = v;
            var cc = cnt;
            var ngs = CollectionsMarshal.AsSpan(lv.NodeGroupStart).ToArray();
            var ges = CollectionsMarshal.AsSpan(lv.GroupEdgeStart).ToArray();
            var gw = CollectionsMarshal.AsSpan(lv.GroupWeight).ToArray();
            var et = CollectionsMarshal.AsSpan(lv.EdgeTarget).ToArray();
            var ek = CollectionsMarshal.AsSpan(lv.EdgeKind).ToArray();
            var offs = CollectionsMarshal.AsSpan(lv.Off).ToArray();
            void Node(int u)
            {
                Span<float> acc = stackalloc float[MAXN];
                Span<float> best = stackalloc float[MAXN];
                acc.Clear();
                double c = 0;
                for (var gi = ngs[u]; gi < ngs[u + 1]; gi++)
                {
                    best.Clear();
                    for (var e = ges[gi]; e < ges[gi + 1]; e++)
                    {
                        var kind = ek[e];
                        var same = kind == 2 && variantB;
                        var src = same ? nv : cv;
                        var b = et[e] * MAXN;
                        if (cc is not null) c += same ? ncnt![et[e]] : cc[et[e]];
                        if (kind == 1)
                        {
                            best[0] = 1f;
                            for (var n = 1; n < MAXN; n++) best[n] = Math.Max(best[n], src[b + n - 1]);
                        }
                        else
                            for (var n = 0; n < MAXN; n++) best[n] = Math.Max(best[n], src[b + n]);
                    }
                    for (var n = 0; n < MAXN; n++) acc[n] += gw[gi] * best[n];
                }
                for (var n = 0; n < MAXN; n++) nv[u * MAXN + n] = acc[n];
                if (ncnt is not null) ncnt[u] = c;
            }
            // off = 1 nodes first: in B they are the targets of the same-level hold edges and have none themselves
            foreach (var pass in new[] { 1, 0 })
            {
                var us = Enumerable.Range(0, count).Where(u => offs[u] == pass).ToArray();
                if (threads > 1 && us.Length >= 4096)
                    Parallel.For(0, us.Length, new ParallelOptions { MaxDegreeOfParallelism = threads }, i => Node(us[i]));
                else
                    foreach (var u in us) Node(u);
            }
            v = nv; cnt = ncnt;
        }
        if (st is not null)
        {
            st.ExpandMs = expandMs; st.LeafMs = leafMs; st.BackupMs = t2.Elapsed.TotalMilliseconds;
            st.TotalMs = total.Elapsed.TotalMilliseconds; st.Leaves = leafStates.Count; st.TreeLeaves = cnt![0];
            st.Nodes = nodes + cur.States.Count; st.Edges = edges; st.HoldNodes = holdNodes;
        }
        return v[..MAXN];
    }

    // ---------- graph ----------
    sealed class Graph
    {
        public int S;
        public long Size;
        public int[] Off = [], Next = [];
        public sbyte[] Dh = [], MaxY = [];
        public byte[] Kind = [];
        public sbyte[] H = [], Bump = [];
        public short[] Roof = [];
        public float[] Exact = [];

        public static Graph Load(string dir)
        {
            var meta = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, "meta.json")))!;
            if ((string)meta["mode"]! != "bag" || (int)meta["nh"]! != NH || (int)meta["heights"]! != HT || (int)meta["ceiling"]! != CEIL
                || (int)meta["bag_count"]! != NB || (int)meta["t_index"]! != TI)
                throw new InvalidDataException("unexpected meta.json (bag mode expected)");
            MAXN = (int)meta["max_n"]!;
            var g = new Graph { S = (int)meta["shapes"]!, Size = (long)meta["size"]! };
            if (g.Size != (long)g.S * HT * NH * NB || g.Size > int.MaxValue) throw new InvalidDataException("size");
            g.Off = ReadArr<int>(Path.Combine(dir, "offsets.i32"));
            g.Next = ReadArr<int>(Path.Combine(dir, "next.i32"));
            g.Dh = ReadArr<sbyte>(Path.Combine(dir, "dh.i8"));
            g.MaxY = ReadArr<sbyte>(Path.Combine(dir, "maxy.i8"));
            g.Kind = ReadArr<byte>(Path.Combine(dir, "kind.u8"));
            if (g.Off.Length != g.S * 7 + 1 || g.Off[^1] != g.Next.Length || g.Dh.Length != g.Next.Length) throw new InvalidDataException("graph sizes");
            var shp = File.ReadAllBytes(Path.Combine(dir, "shapes.bin"));
            if (shp.Length != g.S * 13) throw new InvalidDataException("shapes.bin");
            g.H = new sbyte[g.S * 10]; g.Roof = new short[g.S]; g.Bump = new sbyte[g.S];
            for (var s = 0; s < g.S; s++)
            {
                for (var c = 0; c < 10; c++) g.H[s * 10 + c] = (sbyte)shp[s * 13 + c];
                g.Roof[s] = BitConverter.ToInt16(shp, s * 13 + 10);
                g.Bump[s] = (sbyte)shp[s * 13 + 12];
            }
            g.Exact = ReadArr<float>(Path.Combine(dir, "layers.f32"));
            if (g.Exact.LongLength != MAXN * g.Size) throw new InvalidDataException("layers.f32");
            return g;
        }

        static T[] ReadArr<T>(string path) where T : struct
        {
            using var f = File.OpenRead(path);
            var arr = new T[f.Length / Unsafe.SizeOf<T>()];
            const int chunk = 1 << 24; // elements per read: a byte span of the whole array can exceed int.MaxValue (layers.f32 6.7 GB)
            for (var start = 0; start < arr.Length; start += chunk)
            {
                var bytes = MemoryMarshal.AsBytes(arr.AsSpan(start, Math.Min(chunk, arr.Length - start)));
                while (bytes.Length > 0)
                {
                    var n = f.Read(bytes);
                    if (n <= 0) throw new EndOfStreamException(path);
                    bytes = bytes[n..];
                }
            }
            return arr;
        }

        /// <summary>display_accuracy_bag shape_key / TEST_SHAPE (int64 wrap-around as numpy, floor modulo).</summary>
        public bool IsTestShape(int s)
        {
            long key = 0, pw = 1;
            unchecked
            {
                for (var c = 0; c < 10; c++) { key += H[s * 10 + c] * pw; pw *= 31; }
                key += Roof[s] * 7919L;
                var m = key * 2654435761L % 1000;
                if (m < 0) m += 1000;
                return m < 200;
            }
        }

        /// <summary>Placements of piece at (s, h), the hold becomes holdAfter and the bag bn. A T only as a T-spin.</summary>
        public void Add(int s, int h, int piece, int holdAfter, int bn, List<(int, bool)> outp)
        {
            for (int t = Off[s * 7 + piece], end = Off[s * 7 + piece + 1]; t < end; t++)
            {
                var nh = h + Dh[t];
                if (h + MaxY[t] >= CEIL || Next[t] < 0 || nh >= HT) continue;
                var isSpin = Kind[t] != 0;
                if (piece == TI && !isSpin) continue;
                if (nh < 0) throw new InvalidDataException("negative height");
                outp.Add((MakeIdx(Next[t], nh, holdAfter, bn), isSpin));
            }
        }

        /// <summary>display_accuracy_bag.features().</summary>
        public void Features(int state, Span<float> f)
        {
            var (s, h, hold, b) = Split(state);
            f[..NF].Clear();
            for (var c = 0; c < 10; c++) f[c] = H[s * 10 + c] / 10f;
            for (var c = 0; c < 9; c++) f[10 + c] = (float)(H[s * 10 + c + 1] - H[s * 10 + c]) / 5f;
            for (var c = 0; c < 10; c++) f[19 + c] = (Roof[s] >> c) & 1;
            f[29 + h] = 1f;
            f[29 + HT] = Bump[s] / 10f;
            f[30 + HT + hold] = 1f;
            var bits = b + 1;
            for (var c = 0; c < 7; c++) f[30 + HT + NH + c] = (bits >> c) & 1;
            f[37 + HT + NH] = BitOperations.PopCount((uint)bits) / 7f;
        }
    }

    static int[] ReplayStates(Graph g, string layersDir, Random rng)
    {
        var path = Path.Combine(Path.GetDirectoryName(layersDir.TrimEnd('\\', '/'))!, "values-bag-30m.bin");
        if (!File.Exists(path)) return [];
        var key = new Dictionary<(long, int), int>(g.S);
        for (var s = 0; s < g.S; s++) key[ShapeKey(MemoryMarshal.AsBytes(g.H.AsSpan(s * 10, 10)), g.Roof[s])] = s;
        const int rec = 38; // h i1[10], roof i2, H i1, hold i1, bump i1, bag i2, flag i1, p f4[5]
        var set = new HashSet<int>();
        using var f = File.OpenRead(path);
        var buf = new byte[rec * 65536];
        int got;
        while ((got = f.ReadAtLeast(buf, buf.Length, false)) > 0)
            for (var o = 0; o + rec <= got; o += rec)
            {
                if (buf[o + 17] != 1) continue;
                if (!key.TryGetValue(ShapeKey(buf.AsSpan(o, 10), BitConverter.ToInt16(buf, o + 10)), out var s) || !g.IsTestShape(s)) continue;
                var idx = MakeIdx(s, (sbyte)buf[o + 12], (sbyte)buf[o + 13], BitConverter.ToInt16(buf, o + 15) - 1);
                if (Math.Abs(g.Exact[idx] - BitConverter.ToSingle(buf, o + 18)) > 1e-4) throw new InvalidDataException("replay record does not match layers.f32");
                set.Add(idx);
            }
        var arr = set.Order().ToArray();
        rng.Shuffle(arr);
        return arr;
    }

    static (long, int) ShapeKey(ReadOnlySpan<byte> h, short roof) =>
        (BitConverter.ToInt64(h[..8]), h[8] | (h[9] << 8) | ((ushort)roof << 16));

    // ---------- MLP (fp32, batched, AVX2/FMA micro-kernel 6 rows x 16 outputs), as RuntimeSearch.Mlp with NF = 66 ----------
    sealed class Mlp
    {
        const int RT = 6, OB = 16, ROW_CHUNK = 240, OB_GROUP = 8;
        public int[] In = [], Out = [], OutPad = [];
        float[][] packed = [], bias = [];
        float[] bufA = [], bufB = [];

        public static Mlp Load(string dir)
        {
            var meta = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, "mlp.json")))!;
            var layers = meta["layers"]!.AsArray();
            var m = new Mlp
            {
                In = new int[layers.Count], Out = new int[layers.Count], OutPad = new int[layers.Count],
                packed = new float[layers.Count][], bias = new float[layers.Count][],
            };
            for (var l = 0; l < layers.Count; l++)
            {
                int fin = (int)layers[l]!["in"]!, fout = (int)layers[l]!["out"]!;
                var w = File.ReadAllBytes(Path.Combine(dir, (string)layers[l]!["weight"]!));
                var b = File.ReadAllBytes(Path.Combine(dir, (string)layers[l]!["bias"]!));
                if (w.Length != fin * fout * 4 || b.Length != fout * 4) throw new InvalidDataException($"layer {l} size");
                var wf = MemoryMarshal.Cast<byte, float>(w);
                var pad = (fout + OB - 1) / OB * OB;
                var pk = new float[pad * fin];
                for (var ob = 0; ob < pad / OB; ob++)
                for (var i = 0; i < fin; i++)
                for (var j = 0; j < OB; j++)
                {
                    var o = ob * OB + j;
                    pk[(ob * fin + i) * OB + j] = o < fout ? wf[o * fin + i] : 0f;
                }
                var bp = new float[pad];
                MemoryMarshal.Cast<byte, float>(b).CopyTo(bp);
                m.In[l] = fin; m.Out[l] = fout; m.OutPad[l] = pad; m.packed[l] = pk; m.bias[l] = bp;
                if (l == 0 ? fin != NF : fin != m.OutPad[l - 1]) throw new InvalidDataException($"layer {l} input width");
            }
            if (m.Out[^1] != MAXN) throw new InvalidDataException("output width");
            return m;
        }

        public void Evaluate(Graph g, int[] states, int rows, float[] y, int threads)
        {
            var rp = (rows + RT - 1) / RT * RT;
            var width = Math.Max(NF, OutPad.Max());
            if (bufA.Length < rp * width) { bufA = new float[rp * width]; bufB = new float[rp * width]; }
            var x = bufA;
            Array.Clear(x, 0, rp * NF);
            for (var r = 0; r < rows; r++) g.Features(states[r], x.AsSpan(r * NF, NF));
            var inStride = NF;
            var cur = bufA;
            var nxt = bufB;
            for (var l = 0; l < In.Length; l++)
            {
                var relu = l < In.Length - 1;
                var nob = OutPad[l] / OB;
                var nrc = (rp + ROW_CHUNK - 1) / ROW_CHUNK;
                var nog = (nob + OB_GROUP - 1) / OB_GROUP;
                var items = nrc * nog;
                var (src, dst, li, stride) = (cur, nxt, l, inStride);
                void Item(int it)
                {
                    var rc = it / nog;
                    var og = it % nog;
                    Kernel(li, src, stride, dst, OutPad[li], rc * ROW_CHUNK, Math.Min(rp, (rc + 1) * ROW_CHUNK),
                        og * OB_GROUP, Math.Min(nob, (og + 1) * OB_GROUP), relu);
                }
                if (threads > 1 && items > 1)
                    Parallel.For(0, items, new ParallelOptions { MaxDegreeOfParallelism = threads }, Item);
                else
                    for (var it = 0; it < items; it++) Item(it);
                inStride = OutPad[l];
                (cur, nxt) = (nxt, cur);
            }
            for (var r = 0; r < rows; r++)
            for (var n = 0; n < MAXN; n++)
                y[r * MAXN + n] = 1f / (1f + MathF.Exp(-cur[r * inStride + n]));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<float> Mad(Vector256<float> a, Vector256<float> b, Vector256<float> c) =>
            Fma.IsSupported ? Fma.MultiplyAdd(a, b, c) : a * b + c;

        void Kernel(int l, float[] src, int srcStride, float[] dst, int dstStride, int r0, int r1, int ob0, int ob1, bool relu)
        {
            var fin = In[l];
            ref var w = ref MemoryMarshal.GetArrayDataReference(packed[l]);
            ref var xs = ref MemoryMarshal.GetArrayDataReference(src);
            ref var ys = ref MemoryMarshal.GetArrayDataReference(dst);
            for (var ob = ob0; ob < ob1; ob++)
            {
                var b0 = Vector256.Create(bias[l], ob * OB);
                var b1 = Vector256.Create(bias[l], ob * OB + 8);
                ref var wb = ref Unsafe.Add(ref w, ob * fin * OB);
                for (var r = r0; r < r1; r += RT)
                {
                    Vector256<float> a00 = b0, a01 = b1, a10 = b0, a11 = b1, a20 = b0, a21 = b1,
                        a30 = b0, a31 = b1, a40 = b0, a41 = b1, a50 = b0, a51 = b1;
                    ref var x0 = ref Unsafe.Add(ref xs, r * srcStride);
                    for (var i = 0; i < fin; i++)
                    {
                        var w0 = Vector256.LoadUnsafe(ref wb, (nuint)(i * OB));
                        var w1 = Vector256.LoadUnsafe(ref wb, (nuint)(i * OB + 8));
                        var v = Vector256.Create(Unsafe.Add(ref x0, i));
                        a00 = Mad(w0, v, a00); a01 = Mad(w1, v, a01);
                        v = Vector256.Create(Unsafe.Add(ref x0, srcStride + i));
                        a10 = Mad(w0, v, a10); a11 = Mad(w1, v, a11);
                        v = Vector256.Create(Unsafe.Add(ref x0, 2 * srcStride + i));
                        a20 = Mad(w0, v, a20); a21 = Mad(w1, v, a21);
                        v = Vector256.Create(Unsafe.Add(ref x0, 3 * srcStride + i));
                        a30 = Mad(w0, v, a30); a31 = Mad(w1, v, a31);
                        v = Vector256.Create(Unsafe.Add(ref x0, 4 * srcStride + i));
                        a40 = Mad(w0, v, a40); a41 = Mad(w1, v, a41);
                        v = Vector256.Create(Unsafe.Add(ref x0, 5 * srcStride + i));
                        a50 = Mad(w0, v, a50); a51 = Mad(w1, v, a51);
                    }
                    if (relu)
                    {
                        var z = Vector256<float>.Zero;
                        a00 = Vector256.Max(a00, z); a01 = Vector256.Max(a01, z); a10 = Vector256.Max(a10, z); a11 = Vector256.Max(a11, z);
                        a20 = Vector256.Max(a20, z); a21 = Vector256.Max(a21, z); a30 = Vector256.Max(a30, z); a31 = Vector256.Max(a31, z);
                        a40 = Vector256.Max(a40, z); a41 = Vector256.Max(a41, z); a50 = Vector256.Max(a50, z); a51 = Vector256.Max(a51, z);
                    }
                    var o = (nuint)(r * dstStride + ob * OB);
                    var ds = (nuint)dstStride;
                    a00.StoreUnsafe(ref ys, o); a01.StoreUnsafe(ref ys, o + 8);
                    a10.StoreUnsafe(ref ys, o + ds); a11.StoreUnsafe(ref ys, o + ds + 8);
                    a20.StoreUnsafe(ref ys, o + 2 * ds); a21.StoreUnsafe(ref ys, o + 2 * ds + 8);
                    a30.StoreUnsafe(ref ys, o + 3 * ds); a31.StoreUnsafe(ref ys, o + 3 * ds + 8);
                    a40.StoreUnsafe(ref ys, o + 4 * ds); a41.StoreUnsafe(ref ys, o + 4 * ds + 8);
                    a50.StoreUnsafe(ref ys, o + 5 * ds); a51.StoreUnsafe(ref ys, o + 5 * ds + 8);
                }
            }
        }
    }

    /// <summary>Feature/MLP cross-check: writes sigmoid outputs of the first net for the given states (for a Python comparison).</summary>
    public static void DumpLeaves(string layersDir, string weightsDir, string statesPath, string outPath)
    {
        var g = Graph.Load(layersDir);
        var net = Mlp.Load(weightsDir);
        var idx = MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(statesPath)).ToArray();
        var y = new float[idx.Length * MAXN];
        net.Evaluate(g, idx, idx.Length, y, 8);
        File.WriteAllBytes(outPath, MemoryMarshal.AsBytes(y.AsSpan()).ToArray());
    }
}
