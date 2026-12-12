// Runtime cost of the planned overlay computation (research doc §10.2, §10.7, §10.8), CPU only.
// Usage: EdgeVerify runtime-search <layers dir> <weights dir> <samples> <threads>
//   <layers dir>  : EdgeVerify export-layers output, iid mode (offsets.i32, next.i32, dh.i8, maxy.i8,
//                   kind.u8, shapes.bin, meta.json, layers.f32 = exact P_1..P_5 for the checks)
//   <weights dir> : benchmarks/dump_mlp_weights.py output (mlp.json + raw float32 layers); optional
//                   python-ref*.bin files there (written by a Python run of display_accuracy.search_value)
//                   are compared against the C# search with the MLP at the leaves.
// World and rules as benchmarks/display_accuracy.py expand()/search_value(): pilot B7, i.i.d. pieces,
// hold "T-or-not", a T-spin steps n down (P_0 = 1), dead ends value 0.
// Runtime query: root + known queue of 6 pieces (max only), then k chance plies (mean over 7 pieces),
// then the MLP at the leaves (all distinct leaves of one query in one batched inference call).
// States are deduplicated per level (exact: a value depends only on the state and the remaining plies);
// the tree leaf count (no dedup, as in Python) is reported next to the distinct leaf count.
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using System.Text.Json.Nodes;

static class RuntimeSearch
{
    const int HT = 20, NH = 2, CEIL = 20, TI = 5, MAXN = 5, NF = 52, QUEUE = 6;

    public static void Run(string layersDir, string weightsDir, int samples, int threads)
    {
        threads = Math.Clamp(threads, 1, 8);
        var sw = Stopwatch.StartNew();
        var g = Graph.Load(layersDir);
        var mlp = Mlp.Load(weightsDir);
        Console.WriteLine($"loaded {sw.Elapsed.TotalSeconds:F0}s shapes={g.S} transitions={g.Next.Length} mlp={string.Join("-", mlp.Out)} fma={Fma.IsSupported} avx2={Avx2.IsSupported}");
        var result = new JsonObject { ["threads"] = threads, ["samples"] = samples };

        var rng = new Random(12345);
        var replay = ReplayStates(g, layersDir, rng);
        var uniform = Enumerable.Range(0, 4 * samples).Select(_ => rng.Next((int)g.Size)).ToArray();
        var roots = replay.Length > 0 ? replay.Take(samples).ToArray() : uniform.Take(samples).ToArray();
        Console.WriteLine($"replay distinct states={replay.Length} roots={roots.Length} ({(replay.Length > 0 ? "replay" : "uniform")})");

        // ---- check 1: exact leaves, no queue: k-ply value == exact value ----
        var check = new JsonObject();
        var exactRoots = roots.Take(100).Concat(uniform.Take(100)).ToArray();
        for (var k = 1; k <= 3; k++)
        {
            var maxDiff = 0.0;
            var w = Stopwatch.StartNew();
            foreach (var r in exactRoots)
            {
                var v = Query(g, null, r, [], k, 1, null);
                for (var n = 0; n < MAXN; n++) maxDiff = Math.Max(maxDiff, Math.Abs(v.Value[n] - g.Exact![n * g.Size + r]));
            }
            check[$"exact_leaves_noqueue_k{k}_max_abs_diff"] = maxDiff;
            Console.WriteLine($"check exact leaves k={k} roots={exactRoots.Length} max|diff|={maxDiff:E2} {w.Elapsed.TotalSeconds:F1}s");
        }
        // ---- check 2: L = 1: mean over the 7 known first pieces of the queue value == exact (1 + k chance plies).
        // L = 2: knowing the 2nd piece before placing the 1st is worth something, so the mean is >= exact
        // (reported: max |diff| and the most negative signed diff, which must be >= -1e-5) ----
        foreach (var (L, kMax) in new[] { (1, 2), (2, 1) })
        for (var k = 0; k <= kMax; k++)
        {
            var maxDiff = 0.0;
            var minSigned = double.MaxValue;
            foreach (var r in exactRoots.Take(20))
            {
                var mean = new double[MAXN];
                var nq = (int)Math.Pow(7, L);
                for (var q = 0; q < nq; q++)
                {
                    var queue = new int[L];
                    for (int j = 0, x = q; j < L; j++, x /= 7) queue[j] = x % 7;
                    var v = Query(g, null, r, queue, k, 1, null);
                    for (var n = 0; n < MAXN; n++) mean[n] += v.Value[n] / nq;
                }
                for (var n = 0; n < MAXN; n++)
                {
                    var d = mean[n] - g.Exact![n * g.Size + r];
                    maxDiff = Math.Max(maxDiff, Math.Abs(d));
                    minSigned = Math.Min(minSigned, d);
                }
            }
            check[$"exact_leaves_queue{L}_k{k}_mean_over_queues"] = new JsonObject { ["max_abs_diff"] = maxDiff, ["min_signed_diff"] = minSigned };
            Console.WriteLine($"check queue L={L} k={k} roots=20 mean over 7^{L} queues - exact: max|diff|={maxDiff:E2} min signed={minSigned:E2}");
        }
        // ---- check 3: MLP leaves vs Python search_value ----
        foreach (var file in Directory.GetFiles(weightsDir, "python-ref*.bin").Order())
        {
            var (idx, depths, f32, bf16) = ReadRef(file);
            for (var d = 0; d < depths.Length; d++)
            {
                double maxF = 0, maxB = 0, mismatch = 0, sumF = 0;
                for (var i = 0; i < idx.Length; i++)
                {
                    var v = Query(g, mlp, idx[i], [], depths[d], threads, null);
                    for (var n = 0; n < MAXN; n++)
                    {
                        var a = v.Value[n];
                        var pf = f32[(d * idx.Length + i) * MAXN + n];
                        var pb = bf16[(d * idx.Length + i) * MAXN + n];
                        maxF = Math.Max(maxF, Math.Abs(a - pf));
                        sumF += Math.Abs(a - pf);
                        maxB = Math.Max(maxB, Math.Abs(a - pb));
                        if (Math.Floor(a * 100 + 0.5) != Math.Floor(pf * 100 + 0.5)) mismatch++;
                    }
                }
                var key = $"{Path.GetFileNameWithoutExtension(file)}_k{depths[d]}";
                check[key] = new JsonObject
                {
                    ["states"] = idx.Length, ["max_abs_diff_vs_python_fp32"] = maxF, ["mean_abs_diff_vs_python_fp32"] = sumF / (idx.Length * MAXN),
                    ["display_mismatch_vs_python_fp32"] = mismatch, ["max_abs_diff_vs_python_bf16"] = maxB,
                };
                Console.WriteLine($"check mlp vs python {key} states={idx.Length} max|diff| fp32={maxF:E2} bf16={maxB:E2} display mismatches={mismatch}");
            }
        }
        result["checks"] = check;

        // ---- MLP throughput ----
        var thr = new JsonObject();
        foreach (var t in new[] { 1, threads }.Distinct())
        foreach (var rows in new[] { 1, 32, 256, 2048, 16384 })
        {
            var states = Enumerable.Range(0, rows).Select(i => uniform[i % uniform.Length]).ToArray();
            var outv = new float[rows * MAXN];
            mlp.Evaluate(g, states, rows, outv, t);
            var reps = Math.Max(3, 20000 / rows);
            var w = Stopwatch.StartNew();
            for (var i = 0; i < reps; i++) mlp.Evaluate(g, states, rows, outv, t);
            var sec = w.Elapsed.TotalSeconds / reps;
            var gflops = 2.0 * mlp.MacsPerRow * rows / sec / 1e9;
            thr[$"t{t}_rows{rows}"] = new JsonObject { ["ms"] = Math.Round(sec * 1e3, 3), ["us_per_leaf"] = Math.Round(sec * 1e6 / rows, 2), ["gflops"] = Math.Round(gflops, 1) };
            Console.WriteLine($"mlp t={t} rows={rows} {sec * 1e3:F3} ms  {sec * 1e6 / rows:F2} us/leaf  {gflops:F1} GFLOP/s");
        }
        result["mlp_throughput"] = thr;

        // ---- latency ----
        var lat = new JsonObject();
        var queues = roots.Select((_, i) => { var r = new Random(1000 + i); return Enumerable.Range(0, QUEUE).Select(_ => r.Next(7)).ToArray(); }).ToArray();
        foreach (var withQueue in new[] { true, false })
        foreach (var t in new[] { 1, threads }.Distinct())
        for (var k = 0; k <= 3; k++)
        {
            var stats = new List<Stats>();
            var w = Stopwatch.StartNew();
            for (var i = 0; i < roots.Length; i++)
            {
                var st = new Stats();
                Query(g, mlp, roots[i], withQueue ? queues[i] : [], k, t, st);
                stats.Add(st);
                if (w.Elapsed.TotalSeconds > 600) break; // keep one setting under ~10 minutes
            }
            var key = $"{(withQueue ? "queue6" : "noqueue")}_k{k}_t{t}";
            lat[key] = Summ(stats);
            Console.WriteLine($"{key} n={stats.Count} {lat[key]!.ToJsonString()}");
        }
        result["latency"] = lat;
        var outPath = Path.Combine(weightsDir, "runtime-search.json");
        File.WriteAllText(outPath, result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"wrote {outPath} total {sw.Elapsed.TotalSeconds:F0}s");
    }

    sealed class Stats
    {
        public double ExpandMs, LeafMs, BackupMs, TotalMs, TreeLeaves;
        public long Leaves, Nodes, Edges;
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
            ["median"] = Math.Round(Q(s.Select(f), 0.5), digits), ["p90"] = Math.Round(Q(s.Select(f), 0.9), digits),
            ["max"] = Math.Round(s.Count == 0 ? 0 : s.Max(f), digits),
        };
        return new JsonObject
        {
            ["n"] = s.Count,
            ["total_ms"] = Row(x => x.TotalMs, 3), ["expand_ms"] = Row(x => x.ExpandMs, 3), ["mlp_ms"] = Row(x => x.LeafMs, 3),
            ["backup_ms"] = Row(x => x.BackupMs, 3), ["leaves_distinct"] = Row(x => x.Leaves, 0), ["leaves_tree"] = Row(x => x.TreeLeaves, 0),
            ["dedup_ratio_tree_over_distinct_median"] = Math.Round(Q(s.Select(x => x.TreeLeaves / Math.Max(1, x.Leaves)), 0.5), 2),
            ["nodes"] = Row(x => x.Nodes, 0), ["edges"] = Row(x => x.Edges, 0),
            ["no_leaf_share"] = Math.Round(s.Count == 0 ? 0 : s.Count(x => x.Leaves == 0) / (double)s.Count, 3),
            ["with_leaves"] = s.Count(x => x.Leaves == 0) is > 0 and var dead && dead < s.Count ? Summ(s.Where(x => x.Leaves > 0).ToList()) : null,
        };
    }

    // ---------- search ----------
    sealed class Level
    {
        public int[] States = [];
        public int Count, Groups;
        public int[] GroupStart = [];
        public int[] Child = [];
        public bool[] Spin = [];
    }

    readonly struct QueryResult(float[] value)
    {
        public readonly float[] Value = value;
    }

    /// <summary>Value P_1..P_5 of root with a known queue (max only) and then k chance plies; leaves exact (mlp null) or MLP.</summary>
    static QueryResult Query(Graph g, Mlp? mlp, int root, int[] queue, int k, int threads, Stats? st)
    {
        var total = Stopwatch.StartNew();
        var levels = new List<Level>();
        var cur = new[] { root };
        var curCount = 1;
        var raw = new IntBuf(64);
        var rawSpin = new BoolBuf(64);
        var plies = queue.Length + k;
        long edgesTotal = 0, nodesTotal = 1;
        for (var step = 0; step < plies; step++)
        {
            var chance = step >= queue.Length;
            var groups = chance ? 7 : 1;
            var lv = new Level { States = cur, Count = curCount, Groups = groups, GroupStart = new int[curCount * groups + 1] };
            var map = new Dictionary<int, int>(Math.Max(16, curCount * 8));
            var next = new IntBuf(Math.Max(16, curCount * 8));
            var child = new IntBuf(Math.Max(16, curCount * groups * 8));
            var spin = new BoolBuf(Math.Max(16, curCount * groups * 8));
            for (var u = 0; u < curCount; u++)
            for (var gi = 0; gi < groups; gi++)
            {
                lv.GroupStart[u * groups + gi] = child.N;
                raw.N = 0; rawSpin.N = 0;
                g.Expand(cur[u], chance ? gi : queue[step], raw, rawSpin);
                for (var e = 0; e < raw.N; e++)
                {
                    ref var id = ref CollectionsMarshal.GetValueRefOrAddDefault(map, raw.A[e], out var exists);
                    if (!exists) { id = next.N; next.Add(raw.A[e]); }
                    child.Add(id);
                    spin.Add(rawSpin.A[e]);
                }
            }
            lv.GroupStart[curCount * groups] = child.N;
            lv.Child = child.A; lv.Spin = spin.A;
            edgesTotal += child.N;
            levels.Add(lv);
            cur = next.A; curCount = next.N;
            nodesTotal += curCount;
        }
        var expandMs = total.Elapsed.TotalMilliseconds;
        // leaves
        var t1 = Stopwatch.StartNew();
        var v = new float[Math.Max(1, curCount) * MAXN];
        if (mlp is null)
        {
            for (var i = 0; i < curCount; i++)
            for (var n = 0; n < MAXN; n++) v[i * MAXN + n] = g.Exact![n * g.Size + cur[i]];
        }
        else if (curCount > 0) mlp.Evaluate(g, cur, curCount, v, threads);
        var leafMs = t1.Elapsed.TotalMilliseconds;
        // backup
        var t2 = Stopwatch.StartNew();
        double[]? cnt = st is null ? null : Enumerable.Repeat(1.0, Math.Max(1, curCount)).ToArray();
        for (var li = levels.Count - 1; li >= 0; li--)
        {
            var lv = levels[li];
            var nv = new float[lv.Count * MAXN];
            var ncnt = cnt is null ? null : new double[lv.Count];
            var cv = v;
            var cc = cnt;
            void Node(int u)
            {
                Span<float> acc = stackalloc float[MAXN];
                Span<float> best = stackalloc float[MAXN];
                acc.Clear();
                double c = 0;
                for (var gi = 0; gi < lv.Groups; gi++)
                {
                    best.Clear();
                    for (int e = lv.GroupStart[u * lv.Groups + gi], end = lv.GroupStart[u * lv.Groups + gi + 1]; e < end; e++)
                    {
                        var b = lv.Child[e] * MAXN;
                        if (cc is not null) c += cc[lv.Child[e]];
                        if (lv.Spin[e])
                        {
                            best[0] = 1f;
                            for (var n = 1; n < MAXN; n++) best[n] = Math.Max(best[n], cv[b + n - 1]);
                        }
                        else
                            for (var n = 0; n < MAXN; n++) best[n] = Math.Max(best[n], cv[b + n]);
                    }
                    for (var n = 0; n < MAXN; n++) acc[n] += best[n];
                }
                for (var n = 0; n < MAXN; n++) nv[u * MAXN + n] = acc[n] / lv.Groups;
                if (ncnt is not null) ncnt[u] = c;
            }
            if (threads > 1 && lv.Count >= 4096)
                Parallel.For(0, lv.Count, new ParallelOptions { MaxDegreeOfParallelism = threads }, Node);
            else
                for (var u = 0; u < lv.Count; u++) Node(u);
            v = nv; cnt = ncnt;
        }
        if (st is not null)
        {
            st.ExpandMs = expandMs; st.LeafMs = leafMs; st.BackupMs = t2.Elapsed.TotalMilliseconds;
            st.TotalMs = total.Elapsed.TotalMilliseconds; st.Leaves = curCount; st.TreeLeaves = cnt![0];
            st.Nodes = nodesTotal; st.Edges = edgesTotal;
        }
        return new QueryResult(v[..MAXN]);
    }

    sealed class IntBuf(int cap)
    {
        public int[] A = new int[cap];
        public int N;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Add(int x)
        {
            if (N == A.Length) Array.Resize(ref A, A.Length * 2);
            A[N++] = x;
        }
    }

    sealed class BoolBuf(int cap)
    {
        public bool[] A = new bool[cap];
        public int N;
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void Add(bool x)
        {
            if (N == A.Length) Array.Resize(ref A, A.Length * 2);
            A[N++] = x;
        }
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
        public float[]? Exact;

        public static Graph Load(string dir)
        {
            var meta = JsonNode.Parse(File.ReadAllText(Path.Combine(dir, "meta.json")))!;
            if ((string)meta["mode"]! != "iid" || (int)meta["nh"]! != NH || (int)meta["heights"]! != HT || (int)meta["ceiling"]! != CEIL
                || (int)meta["max_n"]! != MAXN || (int)meta["t_index"]! != TI)
                throw new InvalidDataException("unexpected meta.json");
            var g = new Graph { S = (int)meta["shapes"]!, Size = (long)meta["size"]! };
            if (g.Size != (long)g.S * HT * NH) throw new InvalidDataException("size");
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
            var lp = Path.Combine(dir, "layers.f32");
            g.Exact = ReadArr<float>(lp);
            if (g.Exact.LongLength != MAXN * g.Size) throw new InvalidDataException("layers.f32");
            return g;
        }

        static T[] ReadArr<T>(string path) where T : struct
        {
            using var f = File.OpenRead(path);
            var arr = new T[f.Length / Unsafe.SizeOf<T>()];
            var bytes = MemoryMarshal.AsBytes(arr.AsSpan());
            while (bytes.Length > 0)
            {
                var n = f.Read(bytes);
                if (n <= 0) throw new EndOfStreamException(path);
                bytes = bytes[n..];
            }
            return arr;
        }

        /// <summary>display_accuracy.py expand() for one state and one drawn piece p.</summary>
        public void Expand(int state, int p, IntBuf child, BoolBuf spin)
        {
            var s = state / (HT * NH);
            var r = state % (HT * NH);
            int h = r / NH, hold = r % NH;
            if (p != TI)
            {
                Add(s, h, p, hold, false, child, spin);
                if (hold == 1) Add(s, h, TI, 0, true, child, spin); // play the held T as a spin, the drawn piece goes to hold
            }
            else
            {
                Add(s, h, TI, hold, true, child, spin);
                if (hold == 0) { child.Add((s * HT + h) * NH + 1); spin.Add(false); } // hold the T
            }
        }

        void Add(int s, int h, int piece, int holdAfter, bool spinsOnly, IntBuf child, BoolBuf spin)
        {
            for (int t = Off[s * 7 + piece], end = Off[s * 7 + piece + 1]; t < end; t++)
            {
                var nh = h + Dh[t];
                if (h + MaxY[t] >= CEIL || Next[t] < 0 || nh >= HT) continue;
                var isSpin = Kind[t] != 0;
                if (spinsOnly && !isSpin) continue;
                if (nh < 0) throw new InvalidDataException("negative height");
                child.Add((Next[t] * HT + nh) * NH + holdAfter);
                spin.Add(isSpin);
            }
        }

        /// <summary>display_accuracy.py features().</summary>
        public void Features(int state, Span<float> f)
        {
            var s = state / (HT * NH);
            var r = state % (HT * NH);
            int h = r / NH, hold = r % NH;
            f[..NF].Clear();
            for (var c = 0; c < 10; c++) f[c] = H[s * 10 + c] / 10f;
            for (var c = 0; c < 9; c++) f[10 + c] = (float)(H[s * 10 + c + 1] - H[s * 10 + c]) / 5f;
            for (var c = 0; c < 10; c++) f[19 + c] = (Roof[s] >> c) & 1;
            f[29 + h] = 1f;
            f[49] = Bump[s] / 10f;
            f[50 + hold] = 1f;
        }
    }

    static int[] ReplayStates(Graph g, string layersDir, Random rng)
    {
        var path = Path.Combine(Path.GetDirectoryName(layersDir.TrimEnd('\\', '/'))!, "values-iid-30m.bin");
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
                if (!key.TryGetValue(ShapeKey(buf.AsSpan(o, 10), BitConverter.ToInt16(buf, o + 10)), out var s)) continue;
                set.Add((s * HT + (sbyte)buf[o + 12]) * NH + (sbyte)buf[o + 13]);
            }
        var arr = set.Order().ToArray();
        rng.Shuffle(arr);
        return arr;
    }

    static (long, int) ShapeKey(ReadOnlySpan<byte> h, short roof) =>
        (BitConverter.ToInt64(h[..8]), h[8] | (h[9] << 8) | ((ushort)roof << 16));

    static (int[] idx, int[] depths, float[] f32, float[] bf16) ReadRef(string path)
    {
        using var br = new BinaryReader(File.OpenRead(path));
        var n = br.ReadInt32();
        var nd = br.ReadInt32();
        var depths = Enumerable.Range(0, nd).Select(_ => br.ReadInt32()).ToArray();
        var idx = Enumerable.Range(0, n).Select(_ => br.ReadInt32()).ToArray();
        var f32 = Enumerable.Range(0, nd * n * MAXN).Select(_ => br.ReadSingle()).ToArray();
        var bf16 = Enumerable.Range(0, nd * n * MAXN).Select(_ => br.ReadSingle()).ToArray();
        return (idx, depths, f32, bf16);
    }

    // ---------- MLP (fp32, batched, AVX2/FMA micro-kernel 6 rows x 16 outputs) ----------
    sealed class Mlp
    {
        const int RT = 6, OB = 16, ROW_CHUNK = 240, OB_GROUP = 8;
        public int[] In = [], Out = [], OutPad = [];
        float[][] packed = [], bias = [];
        public long MacsPerRow;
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
                m.MacsPerRow += (long)fin * fout;
                if (l == 0 ? fin != NF : fin != m.OutPad[l - 1]) throw new InvalidDataException($"layer {l} input width");
            }
            if (m.Out[^1] != MAXN) throw new InvalidDataException("output width");
            return m;
        }

        /// <summary>sigmoid(MLP(features(state))) for states[0..rows) into y (rows x 5).</summary>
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
}
