// M5c runtime (research doc §10.10b): the full-board value net of benchmarks/m5c_fullboard_fvi.py (encoding "A",
// 155 features, 1024 x 4 ReLU MLP, sigmoid P_1..P_5) evaluated in C# fp32, and a runtime search on full boards.
//
// Commands
//   m5c-eval <weights dir> <in.bin> <out.f32> <threads>
//     <weights dir> = benchmarks/dump_mlp_weights.py output of an m5c model (A_m5c_final_seed0.pt).
//     <in.bin> = fullboard-expand input records (83 bytes: ushort rows[40], sbyte hold 0..7, short bag 1..127);
//     writes float32 [N, 5] sigmoid outputs (compared with PyTorch by benchmarks/m5c_runtime_check.py).
//   m5c-search <weights dir> <boards.jsonl> <out.json> <roots> <threads> <maxK> <beamW|max> <chanceM|max> [dump states.bin]
//     Roots = distinct replay boards (no cell at row >= 20), with a bag-consistent 7-bag supply: random position j
//     in the current bag, root bag remainder = the not yet drawn pieces of that bag, known queue = next 5 pieces,
//     hold empty with probability 0.2 else a random piece. Value per root for k = 0..maxK chance plies.
//
// Search (the m5c backup, m5c_fullboard_fvi.backup, applied recursively):
//   node = (board rows 0..19, hold 0..7, bag remainder 1..127). Ply d draws piece d of the stream: the known queue
//   piece (weight 1) while d < queue length, else every piece p of the bag with weight 1/|bag|. Children of a drawn p
//   (Pilot.Expand rules): place p (hold unchanged); if hold empty: hold p (board unchanged, consumes the ply);
//   else if hold != p: place the held piece, hold becomes p. Bag' = bag minus p, refilled to 127 when empty.
//   A T-spin child counts one T-spin: P_n(node | p) = max over children of (spin ? P_{n-1} : P_n)(child), P_0 = 1;
//   no child = 0. Leaves (after queue + k plies) = net. Nodes are deduplicated per level by exact state.
//   Exhaustive search is infeasible on full boards (queue 5, k = 0: 8.5M-48M distinct depth-5 nodes on sampled roots),
//   so every created node is net-evaluated and only some are expanded (Query): top beamW per known-queue level by the
//   root-relative score, then on chance levels below the first, the top chanceM children per (parent, drawn piece);
//   nodes not expanded keep their net value. A plumbing check (exhaustive, net leaves) compares k = 1 without queue
//   with the bag-weighted mean over the first piece of queue [p], k = 0.
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using System.Text.Json.Nodes;

static partial class M5cRuntime
{
    const int MAXN = 5, HOLD_EMPTY = 7, NF = 10 + 9 + 10 + 90 + 20 + 8 + 7 + 1; // 155 = m5c feat_a width
    const int QUEUE = 5;
    static readonly bool Verbose = Environment.GetEnvironmentVariable("M5C_VERBOSE") == "1";

    // ---------- encoding A (m5c_fullboard_fvi.feat_a + hold_bag) ----------
    /// <summary>rows: row y bit x (y = 0 bottom), only rows 0..19 are read.</summary>
    public static void Features(ReadOnlySpan<ushort> rows, int hold, int bag, Span<float> f)
    {
        Span<int> h = stackalloc int[10];
        Span<int> cnt = stackalloc int[10];
        for (var y = 0; y < 20; y++)
        {
            var r = rows[y];
            for (var x = 0; x < 10; x++)
                if ((r >> x & 1) != 0) { h[x] = y + 1; cnt[x]++; }
        }
        var mn = 20;
        for (var x = 0; x < 10; x++) mn = Math.Min(mn, h[x]);
        var o = 0;
        for (var x = 0; x < 10; x++) f[o++] = h[x] / 20f;
        for (var x = 0; x < 9; x++) f[o++] = (float)(h[x + 1] - h[x]) / 10f;
        for (var x = 0; x < 10; x++) f[o++] = (h[x] - cnt[x]) / 20f;
        for (var j = 0; j < 9; j++)
        {
            var y = mn - 1 + j;
            for (var x = 0; x < 10; x++)
                f[o++] = y < 0 ? 1f : y > 19 ? 0f : (rows[y] >> x & 1);
        }
        for (var i = 0; i < 20; i++) f[o++] = i == Math.Min(mn, 19) ? 1f : 0f;
        for (var i = 0; i < 8; i++) f[o++] = i == hold ? 1f : 0f;
        var pc = 0;
        for (var p = 0; p < 7; p++) { var b = bag >> p & 1; f[o++] = b; pc += b; }
        f[o++] = pc / 7f;
        if (o != NF) throw new InvalidOperationException("feature width");
    }

    // ---------- state key: rows 0..19 (10 bits each) + hold + bag in 4 ulongs ----------
    readonly record struct Key(ulong A, ulong B, ulong C, ulong D)
    {
        public int Hold => (int)(D >> 20 & 15);
        public int Bag => (int)(D >> 24 & 127);
        public Key Board => this with { D = D & 0xFFFFF };
        public Key With(int hold, int bag) => this with { D = (D & 0xFFFFF) | (ulong)(uint)hold << 20 | (ulong)(uint)bag << 24 };

        public static Key Make(ReadOnlySpan<ushort> rows, int hold, int bag)
        {
            ulong a = 0, b = 0, c = 0, d = 0;
            for (var i = 0; i < 6; i++)
            {
                a |= (ulong)(rows[i] & 0x3FF) << 10 * i;
                b |= (ulong)(rows[6 + i] & 0x3FF) << 10 * i;
                c |= (ulong)(rows[12 + i] & 0x3FF) << 10 * i;
            }
            d = (ulong)(uint)(rows[18] & 0x3FF) | (ulong)(uint)(rows[19] & 0x3FF) << 10 | (ulong)(uint)hold << 20 | (ulong)(uint)bag << 24;
            return new Key(a, b, c, d);
        }

        public void Rows(Span<ushort> rows)
        {
            rows.Clear();
            for (var i = 0; i < 6; i++)
            {
                rows[i] = (ushort)(A >> 10 * i & 0x3FF);
                rows[6 + i] = (ushort)(B >> 10 * i & 0x3FF);
                rows[12 + i] = (ushort)(C >> 10 * i & 0x3FF);
            }
            rows[18] = (ushort)(D & 0x3FF);
            rows[19] = (ushort)(D >> 10 & 0x3FF);
        }
    }

    // ---------- m5c-eval ----------
    public static void Eval(string weightsDir, string inPath, string outPath, int threads)
    {
        threads = Math.Clamp(threads, 1, 8);
        var net = Mlp.Load(weightsDir);
        var data = File.ReadAllBytes(inPath);
        if (data.Length % 83 != 0) throw new InvalidDataException("input length");
        var n = data.Length / 83;
        var x = new float[n * NF];
        var rows = new ushort[40];
        for (var i = 0; i < n; i++)
        {
            var s = data.AsSpan(i * 83, 83);
            for (var y = 0; y < 40; y++) rows[y] = BitConverter.ToUInt16(s.Slice(y * 2, 2));
            int hold = (sbyte)s[80], bag = BitConverter.ToInt16(s.Slice(81, 2));
            if (hold is < 0 or > 7 || bag is < 1 or > 127) throw new InvalidDataException($"state {i}");
            Features(rows, hold, bag, x.AsSpan(i * NF, NF));
        }
        var y5 = new float[n * MAXN];
        var sw = Stopwatch.StartNew();
        net.Evaluate(x, n, y5, threads);
        File.WriteAllBytes(outPath, MemoryMarshal.AsBytes(y5.AsSpan()).ToArray());
        Console.WriteLine($"m5c-eval states={n} mlp={string.Join("-", net.Out)} fma={Fma.IsSupported} {sw.Elapsed.TotalMilliseconds:F1}ms ({sw.Elapsed.TotalMilliseconds * 1000 / n:F2} us/state, {threads} threads)");
    }

    // ---------- m5c-search ----------

    public static void Search(string weightsDir, string boardsPath, string outPath, int rootCount, int threads, int maxK, int beamW, int chanceM, string? dumpPath)
    {
        threads = Math.Clamp(threads, 1, 8);
        var net = Mlp.Load(weightsDir);
        Console.WriteLine($"net mlp={string.Join("-", net.Out)} fma={Fma.IsSupported} threads={threads}");
        // roots
        var boards = new List<ushort[]>();
        var seen = new HashSet<string>();
        int lines = 0, tooHigh = 0;
        foreach (var line in File.ReadLines(boardsPath))
        {
            lines++;
            var item = JsonNode.Parse(line)!;
            var rows = item["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            if (rows.Skip(20).Any(r => r != 0)) { tooHigh++; continue; }
            if (seen.Add(string.Join(",", rows))) boards.Add(rows);
        }
        var rng = new Random(20261214);
        var order = Enumerable.Range(0, boards.Count).OrderBy(_ => rng.Next()).Take(rootCount).ToArray();
        var roots = new List<(ushort[] Rows, int Hold, int Bag, int[] Queue)>();
        foreach (var bi in order)
        {
            var seq = new List<int>();
            for (var b = 0; b < 2; b++) seq.AddRange(Enumerable.Range(0, 7).OrderBy(_ => rng.Next()));
            var j = rng.Next(7);
            var bag = 0;
            for (var i = j; i < 7; i++) bag |= 1 << seq[i];
            var hold = rng.NextDouble() < 0.2 ? HOLD_EMPTY : rng.Next(7);
            roots.Add((boards[bi], hold, bag, seq.Skip(j).Take(QUEUE).ToArray()));
        }
        Console.WriteLine($"boards lines={lines} distinct<=row19={boards.Count} skippedHigh={tooHigh} roots={roots.Count}");
        var result = new JsonObject { ["roots"] = roots.Count, ["threads"] = threads, ["queue"] = QUEUE, ["beam_w"] = beamW, ["chance_m"] = chanceM, ["weights"] = weightsDir };
        // plumbing check (exhaustive): value(no queue, k = 1) == bag-weighted mean over the first piece of value(queue [p], k = 0)
        {
            double maxDiff = 0;
            for (var i = 0; i < 50; i++)
            {
                var r = roots[i];
                var a = Query(net, r.Rows, r.Hold, r.Bag, [], 1, int.MaxValue, int.MaxValue, threads, null, null);
                var mean = new double[MAXN];
                var pc = BitOperations.PopCount((uint)r.Bag);
                for (var p = 0; p < 7; p++)
                {
                    if ((r.Bag >> p & 1) == 0) continue;
                    var b = Query(net, r.Rows, r.Hold, r.Bag, [p], 0, int.MaxValue, int.MaxValue, threads, null, null);
                    for (var n = 0; n < MAXN; n++) mean[n] += b[n] / pc;
                }
                for (var n = 0; n < MAXN; n++) maxDiff = Math.Max(maxDiff, Math.Abs(a[n] - mean[n]));
            }
            result["check_chance_vs_known_mean_max_abs_diff"] = maxDiff;
            Console.WriteLine($"check k=1 no queue vs mean over queue [p] k=0 (50 roots): max|diff|={maxDiff:E2}");
        }

        // warm-up (JIT, thread pool)
        for (var i = 0; i < 3; i++) Query(net, roots[i].Rows, roots[i].Hold, roots[i].Bag, roots[i].Queue, 0, beamW, chanceM, threads, null, null);

        var values = new float[maxK + 1][];
        var lat = new JsonObject();
        List<Key>? dump = dumpPath is null ? null : new List<Key>();
        for (var k = 0; k <= maxK; k++)
        {
            values[k] = new float[roots.Count * MAXN];
            var stats = new List<Stats>();
            var w = Stopwatch.StartNew();
            for (var i = 0; i < roots.Count; i++)
            {
                var st = new Stats();
                var r = roots[i];
                var v = Query(net, r.Rows, r.Hold, r.Bag, r.Queue, k, beamW, chanceM, threads, st, k == 0 && i < 40 ? dump : null);
                v.CopyTo(values[k].AsSpan(i * MAXN, MAXN));
                stats.Add(st);
                if ((i + 1) % 100 == 0) Console.WriteLine($"  k={k} {i + 1}/{roots.Count} {w.Elapsed.TotalSeconds:F0}s");
            }
            lat[$"k{k}"] = Summ(stats);
            Console.WriteLine($"k={k} {lat[$"k{k}"]!.ToJsonString()}");
        }
        result["latency"] = lat;

        // display change vs k = 0 (2 decimals, half up as RuntimeSearchBag.Disp)
        static double Disp(double a) => Math.Floor(a * 100 + 0.5) / 100;
        var disp = new JsonObject();
        var meanVals = new JsonObject();
        for (var k = 0; k <= maxK; k++)
            meanVals[$"k{k}"] = new JsonArray(Enumerable.Range(0, MAXN).Select(n => (JsonNode)Math.Round(Enumerable.Range(0, roots.Count).Average(i => values[k][i * MAXN + n]), 4)).ToArray());
        for (var k = 1; k <= maxK; k++)
        {
            var row = new JsonObject();
            var anyChanged = 0;
            for (var i = 0; i < roots.Count; i++)
                if (Enumerable.Range(0, MAXN).Any(n => Disp(values[k][i * MAXN + n]) != Disp(values[0][i * MAXN + n]))) anyChanged++;
            for (var n = 0; n < MAXN; n++)
            {
                double sumAbs = 0, sumDisp = 0, maxAbs = 0, signed = 0; var changed = 0;
                for (var i = 0; i < roots.Count; i++)
                {
                    double a = values[0][i * MAXN + n], b = values[k][i * MAXN + n];
                    sumAbs += Math.Abs(b - a); signed += b - a; maxAbs = Math.Max(maxAbs, Math.Abs(b - a));
                    var dd = Math.Abs(Disp(b) - Disp(a));
                    sumDisp += dd;
                    if (dd > 1e-9) changed++;
                }
                row[$"P{n + 1}"] = new JsonObject
                {
                    ["mean_abs_diff_display"] = Math.Round(sumDisp / roots.Count, 4), ["mean_abs_diff_raw"] = Math.Round(sumAbs / roots.Count, 4),
                    ["mean_signed_diff_raw"] = Math.Round(signed / roots.Count, 4), ["max_abs_diff_raw"] = Math.Round(maxAbs, 4),
                    ["share_display_changed"] = Math.Round(changed / (double)roots.Count, 3),
                };
            }
            row["share_roots_any_P_changed"] = Math.Round(anyChanged / (double)roots.Count, 3);
            disp[$"k{k}_vs_k0"] = row;
            Console.WriteLine($"k{k} vs k0 {row.ToJsonString()}");
        }
        if (maxK >= 2)
        {
            var row = new JsonObject();
            for (var n = 0; n < MAXN; n++)
            {
                double s = 0; var c = 0;
                for (var i = 0; i < roots.Count; i++)
                {
                    var dd = Math.Abs(Disp(values[2][i * MAXN + n]) - Disp(values[1][i * MAXN + n]));
                    s += dd; if (dd > 1e-9) c++;
                }
                row[$"P{n + 1}"] = new JsonObject { ["mean_abs_diff_display"] = Math.Round(s / roots.Count, 4), ["share_display_changed"] = Math.Round(c / (double)roots.Count, 3) };
            }
            disp["k2_vs_k1"] = row;
            Console.WriteLine($"k2 vs k1 {row.ToJsonString()}");
        }
        result["mean_values"] = meanVals;
        result["display_change"] = disp;
        File.WriteAllText(outPath, result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"wrote {outPath}");
        if (dump is not null && dumpPath is not null)
        {
            // leaf states of the first k = 0 queries (every 7th, up to 4000) for the PyTorch cross-check
            using var bw = new BinaryWriter(File.Create(dumpPath));
            var rows = new ushort[40];
            var written = 0;
            for (var i = 0; i < dump.Count && written < 4000; i += 7, written++)
            {
                dump[i].Rows(rows);
                foreach (var r in rows) bw.Write(r);
                bw.Write((sbyte)dump[i].Hold);
                bw.Write((short)dump[i].Bag);
            }
            Console.WriteLine($"dumped {written} leaf states to {dumpPath}");
        }
    }

    sealed class Stats
    {
        public double ExpandMs, LeafMs, BackupMs, TotalMs;
        public long Evaluated, Expanded, Edges;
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
            ["n"] = s.Count, ["total_ms"] = Row(x => x.TotalMs, 2), ["expand_ms"] = Row(x => x.ExpandMs, 2),
            ["mlp_ms"] = Row(x => x.LeafMs, 2), ["backup_ms"] = Row(x => x.BackupMs, 2),
            ["net_evals"] = Row(x => x.Evaluated, 0), ["expanded_nodes"] = Row(x => x.Expanded, 0), ["edges"] = Row(x => x.Edges, 0),
        };
    }

    // ---------- search ----------
    sealed class Level
    {
        public List<Key> States = new();
        public List<byte> MaxSpin = new();          // max T-spins on a root path (for the beam score)
        public Dictionary<Key, int> Map = new();
        public float[] NetV = [];
        public bool[] Expand = [];
        public int[] NodeGroupStart = [], GroupEdgeStart = [], EdgeTarget = [];
        public float[] GroupWeight = [];
        public byte[] EdgeSpin = [];

        public int Get(Key k, int spins)
        {
            ref var id = ref CollectionsMarshal.GetValueRefOrAddDefault(Map, k, out var exists);
            if (!exists) { id = States.Count; States.Add(k); MaxSpin.Add((byte)spins); }
            else if (spins > MaxSpin[id]) MaxSpin[id] = (byte)spins;
            return id;
        }

        /// <summary>Beam score: mean over n of the root-relative value P_{n - spins}(node), P_{<=0} = 1.</summary>
        public float Score(int u)
        {
            var s = Math.Min((int)MaxSpin[u], MAXN);
            var sum = (float)s;
            for (var n = s; n < MAXN; n++) sum += NetV[u * MAXN + n - s];
            return sum / MAXN;
        }
    }

    static void EvalLevel(INet net, Level lv, int threads, ParallelOptions po, List<Key>? dump, NetCache? cache = null)
    {
        var nl = lv.States.Count;
        lv.NetV = new float[nl * MAXN];
        if (nl == 0) return;
        if (cache is not null) { cache.EvalLevel(net, lv, threads, po); dump?.AddRange(lv.States); return; }
        const int chunk = 16384;
        var xc = new float[Math.Min(chunk, nl) * NF];
        var yc = new float[Math.Min(chunk, nl) * MAXN];
        var leaves = lv.States;
        for (var c0 = 0; c0 < nl; c0 += chunk)
        {
            var m = Math.Min(chunk, nl - c0);
            Parallel.For(0, (m + 255) / 256, po, () => new ushort[40], (c, _, rows) =>
            {
                for (var i = c * 256; i < Math.Min(m, (c + 1) * 256); i++)
                {
                    leaves[c0 + i].Rows(rows);
                    Features(rows, leaves[c0 + i].Hold, leaves[c0 + i].Bag, xc.AsSpan(i * NF, NF));
                }
                return rows;
            }, _ => { });
            net.Evaluate(xc, m, yc, threads);
            Array.Copy(yc, 0, lv.NetV, (long)c0 * MAXN, (long)m * MAXN);
        }
        dump?.AddRange(leaves);
    }

    /// <summary>
    /// Value P_1..P_5 of the root with the known queue (max) then k chance plies (bag-weighted). Every created node is
    /// evaluated by the net; a node that is not expanded keeps its net value as a leaf. Expanded: the root; on the
    /// known plies (levels 1..queue length) the top beamW nodes of the level by Level.Score; on chance levels below the
    /// first one, the top chanceM children (by score) of every (expanded parent, drawn piece) group. Exhaustive when
    /// beamW and chanceM are unlimited (int.MaxValue).
    /// </summary>
    static float[] Query(INet net, ushort[] rootRows, int rootHold, int rootBag, int[] queue, int k, int beamW, int chanceM,
        int threads, Stats? st, List<Key>? dump, NetCache? cache = null, int chanceCap = int.MaxValue, Key[]? bestChild = null)
    {
        var total = Stopwatch.StartNew();
        double netMs = 0;
        var Q = queue.Length;
        var plies = Q + k;
        var levels = new List<Level>();
        var cur = new Level();
        cur.Get(Key.Make(rootRows, rootHold, rootBag), 0);
        cur.NetV = new float[MAXN];
        cur.Expand = [true];
        long edges = 0, evaluated = 0, expanded = 0;
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        for (var d = 0; d < plies; d++)
        {
            var known = d < Q;
            var reqMap = new Dictionary<(Key, int), int>();
            var reqs = new List<(Key Board, int Piece)>();
            int Req(Key board, int piece)
            {
                ref var id = ref CollectionsMarshal.GetValueRefOrAddDefault(reqMap, (board, piece), out var exists);
                if (!exists) { id = reqs.Count; reqs.Add((board, piece)); }
                return id;
            }
            var count = cur.States.Count;
            var groups = new List<(int P, float W, int Own, int Held)>();
            var ngs = new int[count + 1];
            for (var u = 0; u < count; u++)
            {
                ngs[u] = groups.Count;
                if (!cur.Expand[u]) continue;
                expanded++;
                var s = cur.States[u];
                int hold = s.Hold, bag = s.Bag;
                var board = s.Board;
                var pc = BitOperations.PopCount((uint)bag);
                for (var p = 0; p < 7; p++)
                {
                    if (known && p != queue[d]) continue;
                    if ((bag >> p & 1) == 0)
                    {
                        if (known) throw new InvalidDataException("queue piece not in the bag");
                        continue;
                    }
                    var held = hold != HOLD_EMPTY && hold != p ? Req(board, hold) : -1;
                    groups.Add((p, known ? 1f : 1f / pc, Req(board, p), held));
                }
            }
            ngs[count] = groups.Count;
            var moves = new (Key Board, bool Spin)[reqs.Count][];
            Parallel.For(0, reqs.Count, po, () => new ushort[40], (i, _, rows) =>
            {
                reqs[i].Board.Rows(rows);
                var list = Pilot.FullBoardMoves(rows, reqs[i].Piece);
                var arr = new (Key, bool)[list.Count];
                for (var m = 0; m < list.Count; m++) arr[m] = (Key.Make(list[m].After, 0, 0), list[m].Kind != 0);
                moves[i] = arr;
                return rows;
            }, _ => { });
            var next = new Level();
            var ges = new int[groups.Count + 1];
            var gw = new float[groups.Count];
            var et = new List<int>();
            var es = new List<byte>();
            for (var u = 0; u < count; u++)
            {
                if (ngs[u] == ngs[u + 1]) continue;
                var s = cur.States[u];
                var hold = s.Hold;
                int sp = cur.MaxSpin[u];
                for (var gi = ngs[u]; gi < ngs[u + 1]; gi++)
                {
                    var (p, w, own, held) = groups[gi];
                    ges[gi] = et.Count;
                    gw[gi] = w;
                    var rest = s.Bag & ~(1 << p);
                    var bn = rest == 0 ? 127 : rest;
                    foreach (var (b, spin) in moves[own]) { et.Add(next.Get(b.With(hold, bn), sp + (spin ? 1 : 0))); es.Add((byte)(spin ? 1 : 0)); }
                    if (hold == HOLD_EMPTY) { et.Add(next.Get(s.With(p, bn), sp)); es.Add(0); }
                    else if (held >= 0)
                        foreach (var (b, spin) in moves[held]) { et.Add(next.Get(b.With(p, bn), sp + (spin ? 1 : 0))); es.Add((byte)(spin ? 1 : 0)); }
                }
            }
            ges[groups.Count] = et.Count;
            cur.NodeGroupStart = ngs; cur.GroupEdgeStart = ges; cur.GroupWeight = gw;
            cur.EdgeTarget = et.ToArray(); cur.EdgeSpin = es.ToArray();
            edges += et.Count;
            levels.Add(cur);
            var tn = Stopwatch.StartNew();
            EvalLevel(net, next, threads, po, d == plies - 1 ? dump : null, cache);
            netMs += tn.Elapsed.TotalMilliseconds;
            evaluated += next.States.Count;
            var nc = next.States.Count;
            next.Expand = new bool[nc];
            if (d + 1 < plies)
            {
                if (d + 1 <= Q)
                {
                    if (nc <= beamW) Array.Fill(next.Expand, true);
                    else
                    {
                        var sc = new float[nc];
                        var idx = new int[nc];
                        for (var i = 0; i < nc; i++) { sc[i] = -next.Score(i); idx[i] = i; }
                        Array.Sort(sc, idx);
                        for (var i = 0; i < beamW; i++) next.Expand[idx[i]] = true;
                    }
                }
                else
                {
                    var buf = new List<(float, int)>();
                    for (var gi = 0; gi < groups.Count; gi++)
                    {
                        buf.Clear();
                        for (var e = ges[gi]; e < ges[gi + 1]; e++) buf.Add((-next.Score(cur.EdgeTarget[e]), cur.EdgeTarget[e]));
                        buf.Sort();
                        var taken = 0;
                        for (var i = 0; i < buf.Count && taken < chanceM; i++)
                        {
                            if (i > 0 && buf[i].Item2 == buf[i - 1].Item2) continue;
                            next.Expand[buf[i].Item2] = true;
                            taken++;
                        }
                    }
                    if (chanceCap < nc) CapExpanded(next, chanceCap);
                }
            }
            if (Verbose) Console.WriteLine($"    level {d} expanded={ngs.Length - 1} requests={reqs.Count} edges={et.Count} next={nc} {total.Elapsed.TotalMilliseconds:F0}ms");
            cur = next;
        }
        levels.Add(cur);
        var expandMs = total.Elapsed.TotalMilliseconds - netMs;
        // backup: expanded nodes from their groups, others = net value
        var t2 = Stopwatch.StartNew();
        var v = cur.NetV;
        for (var li = levels.Count - 2; li >= 0; li--)
        {
            var lv = levels[li];
            var count = lv.States.Count;
            var nv = (float[])lv.NetV.Clone();
            var cv = v;
            void Node(int u)
            {
                if (lv.NodeGroupStart[u] == lv.NodeGroupStart[u + 1]) return;
                Span<float> acc = stackalloc float[MAXN];
                Span<float> best = stackalloc float[MAXN];
                acc.Clear();
                for (var gi = lv.NodeGroupStart[u]; gi < lv.NodeGroupStart[u + 1]; gi++)
                {
                    best.Clear();
                    for (var e = lv.GroupEdgeStart[gi]; e < lv.GroupEdgeStart[gi + 1]; e++)
                    {
                        var b = lv.EdgeTarget[e] * MAXN;
                        if (lv.EdgeSpin[e] != 0)
                        {
                            best[0] = 1f;
                            for (var n = 1; n < MAXN; n++) best[n] = Math.Max(best[n], cv[b + n - 1]);
                        }
                        else
                            for (var n = 0; n < MAXN; n++) best[n] = Math.Max(best[n], cv[b + n]);
                    }
                    for (var n = 0; n < MAXN; n++) acc[n] += lv.GroupWeight[gi] * best[n];
                }
                for (var n = 0; n < MAXN; n++) nv[u * MAXN + n] = acc[n];
            }
            if (threads > 1 && count >= 4096) Parallel.For(0, count, po, Node);
            else for (var u = 0; u < count; u++) Node(u);
            if (li == 0 && bestChild is not null) bestChild[0] = BestRootChild(lv, levels[1], cv);
            v = nv;
        }
        if (st is not null)
        {
            st.ExpandMs = expandMs; st.LeafMs = netMs; st.BackupMs = t2.Elapsed.TotalMilliseconds;
            st.TotalMs = total.Elapsed.TotalMilliseconds; st.Evaluated = evaluated; st.Expanded = expanded; st.Edges = edges;
        }
        return v[..MAXN];
    }

    // ---------- MLP (fp32, batched, AVX2/FMA micro-kernel 6 rows x 16 outputs), RuntimeSearchBag.Mlp on a feature matrix ----------
    sealed class Mlp : INet
    {
        const int RT = 6, OB = 16, ROW_CHUNK = 240, OB_GROUP = 8;
        /// <summary>k-block of the fp32 kernel (env M5C_KB, 0 = none); partial sums go through dst, so the summation order
        /// and the result are unchanged.</summary>
        static readonly int KB = int.TryParse(Environment.GetEnvironmentVariable("M5C_KB"), out var kbv) ? kbv : 0;
        public int[] In = [], Out = [], OutPad = [];
        public float[][] packed = [], bias = [];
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

        /// <summary>x: rows x NF features (row-major); y: rows x MAXN sigmoid outputs.</summary>
        public void Evaluate(float[] x, int rows, float[] y, int threads)
        {
            var rp = (rows + RT - 1) / RT * RT;
            var width = Math.Max(NF, OutPad.Max());
            if (bufA.Length < rp * width) { bufA = new float[rp * width]; bufB = new float[rp * width]; }
            Array.Clear(bufA, 0, rp * NF);
            Array.Copy(x, bufA, rows * NF);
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

        public void Kernel(int l, float[] src, int srcStride, float[] dst, int dstStride, int r0, int r1, int ob0, int ob1, bool relu)
        {
            var fin = In[l];
            ref var w = ref MemoryMarshal.GetArrayDataReference(packed[l]);
            ref var xs = ref MemoryMarshal.GetArrayDataReference(src);
            ref var ys = ref MemoryMarshal.GetArrayDataReference(dst);
            var kb = KB > 0 ? KB : fin;
            for (var ob = ob0; ob < ob1; ob++)
            {
                var b0 = Vector256.Create(bias[l], ob * OB);
                var b1 = Vector256.Create(bias[l], ob * OB + 8);
                ref var wb = ref Unsafe.Add(ref w, ob * fin * OB);
                for (var k0 = 0; k0 < fin; k0 += kb)
                {
                var k1 = Math.Min(fin, k0 + kb);
                for (var r = r0; r < r1; r += RT)
                {
                    Vector256<float> a00 = b0, a01 = b1, a10 = b0, a11 = b1, a20 = b0, a21 = b1,
                        a30 = b0, a31 = b1, a40 = b0, a41 = b1, a50 = b0, a51 = b1;
                    var o = (nuint)(r * dstStride + ob * OB);
                    var ds = (nuint)dstStride;
                    if (k0 > 0)
                    {
                        a00 = Vector256.LoadUnsafe(ref ys, o); a01 = Vector256.LoadUnsafe(ref ys, o + 8);
                        a10 = Vector256.LoadUnsafe(ref ys, o + ds); a11 = Vector256.LoadUnsafe(ref ys, o + ds + 8);
                        a20 = Vector256.LoadUnsafe(ref ys, o + 2 * ds); a21 = Vector256.LoadUnsafe(ref ys, o + 2 * ds + 8);
                        a30 = Vector256.LoadUnsafe(ref ys, o + 3 * ds); a31 = Vector256.LoadUnsafe(ref ys, o + 3 * ds + 8);
                        a40 = Vector256.LoadUnsafe(ref ys, o + 4 * ds); a41 = Vector256.LoadUnsafe(ref ys, o + 4 * ds + 8);
                        a50 = Vector256.LoadUnsafe(ref ys, o + 5 * ds); a51 = Vector256.LoadUnsafe(ref ys, o + 5 * ds + 8);
                    }
                    ref var x0 = ref Unsafe.Add(ref xs, r * srcStride);
                    for (var i = k0; i < k1; i++)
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
                    if (relu && k1 == fin)
                    {
                        var z = Vector256<float>.Zero;
                        a00 = Vector256.Max(a00, z); a01 = Vector256.Max(a01, z); a10 = Vector256.Max(a10, z); a11 = Vector256.Max(a11, z);
                        a20 = Vector256.Max(a20, z); a21 = Vector256.Max(a21, z); a30 = Vector256.Max(a30, z); a31 = Vector256.Max(a31, z);
                        a40 = Vector256.Max(a40, z); a41 = Vector256.Max(a41, z); a50 = Vector256.Max(a50, z); a51 = Vector256.Max(a51, z);
                    }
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
}
