// 7-bag DP on the pilot transition graph (research doc §9).
// Bag modes: iid (1 state), reduced (T still in the current bag?, pieces left 1..7: 13 states, non-T
// pieces assumed uniform), full (remaining set, 127 states).
// Hold modes: t (holding a T or not, as before), full (held piece I..Z or empty: 8 states).
// The visible next queue is not in the table: at runtime the queue is searched (max only) and the
// table is read at the leaves with the bag state the queue implies; see `queue-cost`.
// P_n layers are computed one at a time (cur + prev in RAM); per layer we record the maximum, the
// share of values whose 2-decimal display is non-zero, and per value a hash of its display sequence.
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;

internal static partial class Pilot
{
    private sealed class Bag
    {
        public int Count;
        public float[,] Prob = new float[0, 0];
        public int[,] Next = new int[0, 0];
        public int Start; // state at the start of a fresh bag
        public string Mode = "";
        public int[] FullToReduced = [];
    }

    private static Bag MakeBag(string mode)
    {
        var bag = new Bag { Mode = mode };
        if (mode == "iid")
        {
            bag.Count = 1; bag.Prob = new float[1, 7]; bag.Next = new int[1, 7];
            for (var p = 0; p < 7; p++) bag.Prob[0, p] = 1f / 7;
        }
        else if (mode == "full")
        {
            // state = remaining set (bits), 1..127 -> index set-1
            bag.Count = 127; bag.Prob = new float[127, 7]; bag.Next = new int[127, 7];
            for (var set = 1; set < 128; set++)
            {
                var n = System.Numerics.BitOperations.PopCount((uint)set);
                for (var p = 0; p < 7; p++)
                {
                    if ((set >> p & 1) == 0) { bag.Next[set - 1, p] = -1; continue; }
                    bag.Prob[set - 1, p] = 1f / n;
                    var rest = set & ~(1 << p);
                    bag.Next[set - 1, p] = (rest == 0 ? 127 : rest) - 1;
                }
            }
            bag.Start = 126;
        }
        else
        {
            // reduced: index = tIn * 7 + (count - 1); valid: tIn=1 count 1..7, tIn=0 count 1..6
            bag.Count = 14; bag.Prob = new float[14, 7]; bag.Next = new int[14, 7];
            for (var tIn = 0; tIn < 2; tIn++)
                for (var count = 1; count <= 7; count++)
                {
                    var i = tIn * 7 + count - 1;
                    var nonT = count - tIn;
                    for (var p = 0; p < 7; p++)
                    {
                        float prob;
                        int nt = tIn, nc = count - 1;
                        if (p == TIndex) { prob = tIn == 1 ? 1f / count : 0f; nt = 0; }
                        else prob = nonT > 0 ? (float)nonT / count / 6f : 0f;
                        if (nc == 0) { nt = 1; nc = 7; }
                        bag.Prob[i, p] = prob;
                        bag.Next[i, p] = nt * 7 + nc - 1;
                    }
                }
            bag.Start = 13;
            bag.FullToReduced = new int[127];
            for (var set = 1; set < 128; set++)
            {
                var tIn = (set >> TIndex & 1);
                var count = System.Numerics.BitOperations.PopCount((uint)set);
                bag.FullToReduced[set - 1] = tIn * 7 + count - 1;
            }
        }
        return bag;
    }

    private const int HoldEmpty = 7;

    private sealed class BagModel
    {
        public Graph G = null!;
        public Bag Bag = null!;
        public bool FullHold;
        public int NH => FullHold ? 8 : 2;
        public long Idx(int s, int h, int hold, int b) => (((long)s * Heights + h) * NH + hold) * Bag.Count + b;
        public long Size => (long)G.Shapes.Length * Heights * NH * Bag.Count;
    }

    private static float BestPiece(BagModel m, int s, int p, int h, int holdAfter, int bNext, float[] cur, float[] prev, bool spinsOnly)
    {
        var g = m.G;
        var best = 0f;
        for (var t = g.Offsets[s * 7 + p]; t < g.Offsets[s * 7 + p + 1]; t++)
        {
            var kind = g.Kind[t];
            if (spinsOnly && kind == 0) continue;
            if (h + g.MaxY[t] >= Ceiling) continue;
            var next = g.Next[t];
            if (next < 0) continue;
            var nh = h + g.DH[t];
            if (nh >= Heights) continue;
            var layer = kind != 0 ? prev : cur;
            best = Math.Max(best, layer[m.Idx(next, nh, holdAfter, bNext)]);
        }
        return best;
    }

    private static float BagValue(BagModel m, int s, int h, int hold, int b, float[] cur, float[] prev)
    {
        var total = 0f;
        for (var p = 0; p < 7; p++)
        {
            var prob = m.Bag.Prob[b, p];
            if (prob == 0f) continue;
            var bn = m.Bag.Next[b, p];
            var isT = p == TIndex;
            float best;
            if (!m.FullHold)
            {
                if (!isT)
                {
                    best = BestPiece(m, s, p, h, hold, bn, cur, prev, false);
                    if (hold == 1) best = Math.Max(best, BestPiece(m, s, TIndex, h, 0, bn, cur, prev, true));
                }
                else
                {
                    best = BestPiece(m, s, TIndex, h, hold, bn, cur, prev, true);
                    if (hold == 0) best = Math.Max(best, cur[m.Idx(s, h, 1, bn)]);
                }
            }
            else
            {
                best = BestPiece(m, s, p, h, hold, bn, cur, prev, isT);
                if (hold == HoldEmpty) best = Math.Max(best, cur[m.Idx(s, h, p, bn)]);
                else if (hold != p) best = Math.Max(best, BestPiece(m, s, hold, h, p, bn, cur, prev, hold == TIndex));
            }
            total += prob * best;
        }
        return total;
    }

    private static bool BagValid(Bag bag, int b) => bag.Mode != "reduced" || !(b / 7 == 0 && b % 7 == 6);

    /// <summary>Solves layer n in place (Gauss-Seidel) given prev.</summary>
    private static void BagLayer(BagModel m, float[] cur, float[] prev, int threads, out int sweeps)
    {
        var count = m.G.Shapes.Length;
        sweeps = 0;
        for (var sweep = 0; sweep < 200; sweep++)
        {
            sweeps++;
            var deltas = new ConcurrentBag<float>();
            Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = threads }, () => 0f, (s, _, maxDelta) =>
            {
                for (var h = Heights - 1; h >= 0; h--)
                    for (var hold = m.NH - 1; hold >= 0; hold--)
                        for (var b = 0; b < m.Bag.Count; b++)
                        {
                            if (!BagValid(m.Bag, b)) continue;
                            var v = BagValue(m, s, h, hold, b, cur, prev);
                            var i = m.Idx(s, h, hold, b);
                            maxDelta = Math.Max(maxDelta, Math.Abs(v - cur[i]));
                            cur[i] = v;
                        }
                return maxDelta;
            }, d => deltas.Add(d));
            if (deltas.Max() < 1e-5f) break;
        }
    }

    private static Graph Subset(Graph g, int maxBump)
    {
        var keep = new int[g.Shapes.Length];
        var list = new List<long>();
        for (var i = 0; i < g.Shapes.Length; i++)
        {
            Representative(g.Shapes[i], out _);
            var index = g.Shapes[i] >> 10;
            var bump = 0;
            for (var x = 0; x < 9; x++) { bump += Math.Abs((int)(index % Base) - Clip); index /= Base; }
            keep[i] = bump <= maxBump ? list.Count : -1;
            if (keep[i] >= 0) list.Add(g.Shapes[i]);
        }
        var sub = new Graph { Shapes = list.ToArray() };
        for (var i = 0; i < sub.Shapes.Length; i++) sub.Index[sub.Shapes[i]] = i;
        var next = new List<int>(); var dh = new List<sbyte>(); var maxY = new List<sbyte>(); var kind = new List<byte>();
        sub.Offsets = new int[sub.Shapes.Length * 7 + 1];
        var k = 0;
        for (var i = 0; i < g.Shapes.Length; i++)
        {
            if (keep[i] < 0) continue;
            for (var p = 0; p < 7; p++)
            {
                sub.Offsets[k * 7 + p] = next.Count;
                for (var t = g.Offsets[i * 7 + p]; t < g.Offsets[i * 7 + p + 1]; t++)
                {
                    next.Add(g.Next[t] < 0 ? -1 : keep[g.Next[t]]); dh.Add(g.DH[t]); maxY.Add(g.MaxY[t]); kind.Add(g.Kind[t]);
                }
            }
            k++;
        }
        sub.Offsets[sub.Shapes.Length * 7] = next.Count;
        sub.Next = next.ToArray(); sub.DH = dh.ToArray(); sub.MaxY = maxY.ToArray(); sub.Kind = kind.ToArray();
        return sub;
    }

    private static long Disp100(float x) => (long)Math.Round(x * 100.0, MidpointRounding.AwayFromZero);

    /// <summary>Full pilot: solve layers until every value displays 0.00; report the optimal layer count
    /// and storage options.</summary>
    public static void BagSolve(string transPath, string bagMode, bool fullHold, string outPath, int threads, int maxBump)
    {
        var clock = Stopwatch.StartNew();
        var g = Load(transPath);
        if (maxBump > 0) g = Subset(g, maxBump);
        var m = new BagModel { G = g, Bag = MakeBag(bagMode), FullHold = fullHold };
        Console.WriteLine($"shapes={g.Shapes.Length} values={m.Size:N0} ({m.Size * 4 / 1048576} MB per layer)");
        var prev = new float[m.Size];
        Array.Fill(prev, 1f);
        var cur = new float[m.Size];
        var hash = new ulong[m.Size];
        var last = new byte[m.Size];
        var layers = new JsonArray();
        var n = 0;
        while (n < 60)
        {
            n++;
            Array.Clear(cur);
            var lc = Stopwatch.StartNew();
            BagLayer(m, cur, prev, threads, out var sweeps);
            float max = 0; long nonzero = 0, valid = 0;
            var maxes = new ConcurrentBag<(float, long, long)>();
            var nn = n;
            Parallel.For(0, threads, t =>
            {
                float mx = 0; long nz = 0, vd = 0;
                for (long i = t; i < cur.Length; i += threads)
                {
                    var b = (int)(i % m.Bag.Count);
                    if (!BagValid(m.Bag, b)) continue;
                    vd++;
                    var d = Disp100(cur[i]);
                    hash[i] = hash[i] * 1000003UL + (ulong)d + 1;
                    if (d != 0) { nz++; last[i] = (byte)nn; }
                    if (cur[i] > mx) mx = cur[i];
                }
                maxes.Add((mx, nz, vd));
            });
            foreach (var (mx, nz, vd) in maxes) { max = Math.Max(max, mx); nonzero += nz; valid += vd; }
            layers.Add(new JsonObject { ["n"] = n, ["max_P"] = Math.Round(max, 5), ["display_nonzero_pct"] = Math.Round(100.0 * nonzero / valid, 4), ["sweeps"] = sweeps, ["seconds"] = Math.Round(lc.Elapsed.TotalSeconds, 1) });
            Console.WriteLine($"n={n} maxP={max:F4} nonzero={100.0 * nonzero / valid:F3}% sweeps={sweeps} {lc.Elapsed.TotalSeconds:F0}s");
            (prev, cur) = (cur, prev);
            if (Disp100(max) == 0) break;
        }
        // storage options
        var validCount = 0L; var sumLast = 0L;
        var lastHist = new long[n + 1];
        for (long i = 0; i < last.Length; i++)
        {
            if (!BagValid(m.Bag, (int)(i % m.Bag.Count))) continue;
            validCount++; sumLast += last[i]; lastHist[last[i]]++;
        }
        var nStore = n - 1; // layer n is all zero
        var sorted = hash.Where((_, i) => BagValid(m.Bag, (int)(i % m.Bag.Count))).ToArray();
        Array.Sort(sorted);
        long distinct = sorted.Length == 0 ? 0 : 1;
        for (var i = 1; i < sorted.Length; i++) if (sorted[i] != sorted[i - 1]) distinct++;
        var idBytes = distinct <= 256 ? 1 : distinct <= 65536 ? 2 : distinct <= 16777216 ? 3 : 4;
        var result = new JsonObject
        {
            ["bag"] = bagMode, ["hold"] = fullHold ? "full" : "T-or-not", ["max_bump"] = maxBump,
            ["shapes"] = g.Shapes.Length, ["values"] = validCount,
            ["layers"] = layers,
            ["layers_to_store"] = nStore,
            ["storage_fixed_bytes_per_value"] = nStore,
            ["storage_variable_mean_bytes_per_value"] = Math.Round((double)sumLast / validCount, 3),
            ["last_nonzero_layer_hist"] = new JsonArray(lastHist.Select(v => (JsonNode)v).ToArray()),
            ["distinct_display_sequences"] = distinct,
            ["storage_dictionary_bytes_per_value"] = idBytes,
            ["storage_dictionary_table_bytes"] = distinct * nStore,
            ["seconds"] = Math.Round(clock.Elapsed.TotalSeconds),
        };
        File.WriteAllText(outPath, result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine(result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }).Replace("\n", " ").Substring(0, 400));
    }

    /// <summary>On a small subset (bump <= maxBump), compares iid / reduced bag and T-only hold against the
    /// reference (full bag, full hold), at the start of a fresh bag and at every mid-bag state.</summary>
    public static void BagCompare(string transPath, string outPath, int maxBump, int maxN, int threads)
    {
        var g = Subset(Load(transPath), maxBump);
        Console.WriteLine($"subset shapes={g.Shapes.Length}");
        var configs = new (string Bag, bool FullHold)[] { ("full", true), ("reduced", true), ("full", false), ("reduced", false), ("iid", false) };
        var models = configs.Select(c => new BagModel { G = g, Bag = MakeBag(c.Bag), FullHold = c.FullHold }).ToArray();
        var prevs = models.Select(mm => { var a = new float[mm.Size]; Array.Fill(a, 1f); return a; }).ToArray();
        var result = new JsonObject { ["shapes"] = g.Shapes.Length, ["max_bump"] = maxBump, ["reference"] = "full bag, full hold" };
        var full = models[0].Bag;
        for (var n = 1; n <= maxN; n++)
        {
            var curs = new float[models.Length][];
            for (var c = 0; c < models.Length; c++)
            {
                curs[c] = new float[models[c].Size];
                BagLayer(models[c], curs[c], prevs[c], threads, out _);
            }
            var layer = new JsonObject();
            for (var c = 1; c < models.Length; c++)
            {
                double sumErr = 0; float maxErr = 0; long cnt = 0, mis = 0, cntStart = 0, misStart = 0;
                var mc = models[c];
                for (var s = 0; s < g.Shapes.Length; s++)
                    for (var h = 0; h < Heights; h++)
                        for (var hold = 0; hold < 8; hold++)
                            for (var set = 1; set < 128; set++)
                            {
                                var refV = curs[0][models[0].Idx(s, h, hold, set - 1)];
                                var hb = mc.FullHold ? hold : hold == TIndex ? 1 : 0;
                                var bb = mc.Bag.Mode == "full" ? set - 1 : mc.Bag.Mode == "reduced" ? mc.Bag.FullToReduced[set - 1] : 0;
                                var v = curs[c][mc.Idx(s, h, hb, bb)];
                                var err = Math.Abs(v - refV);
                                sumErr += err; maxErr = Math.Max(maxErr, err); cnt++;
                                var m1 = Disp100(v) != Disp100(refV);
                                if (m1) mis++;
                                if (set == 127 && hold == HoldEmpty) { cntStart++; if (m1) misStart++; }
                            }
                layer[$"{configs[c].Bag}_bag_{(configs[c].FullHold ? "full" : "T")}_hold"] = new JsonObject
                {
                    ["mean_abs_err"] = Math.Round(sumErr / cnt, 5), ["max_abs_err"] = Math.Round(maxErr, 4),
                    ["display_mismatch_pct_all_states"] = Math.Round(100.0 * mis / cnt, 3),
                    ["display_mismatch_pct_fresh_bag_empty_hold"] = Math.Round(100.0 * misStart / Math.Max(1, cntStart), 3),
                };
            }
            double meanRef = 0; long cr = 0;
            for (var s = 0; s < g.Shapes.Length; s++) for (var h = 0; h < Heights; h++) { meanRef += curs[0][models[0].Idx(s, h, HoldEmpty, 126)]; cr++; }
            layer["reference_mean_P_fresh_bag_empty_hold"] = Math.Round(meanRef / cr, 4);
            result[$"P{n}"] = layer;
            Console.WriteLine($"P{n}: {layer.ToJsonString()}");
            prevs = curs;
        }
        File.WriteAllText(outPath, result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }

    /// <summary>
    /// Layer n solved by bag order instead of Gauss-Seidel: every action consumes a piece, so the remaining
    /// set strictly shrinks and a block (bag set) depends only on its subsets one smaller, except that a
    /// one-piece set wraps to the full set. Given the full-set block, sizes 1..6 are each computed in one
    /// pass, then the full set; repeat until the full set converges. A target set needs only its 7 subsets
    /// (cur and prev) in memory, which is what makes an out-of-core run by blocks possible.
    /// </summary>
    private static int BagLayerOrdered(BagModel m, float[] cur, float[] prev, int threads)
    {
        var count = m.G.Shapes.Length;
        var order = Enumerable.Range(1, 126).OrderBy(set => System.Numerics.BitOperations.PopCount((uint)set)).ToArray();
        var passes = 0;
        for (var pass = 0; pass < 500; pass++)
        {
            passes++;
            foreach (var set in order)
            {
                var b = set - 1;
                Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = threads }, s =>
                {
                    for (var h = 0; h < Heights; h++)
                        for (var hold = 0; hold < m.NH; hold++)
                            cur[m.Idx(s, h, hold, b)] = BagValue(m, s, h, hold, b, cur, prev);
                });
            }
            var deltas = new ConcurrentBag<float>();
            Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = threads }, () => 0f, (s, _, md) =>
            {
                for (var h = 0; h < Heights; h++)
                    for (var hold = 0; hold < m.NH; hold++)
                    {
                        var i = m.Idx(s, h, hold, 126);
                        var v = BagValue(m, s, h, hold, 126, cur, prev);
                        md = Math.Max(md, Math.Abs(v - cur[i]));
                        cur[i] = v;
                    }
                return md;
            }, d => deltas.Add(d));
            if (deltas.Max() < 1e-6f) break;
        }
        return passes;
    }

    /// <summary>Exactness check of the bag-ordered solver against Gauss-Seidel, then compression
    /// statistics of the display table (full bag, full hold) on the subset bump <= maxBump.</summary>
    public static void BagCompress(string transPath, string outPath, int maxBump, int threads)
    {
        var g = Subset(Load(transPath), maxBump);
        var m = new BagModel { G = g, Bag = MakeBag("full"), FullHold = true };
        Console.WriteLine($"shapes={g.Shapes.Length} values={m.Size:N0}");
        var layers = new List<float[]>();
        var p0 = new float[m.Size]; Array.Fill(p0, 1f); layers.Add(p0);
        var result = new JsonObject { ["shapes"] = g.Shapes.Length, ["max_bump"] = maxBump, ["values"] = m.Size };
        var check = new JsonArray();
        for (var n = 1; n <= 60; n++)
        {
            var a = new float[m.Size];
            var clock = Stopwatch.StartNew();
            var passes = BagLayerOrdered(m, a, layers[n - 1], threads);
            var ordered = clock.Elapsed.TotalSeconds;
            if (n <= 3)
            {
                var gs = new float[m.Size];
                clock.Restart();
                BagLayer(m, gs, layers[n - 1], threads, out var sweeps);
                var gsSec = clock.Elapsed.TotalSeconds;
                float maxDiff = 0; long dispDiff = 0;
                for (long i = 0; i < m.Size; i++)
                {
                    maxDiff = Math.Max(maxDiff, Math.Abs(a[i] - gs[i]));
                    if (Disp100(a[i]) != Disp100(gs[i])) dispDiff++;
                }
                check.Add(new JsonObject { ["n"] = n, ["ordered_passes"] = passes, ["ordered_seconds"] = Math.Round(ordered, 1), ["gauss_seidel_sweeps"] = sweeps, ["gauss_seidel_seconds"] = Math.Round(gsSec, 1), ["max_abs_diff"] = maxDiff, ["display_diff_values"] = dispDiff });
                Console.WriteLine($"n={n} ordered passes={passes} {ordered:F0}s  gs sweeps={sweeps} {gsSec:F0}s  maxDiff={maxDiff:E2} dispDiff={dispDiff}");
            }
            layers.Add(a);
            if (Disp100(a.Max()) == 0) break;
        }
        result["ordered_vs_gauss_seidel"] = check;
        var nStore = layers.Count - 2;
        result["layers_to_store"] = nStore;

        // display sequences -> ids
        var seqId = new Dictionary<ulong, int>();
        var ids = new int[m.Size];
        long zero = 0;
        for (long i = 0; i < m.Size; i++)
        {
            ulong key = 0;
            for (var n = 1; n <= nStore; n++) key = key * 101 + (ulong)Disp100(layers[n][i]);
            if (key == 0) zero++;
            if (!seqId.TryGetValue(key, out var id)) { id = seqId.Count; seqId[key] = id; }
            ids[i] = id;
        }
        int Bytes(long distinct) => distinct <= 256 ? 1 : distinct <= 65536 ? 2 : distinct <= 16777216 ? 3 : 4;
        var seqBytes = Bytes(seqId.Count);
        // vectors over the bag (per shape, height, hold) and over hold x bag (per shape, height)
        var bagVec = new Dictionary<ulong, int>(); var allVec = new Dictionary<ulong, int>();
        long bagVecZero = 0; double distinctPerVec = 0; long vecCount = 0;
        for (var s = 0; s < g.Shapes.Length; s++)
            for (var h = 0; h < Heights; h++)
            {
                ulong whole = 1469598103934665603UL;
                for (var hold = 0; hold < 8; hold++)
                {
                    var start = m.Idx(s, h, hold, 0);
                    var seg = new int[127];
                    Array.Copy(ids, start, seg, 0, 127);
                    ulong keyStr = 1469598103934665603UL;
                    foreach (var v in seg) keyStr = (keyStr ^ (ulong)v) * 1099511628211UL;
                    if (!bagVec.ContainsKey(keyStr)) bagVec[keyStr] = bagVec.Count;
                    if (seg.All(x => x == ids[m.Idx(s, h, hold, 0)]) && seqId.Count > 0 && seg[0] == seqId.GetValueOrDefault(0UL, -1)) bagVecZero++;
                    distinctPerVec += seg.Distinct().Count(); vecCount++;
                    whole = (whole ^ (ulong)bagVec[keyStr]) * 1099511628211UL;
                }
                var w = whole;
                if (!allVec.ContainsKey(w)) allVec[w] = allVec.Count;
            }
        var shByte = (long)g.Shapes.Length * Heights;
        long plain = m.Size * seqBytes;
        long schemeBag = vecCount * Bytes(bagVec.Count) + (long)bagVec.Count * 127 * seqBytes;
        long schemeAll = shByte * Bytes(allVec.Count) + (long)allVec.Count * 8 * Bytes(bagVec.Count) + (long)bagVec.Count * 127 * seqBytes;
        result["distinct_display_sequences"] = seqId.Count;
        result["all_zero_values_pct"] = Math.Round(100.0 * zero / m.Size, 2);
        result["bag_vectors_total"] = vecCount;
        result["bag_vectors_distinct"] = bagVec.Count;
        result["bag_vectors_all_zero_pct"] = Math.Round(100.0 * bagVecZero / vecCount, 2);
        result["mean_distinct_values_among_127_bag_states"] = Math.Round(distinctPerVec / vecCount, 2);
        result["hold_bag_vectors_total"] = shByte;
        result["hold_bag_vectors_distinct"] = allVec.Count;
        result["bytes_plain_ids"] = plain;
        result["bytes_bag_vector_dictionary"] = schemeBag;
        result["bytes_two_level_dictionary"] = schemeAll;
        result["bytes_per_value_plain"] = Math.Round((double)plain / m.Size, 3);
        result["bytes_per_value_bag_dictionary"] = Math.Round((double)schemeBag / m.Size, 3);
        result["bytes_per_value_two_level"] = Math.Round((double)schemeAll / m.Size, 3);
        File.WriteAllText(outPath, result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine(result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }

    /// <summary>Value of the visible pieces of the next bag: at a bag boundary, compares the table value
    /// for a fresh bag (expectation over the next bag) with the value conditioned on the first j pieces of
    /// the next bag being visible (deterministic search over them, table at the leaves with the implied
    /// bag state). Reference model: full bag, full hold, on the subset bump <= maxBump.</summary>
    public static void PreviewValue(string transPath, string outPath, int maxBump, int maxN, int samples, int threads)
    {
        var g = Subset(Load(transPath), maxBump);
        var m = new BagModel { G = g, Bag = MakeBag("full"), FullHold = true };
        var layers = new float[maxN + 1][];
        layers[0] = new float[m.Size]; Array.Fill(layers[0], 1f);
        for (var n = 1; n <= maxN; n++) { layers[n] = new float[m.Size]; BagLayer(m, layers[n], layers[n - 1], threads, out _); }
        double Cond(int s, int h, int hold, int n, int[] prefix, int idx, int rem)
        {
            if (n <= 0) return 1;
            if (idx == prefix.Length) return layers[n][m.Idx(s, h, hold, rem - 1)];
            var p = prefix[idx];
            var nrem = rem & ~(1 << p); if (nrem == 0) nrem = 127;
            double best = 0;
            void Place(int piece, int holdAfter)
            {
                for (var t = g.Offsets[s * 7 + piece]; t < g.Offsets[s * 7 + piece + 1]; t++)
                {
                    var kind = g.Kind[t];
                    if (piece == TIndex && kind == 0) continue;
                    if (h + g.MaxY[t] >= Ceiling || g.Next[t] < 0) continue;
                    var nh = h + g.DH[t];
                    if (nh >= Heights) continue;
                    best = Math.Max(best, Cond(g.Next[t], nh, holdAfter, n - (kind != 0 ? 1 : 0), prefix, idx + 1, nrem));
                }
            }
            Place(p, hold);
            if (hold == HoldEmpty) best = Math.Max(best, Cond(s, h, p, n, prefix, idx + 1, nrem));
            else if (hold != p) Place(hold, p);
            return best;
        }
        var rng = new Random(9);
        var result = new JsonObject { ["shapes"] = g.Shapes.Length, ["max_bump"] = maxBump, ["samples_per_j"] = samples };
        for (var j = 1; j <= 5; j++)
        {
            var node = new JsonObject();
            for (var n = 1; n <= maxN; n++)
            {
                long mis = 0, cnt = 0; double sumGain = 0, maxGain = 0;
                for (var k = 0; k < samples; k++)
                {
                    var s = rng.Next(g.Shapes.Length); var h = rng.Next(Heights); var hold = rng.Next(8);
                    var fresh = layers[n][m.Idx(s, h, hold, 126)];
                    if (fresh <= 0) { k--; continue; }
                    var prefix = Enumerable.Range(0, 7).OrderBy(_ => rng.Next()).Take(j).ToArray();
                    var cond = Cond(s, h, hold, n, prefix, 0, 127);
                    cnt++;
                    if (Disp100((float)cond) != Disp100(fresh)) mis++;
                    sumGain += cond - fresh; maxGain = Math.Max(maxGain, Math.Abs(cond - fresh));
                }
                node[$"P{n}"] = new JsonObject
                {
                    ["display_mismatch_pct"] = Math.Round(100.0 * mis / cnt, 2),
                    ["mean_signed_diff"] = Math.Round(sumGain / cnt, 4), ["max_abs_diff"] = Math.Round(maxGain, 4),
                };
            }
            result[$"next_bag_pieces_visible_{j}"] = node;
            Console.WriteLine($"j={j} {node.ToJsonString()}");
        }
        File.WriteAllText(outPath, result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }

    /// <summary>Runtime cost of searching the visible queue (q pieces, with hold) on the pilot graph from
    /// replay-board states: distinct nodes and milliseconds per search.</summary>
    public static void QueueCost(string transPath, string boardsPath, int q, int samples)
    {
        var g = Load(transPath);
        var rng = new Random(3);
        var starts = new List<(int S, int H)>();
        foreach (var line in File.ReadLines(boardsPath))
        {
            var item = JsonNode.Parse(line)!;
            var rows = item["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            var key = Abstract(rows, out var min);
            if (g.Index.TryGetValue(key, out var s) && min < Heights) starts.Add((s, min));
        }
        var nodes = new List<long>(); var ms = new List<double>();
        for (var k = 0; k < samples; k++)
        {
            var (s0, h0) = starts[rng.Next(starts.Count)];
            var bag = Enumerable.Range(0, 7).OrderBy(_ => rng.Next()).Concat(Enumerable.Range(0, 7).OrderBy(_ => rng.Next())).ToArray();
            var offset = rng.Next(7);
            var queue = bag.Skip(offset).Take(q + 1).ToArray();
            var clock = Stopwatch.StartNew();
            var frontier = new HashSet<(int, int, int)> { (s0, h0, HoldEmpty) };
            long total = 1;
            for (var d = 0; d <= q; d++)
            {
                var p = queue[d];
                var next = new HashSet<(int, int, int)>();
                foreach (var (s, h, hold) in frontier)
                {
                    void Expand(int piece, int holdAfter)
                    {
                        for (var t = g.Offsets[s * 7 + piece]; t < g.Offsets[s * 7 + piece + 1]; t++)
                        {
                            if (piece == TIndex && g.Kind[t] == 0) continue;
                            if (h + g.MaxY[t] >= Ceiling || g.Next[t] < 0) continue;
                            var nh = h + g.DH[t];
                            if (nh >= Heights) continue;
                            next.Add((g.Next[t], nh, holdAfter));
                        }
                    }
                    Expand(p, hold);
                    if (hold == HoldEmpty) next.Add((s, h, p));
                    else if (hold != p) Expand(hold, p);
                }
                total += next.Count;
                frontier = next;
            }
            clock.Stop();
            nodes.Add(total); ms.Add(clock.Elapsed.TotalMilliseconds);
        }
        nodes.Sort(); ms.Sort();
        Console.WriteLine($"q={q} samples={samples} nodes median={nodes[nodes.Count / 2]} p90={nodes[nodes.Count * 9 / 10]} max={nodes[^1]}  ms median={ms[ms.Count / 2]:F2} p90={ms[ms.Count * 9 / 10]:F2} max={ms[^1]:F2}");
    }
}
