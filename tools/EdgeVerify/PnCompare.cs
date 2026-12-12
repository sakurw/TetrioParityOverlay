// Exact P_n layers vs compact approximations (research doc §9, "P_n の層を削る").
// Exact: P_1..P_maxN from Solve (each layer with its own optimal policy).
// V_fp: expected number of counted T-spins before a dead end, from its own single fixed point
// (what a compact table would store instead of the layers).
// Approximations of P_n (n >= 1):
//   G_V   : P_1 and V_fp, geometric tail r = 1 - P_1 / V_fp
//   G_Vs  : P_1 and V_sum (= sum of exact layers), same formula (isolates the policy mix of V_fp)
//   G_12  : P_1, P_2, r = P_2 / P_1
//   G_123 : P_1, P_2, P_3 exact, then r = P_3 / P_2
//   G_V8  : G_V with P_1 and r each stored in 8 bits (linear, step 1/255)
//   G_V16 : G_V with P_1 and r each stored in 16 bits
//   G_1238: G_123 with each stored value in 8 bits
//   L8    : every exact layer stored in 8 bits (reference: precision only, no tail model)
// Metric of record: share of values whose 2-decimal display changes (round half away from zero),
// plus |error| statistics. Sets: every DP value with P_1 > 0, values with P_1 >= 0.5, and the
// states of real post-T-spin replay boards inside the range (holdT = 0).
using System.Collections.Concurrent;
using System.Text.Json;
using System.Text.Json.Nodes;

internal static partial class Pilot
{
    private static readonly string[] ApproxNames = ["G_V", "G_Vs", "G_12", "G_123", "G_V8", "G_V16", "G_1238", "L8"];
    private const int ErrBins = 1000; // 1e-4 per bin up to 0.1, last bin = overflow

    private sealed class Acc
    {
        public long[,] Count, Mismatch, Over5;
        public double[,] SumErr;
        public float[,] MaxErr;
        public long[,,] Hist;
        public double[] SumExact, MaxExact;
        public long[] NonZero, LastNonZero;
        public Acc(int a, int n)
        {
            Count = new long[a, n]; Mismatch = new long[a, n]; Over5 = new long[a, n];
            SumErr = new double[a, n]; MaxErr = new float[a, n]; Hist = new long[a, n, ErrBins + 1];
            SumExact = new double[n]; MaxExact = new double[n]; NonZero = new long[n]; LastNonZero = new long[n + 1];
        }
        public void Merge(Acc o)
        {
            for (var a = 0; a < Count.GetLength(0); a++)
                for (var n = 0; n < Count.GetLength(1); n++)
                {
                    Count[a, n] += o.Count[a, n]; Mismatch[a, n] += o.Mismatch[a, n]; Over5[a, n] += o.Over5[a, n];
                    SumErr[a, n] += o.SumErr[a, n]; MaxErr[a, n] = Math.Max(MaxErr[a, n], o.MaxErr[a, n]);
                    for (var b = 0; b <= ErrBins; b++) Hist[a, n, b] += o.Hist[a, n, b];
                }
            for (var n = 0; n < SumExact.Length; n++)
            {
                SumExact[n] += o.SumExact[n]; MaxExact[n] = Math.Max(MaxExact[n], o.MaxExact[n]); NonZero[n] += o.NonZero[n];
            }
            for (var n = 0; n < LastNonZero.Length; n++) LastNonZero[n] += o.LastNonZero[n];
        }
    }

    private static float Q(float x, int levels) => MathF.Round(Math.Clamp(x, 0f, 1f) * levels) / levels;
    private static long Disp(double x) => (long)Math.Round(x * 100, MidpointRounding.AwayFromZero);

    private static void AddSample(Acc acc, float[][] layers, float vfp, int i, int maxN, double[] approx)
    {
        var p1 = layers[1][i]; var p2 = layers[2][i]; var p3 = layers[3][i];
        double vsum = 0;
        for (var n = 1; n <= maxN; n++) vsum += layers[n][i];
        double Geo(double first, double r, int n) => first * Math.Pow(r, n - 1);
        double RV(double a, double v) => v > a && a > 0 ? 1 - a / v : 0;
        var rV = RV(p1, vfp); var rVs = RV(p1, vsum);
        var r12 = p1 > 0 ? Math.Min(1, p2 / p1) : 0;
        var r23 = p2 > 0 ? Math.Min(1, p3 / p2) : 0;
        var p1q8 = Q(p1, 255); var rV8 = Q((float)rV, 255);
        var p1q16 = Q(p1, 65535); var rV16 = Q((float)rV, 65535);
        var p2q8 = Q(p2, 255); var p3q8 = Q(p3, 255);
        var r23q8 = p2q8 > 0 ? Math.Min(1, p3q8 / p2q8) : 0;
        var last = 0;
        for (var n = 1; n <= maxN; n++)
        {
            double exact = layers[n][i];
            acc.SumExact[n - 1] += exact;
            if (exact > acc.MaxExact[n - 1]) acc.MaxExact[n - 1] = exact;
            if (Disp(exact) != 0) { acc.NonZero[n - 1]++; last = n; }
            approx[0] = Geo(p1, rV, n);
            approx[1] = Geo(p1, rVs, n);
            approx[2] = Geo(p1, r12, n);
            approx[3] = n <= 3 ? exact : p3 * Math.Pow(r23, n - 3);
            approx[4] = Geo(p1q8, rV8, n);
            approx[5] = Geo(p1q16, rV16, n);
            approx[6] = n == 1 ? p1q8 : n == 2 ? p2q8 : n == 3 ? p3q8 : p3q8 * Math.Pow(r23q8, n - 3);
            approx[7] = Q(layers[n][i], 255);
            for (var a = 0; a < ApproxNames.Length; a++)
            {
                var err = (float)Math.Abs(approx[a] - exact);
                acc.Count[a, n - 1]++;
                acc.SumErr[a, n - 1] += err;
                if (err > acc.MaxErr[a, n - 1]) acc.MaxErr[a, n - 1] = err;
                if (err >= 0.005f) acc.Over5[a, n - 1]++;
                if (Disp(approx[a]) != Disp(exact)) acc.Mismatch[a, n - 1]++;
                acc.Hist[a, n - 1, Math.Min(ErrBins, (int)(err * 1e4))]++;
            }
        }
        acc.LastNonZero[last]++;
    }

    private static float[] SolveV(Graph g, int threads)
    {
        var count = g.Shapes.Length;
        var v = new float[count * Heights * 2];
        var clock = System.Diagnostics.Stopwatch.StartNew();
        for (var sweep = 0; sweep < 1000; sweep++)
        {
            var deltas = new ConcurrentBag<float>();
            Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = threads }, () => 0f, (s, _, maxDelta) =>
            {
                for (var h = Heights - 1; h >= 0; h--)
                    for (var holdT = 1; holdT >= 0; holdT--)
                    {
                        var total = 0f;
                        for (var p = 0; p < 7; p++)
                        {
                            float best;
                            if (p != TIndex)
                            {
                                best = BestV(g, v, s, p, h, holdT, false);
                                if (holdT == 1) best = Math.Max(best, BestV(g, v, s, TIndex, h, 0, true));
                            }
                            else
                            {
                                best = BestV(g, v, s, TIndex, h, holdT, true);
                                if (holdT == 0) best = Math.Max(best, v[Idx(s, h, 1)]);
                            }
                            total += best;
                        }
                        var value = total / 7f;
                        var i = Idx(s, h, holdT);
                        maxDelta = Math.Max(maxDelta, Math.Abs(value - v[i]));
                        v[i] = value;
                    }
                return maxDelta;
            }, d => deltas.Add(d));
            var delta = deltas.Max();
            if (delta < 1e-6f) { Console.WriteLine($"V converged sweeps={sweep + 1} seconds={clock.Elapsed.TotalSeconds:F1}"); break; }
        }
        return v;
    }

    private static float BestV(Graph g, float[] v, int s, int p, int h, int holdAfter, bool spinsOnly)
    {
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
            best = Math.Max(best, (kind != 0 ? 1f : 0f) + v[Idx(next, nh, holdAfter)]);
        }
        return best;
    }

    public static void PnCompare(string transPath, string boardsPath, string outPath, int maxN, int threads)
    {
        var g = Load(transPath);
        var layers = Solve(g, maxN, 1, threads);
        var vfp = SolveV(g, threads);
        var total = layers[0].Length;
        var tailMax = layers[maxN].Max();
        Console.WriteLine($"layers done; max P_{maxN} = {tailMax:E2}");

        var sets = new[] { "all_P1_gt_0", "P1_ge_0.5", "replay_boards" };
        var accs = sets.Select(_ => new Acc(ApproxNames.Length, maxN)).ToArray();
        var gate = new object();
        Parallel.For(0, total, new ParallelOptions { MaxDegreeOfParallelism = threads },
            () => (new Acc(ApproxNames.Length, maxN), new Acc(ApproxNames.Length, maxN), new double[ApproxNames.Length]),
            (i, _, local) =>
            {
                var p1 = layers[1][i];
                if (p1 <= 0) return local;
                AddSample(local.Item1, layers, vfp[i], i, maxN, local.Item3);
                if (p1 >= 0.5f) AddSample(local.Item2, layers, vfp[i], i, maxN, local.Item3);
                return local;
            },
            local => { lock (gate) { accs[0].Merge(local.Item1); accs[1].Merge(local.Item2); } });

        var replayStates = 0; var replaySeen = 0;
        var buffer = new double[ApproxNames.Length];
        foreach (var line in File.ReadLines(boardsPath))
        {
            var item = JsonNode.Parse(line)!;
            replaySeen++;
            var rows = item["rows"]!.AsArray().Select(x => (ushort)x!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            var key = Abstract(rows, out var min);
            if (!g.Index.TryGetValue(key, out var shape) || min >= Heights) continue;
            replayStates++;
            AddSample(accs[2], layers, vfp[Idx(shape, min, 0)], Idx(shape, min, 0), maxN, buffer);
        }

        var result = new JsonObject
        {
            ["max_n"] = maxN, ["max_P_at_max_n"] = tailMax, ["values"] = total,
            ["replay_boards"] = replaySeen, ["replay_boards_in_range"] = replayStates,
            ["display_rule"] = "round(x*100) half away from zero; mismatch = displayed 2-decimal value differs",
        };
        for (var si = 0; si < sets.Length; si++)
        {
            var acc = accs[si];
            var setNode = new JsonObject { ["samples"] = acc.Count[0, 0] };
            var meanExact = new JsonArray();
            for (var n = 0; n < maxN; n++) meanExact.Add(Math.Round(acc.SumExact[n] / Math.Max(1, acc.Count[0, n]), 6));
            setNode["mean_exact_P"] = meanExact;
            setNode["max_exact_P"] = new JsonArray(acc.MaxExact.Select(x => (JsonNode)Math.Round(x, 5)).ToArray());
            setNode["display_nonzero_pct"] = new JsonArray(acc.NonZero.Select(x => (JsonNode)Math.Round(100.0 * x / Math.Max(1, acc.Count[0, 0]), 4)).ToArray());
            setNode["last_nonzero_display_n_hist"] = new JsonArray(acc.LastNonZero.Select(x => (JsonNode)x).ToArray());
            Console.WriteLine($"{sets[si]} maxP by n: {string.Join(" ", acc.MaxExact.Take(12).Select(x => x.ToString("F3")))}  lastNonZero hist: {string.Join(" ", acc.LastNonZero.Take(12))}");
            for (var a = 0; a < ApproxNames.Length; a++)
            {
                var rows = new JsonArray();
                long allCount = 0, allMismatch = 0, allOver = 0;
                for (var n = 0; n < maxN; n++)
                {
                    var c = acc.Count[a, n];
                    long cum = 0; var p99 = 0.0; var p999 = 0.0;
                    for (var b = 0; b <= ErrBins; b++)
                    {
                        cum += acc.Hist[a, n, b];
                        if (p99 == 0 && cum >= 0.99 * c) p99 = (b + 1) * 1e-4;
                        if (p999 == 0 && cum >= 0.999 * c) { p999 = (b + 1) * 1e-4; break; }
                    }
                    allCount += c; allMismatch += acc.Mismatch[a, n]; allOver += acc.Over5[a, n];
                    rows.Add(new JsonObject
                    {
                        ["n"] = n + 1,
                        ["mean_abs_err"] = Math.Round(acc.SumErr[a, n] / Math.Max(1, c), 6),
                        ["p99_abs_err_le"] = Math.Round(p99, 4), ["p999_abs_err_le"] = Math.Round(p999, 4),
                        ["max_abs_err"] = Math.Round(acc.MaxErr[a, n], 5),
                        ["err_ge_0.005_pct"] = Math.Round(100.0 * acc.Over5[a, n] / Math.Max(1, c), 4),
                        ["display_mismatch_pct"] = Math.Round(100.0 * acc.Mismatch[a, n] / Math.Max(1, c), 4),
                    });
                }
                setNode[ApproxNames[a]] = new JsonObject
                {
                    ["display_mismatch_pct_all_n"] = Math.Round(100.0 * allMismatch / Math.Max(1, allCount), 4),
                    ["err_ge_0.005_pct_all_n"] = Math.Round(100.0 * allOver / Math.Max(1, allCount), 4),
                    ["by_n"] = rows,
                };
                Console.WriteLine($"{sets[si]} {ApproxNames[a]}: mismatch(all n)={100.0 * allMismatch / Math.Max(1, allCount):F3}% " +
                    string.Join(" ", Enumerable.Range(0, Math.Min(6, maxN)).Select(n => $"n{n + 1}:{100.0 * acc.Mismatch[a, n] / Math.Max(1, acc.Count[a, n]):F2}%/{acc.MaxErr[a, n]:F3}")));
            }
            result[sets[si]] = setNode;
        }
        File.WriteAllText(outPath, result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine("done");
    }
}
