// pilot-mc: pilot-dp's Monte Carlo validation (SolveAndValidate / Play in Pilot.cs) with a selectable state
// abstraction, so graphs built with AbstractFull (pilot5-trans.bin, PilotTransFull.cs) are mapped the same way
// they were built. "abstract" reproduces pilot-dp's mapping (pilot4-trans.bin). Same DP (Solve, iid pieces,
// hold T-or-not), same greedy policy, same per-board seeds as pilot-dp; P_n validated for n = 1..maxN, with
// 95% confidence intervals (pooled Wilson over all games, and board-clustered normal).
//
// Command
//   pilot-mc <trans.bin> <boards.jsonl> <out.json> <full|abstract> <maxN> <boards> <games> <threads>
//     mc            : real replay start board, unrestricted moves (children valued by the DP, 0 off-model)
//     mc_rep        : representative start board of the same state, unrestricted moves
//     mc_rep_exact  : representative start board, only moves whose child is exactly a model state
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using TetrioParity.Core.Gameplay;

internal static partial class Pilot
{
    public static void McValidate(string transPath, string boardsPath, string outPath, bool full, int maxN,
        int boardsLimit, int games, int threads)
    {
        if (!UseFast) throw new ArgumentException("pilot-mc requires --fast (FastReach move generation)");
        var clock = Stopwatch.StartNew();
        Func<ushort[], (long Key, int Min)> abs = full
            ? rows => (AbstractFull(rows, out var m), m)
            : rows => (Abstract(rows, out var m), m);
        var g = Load(transPath);
        Console.WriteLine($"loaded shapes={g.Shapes.Length} transitions={g.Next.Length} abstraction={(full ? "AbstractFull" : "Abstract")} generator={(UseFast ? "FastReach" : "Core")} ({clock.Elapsed.TotalSeconds:F0}s)");
        var layers = Solve(g, maxN, 1, threads);
        for (var n = 1; n <= maxN; n++) Console.WriteLine($"P{n} all-values mean={layers[n].Average(v => (double)v):F5}");
        Console.WriteLine($"dp done {clock.Elapsed.TotalSeconds:F0}s");

        var starts = new List<(int Bid, ushort[] Rows, int Shape, int H, ushort[] Rep)>();
        var inRange = 0; var seen = 0; var repMismatch = 0;
        foreach (var line in File.ReadLines(boardsPath))
        {
            var item = JsonNode.Parse(line)!;
            if (item["split"]!.GetValue<string>() != "test") continue;
            seen++;
            var rows = item["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            var (key, min) = abs(rows);
            if (!g.Index.TryGetValue(key, out var shape) || min >= Heights) continue;
            inRange++;
            if (starts.Count >= boardsLimit) continue;
            // the representative board must map back to the start state (as bag-mc's random starts); skip otherwise
            var rep = RepresentativeAt(g.Shapes[shape], min);
            var (rk, rm) = abs(rep);
            if (rk != g.Shapes[shape] || rm != min || !IsExact(rep, rk, rm)) { repMismatch++; continue; }
            starts.Add((item["bid"]!.GetValue<int>(), rows, shape, min, rep));
        }
        Console.WriteLine($"test boards={seen} inRange={inRange} repMismatchSkipped={repMismatch} validated={starts.Count} games/board/variant={games}");

        var results = new ConcurrentBag<JsonObject>();
        Parallel.ForEach(starts, new ParallelOptions { MaxDegreeOfParallelism = threads }, start =>
        {
            var row = new JsonObject { ["bid"] = start.Bid, ["H"] = start.H };
            var rep = start.Rep;
            for (var n = 1; n <= maxN; n++)
            {
                var rng = new Random(start.Bid * 31 + n);
                int Count(ushort[] board, bool exactOnly)
                {
                    var s = 0;
                    for (var game = 0; game < games; game++) if (PlayWith(g, layers, board, n, rng, abs, exactOnly)) s++;
                    return s;
                }
                row[$"P{n}_dp"] = (double)layers[n][Idx(start.Shape, start.H, 0)];
                row[$"P{n}_mc"] = Count(start.Rows, false);
                row[$"P{n}_mc_rep"] = Count(rep, false);
                row[$"P{n}_mc_rep_exact"] = Count(rep, true);
            }
            results.Add(row);
        });
        var list = results.OrderBy(r => r["bid"]!.GetValue<int>()).ToList();
        var summary = new JsonObject
        {
            ["trans"] = transPath, ["abstraction"] = full ? "AbstractFull" : "Abstract", ["generator"] = UseFast ? "FastReach" : "Core",
            ["shapes"] = g.Shapes.Length, ["transitions"] = g.Next.Length, ["test_boards"] = seen, ["test_boards_in_range"] = inRange,
            ["validated_boards"] = list.Count, ["rep_mismatch_skipped"] = repMismatch, ["games_per_board_per_variant"] = games,
        };
        for (var n = 1; n <= maxN; n++)
        {
            var dp = list.Select(r => r[$"P{n}_dp"]!.GetValue<double>()).ToArray();
            var o = new JsonObject { ["mean_dp"] = Math.Round(dp.Average(), 4) };
            var line = $"P{n}: dp={dp.Average():F4}";
            foreach (var v in new[] { "mc", "mc_rep", "mc_rep_exact" })
            {
                var wins = list.Select(r => r[$"P{n}_{v}"]!.GetValue<int>() / (double)games).ToArray();
                var total = list.Count * games;
                var k = wins.Sum() * games;
                var (lo, hi) = Wilson(k, total);
                var mean = wins.Average();
                var sd = Math.Sqrt(wins.Select(w => (w - mean) * (w - mean)).Sum() / Math.Max(1, wins.Length - 1));
                var half = 1.96 * sd / Math.Sqrt(wins.Length);
                var diff = dp.Zip(wins, (a, b) => b - a).ToArray();
                var dMean = diff.Average();
                var dSd = Math.Sqrt(diff.Select(d => (d - dMean) * (d - dMean)).Sum() / Math.Max(1, diff.Length - 1));
                var dHalf = 1.96 * dSd / Math.Sqrt(diff.Length);
                o[v] = new JsonObject
                {
                    ["rate"] = Math.Round(mean, 4), ["successes"] = (int)Math.Round(k), ["games"] = total,
                    ["wilson95"] = new JsonArray(Math.Round(lo, 4), Math.Round(hi, 4)),
                    ["board_cluster95"] = new JsonArray(Math.Round(mean - half, 4), Math.Round(mean + half, 4)),
                    ["mean_mc_minus_dp"] = Math.Round(dMean, 4), ["mean_mc_minus_dp_ci95_half"] = Math.Round(dHalf, 4),
                    ["mean_abs_diff"] = Math.Round(diff.Average(Math.Abs), 4),
                };
                line += $" | {v}={mean:F4} wilson[{lo:F4},{hi:F4}] cluster[{mean - half:F4},{mean + half:F4}] mc-dp={dMean:+0.0000;-0.0000}±{dHalf:F4}";
            }
            summary[$"P{n}"] = o;
            Console.WriteLine(line);
        }
        summary["boards"] = new JsonArray(list.Select(r => (JsonNode)r).ToArray());
        summary["total_seconds"] = clock.Elapsed.TotalSeconds;
        File.WriteAllText(outPath, summary.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"done {clock.Elapsed.TotalSeconds:F0}s");
    }

    private static (double Lo, double Hi) Wilson(double k, double n)
    {
        if (n <= 0) return (0, 0);
        const double z = 1.96;
        var p = k / n;
        var denom = 1 + z * z / n;
        var center = (p + z * z / (2 * n)) / denom;
        var half = z * Math.Sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom;
        return (center - half, center + half);
    }

    /// <summary>Play (Pilot.cs) with a selectable abstraction; identical otherwise (trace code removed).</summary>
    private static bool PlayWith(Graph g, float[][] layers, ushort[] start, int target, Random rng,
        Func<ushort[], (long Key, int Min)> abs, bool exactOnly)
    {
        var rows = (ushort[])start.Clone();
        var holdT = 0;
        var achieved = 0;
        for (var step = 0; step < 300; step++)
        {
            var p = rng.Next(7);
            var need = target - achieved;
            var bestValue = -1f;
            ushort[]? bestRows = null;
            var bestHold = holdT;
            var bestSpin = false;
            void Consider(int piece, int holdAfter)
            {
                foreach (var move in Moves(rows, null, piece, null!, null!))
                {
                    if (move.MaxY >= Ceiling) continue;
                    var spin = move.Kind != 0;
                    if (piece == TIndex && !spin) continue;
                    var remaining = need - (spin ? 1 : 0);
                    float value;
                    if (remaining <= 0)
                    {
                        if (exactOnly)
                        {
                            var (k0, m0) = abs(move.After);
                            if (!IsExact(move.After, k0, m0) || !g.Index.ContainsKey(k0)) continue;
                        }
                        value = 2f;
                    }
                    else
                    {
                        var (key, min) = abs(move.After);
                        if (exactOnly && (!IsExact(move.After, key, min) || !g.Index.ContainsKey(key))) continue;
                        value = g.Index.TryGetValue(key, out var s) && min < Heights ? layers[remaining][Idx(s, min, holdAfter)] : 0f;
                    }
                    if (value > bestValue) { bestValue = value; bestRows = move.After; bestHold = holdAfter; bestSpin = spin; }
                }
            }
            if (p != TIndex)
            {
                Consider(p, holdT);
                if (holdT == 1) Consider(TIndex, 0);
            }
            else
            {
                Consider(TIndex, holdT);
                if (holdT == 0)
                {
                    var (key, min) = abs(rows);
                    var value = g.Index.TryGetValue(key, out var s) && min < Heights ? layers[need][Idx(s, min, 1)] : 0f;
                    if (value > bestValue) { bestValue = value; bestRows = rows; bestHold = 1; bestSpin = false; }
                }
            }
            if (bestRows is null) return false;
            rows = bestRows;
            holdT = bestHold;
            if (bestSpin) achieved++;
            if (achieved >= target) return true;
        }
        return false;
    }
}
