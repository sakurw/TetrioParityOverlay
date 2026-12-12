// Error of handling the rows a D=1 node does not know as a chance branch (research doc §9).
// For each event (a real T-spin placement from a test-split replay segment) the successor value is
// computed on the true board and on completions of the hidden rows: chain samples (chance model),
// "the shaft continues" and "far hole" deterministic completions. The value function is the pilot DP
// (surface + one roof, B<=7), used as a surrogate: only events whose true successor lies inside the
// pilot range are scored; completions leaving the range count as 0 (a dead end, as in the DP).
using System.Text.Json;
using System.Text.Json.Nodes;

internal static partial class Pilot
{
    public static void ChanceEval(string transPath, string eventsPath, string outPath, int threads)
    {
        var g = Load(transPath);
        const int maxN = 3;
        var layers = Solve(g, maxN, 1, threads);

        double Value(ushort[] rows, int[][] tcells, int n, out bool valid, out bool inRange)
        {
            valid = true; inRange = false;
            var after = (ushort[])rows.Clone();
            foreach (var c in tcells)
            {
                if ((after[c[1]] >> c[0] & 1) != 0) { valid = false; return 0; }
                after[c[1]] |= (ushort)(1 << c[0]);
            }
            var kept = after.Where(r => r != 0x3FF).ToList();
            while (kept.Count < 40) kept.Add(0);
            var arr = kept.Take(40).ToArray();
            var key = Abstract(arr, out var min);
            if (!g.Index.TryGetValue(key, out var s) || min >= Heights) return 0;
            inRange = true;
            return layers[n][Idx(s, min, 0)];
        }

        ushort[] Rows(JsonNode node) => node.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 44)).Take(40).ToArray();

        string[] groups = ["node_exact", "not_node_exact", "not_node_exact_hidden_multi_hole"];
        string[] methods = ["chance", "rep_shaft", "rep_far"];
        var sumErr = new double[groups.Length, methods.Length, maxN + 1];
        var sumBias = new double[groups.Length, methods.Length, maxN + 1];
        var mismatch = new long[groups.Length, methods.Length, maxN + 1];
        var over5 = new long[groups.Length, methods.Length, maxN + 1];
        var count = new long[groups.Length];
        var sumTrue = new double[groups.Length, maxN + 1];
        long events = 0, outOfRange = 0, invalidSamples = 0, totalSamples = 0;
        foreach (var line in File.ReadLines(eventsPath))
        {
            var ev = JsonNode.Parse(line)!;
            events++;
            var tcells = ev["t"]!.AsArray().Select(c => c!.AsArray().Select(v => v!.GetValue<int>()).ToArray()).ToArray();
            var truth = Rows(ev["rows"]!);
            Value(truth, tcells, 1, out _, out var trueIn);
            if (!trueIn) { outOfRange++; continue; }
            var nodeExact = ev["node_exact"]!.GetValue<bool>();
            var multi = ev["hidden_multi_hole"]!.GetValue<bool>();
            var gi = nodeExact ? 0 : 1;
            var samples = ev["samples"]!.AsArray().Select(s => Rows(s!)).ToArray();
            var reps = new[] { Rows(ev["rep_shaft"]!), Rows(ev["rep_far"]!) };
            foreach (var group in multi && !nodeExact ? new[] { gi, 2 } : new[] { gi })
            {
                count[group]++;
                for (var n = 1; n <= maxN; n++)
                {
                    var t = Value(truth, tcells, n, out _, out _);
                    sumTrue[group, n] += t;
                    double sum = 0; var valid = 0;
                    foreach (var sample in samples)
                    {
                        var v = Value(sample, tcells, n, out var ok, out _);
                        if (n == 1 && group == gi) { totalSamples++; if (!ok) invalidSamples++; }
                        if (!ok) continue;
                        sum += v; valid++;
                    }
                    var est = new double[] { valid > 0 ? sum / valid : 0, Value(reps[0], tcells, n, out _, out _), Value(reps[1], tcells, n, out _, out _) };
                    for (var m = 0; m < methods.Length; m++)
                    {
                        var err = est[m] - t;
                        sumErr[group, m, n] += Math.Abs(err);
                        sumBias[group, m, n] += err;
                        if (Math.Abs(err) >= 0.005) over5[group, m, n]++;
                        if (Math.Round(est[m] * 100, MidpointRounding.AwayFromZero) != Math.Round(t * 100, MidpointRounding.AwayFromZero)) mismatch[group, m, n]++;
                    }
                }
            }
        }
        var result = new JsonObject
        {
            ["events"] = events, ["true_successor_outside_pilot_range"] = outOfRange,
            ["chance_samples_invalid_pct"] = Math.Round(100.0 * invalidSamples / Math.Max(1, totalSamples), 2),
            ["value_function"] = "pilot v3 DP (surface + one roof, B<=7, i.i.d. pieces), surrogate",
        };
        for (var gIdx = 0; gIdx < groups.Length; gIdx++)
        {
            var node = new JsonObject { ["events"] = count[gIdx] };
            for (var n = 1; n <= maxN; n++) node[$"mean_true_P{n}"] = Math.Round(sumTrue[gIdx, n] / Math.Max(1, count[gIdx]), 4);
            for (var m = 0; m < methods.Length; m++)
            {
                var mnode = new JsonObject();
                for (var n = 1; n <= maxN; n++)
                    mnode[$"P{n}"] = new JsonObject
                    {
                        ["mean_abs_err"] = Math.Round(sumErr[gIdx, m, n] / Math.Max(1, count[gIdx]), 4),
                        ["bias"] = Math.Round(sumBias[gIdx, m, n] / Math.Max(1, count[gIdx]), 4),
                        ["err_ge_0.005_pct"] = Math.Round(100.0 * over5[gIdx, m, n] / Math.Max(1, count[gIdx]), 1),
                        ["display_mismatch_pct"] = Math.Round(100.0 * mismatch[gIdx, m, n] / Math.Max(1, count[gIdx]), 1),
                    };
                node[methods[m]] = mnode;
            }
            result[groups[gIdx]] = node;
        }
        File.WriteAllText(outPath, result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine(result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }
}
