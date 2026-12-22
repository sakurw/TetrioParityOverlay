using System.Text.Json.Nodes;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Bench;

/// <summary>
/// join: time of the display search when the 7-bag position is not known yet. Every one of the 546 E1 starts with all bag
/// remainders that fit its 5 NEXT pieces (at most 8), in one call. Also the same with one known remainder.
/// The FNV hash covers every mean / min / max value, so two builds with the same hash give the same values.
/// </summary>
internal static class JoinBench
{
    public static JsonObject Run(string repo, string modelDir, int threads, int repeat)
    {
        var watch = System.Diagnostics.Stopwatch.StartNew();
        var model = ContinuationQueueModel.Load(modelDir);
        Console.WriteLine($"loaded in {watch.ElapsedMilliseconds} ms");
        var data = File.ReadAllBytes(Path.Combine(repo, "tools", "ContinuationRuntime.Tests", "Fixtures", "e1-states.bin"));
        var search = new ContinuationQueueRootSearch(model);
        var options = ContinuationQueueRootSearch.DisplayOptions with { Threads = threads };
        var result = new JsonObject { ["model"] = model.ModelId, ["threads"] = threads };
        foreach (var join in new[] { false, true })
        {
            var roots = new List<ContinuationRootRequest>();
            for (var at = 4; at < data.Length; at += 50)
            {
                var rows = new ushort[40];
                for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(data, at + 2 * y);
                int current = data[at + 43];
                var next = Enumerable.Range(44, 5).Select(j => (int)data[at + j]).ToArray();
                roots.Add(new ContinuationRootRequest(rows, current, (sbyte)data[at + 40], false, next, join
                    ? Enumerable.Range(1, 127).Where(b => ContinuationRootRequest.IsConsistent(b, next)).ToArray()
                    : [ContinuationRootRequest.RemainingBagFromE1Bag0(BitConverter.ToInt16(data, at + 41), current)]));
            }
            foreach (var r in roots.Take(60)) search.Evaluate(r, options, CancellationToken.None);
            var ms = new List<double>();
            var evals = new List<double>();
            var hash = 14695981039346656037UL;
            for (var k = 0; k < repeat; k++)
                foreach (var r in roots)
                {
                    var v = search.Evaluate(r, options, CancellationToken.None);
                    ms.Add(v.Elapsed.TotalMilliseconds);
                    evals.Add(v.NetEvaluations);
                    if (k == 0)
                        foreach (var x in new[] { v.Mean, v.Min, v.Max }.SelectMany(p => p.ToArray())) hash = (hash ^ BitConverter.SingleToUInt32Bits(x)) * 1099511628211UL;
                }
            ms.Sort(); evals.Sort();
            double Q(List<double> x, double q) => Math.Round(x[(int)(q * (x.Count - 1) + 0.5)], 1);
            var row = new JsonObject
            {
                ["bags_mean"] = Math.Round(roots.Average(r => r.RemainingBagHypotheses.Count), 2), ["hash"] = hash.ToString("X16"),
                ["ms_p50"] = Q(ms, 0.5), ["ms_p95"] = Q(ms, 0.95), ["ms_p99"] = Q(ms, 0.99), ["ms_max"] = Q(ms, 1),
                ["evals_p50"] = Q(evals, 0.5), ["evals_p95"] = Q(evals, 0.95), ["evals_max"] = Q(evals, 1),
            };
            Console.WriteLine($"{(join ? "all remainders" : "known bag")}: {row.ToJsonString()}");
            result[join ? "all remainders" : "known bag"] = row;
        }
        return result;
    }
}
