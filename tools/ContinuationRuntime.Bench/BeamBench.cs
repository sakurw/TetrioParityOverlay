using System.Text.Json.Nodes;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Bench;

/// <summary>
/// beams: value lost and time saved by not valuing every root child (depth 1, 546 E1 starts), against all children in fp32.
/// Fixed beam: P_n over the best children for n only. Widening: the display search. Fewer children can only lower a value.
/// </summary>
internal static class BeamBench
{
    public static JsonObject Run(string repo, string modelDir, int threads)
    {
        var model = ContinuationQueueModel.Load(modelDir);
        var data = File.ReadAllBytes(Path.Combine(repo, "tools", "ContinuationRuntime.Tests", "Fixtures", "e1-states.bin"));
        var roots = new List<ContinuationRootRequest>();
        for (var at = 4; at < data.Length; at += 50)
        {
            var rows = new ushort[40];
            for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(data, at + 2 * y);
            int current = data[at + 43];
            roots.Add(new ContinuationRootRequest(rows, current, (sbyte)data[at + 40], false, Enumerable.Range(44, 5).Select(j => (int)data[at + j]).ToArray(),
                [ContinuationRootRequest.RemainingBagFromE1Bag0(BitConverter.ToInt16(data, at + 41), current)]));
        }
        float[]? reference = null;
        var result = new JsonObject { ["model"] = model.ModelId, ["threads"] = threads };
        foreach (var (beam, isFixed, slack, precision) in new[]
        {
            (100_000, true, 0f, ContinuationNetPrecision.Fp32), (8, true, 0f, ContinuationNetPrecision.Fp32), (8, false, 0f, ContinuationNetPrecision.Fp32),
            (3, false, 0f, ContinuationNetPrecision.Fp32), (4, false, 0f, ContinuationNetPrecision.Fp32), (4, false, 0.02f, ContinuationNetPrecision.Fp32),
            (4, false, 0.05f, ContinuationNetPrecision.Fp32), (4, false, 0f, ContinuationNetPrecision.Int8),
        })
        {
            var search = new ContinuationQueueRootSearch(model) { FixedBeam = isFixed, Slack = slack };
            var options = new ContinuationSearchOptions(Beam: beam, Depth: 1, Threads: threads, Precision: precision);
            foreach (var r in roots.Take(60)) search.Evaluate(r, options, CancellationToken.None);
            var values = new List<float>();
            var ms = new List<double>();
            var evals = new List<double>();
            foreach (var r in roots)
            {
                var v = search.Evaluate(r, options, CancellationToken.None);
                values.AddRange(v.Mean.ToArray());
                ms.Add(v.Elapsed.TotalMilliseconds);
                evals.Add(v.NetEvaluations);
            }
            reference ??= values.ToArray();
            var loss = reference.Zip(values, (a, b) => (double)a - b).ToArray();
            ms.Sort(); evals.Sort();
            double Q(List<double> x, double q) => Math.Round(x[(int)(q * (x.Count - 1) + 0.5)], 1);
            var row = new JsonObject
            {
                ["mean_loss"] = Math.Round(loss.Average(), 6), ["max_loss"] = Math.Round(loss.Max(), 4),
                ["same_2_decimals"] = Math.Round(reference.Zip(values, (a, b) => Math.Floor(a * 100.0 + 0.5) == Math.Floor(b * 100.0 + 0.5)).Average(x => x ? 1.0 : 0), 4),
                ["ms_p50"] = Q(ms, 0.5), ["ms_p95"] = Q(ms, 0.95), ["ms_p99"] = Q(ms, 0.99), ["evals_p50"] = Q(evals, 0.5), ["evals_p95"] = Q(evals, 0.95),
            };
            var name = (isFixed ? $"fixed beam {beam}" : $"widening by {beam}, slack {slack}") + $", {precision}";
            Console.WriteLine($"{name}: {row.ToJsonString()}");
            result[name] = row;
        }
        return result;
    }
}
