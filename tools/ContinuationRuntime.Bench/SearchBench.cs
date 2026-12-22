using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Bench;

/// <summary>
/// search &lt;starts.bin&gt; &lt;out.json&gt; --model &lt;dir&gt; --configs "b16d3,b8d4i,m4,g" [--ref b64d5] [--threads 4] [--bags 1] [--every 1]
/// Values and times of several searches against one large beam, on the evaluation starts (benchmarks/queue_look_reference.py starts).
/// bBdD = beam, mB = one exact backup below the best children (B per P_n at a time), g = best child by the net; suffix i = int8,
/// f = fp32 (default), sN = the small net of the folder ranks and the large one values N leaves per P_n, z = a beam that dies keeps its last value. --bags 1: all bag remainders that fit the NEXT pieces.
/// --truth exact-fullboard-truth-v3.json: also the error against the solved values of real boards (docs/EXACT_FULLBOARD_20261222.md).
/// The reference values are kept next to the output file. real = weighted with the replay population, high = tall pool boards.
/// </summary>
internal static class SearchBench
{
    private sealed record Start(ContinuationRootRequest Request, int Group, double Weight);

    public static int Run(string[] args)
    {
        string Text(string name, string d) => Array.IndexOf(args, name) is >= 0 and var i ? args[i + 1] : d;
        var threads = int.Parse(Text("--threads", "4"));
        var allBags = Text("--bags", "0") == "1";
        var model = ContinuationQueueModel.Load(Text("--model", ""));
        var small = Directory.Exists(Path.Combine(Text("--model", ""), "small")) ? ContinuationQueueModel.Load(Path.Combine(Text("--model", ""), "small")) : null;
        var starts = Read(args[1], allBags).Where((_, i) => i % int.Parse(Text("--every", "1")) == 0).ToList();
        var reference = Text("--ref", "b64d5");
        var cache = $"{args[2]}.{model.ModelId}-{reference}-{(allBags ? "bags" : "known")}-{starts.Count}.f32";
        float[] expected;
        if (File.Exists(cache)) expected = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(cache)).ToArray();
        else
        {
            expected = Values(new ContinuationQueueRootSearch(model, null, reference.Contains('s') ? small : null), starts, Options(reference, threads), out var t);
            Console.WriteLine($"reference {reference}: {Quantiles(t.Select(x => x.Ms))} ms");
            File.WriteAllBytes(cache, MemoryMarshal.AsBytes(expected.AsSpan()).ToArray());
        }
        var result = new JsonObject { ["model"] = model.ModelId, ["reference"] = reference, ["threads"] = threads, ["all_bags"] = allBags, ["states"] = starts.Count };
        foreach (var config in Text("--configs", "b16d3").Split(','))
        {
            var search = new ContinuationQueueRootSearch(model, null, config.Contains('s') ? small : null);
            var options = Options(config, threads);
            Values(search, starts.Where((_, i) => i % 11 == 0).ToList(), options, out _);
            var v = Values(search, starts, options, out var runs);
            var row = new JsonObject { ["ms"] = Quantiles(runs.Select(x => x.Ms)), ["evals"] = Quantiles(runs.Select(x => (double)x.Evals)) };
            foreach (var (name, group) in new[] { ("real", 0), ("high", 1), ("easy", 2) })
            {
                var (sum, abs, signed, over) = (0.0, new double[5], new double[5], 0.0);
                for (var i = 0; i < starts.Count; i++)
                {
                    if (starts[i].Group != group) continue;
                    var w = starts[i].Weight;
                    sum += w;
                    for (var n = 0; n < 5; n++)
                    {
                        var d = (double)v[i * 5 + n] - expected[i * 5 + n];
                        abs[n] += w * Math.Abs(d);
                        signed[n] += w * d;
                        if (Math.Abs(d) > 0.02) over += w / 5;
                    }
                }
                row[name] = new JsonObject
                {
                    ["abs"] = Json(abs.Select(x => x / sum)), ["abs_mean"] = Math.Round(abs.Sum() / 5 / sum, 5),
                    ["signed"] = Json(signed.Select(x => x / sum)), ["over_0.02"] = Math.Round(over / sum, 4),
                };
            }
            if (Text("--truth", "") is { Length: > 0 } truth) row["truth"] = Truth(search, options, truth);
            Console.WriteLine($"{config,-9} ms {row["ms"]!["p50"],6} / {row["ms"]!["p95"],6} / {row["ms"]!["p99"],6}  evals {row["evals"]!["p50"],6} / {row["evals"]!["p95"],6}  " +
                string.Join("  ", new[] { "real", "high", "easy" }.Select(g => $"{g} |d| {row[g]!["abs_mean"]} bias {row[g]!["signed"]!.ToJsonString()} >0.02 {row[g]!["over_0.02"]}")) + (row["truth"] is { } x ? $"  truth {x.ToJsonString()}" : ""));
            result[config] = row;
            File.WriteAllText(args[2], result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        }
        return 0;
    }

    /// <summary>Mean |error| of P_1..P_5 over the states whose value is solved; "between": only values strictly between 0 and 1.</summary>
    private static JsonObject Truth(ContinuationQueueRootSearch search, ContinuationSearchOptions options, string path)
    {
        using var json = JsonDocument.Parse(File.ReadAllText(path));
        var (sum, count, sumBetween, countBetween) = (new double[5], new int[5], new double[5], new int[5]);
        foreach (var e in json.RootElement.GetProperty("states").EnumerateArray())
        {
            int[] Ints(string name) => e.GetProperty(name).EnumerateArray().Select(v => v.GetInt32()).ToArray();
            var rows = new ushort[40];
            var r = Ints("rows");
            for (var y = 0; y < r.Length; y++) rows[y] = (ushort)r[y];
            var w = Ints("w");
            var bag = e.GetProperty("bag").GetInt32();
            for (var i = w.Length - 1; i >= 1; i--) bag = (bag == 127 ? 0 : bag) | 1 << w[i]; // back to the set before the first NEXT piece
            var v = search.Evaluate(new ContinuationRootRequest(rows, w[0], e.GetProperty("hold").GetInt32(), false, w[1..], [bag]), options, CancellationToken.None).Mean;
            for (var n = 1; n <= 5; n++)
            {
                var (lo, hi) = (e.GetProperty("lo")[n - 1].GetDouble(), e.GetProperty("hi")[n - 1].GetDouble());
                if (hi - lo > 1e-4) continue;
                var d = Math.Abs(v[n] - lo);
                sum[n - 1] += d;
                count[n - 1]++;
                if (lo is > 0.001 and < 0.999) { sumBetween[n - 1] += d; countBetween[n - 1]++; }
            }
        }
        return new JsonObject
        {
            ["abs"] = Json(sum.Zip(count, (a, b) => a / Math.Max(b, 1))), ["states"] = new JsonArray(count.Select(c => (JsonNode)c).ToArray()),
            ["abs_between"] = Json(sumBetween.Zip(countBetween, (a, b) => a / Math.Max(b, 1))), ["states_between"] = new JsonArray(countBetween.Select(c => (JsonNode)c).ToArray()),
        };
    }

    private static JsonArray Json(IEnumerable<double> v) => new(v.Select(x => (JsonNode)Math.Round(x, 4)).ToArray());

    private static JsonObject Quantiles(IEnumerable<double> values)
    {
        var x = values.Order().ToArray();
        double Q(double q) => Math.Round(x[(int)(q * (x.Length - 1) + 0.5)], 1);
        return new JsonObject { ["p50"] = Q(0.5), ["p95"] = Q(0.95), ["p99"] = Q(0.99), ["max"] = Q(1) };
    }

    internal static ContinuationSearchOptions Options(string config, int threads)
    {
        var m = System.Text.RegularExpressions.Regex.Match(config, "^(?:b([0-9]+)d([0-5])|m([0-9]+)|g)([if]?)(?:s([0-9]+))?(z?)$");
        if (!m.Success) throw new ArgumentException(config);
        var precision = m.Groups[4].Value == "i" ? ContinuationNetPrecision.Int8 : ContinuationNetPrecision.Fp32;
        var o = new ContinuationSearchOptions(Depth: 0, Threads: threads, Precision: precision, ValueDefinition:
            m.Groups[6].Value == "z" ? ContinuationRootValueDefinition.DeepestLiveLevel : ContinuationRootValueDefinition.DeadEndIsZero);
        if (m.Groups[5].Success) o = o with { Leaves = int.Parse(m.Groups[5].Value) };
        return m.Groups[1].Success ? o with { Method = ContinuationQueueMethod.Beam, Beam = int.Parse(m.Groups[1].Value), Depth = int.Parse(m.Groups[2].Value) }
            : m.Groups[3].Success ? o with { Beam = int.Parse(m.Groups[3].Value), Depth = 1 } : o;
    }

    private static float[] Values(ContinuationQueueRootSearch search, List<Start> starts, ContinuationSearchOptions options, out List<(double Ms, long Evals)> runs)
    {
        runs = [];
        var v = new List<float>();
        foreach (var s in starts)
        {
            var r = search.Evaluate(s.Request, options, CancellationToken.None);
            v.AddRange(r.Mean.ToArray());
            runs.Add((r.Elapsed.TotalMilliseconds, r.NetEvaluations));
        }
        return v.ToArray();
    }

    private static List<Start> Read(string path, bool allBags)
    {
        const int size = 54;
        var d = File.ReadAllBytes(path);
        var list = new List<Start>();
        for (var o = 0; o < d.Length; o += size)
        {
            var rows = new ushort[40];
            for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(d, o + 2 * y);
            var current = (int)d[o + 43];
            var next = Enumerable.Range(44, 5).Select(j => (int)d[o + j]).ToArray();
            var bags = allBags ? Enumerable.Range(1, 127).Where(b => ContinuationRootRequest.IsConsistent(b, next)).ToArray()
                : [ContinuationRootRequest.RemainingBagFromE1Bag0(BitConverter.ToInt16(d, o + 41), current)];
            list.Add(new Start(new ContinuationRootRequest(rows, current, (sbyte)d[o + 40], false, next, bags), d[o + 49], BitConverter.ToSingle(d, o + 50)));
        }
        return list;
    }
}
