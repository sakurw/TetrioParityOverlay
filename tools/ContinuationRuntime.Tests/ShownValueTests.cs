using System.Text.Json.Nodes;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Tests;

/// <summary>ContinuationShownValue. The values of the parts against Python: queue V3.</summary>
internal static class ShownValueTests
{
    private const string Row = "[0.089, 0.772, 0.496]";
    private static string Entry(string row = Row, int rows = 5, string more = "\"clip\": 0.001, \"beam\": 24, \"depth\": 5", string formula = ContinuationShownValue.Formula) =>
        $$"""{ "formula": "{{formula}}", {{more}}, "coefficients": [{{string.Join(", ", Enumerable.Repeat(row, rows))}}] }""";

    public static void Formula()
    {
        Assert.True(ContinuationShownValue.Parse(null) is null, "no entry");
        var mix = ContinuationShownValue.Parse(JsonNode.Parse(Entry()))!;
        static double Python(double v, double w) // combine of benchmarks/m6_fit.py
        {
            static double L(double x) { x = Math.Min(Math.Max(x, 1e-3), 1 - 1e-3); return Math.Log(x / (1 - x)); }
            return v <= 1e-3 ? 0 : 1 / (1 + Math.Exp(-(0.089 + 0.772 * L(v) + 0.496 * L(w))));
        }
        foreach (var v in new[] { 0, 1e-4, 1e-3, 0.0011, 0.03, 0.5, 0.97, 0.9995, 0.9999999 })
            foreach (var w in new[] { 0, 0.02, 0.5, 0.9, 1 })
                for (var n = 1; n <= 5; n++) Assert.True(Math.Abs(mix.Mix(n, v, w) - Python(v, w)) < 1e-12, $"{v} {w}: {mix.Mix(n, v, w)}");
        Assert.True(mix.Mix(3, 1, 0.2) == 1 && mix.Mix(3, 0, 1) == 0, "a line that was found, and no line at all");
        var own = ContinuationShownValue.Parse(JsonNode.Parse(Entry().Replace(Row + "] }", "[0, 1, 0]] }")))!;
        Assert.True(Math.Abs(own.Mix(5, 0.37, 0.9) - 0.37) < 1e-12 && Math.Abs(own.Mix(4, 0.37, 0.9) - 0.37) > 0.1, "every P_n has its own numbers");
        foreach (var bad in new[] { Entry(rows: 4), Entry("[1, 2]"), Entry("[0, -1, 1]"), Entry(formula: "other"), Entry(more: "\"clip\": 0.001, \"beam\": 24"), Entry(more: "\"clip\": 0, \"beam\": 24, \"depth\": 5"), Entry("[\"a\", 1, 1]"), "[]" })
            Assert.Throws<InvalidDataException>(() => ContinuationShownValue.Parse(JsonNode.Parse(bad)), bad);
    }

    private static string With(string model, string entry, string name)
    {
        var to = Path.Combine(Path.GetTempPath(), $"shown-value-{Environment.ProcessId}-{name}");
        foreach (var f in Directory.GetFiles(model, "*", SearchOption.AllDirectories))
        {
            var target = Path.Combine(to, Path.GetRelativePath(model, f));
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            File.Copy(f, target, true);
        }
        var j = JsonNode.Parse(File.ReadAllText(Path.Combine(to, "model.json")))!;
        j["shownValue"] = JsonNode.Parse(entry);
        File.WriteAllText(Path.Combine(to, "model.json"), j.ToJsonString());
        return to;
    }

    public static void InTheSearch(string model, string starts)
    {
        var folders = new List<string>();
        try
        {
            string Make(string entry, string name) { var f = With(model, entry, name); folders.Add(f); return f; }
            var plain = ContinuationQueueRootSearch.Load(model);
            var mixed = ContinuationQueueRootSearch.Load(Make(Entry(), "mix"));
            var same = ContinuationQueueRootSearch.Load(Make(Entry("[0, 1, 0]", more: "\"clip\": 1e-9, \"beam\": 24, \"depth\": 5"), "same"));
            var child = ContinuationQueueRootSearch.Load(Make(Entry("[0, 0, 1]", more: "\"clip\": 1e-9, \"beam\": 24, \"depth\": 5"), "child"));
            var none = CancellationToken.None;
            var o = plain.DisplayFor(1) with { Threads = 2, BudgetMilliseconds = 0, RootMonotone = ContinuationMonotone.None };
            var shown = plain.DisplayFor(1) with { Threads = 2, BudgetMilliseconds = 60_000 };
            var (changed, extra, max) = (0, 0L, 0.0);
            foreach (var s in GoldenTests.ReadStarts(starts).Where((_, i) => i % 25 == 0))
            {
                var r = GoldenTests.ToRequest(s);
                var (a, b, c, m) = (plain.Evaluate(r, o, none), same.Evaluate(r, o, none), child.Evaluate(r, o, none), mixed.Evaluate(r, o, none));
                for (var n = 1; n <= 5; n++)
                {
                    Assert.True(Math.Abs(a.Mean[n] - b.Mean[n]) <= 1e-6, $"weight 1 on the search maximum: P{n} {a.Mean[n]} {b.Mean[n]}");
                    // the parts put together outside give what the search gives
                    var expected = mixed.Manifest.ShownValue!.Mix(n, a.Mean[n], c.Mean[n]);
                    max = Math.Max(max, Math.Abs(expected - m.Mean[n]));
                    if (Math.Abs(m.Mean[n] - a.Mean[n]) > 1e-3) changed++;
                }
                extra = Math.Max(extra, m.NetEvaluations - a.NetEvaluations);
                Assert.True(mixed.Evaluate(r, o with { Mix = false }, none).Mean == a.Mean && plain.Evaluate(r, o, none).Mean == a.Mean, "switched off = as without the entry");
                Assert.True(mixed.Evaluate(r, o with { Beam = 16 }, none).Mean == plain.Evaluate(r, o with { Beam = 16 }, none).Mean, "another search than the fitted one stays as it is");
                // the display: the steps before the last one are plain, the order of P_n holds, the same every time
                var (d, p) = (mixed.Evaluate(r, shown, none), plain.Evaluate(r, shown, none));
                Assert.True(d.Steps.Count == p.Steps.Count && d.Steps.SkipLast(1).SequenceEqual(p.Steps.SkipLast(1)) && d.Mean == mixed.Evaluate(r, shown with { Threads = 4 }, none).Mean, "steps");
                for (var n = 1; n < 5; n++) Assert.True(d.Mean[n] >= d.Mean[n + 1], "P_n increases");
                // several bags = one by one
                var bags = Enumerable.Range(1, 127).Where(h => ContinuationRootRequest.IsConsistent(h, r.Next)).Take(3).ToArray();
                var many = mixed.Evaluate(r with { RemainingBagHypotheses = bags }, o, none).Mean;
                var single = bags.Select(h => mixed.Evaluate(r with { RemainingBagHypotheses = [h] }, o, none).Mean).ToArray();
                for (var n = 1; n <= 5; n++) Assert.True(Math.Abs(many[n] - single.Average(v => (double)v[n])) <= 1e-6, $"bags, P{n}");
                mixed.Evaluate(r with { Next = r.Next.Take(3).ToArray() }, shown, none);
            }
            Program.Info($"{changed} values changed; at most {extra} more evaluations of the large net; parts put together: max|diff|={max:E1}");
            Assert.True(changed > 20 && extra <= 5 && max <= 1e-6, "mix in the search");
            var full = new ushort[40];
            for (var y = 0; y < 20; y++) full[y] = (ushort)(0x3FF & ~(1 << (y % 2 == 0 ? 0 : 9)));
            var dead = mixed.Evaluate(GoldenTests.ToRequest(GoldenTests.ReadStarts(starts)[0]) with { Rows = full, HoldUsed = true }, shown, none);
            Assert.True(dead.IsDeadEnd && dead.Mean.ToArray().All(v => v == 0), "no placement stays 0");
        }
        finally { foreach (var f in folders) if (Directory.Exists(f)) Directory.Delete(f, true); }
    }

    /// <summary>"wide": the last step runs for the positions of the rule only, gives what a search of that width gives, and a result without it is complete.</summary>
    public static void WideStep(string model, string starts)
    {
        const string Rule = "\"wide\": { \"beam\": 40, \"least_height\": 4, \"low\": 0.05, \"high\": 0.95, \"coefficients\": [[0.1, 0.9, 0.3], [0.1, 0.9, 0.3], [0.1, 0.9, 0.3], [0.1, 0.9, 0.3], [0.1, 0.9, 0.3]] }";
        static string Full(string rule) => Entry(more: "\"clip\": 0.001, \"beam\": 24, \"depth\": 5, " + rule);
        foreach (var bad in new[] { Rule.Replace("40", "24"), Rule.Replace("0.95", "0.01"), Rule.Replace("\"low\": 0.05, ", ""), Rule.Replace("[0.1, 0.9, 0.3]] }", "[0.1]] }") })
            Assert.Throws<InvalidDataException>(() => ContinuationShownValue.Parse(JsonNode.Parse(Full(bad))), bad);
        ContinuationShownValue P(string e) => ContinuationShownValue.Parse(JsonNode.Parse(e))!;
        Assert.True(ContinuationShownValue.Same(P(Full(Rule)), P(Full(Rule))) && !ContinuationShownValue.Same(P(Full(Rule)), P(Entry())) && !ContinuationShownValue.Same(P(Full(Rule)), P(Full(Rule.Replace("0.9,", "0.8,"))))
            && !ContinuationShownValue.Same(P(Full(Rule)), P(Full(Rule.Replace("least_height\": 4", "least_height\": 5")))), "same numbers");
        var folders = new List<string>();
        try
        {
            string Make(string entry, string name) { var f = With(model, entry, name); folders.Add(f); return f; }
            var (narrow, wide) = (ContinuationQueueRootSearch.Load(Make(Entry(), "narrow")), ContinuationQueueRootSearch.Load(Make(Full(Rule), "wide")));
            // the same numbers as an ordinary mix for that width
            var alone = ContinuationQueueRootSearch.Load(Make(Entry("[0.1, 0.9, 0.3]", more: "\"clip\": 0.001, \"beam\": 40, \"depth\": 5"), "alone"));
            var none = CancellationToken.None;
            var o = wide.DisplayFor(1) with { Threads = 2, BudgetMilliseconds = 60_000 };
            Assert.True(o.WidestBeam == 40 && narrow.DisplayFor(1).WidestBeam == 0 && wide.DisplayFor(2).WidestBeam == 0, "display settings");
            var (widened, left, far) = (0, 0, 0.0);
            foreach (var s in GoldenTests.ReadStarts(starts).Where((_, i) => i % 7 == 0))
            {
                var r = GoldenTests.ToRequest(s);
                var (a, b) = (narrow.Evaluate(r, o with { WidestBeam = 0 }, none), wide.Evaluate(r, o, none));
                if (b.IsDeadEnd) continue;
                var lowest = Enumerable.Range(0, 10).Min(x => Enumerable.Range(0, 20).Where(y => (r.Rows[y] >> x & 1) != 0).Select(y => y + 1).DefaultIfEmpty(0).Max());
                var needed = lowest >= 4 && Enumerable.Range(1, 5).Any(n => a.Mean[n] > 0.05 && a.Mean[n] < 0.95);
                Assert.True(!b.IsCut && b.Beam == (needed ? 40 : 24) && b.Steps.Count == a.Steps.Count + (needed ? 1 : 0), $"rule: {b.Beam}, lowest column {lowest}");
                if (!needed) { left++; Assert.True(b.Mean == a.Mean, "without the step nothing changes"); continue; }
                widened++;
                Assert.True(b.Steps[^2].Mean == a.Mean, "the step before");
                var other = alone.Evaluate(r, o with { Beam = 40, WidestBeam = 0, BudgetMilliseconds = 0 }, none);
                far = Math.Max(far, Enumerable.Range(1, 5).Max(n => Math.Abs((double)b.Mean[n] - other.Mean[n])));
                // time for a part only: the result of the step before is complete, that of the small beam is not
                var late = wide.Evaluate(r, o with { BudgetMilliseconds = 6 }, none);
                Assert.True(late.IsCut == (late.DepthUsed < 5), $"mark {late.Beam}");
            }
            Program.Info($"{widened} positions with the wide step, {left} without; against a plain search of that width max|diff|={far:E1}");
            Assert.True(widened > 5 && left > 5 && far <= 1e-6, "both kinds, same values");
        }
        finally { foreach (var f in folders) if (Directory.Exists(f)) Directory.Delete(f, true); }
    }

    /// <summary>
    /// blend-vectors of the trainer (benchmarks/m6_fit.py shown_parts, combine) for m6-avg-9-10-11. The formula exactly; with that net at hand also the
    /// parts from the search. Python used bfloat16, so its parts are off by up to about 0.01.
    /// </summary>
    public static void MatchesPython(string fixture, string? model)
    {
        var j = JsonNode.Parse(File.ReadAllText(fixture))!;
        double[] D(JsonNode? n) => n!.AsArray().Select(v => (double)v!).ToArray();
        var row = "[" + string.Join(", ", D(j["coefficients"]).Select(v => v.ToString("R", System.Globalization.CultureInfo.InvariantCulture))) + "]";
        var mix = ContinuationShownValue.Parse(JsonNode.Parse(Entry(row)))!;
        var cases = j["cases"]!.AsArray();
        var (worst, certain) = (0.0, 0);
        foreach (var c in cases)
            for (var n = 1; n <= 5; n++)
            {
                var (v, w, e) = (D(c!["max"])[n - 1], D(c["child"])[n - 1], D(c["blend"])[n - 1]);
                if (v >= 1) { certain++; Assert.True(mix.Mix(n, v, w) == 1 && e > 0.96, $"{v} {w} {e}"); continue; } // kept at 1 here, see Mix
                worst = Math.Max(worst, Math.Abs(mix.Mix(n, v, w) - e));
            }
        Program.Info($"{cases.Count} positions, formula max|diff|={worst:E1}, {certain} values with a maximum of 1");
        Assert.True(cases.Count == 200 && worst < 1e-6, $"formula: {worst:E2}");
        if (model is null || !Directory.Exists(model) || ContinuationQueueModel.Load(model, buildInt8: false).ModelId != "m6-avg-9-10-11") { Program.Info("the net of the vectors was not found: its search was not compared"); return; }
        var search = new ContinuationQueueRootSearch(ContinuationQueueModel.Load(model), null, ContinuationQueueModel.Load(Path.Combine(model, "small"))) { ShownValue = mix, NetMonotone = ContinuationMonotone.None };
        var o = search.DisplayFor(1) with { BudgetMilliseconds = 0, Precision = ContinuationNetPrecision.Fp32, RootMonotone = ContinuationMonotone.None };
        var (plain, mixed) = (new List<double>(), new List<double>());
        foreach (var c in cases)
        {
            var rows = new ushort[40];
            D(c!["rows"]).Select(v => (ushort)v).ToArray().CopyTo(rows, 0);
            var p = D(c["pieces"]).Select(v => (int)v).ToArray();
            var request = new ContinuationRootRequest(rows, p[0], (int)c["hold"]!, false, p[1..], [ContinuationRootRequest.RemainingBagFromE1Bag0((int)c["bag"]!, p[0])]);
            var (a, b) = (search.Evaluate(request, o with { Mix = false }, CancellationToken.None).Mean, search.Evaluate(request, o, CancellationToken.None).Mean);
            for (var n = 1; n <= 5; n++)
            {
                plain.Add(Math.Abs(a[n] - D(c["max"])[n - 1]));
                mixed.Add(Math.Abs(b[n] - D(c["blend"])[n - 1]));
            }
        }
        double Q(List<double> x, double q) => x.Order().ElementAt((int)(q * (x.Count - 1)));
        Program.Info($"search of {search.ModelId} vs Python (bfloat16): maximum median {Q(plain, 0.5):E1} p95 {Q(plain, 0.95):F4} max {plain.Max():F3}; mixed median {Q(mixed, 0.5):E1} p95 {Q(mixed, 0.95):F4} max {mixed.Max():F3}");
        Assert.True(Q(plain, 0.95) < 0.015 && Q(mixed, 0.95) < 0.02, "the search differs from Python");
    }
}
