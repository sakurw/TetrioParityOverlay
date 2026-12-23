using System.Text.Json.Nodes;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Tests;

/// <summary>ContinuationValueShift: the shown value moved toward a stronger player. The function against Python; in the search with the proof.</summary>
internal static class ValueShiftTests
{
    private const string One = "[null, null, null, [[0.3, 0.39, 0.28, 0.16]], [[0.31, 0.4, 0.32, 0.24]]]";
    private static string Shift(string ranges, int least = 6) => $$"""{ "least_height": {{least}}, "split_height": 10, "ranges": {{ranges}} }""";
    private static string Entry(string? shift, string formula) => $$"""
        { "formula": "{{formula}}", "clip": 0.001, "beam": 24, "depth": 5, "coefficients": [[2, 0.3, 0], [1.5, 0.3, 0], [1, 0.3, 0], [0, 0.3, 0], [-1, 0.3, 0]]{{(shift is null ? "" : $", \"shift\": {shift}")}} }
        """;

    private static ContinuationShownValue Parse(string? shift, string? formula = null) =>
        ContinuationShownValue.Parse(JsonNode.Parse(Entry(shift, formula ?? (shift is null ? ContinuationShownValue.Formula : ContinuationShownValue.ShiftedFormula))))!;

    public static void Function(string fixture)
    {
        var j = JsonNode.Parse(File.ReadAllText(fixture))!;
        double[] D(JsonNode? n) => n!.AsArray().Select(v => (double)v!).ToArray();
        var (value, lowest, worst, moved) = (D(j["value"]), D(j["lowest"]), 0.0, 0);
        foreach (var c in j["cases"]!.AsArray())
        {
            var shift = Parse(Shift($"[null, null, null, null, {c!["ranges"]!.ToJsonString()}]")).Shift!;
            var expected = D(c["result"]);
            for (var i = 0; i < value.Length; i++)
            {
                var v = shift.At(5, value[i], (int)lowest[i]);
                worst = Math.Max(worst, Math.Abs(v - expected[i]));
                if (v > value[i]) moved++;
                Assert.True(shift.At(4, value[i], (int)lowest[i]) == value[i], "null: stays");
            }
            foreach (var h in new[] { 6, 9, 10, 20 })
                for (var k = 1; k < 5000; k++) Assert.True(shift.At(5, k / 5000.0, h) > shift.At(5, (k - 1) / 5000.0, h), $"order of two values at {k / 5000.0}");
        }
        Program.Info($"{3 * value.Length} values, {moved} moved, against Python max|diff|={worst:E1}");
        Assert.True(worst < 1e-12 && moved > 200, "function");
    }

    /// <summary>"refined": one number per number of moves, else the shift of the first value; and the fitted ranges of the reliability file.</summary>
    public static void Refined()
    {
        static double Up(double v, double a) => 1 / (1 + Math.Exp(-(Math.Log(v / (1 - v)) + a)));
        string With(string refined) => Shift(One).Replace("\"ranges\"", $"\"refined\": {refined}, \"ranges\"");
        const string Table = "[null, null, null, { \"1\": 0.5, \"2\": 0.4, \"4\": 0.6 }, null]";
        var (shift, first) = (Parse(With(Table)).Shift!, Parse(Shift(One)).Shift!);
        var rows = new ushort[40];
        for (var y = 0; y < 9; y++) rows[y] = (ushort)(0x3FF & ~(1 << (y % 2)));
        var tall = new ContinuationRootRequest(rows, 4, 7, false, [5, 0, 3, 1, 2], [127 & ~(1 << 4)]);
        var low = tall with { Rows = new ushort[40] };
        foreach (var v in new[] { .06, .3, .5, .77, .94 })
        {
            foreach (var (moves, a) in new[] { (1, .5), (2, .4), (3, .4), (4, .6), (9, .6) })
                Assert.True(Math.Abs(shift.Refined(4, v, moves, tall) - Up(v, a)) < 1e-12 && shift.Refined(4, v, moves, low) == v, $"P4 after {moves} moves");
            Assert.True(shift.Refined(5, v, 2, tall) == first.At(5, v, ContinuationReliabilityModel.Shape(rows).Lowest) && shift.Refined(3, v, 2, tall) == v && first.Refined(4, v, 4, tall) == first.At(4, v, 8), "without a table: as the first value");
            Assert.True(shift.At(4, v, 8) == first.At(4, v, 8), "the first value does not use the table");
        }
        Assert.True(shift.Refined(4, .02, 1, tall) == .02 && shift.Refined(4, .98, 1, tall) == .98 && shift.Refined(4, .03, 1, tall) < Up(.03, .5) && double.IsNaN(shift.Refined(4, double.NaN, 1, tall)), "ends");
        foreach (var bad in new[] { "[null]", "[null, null, null, {}, null]", Table.Replace("\"1\"", "\"3\""), Table.Replace("0.5", "-0.5"), Table.Replace("0.5", "1.5"), Table.Replace("\"2\"", "\"x\""), Table.Replace("\"2\"", "\"0\""), "[1, 2, 3, 4, 5]" })
            Assert.Throws<InvalidDataException>(() => Parse(With(bad)), bad);
        Assert.True(ContinuationShownValue.Same(Parse(With(Table)), Parse(With(Table))) && !ContinuationShownValue.Same(Parse(With(Table)), Parse(Shift(One))) && !ContinuationShownValue.Same(Parse(With(Table)), Parse(With(Table.Replace("0.6", "0.61")))), "same numbers");
    }

    public static void Entries()
    {
        Assert.True(Parse(null).Shift is null && Parse(Shift(One)).Shift is { LeastHeight: 6, SplitHeight: 10 }, "old and new entry");
        foreach (var bad in new[]
        {
            Entry(Shift(One), ContinuationShownValue.Formula), Entry(null, ContinuationShownValue.ShiftedFormula), // an old runtime would show the values without it
            Entry(Shift("[null, null, null, null]"), "logit-mix-2"), Entry(Shift("[null, null, null, null, [[0.1, 0.1, 0.1]]]"), "logit-mix-2"), Entry(Shift("[null, null, null, null, []]"), "logit-mix-2"),
            Entry(Shift("[null, null, null, null, [[0.1, 0.1, 0.1, -0.1]]]"), "logit-mix-2"), Entry(Shift("[null, null, null, null, [[0, 0, 0, 1]]]"), "logit-mix-2"),
            Entry(Shift("[null, null, null, null, [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]]"), "logit-mix-2"), Entry(Shift("[null, null, null, null, \"a\"]"), "logit-mix-2"),
            Entry(Shift(One).Replace("\"split_height\": 10, ", ""), "logit-mix-2"), Entry(Shift(One, 12), "logit-mix-2"),
        }) Assert.Throws<InvalidDataException>(() => ContinuationShownValue.Parse(JsonNode.Parse(bad)), bad);
        // the reliability classes are tied to the numbers
        Assert.True(ContinuationShownValue.Same(Parse(Shift(One)), Parse(Shift(One))) && !ContinuationShownValue.Same(Parse(Shift(One)), Parse(null))
            && !ContinuationShownValue.Same(Parse(Shift(One)), Parse(Shift(One.Replace("0.16", "0.17")))) && !ContinuationShownValue.Same(Parse(Shift(One)), Parse(Shift(One, 7))), "same numbers");
    }

    /// <summary>Made-up results and bounds: never above a bound, in order, never lower than before, one value for Mean, Min and Max.</summary>
    public static void Bounds(string model, string starts)
    {
        var search = ContinuationQueueRootSearch.Load(model);
        var o = search.DisplayFor(1) with { Threads = 1, BudgetMilliseconds = 0 };
        var rows = new ushort[40];
        for (var y = 0; y < 8; y++) rows[y] = (ushort)(0x3FF & ~(1 << (y % 2)));
        var r = GoldenTests.ToRequest(GoldenTests.ReadStarts(starts)[0]) with { Rows = rows };
        using var prover = new ContinuationProver(null);
        var (result, proof, shown) = (search.Evaluate(r, o, CancellationToken.None), prover.Prove(r, new ContinuationProofOptions(1, 1), CancellationToken.None), Parse(Shift(One)));
        var lowest = ContinuationReliabilityModel.Shape(rows).Lowest;
        var (random, capped, ordered) = (new Random(4), 0, 0);
        for (var k = 0; k < 2000; k++)
        {
            var hi = Enumerable.Range(0, 5).Select(_ => random.Next(2) == 0 ? 1 : random.NextDouble()).OrderDescending().ToArray();
            var v = Enumerable.Range(0, 5).Select(i => random.NextDouble()).OrderDescending().Select((x, i) => (float)Math.Min(x, hi[i])).ToArray();
            for (var i = 1; i < 5; i++) v[i] = Math.Min(v[i], v[i - 1]);
            var mean = ContinuationProbabilities.FromSpan(v);
            var p = shown.Show(r, result with { Mean = mean, Min = mean, Max = mean }, o, proof with { Bounds = hi.Select(h => new ContinuationBounds(0, h)).ToArray() });
            Assert.True(p.Min == p.Mean && p.Max == p.Mean && p.Mean.P1 == mean.P1 && p.Mean.P2 == mean.P2 && p.Mean.P3 == mean.P3, "P_1 to P_3 stay");
            for (var n = 4; n <= 5; n++)
            {
                var free = shown.Shift!.At(n, mean[n], lowest);
                var expected = Math.Min(Math.Min(free, hi[n - 1]), p.Mean[n - 1]);
                if (free > hi[n - 1] + 1e-6) capped++; else if (free > p.Mean[n - 1] + 1e-6) ordered++;
                Assert.True(Math.Abs(p.Mean[n] - expected) < 1e-6 && p.Mean[n] <= hi[n - 1] + 1e-6 && p.Mean[n] >= mean[n], $"P{n}: {mean[n]} -> {p.Mean[n]}, bound {hi[n - 1]}, expected {expected}");
            }
        }
        Program.Info($"{capped} values stopped by a bound, {ordered} by the one before");
        Assert.True(capped > 100 && ordered > 100, "both cases");
    }

    public static void InTheSearch(string model, string starts)
    {
        ContinuationQueueRootSearch Load(ContinuationShownValue shown) => new(ContinuationQueueModel.Load(model), null, Directory.Exists(Path.Combine(model, "small")) ? ContinuationQueueModel.Load(Path.Combine(model, "small")) : null) { ShownValue = shown };
        var (plain, moved) = (Load(Parse(null)), Load(Parse(Shift(One, 3))));
        var shift = moved.ShownValue!.Shift!;
        using var prover = new ContinuationProver(null);
        var proofs = new ContinuationCertifiedOptions { Proof = new ContinuationProofOptions(200, 1) };
        using var b = new ContinuationCertifiedEvaluator(moved, prover, proofs);
        var none = CancellationToken.None;
        var o = plain.DisplayFor(1) with { Threads = 1, BudgetMilliseconds = 60_000 };
        var (changed, capped, low, early) = (0, 0, 0, 0);
        var random = new Random(3);
        foreach (var (s, k) in GoldenTests.ReadStarts(starts).Where((_, i) => i % 12 == 0).Select((s, k) => (s, k)))
        {
            var r = GoldenTests.ToRequest(s);
            if (k % 3 == 0)
            {
                var rows = new ushort[40]; // tall with little room: useful upper bounds
                for (var y = 0; y < 13 + k % 6; y++) rows[y] = (ushort)(0x3FF & ~(1 << (y % 3 == 0 ? 2 + random.Next(6) : 4)));
                r = r with { Rows = rows };
            }
            var lowest = ContinuationReliabilityModel.Shape(r.Rows).Lowest;
            Assert.True(plain.Evaluate(r, o, none).Mean == moved.Evaluate(r, o, none).Mean, "the search itself does not use it (the refiners average its values)");
            var y1 = b.Evaluate(r, o, u =>
            {
                early++;
                var inner = plain.Evaluate(r, o, none);
                if (!u.IsDeadEnd) Assert.True(Math.Abs(u.Mean[4] - Math.Min(u.Mean[3], shift.At(4, inner.Mean[4], lowest))) < 1e-6, "before the proof");
            }, none);
            var proof = b.LastProof!;
            var x = plain.Evaluate(r, o, none); // the values before the shift, in the same bounds (the prover knows more the second time)
            x = x with { Mean = proof.Clamp(x.Mean) };
            Assert.True(y1.Steps.Select(q => q.Mean).SequenceEqual(x.Steps.Select(q => q.Mean)), "the steps keep the values before");
            if (x.IsDeadEnd) { Assert.True(y1.Mean == x.Mean, "no placement"); continue; }
            if (lowest < 3) low++;
            for (var n = 1; n <= 5; n++)
            {
                var free = shift.At(n, x.Mean[n], lowest);
                var expected = Math.Min(Math.Min(free, proof.Bounds[n - 1].Hi), n > 1 ? y1.Mean[n - 1] : 1);
                if (free > proof.Bounds[n - 1].Hi + 1e-6) capped++;
                Assert.True(Math.Abs(y1.Mean[n] - Math.Max(expected, x.Mean[n])) < 1e-6, $"P{n}: {x.Mean[n]} -> {y1.Mean[n]}, expected {expected}");
                Assert.True(y1.Mean[n] <= proof.Bounds[n - 1].Hi + 1e-6 && y1.Mean[n] >= x.Mean[n] && (n == 1 || y1.Mean[n] <= y1.Mean[n - 1]) && (n > 3 && lowest >= 3 || y1.Mean[n] == x.Mean[n]), $"P{n}: bounds, order, only P_4 and P_5");
                if (y1.Mean[n] > x.Mean[n] + 1e-4) changed++;
            }
            // results of another search than the fitted one stay
            Assert.True(moved.ShownValue.Show(r, x with { IsCut = true }, o, null).Mean == x.Mean && moved.ShownValue.Show(r, x with { BagHypotheses = 2 }, o, null).Mean == x.Mean
                && moved.ShownValue.Show(r, x with { DepthUsed = 3 }, o, null).Mean == x.Mean && moved.ShownValue.Show(r, x with { Beam = 8 }, o, null).Mean == x.Mean
                && moved.ShownValue.Show(r, x, o with { Mix = false }, null).Mean == x.Mean, "other searches");
        }
        Program.Info($"{changed} values moved, {capped} stopped by a proven bound, {low} low boards without it, {early} shown before the proof");
        Assert.True(changed > 10 && low > 0, "all cases seen");
    }
}
