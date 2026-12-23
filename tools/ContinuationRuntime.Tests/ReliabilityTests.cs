using System.Diagnostics;
using System.Text.Json;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Tests;

/// <summary>Fixtures/reliability: benchmarks/reliability_fit.py fixture. Whether the rule itself is right is measured by benchmarks/reliability_test.py.</summary>
internal static class ReliabilityTests
{
    private static readonly (int Depth, int Beam)[] Steps = [(0, 24), (3, 8), (5, 24)];

    private static ContinuationProof Proof(double[] lo, double[] hi)
    {
        var b = lo.Zip(hi, (l, h) => new ContinuationBounds(l, h)).ToArray();
        return new ContinuationProof(b, b, b, 0, TimeSpan.Zero);
    }

    private static ContinuationRootRequest Request(ushort[]? rows = null, int next = 5) => new(rows ?? new ushort[40], 0, 1, false, new[] { 2, 3, 4, 5, 6 }.Take(next).ToArray(), [127]);

    private static ContinuationRootResult Result(IReadOnlyList<double[]> steps, double[]? shown = null, bool cut = false)
    {
        static ContinuationProbabilities P(double[] v) => ContinuationProbabilities.FromSpan(Array.ConvertAll(v, x => (float)x));
        var mean = P(shown ?? steps[^1]);
        return new ContinuationRootResult(mean, mean, mean, 1, Steps[steps.Count - 1].Depth, Steps[steps.Count - 1].Beam, ContinuationNetPrecision.Int8, false, 0, 0, 0, TimeSpan.Zero, "m", "r")
            { IsCut = cut, Steps = steps.Select((v, i) => new ContinuationSearchStep(Steps[i].Depth, Steps[i].Beam, P(v))).ToArray() };
    }

    public static void MatchesPython(string directory)
    {
        var model = ContinuationReliabilityModel.Load(directory)!;
        using var json = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, "cases.json")));
        static double[] D(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();
        var (max, classes, cases) = (0.0, new int[4], 0);
        foreach (var c in json.RootElement.EnumerateArray())
        {
            var rows = new ushort[40];
            D(c.GetProperty("rows")).Select(v => (ushort)v).ToArray().CopyTo(rows, 0);
            var expected = c.GetProperty("expected").EnumerateArray().Select(D).ToArray();
            var e = model.Estimate(Request(rows), Result(c.GetProperty("steps").EnumerateArray().Select(D).ToArray(), expected.Select(x => x[0]).ToArray()), Proof(D(c.GetProperty("lo")), D(c.GetProperty("hi"))))!;
            for (var n = 0; n < 5; n++)
            {
                Assert.True((int)e[n].Class == (int)expected[n][1], $"case {cases} P{n + 1}: {e[n]}, expected {string.Join(" ", expected[n])}");
                max = Math.Max(max, Math.Max(Math.Abs(e[n].Low - expected[n][2]), Math.Abs(e[n].High - expected[n][3])));
                classes[(int)e[n].Class]++;
            }
            cases++;
        }
        Program.Info($"{cases} searches: ranges within {max:E1}, classes {string.Join("/", classes)}");
        Assert.True(cases == 300 && max < 1e-5 && classes.All(k => k > 50), $"ranges differ by {max:E2}");
    }

    /// <summary>"refined" in reliability.json: spread by the value and the number of moves (benchmarks/refined_ranges.py spread, ends); refused when it is damaged.</summary>
    public static void RefinedRanges(string directory)
    {
        var folder = Directory.CreateTempSubdirectory("reliability-refined-").FullName;
        try
        {
            var plain = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(Path.Combine(directory, "reliability.json")))!;
            ContinuationReliabilityModel With(string? refined)
            {
                var j = plain.DeepClone();
                if (refined is not null) j["refined"] = System.Text.Json.Nodes.JsonNode.Parse(refined);
                var bytes = System.Text.Encoding.UTF8.GetBytes(j.ToJsonString());
                File.WriteAllBytes(Path.Combine(folder, "reliability.json"), bytes);
                var m = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(Path.Combine(directory, "model.json")))!;
                m["reliability"]!["sha256"] = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(bytes));
                File.WriteAllText(Path.Combine(folder, "model.json"), m.ToJsonString());
                return ContinuationReliabilityModel.Load(folder)!;
            }
            const string Table = """[null, null, null, { "1": { "spread": [-1, 0.5], "q05": -1.7, "q95": 1.9 }, "4": { "spread": [-1.5, 0.4], "q05": -1.645, "q95": 2 } }, null]""";
            var model = With(Table);
            foreach (var v in new[] { .06, .5, .9 })
                foreach (var (moves, a, b, low, high) in new[] { (1, -1, .5, -1.7, 1.9), (2, -1, .5, -1.7, 1.9), (3, -1, .5, -1.7, 1.9), (4, -1.5, .4, -1.645, 2.0) })
                {
                    var s = Math.Min(.3, Math.Exp(a + b * Math.Log(v * (1 - v) + 1e-3)));
                    var r = model.Better(4, v, moves)!.Value;
                    Assert.True(Math.Abs(r.Low - Math.Max(0, v + low * s)) < 1e-12 && Math.Abs(r.High - Math.Min(1, v + high * s)) < 1e-12, $"{v} after {moves}: {r}");
                }
            Assert.True(model.Better(5, .5, 1) is null && With(null).Better(4, .5, 1) is null, "not fitted");
            foreach (var bad in new[] { "[null]", Table.Replace("\"1\"", "\"2\""), Table.Replace("-1.7", "0.1"), Table.Replace("1.9", "-1"), Table.Replace("[-1, 0.5]", "[-1]"), Table.Replace("\"4\"", "\"a\"") })
                Assert.Throws<InvalidDataException>(() => With(bad), bad);
        }
        finally { Directory.Delete(folder, true); }
    }

    /// <summary>Every doubt lowers the class; nothing but a proof makes a value below 1.00 a reliable one.</summary>
    public static void Cautious(string directory)
    {
        var model = ContinuationReliabilityModel.Load(directory)!;
        double[] sure = [1, 0.99999, 0.99998, 0.99997, 0.99996], none = new double[5], all = [1, 1, 1, 1, 1];
        double[][] full = [sure, sure, sure];
        ContinuationReliabilityClass[] Classes(ContinuationRootResult r, ContinuationProof? p = null, ContinuationRootRequest? q = null) => model.Estimate(q ?? Request(), r, p)!.Select(e => e.Class).ToArray();
        const ContinuationReliabilityClass proven = ContinuationReliabilityClass.Proven, settled = ContinuationReliabilityClass.Settled;
        var c = Classes(Result(full));
        Assert.True(c.All(x => x == settled), "1.00 after the full search");
        double[] first = [1, 0.9, 0.9, 0.9, 0.9], third = [1, 1, 0.9999, 0.9, 0.9];
        Assert.True(Classes(Result([first, first, first]))[0] > settled, "P_1 alone needs a proof");
        c = Classes(Result([third, third, third]));
        Assert.True(c[0] == settled && c[1] == settled && c[2] == settled && c[3] > settled && c[4] > settled, "a sure P_3 = 1.00 carries P_1 and P_2");
        Assert.True(Classes(Result(full), Proof([1, 1, 1, 0, 0], all)).SequenceEqual([proven, proven, proven, settled, settled]), "proof");
        Assert.True(Classes(Result(full, cut: true)).All(x => x > settled) && Classes(Result(full.Take(2).ToArray())).All(x => x > settled) && Classes(Result(full.Take(1).ToArray())).All(x => x > settled), "cut search");
        Assert.True(Classes(Result(full), q: Request(next: 4)).All(x => x > settled), "short NEXT");
        Assert.True(Classes(Result(full) with { BagHypotheses = 2 }).All(x => x > settled), "several bags");
        double[] below = [0.9985, 0.9985, 0.9985, 0.9985, 0.9985], half = [0.5, 0.5, 0.5, 0.5, 0.5];
        Assert.True(Classes(Result([below, below, below])).All(x => x > settled), "0.9985 is shown as 1.00 and is not settled");
        Assert.True(Classes(Result([none, none, none])).All(x => x > settled) && Classes(Result([none, none, none]), Proof(none, none)).All(x => x == proven), "0.00 needs a proof");
        Assert.True(Classes(Result([half, half, half])).All(x => x == ContinuationReliabilityClass.Rough) && Classes(Result([half, half, half]), Proof(half, half)).All(x => x == proven), "0.50");
        Assert.True(Classes(Result(full), Proof(none, [1, 1, 1, 0.9999, 0.9])).Skip(3).All(x => x != settled), "an upper bound below 1");

        // values that moved between the steps are less sure; a proof cuts the range; bags widen it
        double[] moved = [0.6, 0.6, 0.6, 0.6, 0.6], v = [0.9, 0.9, 0.9, 0.9, 0.9];
        var (calm, wild) = (model.Estimate(Request(), Result([v, v, v]), null)!, model.Estimate(Request(), Result([moved, moved, v]), null)!);
        for (var n = 0; n < 5; n++) Assert.True(wild[n].High - wild[n].Low >= calm[n].High - calm[n].Low, "a value that moved");
        var cutOff = model.Estimate(Request(), Result([v, v, v]), Proof([0.89, 0.89, 0.89, 0.89, 0.89], all))!;
        Assert.True(cutOff.All(e => e.Low >= 0.89 && e.Class == ContinuationReliabilityClass.Approximate || e.High > 0.95), "the proof bounds the range");
        var bags = Result([v, v, v]) with { BagHypotheses = 2, Min = ContinuationProbabilities.FromSpan([0.7f, 0.7f, 0.7f, 0.7f, 0.7f]) };
        Assert.True(model.Estimate(Request(), bags, null)!.All(e => e.Low < 0.7 && e.Class == ContinuationReliabilityClass.Rough), "the smallest value of the bags is in the range");
        // a mean of 1 and 0.98: proven for each bag, not for the shown mean
        var (one, less) = (Enumerable.Repeat(new ContinuationBounds(1, 1), 5).ToArray(), Enumerable.Repeat(new ContinuationBounds(0.98, 0.98), 5).ToArray());
        var mean = Enumerable.Repeat(new ContinuationBounds(0.99, 0.99), 5).ToArray();
        Assert.True(Classes(Result([v, v, v], [0.99, 0.99, 0.99, 0.99, 0.99]) with { BagHypotheses = 2 }, new ContinuationProof(mean, less, one, 0, TimeSpan.Zero)).All(x => x != proven), "bags with other proven values");

        Assert.True(Classes(Result(full) with { IsDeadEnd = true, Steps = [] }).All(x => x == proven), "no placement");
        Assert.True(model.Estimate(Request(), Result(full) with { Steps = [] }, null) is null, "a search without steps");
        foreach (var e in new[] { calm, wild, cutOff }.SelectMany(x => x)) Assert.True(e.Low <= 0.9 + 1e-6 && e.High >= 0.9 - 1e-6 && e.Low >= 0 && e.High <= 1, "the shown value is in its range");
    }

    public static void LoadErrors(string directory)
    {
        var root = Path.Combine(Path.GetTempPath(), "reliability-tests-" + Environment.ProcessId);
        try
        {
            string Copy(string name, Func<string, string>? file = null, Func<string, string>? manifest = null, bool rehash = false)
            {
                var to = Directory.CreateDirectory(Path.Combine(root, name)).FullName;
                var (text, m) = (File.ReadAllText(Path.Combine(directory, "reliability.json")), File.ReadAllText(Path.Combine(directory, "model.json")));
                var changed = file?.Invoke(text) ?? text;
                Assert.True(file is null || changed != text, name);
                File.WriteAllText(Path.Combine(to, "reliability.json"), changed);
                if (rehash) m = System.Text.RegularExpressions.Regex.Replace(m, "[0-9a-f]{64}", Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(Path.Combine(to, "reliability.json")))));
                File.WriteAllText(Path.Combine(to, "model.json"), manifest?.Invoke(m) ?? m);
                return to;
            }
            Assert.True(ContinuationReliabilityModel.Load(Copy("same")) is not null, "copy");
            Assert.True(ContinuationReliabilityModel.Load(Copy("none", manifest: _ => "{}")) is null, "no entry");
            void Refused(string dir) => Assert.Throws<InvalidDataException>(() => ContinuationReliabilityModel.Load(dir), Path.GetFileName(dir));
            Refused(Copy("changed", s => s.Replace("0.001", "0.002")));
            Refused(Copy("path", manifest: m => m.Replace("reliability.json", "../reliability.json")));
            Refused(Copy("missing", manifest: m => m.Replace("reliability.json", "other.json")));
            Refused(Copy("format", s => s.Replace("\"formatVersion\": 1", "\"formatVersion\": 2"), rehash: true));
            Refused(Copy("text", _ => "{", rehash: true));
            Refused(Copy("steps", s => s.Replace("\"steps\"", "\"stages\""), rehash: true));
            // numbers fitted for the plain search maximum do not fit a mixed value, and the other way round
            const string mix = "\"shownValue\": { \"formula\": \"logit-mix-1\", \"clip\": 0.001, \"beam\": 24, \"depth\": 5, \"coefficients\": [[0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0.1, 0.7, 0.5]] }";
            string AddMix(string json) => json.Insert(json.IndexOf('{') + 1, mix + ", ");
            Refused(Copy("mixed model", manifest: AddMix));
            Refused(Copy("mixed numbers", AddMix, rehash: true));
            Assert.True(ContinuationReliabilityModel.Load(Copy("both", AddMix, AddMix, rehash: true)) is not null, "fitted for the same mix");
            Refused(Copy("other mix", AddMix, m => AddMix(m).Replace("0.7", "0.8"), rehash: true));
            Refused(Copy("number", s => s.Replace("\"top\": 0.001", "\"top\": 0"), rehash: true));
        }
        finally { if (Directory.Exists(root)) Directory.Delete(root, true); }
    }

    public static void OnARealSearch(string directory, string net, string starts)
    {
        var (model, search) = (ContinuationReliabilityModel.Load(directory)!, ContinuationQueueRootSearch.Load(net));
        var request = GoldenTests.ToRequest(GoldenTests.ReadStarts(starts)[14]);
        var o = search.DisplayFor(1) with { BudgetMilliseconds = 60_000, Threads = 2 };
        var r = search.Evaluate(request, o, CancellationToken.None);
        Assert.True(r.Steps.Select(s => (s.Depth, s.Beam)).SequenceEqual(ContinuationQueueRootSearch.Steps(o.Depth, o)) && r.Steps.Select(s => (s.Depth, s.Beam)).SequenceEqual(Steps) && r.Steps[^1].Mean == r.Mean, "steps: " + string.Join(" ", r.Steps));
        Assert.True(search.Evaluate(request, o with { BudgetMilliseconds = 0 }, CancellationToken.None).Steps.Count == 0, "no steps without a time limit");
        var many = search.Evaluate(request, search.DisplayFor(2) with { BudgetMilliseconds = 60_000 }, CancellationToken.None);
        Assert.True(model.Estimate(request, many, null)!.All(e => !e.TwoDecimals), "the search for several bags is not the one that was tested");
        for (var i = 0; i < 2000; i++) model.Estimate(request, r, null);
        var clock = Stopwatch.StartNew();
        for (var i = 0; i < 2000; i++) model.Estimate(request, r, null);
        Program.Info($"{clock.Elapsed.TotalMicroseconds / 2000:F1} us per estimate");
        Assert.True(clock.Elapsed.TotalMilliseconds / 2000 < 0.5, "the estimate is slow");
    }
}
