// How far a shown P_n can be trusted. A search value has an error that is easy to predict in size, not in direction: it is large for
// values in the middle, for values that moved between the steps of the search, and on boards with little room. Rule and numbers:
// benchmarks/reliability_fit.py, checked once on fresh positions by benchmarks/reliability_test.py. Needs no extra search.
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace TetrioParity.ContinuationRuntime;

public enum ContinuationReliabilityClass
{
    /// <summary>The proof leaves at most 0.005 to either side of the shown value.</summary>
    Proven,
    /// <summary>
    /// Shown as 1.00 without a proof, with a raw value of 0.999 or more after the full search. That such values are right to 2 decimals is known
    /// for the group, from played games (reliability_test.py), not for the single position. Also a 1.00 below such a value (P_n is at least P_(n + 1)).
    /// </summary>
    Settled,
    /// <summary>Within 0.05: 98% of such values on the fresh positions.</summary>
    Approximate,
    /// <summary>The range is wider than that.</summary>
    Rough,
}

/// <summary>
/// Low, High: fitted so that 9 of 10 values lie in the range; on fresh positions 99% of the approximate and 84% of the rough ones did. Measured
/// against strong play, so the optimum may be higher.
/// </summary>
public readonly record struct ContinuationReliability(ContinuationReliabilityClass Class, double Low, double High)
{
    /// <summary>Both shown decimals can be trusted.</summary>
    public bool TwoDecimals => Class is ContinuationReliabilityClass.Proven or ContinuationReliabilityClass.Settled;
}

/// <summary>The fitted numbers for one net ("reliability" in its model.json).</summary>
public sealed class ContinuationReliabilityModel
{
    private const int Features = 11, MaxN = ContinuationValueConstants.MaxN;
    private const double HalfStep = 0.005;

    private sealed record Step(double[] Weights, double[] Q05, double[] Q95);
    private sealed record BetterStep(int Moves, double A, double B, double Q05, double Q95);

    private readonly double _top, _half, _largest, _leastLow;
    private readonly bool[][] _topAllowed; // [n - 1][band of the lowest column: 0-5, 6-9, 10 and more]
    private readonly Step[] _steps;        // 0: children of the root, 1: small beam, 2: full search
    private readonly BetterStep[][] _better = [[], [], [], [], []]; // [n - 1]: values of a refiner, by moves; empty = not fitted

    private ContinuationReliabilityModel(JsonNode j, JsonNode? shownValue)
    {
        // the numbers describe the error of one kind of value; for another kind they would be wrong without anybody noticing
        if (!ContinuationShownValue.Same(ContinuationShownValue.Parse(j["shownValue"]), ContinuationShownValue.Parse(shownValue)))
            throw new InvalidDataException("reliability was fitted for another shownValue than the one in model.json: run benchmarks/reliability_fit.py refit");
        double[] Numbers(JsonNode? n, int count, string name) => n?.AsArray().Select(v => (double)v!).ToArray() is { } a && a.Length == count && a.All(double.IsFinite)
            ? a : throw new InvalidDataException($"reliability: {name} needs {count} numbers");
        if ((int?)j["formatVersion"] != 1) throw new InvalidDataException("reliability: formatVersion");
        if (j["features"]?.AsArray().Count != Features) throw new InvalidDataException("reliability: other features");
        double One(string name) => (double?)j[name] is { } v && double.IsFinite(v) && v > 0 ? v : throw new InvalidDataException($"reliability: {name}");
        (_top, _half, _largest, _leastLow) = (One("top"), One("half_b"), One("largest_s"), One("least_s_n12"));
        _topAllowed = j["top_allowed"]?.AsArray().Select(r => r!.AsArray().Select(v => (bool)v!).ToArray()).ToArray() ?? [];
        if (_topAllowed.Length != MaxN || _topAllowed.Any(r => r.Length != 3)) throw new InvalidDataException("reliability: top_allowed");
        _steps = j["steps"]?.AsArray().Select((s, i) => new Step(Numbers(s?["weights"], Features, $"weights of step {i}"), Numbers(s?["q05"], 2, "q05"), Numbers(s?["q95"], 2, "q95"))).ToArray() ?? [];
        if (_steps.Length != 3 || _steps.Any(s => s.Q05.Any(q => q > 0) || s.Q95.Any(q => q < 0))) throw new InvalidDataException("reliability: steps");
        if (j["refined"] is { } refined)
        {
            if (refined is not JsonArray { Count: MaxN } rows) throw new InvalidDataException("reliability: refined needs 5 entries");
            _better = rows.Select(r => r is null ? [] : r.AsObject().Select(m =>
            {
                if (!int.TryParse(m.Key, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out var moves) || moves < 1) throw new InvalidDataException("reliability: refined moves");
                var s = Numbers(m.Value?["spread"], 2, "refined spread");
                return (double?)m.Value!["q05"] is { } low and <= 0 && (double?)m.Value["q95"] is { } high and >= 0 && double.IsFinite(low) && double.IsFinite(high) ? new BetterStep(moves, s[0], s[1], low, high)
                    : throw new InvalidDataException("reliability: refined q05, q95");
            }).OrderBy(s => s.Moves).ToArray()).ToArray();
            if (_better.Any(b => b.Length > 0 && b[0].Moves != 1)) throw new InvalidDataException("reliability: refined needs an entry for one move");
        }
    }

    /// <summary>
    /// The file named by "reliability": { "file", "sha256" } in model.json. Null without that entry; InvalidDataException when it is missing, another
    /// one or damaged.
    /// </summary>
    public static ContinuationReliabilityModel? Load(string directory)
    {
        var manifest = JsonNode.Parse(File.ReadAllText(Path.Combine(directory, "model.json")));
        if (manifest?["reliability"] is not { } entry) return null;
        var (file, expected) = ((string?)entry["file"], (string?)entry["sha256"]);
        if (file is null || Path.GetFileName(file) != file) throw new InvalidDataException("model.json: reliability needs a plain file name");
        var path = Path.Combine(directory, file);
        if (!File.Exists(path)) throw new InvalidDataException($"missing file {file}");
        var bytes = File.ReadAllBytes(path);
        var hash = Convert.ToHexString(SHA256.HashData(bytes));
        if (!string.Equals(hash, expected, StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException($"{file}: SHA-256 {hash} does not match the manifest");
        try { return new ContinuationReliabilityModel(JsonNode.Parse(bytes) ?? throw new InvalidDataException($"{file}: empty"), manifest["shownValue"]); }
        catch (Exception e) when (e is JsonException or InvalidOperationException or FormatException) { throw new InvalidDataException($"{file}: {e.Message}", e); }
    }

    /// <summary>
    /// [n - 1]. result: of the search, after the proof when there is one. proof: null = none (yet). Null when the result does not come from a search in
    /// steps (ContinuationSearchOptions.BudgetMilliseconds). Several bag hypotheses: a range over all of them, and never Settled.
    /// </summary>
    public IReadOnlyList<ContinuationReliability>? Estimate(ContinuationRootRequest request, ContinuationRootResult result, ContinuationProof? proof)
    {
        var list = new ContinuationReliability[MaxN];
        if (result.IsDeadEnd)
        {
            Array.Fill(list, new ContinuationReliability(ContinuationReliabilityClass.Proven, 0, 0)); // no placement at all
            return list;
        }
        var steps = result.Steps;
        if (steps.Count == 0) return null;
        var last = steps[^1];
        // which numbers hold: a shallower or narrower search than the one they were fitted for counts as the small beam
        var kind = last.Depth == 0 ? 0 : last is { Depth: >= 5, Beam: >= 24 } && steps.Count >= 3 && request.Next.Count >= MaxN && result.BagHypotheses == 1 ? 2 : 1;
        var (lowest, free) = Shape(request.Rows);
        for (var n = 1; n <= MaxN; n++)
        {
            var (lo, hi) = proof is null ? (0.0, 1.0) : (proof.Min[n - 1].Lo, proof.Max[n - 1].Hi);
            var (shown, least, most) = ((double)result.Mean[n], (double)result.Min[n], (double)result.Max[n]);
            double raw = last.Mean[n];
            var step = _steps[kind];
            var group = n <= 2 ? 0 : 1;
            var s = Spread(step.Weights, n, raw, kind == 0 ? null : steps[kind - 1].Mean[n] /* not the full step before a wider one: as fitted */, kind == 0 ? null : steps[0].Mean[n], free);
            var low = Math.Clamp(Math.Min(least, shown) + step.Q05[group] * s, lo, Math.Max(lo, hi));
            var high = Math.Clamp(Math.Max(most, shown) + step.Q95[group] * s, lo, Math.Max(lo, hi));
            var kindOf = shown - lo <= HalfStep + 1e-9 && hi - shown <= HalfStep + 1e-9 ? ContinuationReliabilityClass.Proven
                : kind == 2 && !result.IsCut && _topAllowed[n - 1][lowest < 6 ? 0 : lowest < 10 ? 1 : 2] && raw >= 1 - _top && hi >= 1 - 1e-9 ? ContinuationReliabilityClass.Settled
                : Math.Max(shown - low, high - shown) <= _half ? ContinuationReliabilityClass.Approximate : ContinuationReliabilityClass.Rough;
            list[n - 1] = new ContinuationReliability(kindOf, low, high);
        }
        // P_1 >= P_2 >= ...: when P_(n + 1) = 1.00 is right to 2 decimals, so is a P_n shown as 1.00
        for (var n = MaxN - 1; n >= 1; n--)
            if (list[n].Class == ContinuationReliabilityClass.Settled && !list[n - 1].TwoDecimals && result.Mean[n] >= 1 - HalfStep)
                list[n - 1] = list[n - 1] with { Class = ContinuationReliabilityClass.Settled, Low = Math.Min(Math.Max(list[n - 1].Low, list[n].Low), result.Mean[n]) };
        return list;
    }

    /// <summary>
    /// 90% range of a shown P_n that comes from a refiner (average after `moves` moves, with its shift), before the proven bounds: benchmarks/refined_ranges.py. The
    /// largest entry that is not above the moves counts. Null: not fitted for this P_n.
    /// </summary>
    public (double Low, double High)? Better(int n, double v, int moves)
    {
        if (_better[n - 1] is not { Length: > 0 } list) return null;
        var f = list.Last(b => b.Moves == 1 || b.Moves <= moves);
        var s = Math.Min(_largest, Math.Exp(f.A + f.B * Math.Log(v * (1 - v) + 1e-3)));
        return (Math.Max(0, v + f.Q05 * s), Math.Min(1, v + f.Q95 * s));
    }

    /// <summary>Standard deviation of the error, FEATURES of reliability_fit.py.</summary>
    private double Spread(double[] w, int n, double v, double? before, double? root, int free)
    {
        var a = Math.Log(v * (1 - v) + 1e-3);
        double Moved(double? from) => Math.Log((from is { } f ? Math.Abs(v - f) : 0) + 0.003);
        var x = w[n - 1] + w[5] * a + w[6] * a * a + w[7] * v + w[8] * Moved(before) + w[9] * Moved(root) + w[10] * free / 100;
        return Math.Max(Math.Exp(Math.Clamp(x, -9, Math.Log(_largest))), n <= 2 ? _leastLow : 0);
    }

    /// <summary>Height of the lowest column, and the cells above the columns up to row 20.</summary>
    internal static (int Lowest, int Free) Shape(ushort[] rows)
    {
        var (lowest, free) = (20, 0);
        for (var x = 0; x < 10; x++)
        {
            var h = 20;
            while (h > 0 && (rows[h - 1] >> x & 1) == 0) h--;
            lowest = Math.Min(lowest, h);
            free += 20 - h;
        }
        return (lowest, free);
    }
}
