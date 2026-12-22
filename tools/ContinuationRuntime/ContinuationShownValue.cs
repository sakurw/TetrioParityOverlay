// The shown value as a fitted mix of the search maximum and the net's own value of the move the search chose. The two err in opposite
// directions: the maximum over many last positions picks those the net reads too high, the chosen child alone is read too low.
// Formula and fit: benchmarks/m6_fit.py (combine, fit_shown). Off unless model.json has "shownValue".
using System.Text.Json.Nodes;

namespace TetrioParity.ContinuationRuntime;

/// <summary>
/// "shownValue": { "formula": "logit-mix-1", "clip": 0.001, "beam": 24, "depth": 5, "coefficients": [[a, b, c] for P_1 .. P_5] } in model.json:
/// P_n = sigmoid(a + b logit(v) + c logit(w)), v = maximum of the search, w = value of its first move by the large net with every visible NEXT piece,
/// both kept within clip and 1 - clip. Only for the search it was fitted for (beam, depth): the result of a cut search stays as it is.
/// </summary>
public sealed class ContinuationShownValue
{
    public const string Formula = "logit-mix-1";

    private readonly double[][] _coefficients;

    public double Clip { get; }
    public int Beam { get; }
    public int Depth { get; }
    public IReadOnlyList<IReadOnlyList<double>> Coefficients => _coefficients;

    private ContinuationShownValue(double clip, int beam, int depth, double[][] coefficients) => (Clip, Beam, Depth, _coefficients) = (clip, beam, depth, coefficients);

    /// <summary>Null without the entry; InvalidDataException when it is not exactly as described above.</summary>
    public static ContinuationShownValue? Parse(JsonNode? entry)
    {
        if (entry is null) return null;
        try
        {
            if ((string?)entry["formula"] != Formula) throw new InvalidDataException($"model.json: unknown shownValue formula {entry["formula"]}");
            var c = entry["coefficients"]?.AsArray().Select(r => r!.AsArray().Select(v => (double)v!).ToArray()).ToArray() ?? [];
            if (c.Length != ContinuationValueConstants.MaxN || c.Any(r => r.Length != 3 || !r.All(double.IsFinite)) || c.Any(r => r[1] < 0 || r[2] < 0))
                throw new InvalidDataException("model.json: shownValue needs 5 x 3 finite coefficients, b and c not negative");
            var (clip, beam, depth) = ((double?)entry["clip"] ?? 0, (int?)entry["beam"] ?? 0, (int?)entry["depth"] ?? 0);
            if (clip is not (> 0 and < 0.5) || beam < 1 || depth is < 1 or > ContinuationValueConstants.MaxN) throw new InvalidDataException("model.json: shownValue clip, beam or depth");
            return new(clip, beam, depth, c);
        }
        catch (Exception e) when (e is InvalidOperationException or FormatException) { throw new InvalidDataException($"model.json: shownValue: {e.Message}", e); }
    }

    /// <summary>
    /// n = 1..5. A search maximum of exactly 1 is a line that really makes the T-spins with the visible pieces, so it stays 1; at clip or less
    /// the search has lost every line: 0.
    /// </summary>
    public double Mix(int n, double v, double w)
    {
        if (v >= 1) return 1;
        if (v <= Clip) return 0;
        var c = _coefficients[n - 1];
        return 1 / (1 + Math.Exp(-(c[0] + c[1] * Logit(v) + c[2] * Logit(w))));
    }

    private double Logit(double x)
    {
        x = Math.Clamp(x, Clip, 1 - Clip);
        return Math.Log(x / (1 - x));
    }

    /// <summary>The same numbers (null = no mix).</summary>
    internal static bool Same(ContinuationShownValue? a, ContinuationShownValue? b) => a is null || b is null ? ReferenceEquals(a, b)
        : a.Clip == b.Clip && a.Beam == b.Beam && a.Depth == b.Depth && a._coefficients.Zip(b._coefficients).All(x => x.First.AsSpan().SequenceEqual(x.Second));
}
