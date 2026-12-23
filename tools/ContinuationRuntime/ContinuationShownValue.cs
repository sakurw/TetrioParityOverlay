// The shown value as a fitted mix of the search maximum and the net's own value of the move the search chose. The two err in opposite
// directions: the maximum over many last positions picks those the net reads too high, the chosen child alone is read too low.
// Formula and fit: benchmarks/m6_fit.py (combine, fit_shown). Off unless model.json has "shownValue".
using System.Text.Json.Nodes;

namespace TetrioParity.ContinuationRuntime;

/// <summary>
/// "shownValue": { "formula": "logit-mix-1", "clip": 0.001, "beam": 24, "depth": 5, "coefficients": [[a, b, c] for P_1 .. P_5] } in model.json:
/// P_n = sigmoid(a + b logit(v) + c logit(w)), v = maximum of the search, w = value of its first move by the large net with every visible NEXT piece,
/// both kept within clip and 1 - clip. Only for the search it was fitted for (beam, depth): the result of a cut search stays as it is.
/// Optional "wide": { "beam", "least_height", "low", "high", "coefficients" }: a wider last step with its own numbers for the display, only for
/// positions that need it: lowest column at least least_height, and some P_n of the step before strictly between low and high. It uses time that is
/// left; without it the result is complete too (ContinuationRootResult.Beam tells which one it is).
/// "formula": "logit-mix-2" is the same with "shift" (ContinuationValueShift), which is added when the value is shown: a runtime that does not know it refuses
/// the folder instead of showing other values than those that were tested.
/// </summary>
public sealed class ContinuationShownValue
{
    public const string Formula = "logit-mix-1", ShiftedFormula = "logit-mix-2";

    private readonly double[][] _coefficients;

    /// <summary>The wider last step.</summary>
    public sealed record WideStep(int Beam, int LeastHeight, double Low, double High, IReadOnlyList<IReadOnlyList<double>> Coefficients)
    {
        internal bool Needed(int lowestColumn, ContinuationProbabilities p) => lowestColumn >= LeastHeight && Enumerable.Range(1, ContinuationValueConstants.MaxN).Any(n => p[n] > Low && p[n] < High);
    }

    public WideStep? Wide { get; }

    /// <summary>Null: none. The search itself does not use it: ContinuationCertifiedEvaluator and Show do.</summary>
    public ContinuationValueShift? Shift { get; private init; }

    public double Clip { get; }
    public int Beam { get; }
    public int Depth { get; }
    public IReadOnlyList<IReadOnlyList<double>> Coefficients => _coefficients;

    private ContinuationShownValue(double clip, int beam, int depth, double[][] coefficients, WideStep? wide) => (Clip, Beam, Depth, _coefficients, Wide) = (clip, beam, depth, coefficients, wide);

    /// <summary>Null without the entry; InvalidDataException when it is not exactly as described above.</summary>
    public static ContinuationShownValue? Parse(JsonNode? entry)
    {
        if (entry is null) return null;
        try
        {
            var shifted = (string?)entry["formula"] == ShiftedFormula;
            if (!shifted && (string?)entry["formula"] != Formula) throw new InvalidDataException($"model.json: unknown shownValue formula {entry["formula"]}");
            static double[][] Numbers(JsonNode? n)
            {
                var c = n?.AsArray().Select(r => r!.AsArray().Select(v => (double)v!).ToArray()).ToArray() ?? [];
                return c.Length != ContinuationValueConstants.MaxN || c.Any(r => r.Length != 3 || !r.All(double.IsFinite)) || c.Any(r => r[1] < 0 || r[2] < 0)
                    ? throw new InvalidDataException("model.json: shownValue needs 5 x 3 finite coefficients, b and c not negative") : c;
            }
            var c = Numbers(entry["coefficients"]);
            var (clip, beam, depth) = ((double?)entry["clip"] ?? 0, (int?)entry["beam"] ?? 0, (int?)entry["depth"] ?? 0);
            if (clip is not (> 0 and < 0.5) || beam < 1 || depth is < 1 or > ContinuationValueConstants.MaxN) throw new InvalidDataException("model.json: shownValue clip, beam or depth");
            WideStep? wide = null;
            if (entry["wide"] is { } w)
            {
                wide = new((int?)w["beam"] ?? 0, (int?)w["least_height"] ?? -1, (double?)w["low"] ?? -1, (double?)w["high"] ?? -1, Numbers(w["coefficients"]));
                if (wide.Beam <= beam || wide.LeastHeight < 0 || !(wide.Low >= 0 && wide.High > wide.Low && wide.High <= 1)) throw new InvalidDataException("model.json: shownValue wide");
            }
            if (shifted != entry["shift"] is not null) throw new InvalidDataException($"model.json: shownValue shift belongs to {ShiftedFormula}, and only to it");
            return new(clip, beam, depth, c, wide) { Shift = shifted ? ContinuationValueShift.Parse(entry["shift"]!) : null };
        }
        catch (Exception e) when (e is InvalidOperationException or FormatException) { throw new InvalidDataException($"model.json: shownValue: {e.Message}", e); }
    }

    /// <summary>
    /// n = 1..5. A search maximum of exactly 1 is a line that really makes the T-spins with the visible pieces, so it stays 1; at clip or less
    /// the search has lost every line: 0.
    /// </summary>
    public double Mix(int n, double v, double w, bool wide = false)
    {
        if (v >= 1) return 1;
        if (v <= Clip) return 0;
        var c = wide ? Wide!.Coefficients[n - 1] : _coefficients[n - 1];
        return 1 / (1 + Math.Exp(-(c[0] + c[1] * Logit(v) + c[2] * Logit(w))));
    }

    /// <summary>
    /// The result of the search as it is shown: with Shift, when there is one and the result is of the search the formula was fitted for (not cut, one bag
    /// hypothesis, 5 NEXT pieces). proof: null = none (yet); the result has to be inside its bounds already.
    /// </summary>
    public ContinuationRootResult Show(ContinuationRootRequest request, ContinuationRootResult result, ContinuationSearchOptions options, ContinuationProof? proof) =>
        Shift is null || !options.Mix || result.IsCut || result.IsDeadEnd || result.BagHypotheses != 1 || result.DepthUsed != Depth || result.Beam != Beam && result.Beam != Wide?.Beam
            ? result : Shift.Apply(request, result, proof);

    private double Logit(double x)
    {
        x = Math.Clamp(x, Clip, 1 - Clip);
        return Math.Log(x / (1 - x));
    }

    /// <summary>The same numbers (null = no mix).</summary>
    internal static bool Same(ContinuationShownValue? a, ContinuationShownValue? b) => a is null || b is null ? ReferenceEquals(a, b)
        : a.Clip == b.Clip && a.Beam == b.Beam && a.Depth == b.Depth && Same(a._coefficients, b._coefficients) && ContinuationValueShift.Same(a.Shift, b.Shift) && (a.Wide is null) == (b.Wide is null)
          && (a.Wide is null || a.Wide with { Coefficients = b.Wide!.Coefficients } == b.Wide && Same(a.Wide.Coefficients, b.Wide.Coefficients));

    private static bool Same(IReadOnlyList<IReadOnlyList<double>> a, IReadOnlyList<IReadOnlyList<double>> b) => a.Zip(b).All(x => x.First.SequenceEqual(x.Second));
}
