// A second step of the shown value: the fitted mix (ContinuationShownValue) is moved toward the results of a stronger player, by the smallest amount its
// games prove in each range of the value. Fit and rule: benchmarks/refit_w5.py (curve, move, w5). Off unless "shownValue" has "shift".
using System.Text.Json.Nodes;

namespace TetrioParity.ContinuationRuntime;

/// <summary>
/// "shift": { "least_height": 6, "split_height": 10, "ranges": [null or [[s1, s2, s3, s4]] or two such rows, for P_1 .. P_5] }.
/// s1 .. s4 are added to the logit of a value of .05-.25, .25-.5, .5-.75, .75-.95; between the middles of two ranges the shift runs through the smaller one
/// at the border, and it fades to nothing at .02 and .98. Two rows: lowest column below split_height, and from there on. Only for positions whose lowest
/// column is at least least_height. The function takes the value as it was shown before (inside the proven bounds, in order), or the average of a refiner.
/// Optional "refined": [null or { "1": a, "2": a, "4": a }, for P_1 .. P_5]: values of a refiner get this one number instead, by the number of moves; the largest
/// entry that is not above the moves of the answer counts. null = the shift of the first value (benchmarks/refine_b2_score.py).
/// </summary>
public sealed class ContinuationValueShift
{
    private const int Ranges = 4;
    private const double Least = 0.02, Most = 0.98;
    private static readonly double[] Knots = [.. new[] { Least, .05, .15, .25, .375, .5, .625, .75, .85, .95, Most }.Select(Logit)];

    private readonly double[]?[][] _shifts; // [n - 1][row]: shift at every knot; null = stays
    private readonly (int Moves, double[] Knots)[][] _refined; // [n - 1]: by moves, rising; empty = as the first value

    public int LeastHeight { get; }
    public int SplitHeight { get; }

    private ContinuationValueShift(int leastHeight, int splitHeight, double[]?[][] shifts, (int, double[])[][] refined) => (LeastHeight, SplitHeight, _shifts, _refined) = (leastHeight, splitHeight, shifts, refined);

    internal static ContinuationValueShift Parse(JsonNode entry)
    {
        static InvalidDataException Bad(string what) => new($"model.json: shownValue shift: {what}");
        var (least, split) = ((int?)entry["least_height"] ?? -1, (int?)entry["split_height"] ?? -1);
        if (least < 0 || split <= least) throw Bad("least_height and a larger split_height are needed");
        if (entry["ranges"] is not JsonArray { Count: ContinuationValueConstants.MaxN } ranges) throw Bad("ranges needs 5 entries");
        var shifts = ranges.Select(r => r is null ? [] : r.AsArray().Select(row => AtKnots(row!.AsArray().Select(v => (double)v!).ToArray())).ToArray()).ToArray();
        if (shifts.Any(r => r.Length > 2) || ranges.Any(r => r is JsonArray { Count: 0 })) throw Bad("null, one or two rows per P_n");
        var refined = new (int, double[])[ContinuationValueConstants.MaxN][];
        Array.Fill(refined, []);
        if (entry["refined"] is { } table)
        {
            if (table is not JsonArray { Count: ContinuationValueConstants.MaxN } rows) throw Bad("refined needs 5 entries");
            refined = rows.Select(r => r is null ? [] : r.AsObject().Select(m => int.TryParse(m.Key, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out var moves) && moves > 0 && m.Value is { } a
                ? (moves, AtKnots([(double)a, (double)a, (double)a, (double)a])) : throw Bad("refined: numbers of moves and one shift each")).OrderBy(m => m.Item1).ToArray()).ToArray();
            if (rows.Any(r => r is JsonObject { Count: 0 }) || refined.Any(r => r.Length > 0 && r[0].Item1 != 1)) throw Bad("refined: an entry for one move is needed");
        }
        return new(least, split, shifts, refined);

        static double[] AtKnots(double[] s)
        {
            if (s.Length != Ranges || !s.All(v => double.IsFinite(v) && v >= 0)) throw Bad("4 finite numbers, not negative, per row");
            double[] y = [0, s[0], s[0], Math.Min(s[0], s[1]), s[1], Math.Min(s[1], s[2]), s[2], Math.Min(s[2], s[3]), s[3], s[3], 0];
            for (var i = 1; i < y.Length; i++)
                if (y[i] - y[i - 1] <= Knots[i - 1] - Knots[i]) throw Bad("these numbers would turn the order of two values around");
            return y;
        }
    }

    private static double Logit(double x) => Math.Log(x / (1 - x));

    /// <summary>n = 1..5, v = value shown before, lowest = height of the lowest column. Never lower than v.</summary>
    public double At(int n, double v, int lowest)
    {
        var rows = _shifts[n - 1];
        if (rows.Length == 0 || lowest < LeastHeight || !(v > Least && v < Most)) return v;
        return Moved(rows[rows.Length == 2 && lowest >= SplitHeight ? 1 : 0]!, v);
    }

    /// <summary>The value of a refiner after `moves` moves, on the board of the request.</summary>
    public double Refined(int n, double v, int moves, ContinuationRootRequest request)
    {
        var lowest = ContinuationReliabilityModel.Shape(request.Rows).Lowest;
        var table = _refined[n - 1];
        return table.Length == 0 ? At(n, v, lowest) : lowest < LeastHeight || !(v > Least && v < Most) ? v : Moved(table.Last(t => t.Moves == 1 || t.Moves <= moves).Knots, v);
    }

    private static double Moved(double[] y, double v)
    {
        var x = Logit(v);
        var i = 1;
        while (i < Knots.Length - 1 && x > Knots[i]) i++;
        var shift = y[i - 1] + (y[i] - y[i - 1]) * (x - Knots[i - 1]) / (Knots[i] - Knots[i - 1]);
        return Math.Max(v, 1 / (1 + Math.Exp(-(x + shift))));
    }

    /// <summary>
    /// The result of a complete search with one bag hypothesis as it is shown; ContinuationRootResult.Steps keep the values before. proof: null = none (yet).
    /// The proven bounds hold, and P_n is at least P_(n + 1); only the later one gives way.
    /// </summary>
    internal ContinuationRootResult Apply(ContinuationRootRequest request, ContinuationRootResult result, ContinuationProof? proof)
    {
        var lowest = ContinuationReliabilityModel.Shape(request.Rows).Lowest;
        var v = result.Mean.ToArray();
        var changed = false;
        for (var n = 1; n <= v.Length; n++)
        {
            var before = v[n - 1];
            var moved = Math.Min(At(n, before, lowest), proof?.Bounds[n - 1].Hi ?? 1);
            if (moved > before) v[n - 1] = (float)moved;
            if (n > 1 && v[n - 1] > v[n - 2]) v[n - 1] = v[n - 2];
            changed |= v[n - 1] != before;
        }
        if (!changed) return result;
        var mean = ContinuationProbabilities.FromSpan(v);
        return result with { Mean = mean, Min = mean, Max = mean };
    }

    internal static bool Same(ContinuationValueShift? a, ContinuationValueShift? b) => a is null || b is null ? ReferenceEquals(a, b)
        : a.LeastHeight == b.LeastHeight && a.SplitHeight == b.SplitHeight && a._shifts.Zip(b._shifts).All(p => p.First.Length == p.Second.Length && p.First.Zip(p.Second).All(r => r.First!.SequenceEqual(r.Second!)))
          && a._refined.Zip(b._refined).All(p => p.First.Length == p.Second.Length && p.First.Zip(p.Second).All(r => r.First.Moves == r.Second.Moves && r.First.Knots.SequenceEqual(r.Second.Knots)));
}
