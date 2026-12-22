// The second net ("evals41", benchmarks/m6_evals.py): other T-spin quantities of a position. All of them are values UNDER THE PLAY THAT
// AIMS AT P_5 (at P_3 or P_1 when that is hopeless), not optima of their own. So they are never maximised: the net is asked about the position after the move that the search
// chose for P_5, and the answer is turned into the value of that move.
namespace TetrioParity.ContinuationRuntime;

/// <summary>
/// Values of the position on the move (mean over bag hypotheses and unseen NEXT pieces). A "turn" is one piece drawn.
/// Spins[n - 1]: at least n T-spins, n = 1..10. Attack[n - 1]: expected attack of the next n T-spins (mini 0, mini double 1, single 2,
/// double 4, triple 6; no back-to-back or combo). Kinds: the next T-spin exists and is mini / single / double / triple.
/// Within[k - 1]: a T-spin within k turns, k = 1..14. Big: at least 1 / 2 full doubles or triples. NextT: the next T that is drawn is spun on
/// that turn; null when the request does not tell whether a T in play was drawn on this turn (HOLD used).
/// </summary>
public sealed record ContinuationMetrics(
    IReadOnlyList<double> Spins, IReadOnlyList<double> Attack, IReadOnlyList<double> Kinds, IReadOnlyList<double> Within, IReadOnlyList<double> Big, double? NextT)
{
    public const string OutputRule = "evals41";
    public const int Count = 41;
    private const int S = 0, A = 10, K = 20, F = 24, Q = 38, D = 40;

    /// <summary>Expected T-spins before the dead end, counted up to 10.</summary>
    public double ExpectedSpins => Spins.Sum();
    /// <summary>Expected attack of at most the next 10 T-spins.</summary>
    public double ExpectedAttack => Attack[^1];

    /// <summary>Turn on which the first visible T is drawn (1 = the current piece); 0: none is visible.</summary>
    public int VisibleT { get; init; }

    /// <summary>The values for every bag hypothesis alone; empty when there is only one.</summary>
    public IReadOnlyList<ContinuationMetrics> PerBag { get; init; } = [];

    /// <summary>The chosen move is a T-spin for every bag hypothesis (no other move has a value for the first turn). The mean of ones is 1 up to rounding.</summary>
    public bool SpinsNow => Within[0] >= 1 - 1e-9;

    /// <summary>Raw outputs -> values (m6_evals.decode_log; attack is not divided).</summary>
    internal static double[] Decode(ReadOnlySpan<float> z)
    {
        var v = new double[Count];
        var p = 1.0;
        for (var n = 0; n < 10; n++)
        {
            v[S + n] = p *= Sigmoid(z[S + n]);
            v[A + n] = 6 * (n + 1) * Sigmoid(z[A + n]);
        }
        var top = Math.Max(Math.Max(z[K], z[K + 1]), Math.Max(z[K + 2], z[K + 3]));
        var sum = 0.0;
        for (var k = 0; k < 4; k++) sum += v[K + k] = Math.Exp(z[K + k] - top);
        for (var k = 0; k < 4; k++) v[K + k] *= v[S] / sum;
        p = v[S];
        for (var k = 13; k >= 0; k--) v[F + k] = p *= Sigmoid(z[F + k]);
        v[Q] = v[S] * Sigmoid(z[Q]);
        v[Q + 1] = v[Q] * Sigmoid(z[Q + 1]);
        v[D] = Sigmoid(z[D]);
        return v;

        static double Sigmoid(double x) => 1 / (1 + Math.Exp(-x));
    }

    /// <summary>
    /// Value of the position after a move -> value of the move (m6_evals.after_move). kind: 0 no spin, 1 mini, 2 / 3 / 4 full single /
    /// double / triple; doubleMini: a mini that clears two lines; drawnT: the piece drawn on this turn is a T.
    /// </summary>
    internal static double[] AfterMove(double[] v, int kind, bool doubleMini, bool drawnT)
    {
        var r = (double[])v.Clone();
        if (drawnT) r[D] = kind != 0 ? 1 : 0;
        if (kind == 0)
        {
            r[F] = 0;
            Array.Copy(v, F, r, F + 1, 13);
            return r;
        }
        double attack = kind switch { 1 => doubleMini ? 1 : 0, 2 => 2, 3 => 4, _ => 6 };
        r[S] = 1;
        Array.Copy(v, S, r, S + 1, 9);
        for (var n = 0; n < 10; n++) r[A + n] = attack + (n == 0 ? 0 : v[A + n - 1]);
        for (var k = 0; k < 4; k++) r[K + k] = k == kind - 1 ? 1 : 0;
        for (var k = 0; k < 14; k++) r[F + k] = 1;
        if (kind >= 3) (r[Q], r[Q + 1]) = (1, v[Q]);
        return r;
    }

    internal static ContinuationMetrics From(double[] v, bool nextTKnown) =>
        new(v[S..A], v[A..K], v[K..F], v[F..Q], v[Q..D], nextTKnown ? v[D] : null);

    /// <summary>
    /// Made consistent with the P_1..P_5 shown next to it and with itself. best: values of the best play, so this play reaches n T-spins at
    /// most that often (proven bounds are already in them). The other rules hold for every way of playing: a next T-spin that is a double or
    /// triple counts for Big[0]; Big[0] without one needs a second T-spin; a T that is visible is spun on its turn only if there is a T-spin
    /// within that many turns; the attack is at most that of the next kind and 6 for every further T-spin. All rules are linear, so they
    /// also hold for means over bag hypotheses.
    /// </summary>
    public ContinuationMetrics Fit(ContinuationProbabilities best)
    {
        var spins = Spins.Select((x, i) => Math.Min(x, best[Math.Min(i + 1, ContinuationValueConstants.MaxN)])).ToArray();
        var (one, two) = (spins[0], spins[1]);
        var scale = Math.Min(1, one / Math.Max(Kinds.Sum(), 1e-300));
        var kinds = Kinds.Select(x => x * scale).ToArray();
        var within = Within.Select(x => Math.Min(x, one)).ToArray();
        var full = kinds[2] + kinds[3];
        var big = Math.Min(Math.Max(Big[0], full), Math.Min(one, full + two));
        var attack = new double[Attack.Count];
        var most = kinds[0] + 2 * kinds[1] + 4 * kinds[2] + 6 * kinds[3];
        for (var n = 0; n < attack.Length; n++)
        {
            if (n > 0) most += 6 * spins[n];
            attack[n] = Math.Min(Attack[n], most);
        }
        return this with
        {
            Spins = spins, Attack = attack, Kinds = kinds, Within = within, Big = [big, Math.Min(Big[1], Math.Min(two, big))],
            NextT = NextT is { } t ? Math.Min(t, VisibleT > 0 ? within[VisibleT - 1] : one) : null,
        };
    }
    /// <summary>
    /// Within[k - 1] moved below the chance that a T has been seen by turn k at all: a T-spin needs one. pieces: current, then the visible
    /// NEXT pieces; hasT: the hold is a T; bags: possible sets left after the last visible piece.
    /// </summary>
    internal ContinuationMetrics ClampByArrival(IReadOnlyList<int> pieces, bool hasT, IReadOnlyList<int> bags)
    {
        const int t = ContinuationValueConstants.TIndex;
        if (hasT) return this;
        var within = Within.ToArray();
        for (var k = 1; k <= within.Length; k++)
        {
            if (pieces.Take(k).Contains(t)) break;
            within[k - 1] = Math.Min(within[k - 1], k <= pieces.Count ? 0 : bags.Average(b => Arrived(b, k - pieces.Count)));
        }
        return this with { Within = within };

        // chance that a T is among the next `draws` pieces
        static double Arrived(int bag, int draws)
        {
            var left = int.PopCount(bag);
            if ((bag >> t & 1) != 0) return Math.Min(1, (double)draws / left);
            return draws <= left ? 0 : Math.Min(1, (draws - left) / 7.0);
        }
    }
}
