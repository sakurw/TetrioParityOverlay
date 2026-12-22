namespace TetrioParity.ContinuationRuntime;

public sealed partial class ContinuationQueueRootSearch
{
    private readonly ContinuationQueueModel? _metricsModel;

    /// <summary>
    /// The second net (output rule "evals41"). With it, results of the Beam method carry Metrics for the move the search chose, see Moves.
    /// It must have the same rules; Load takes it from the subfolder "metrics".
    /// </summary>
    public ContinuationQueueModel? Metrics
    {
        get => _metricsModel;
        init
        {
            if (value is null) return;
            if (value.Manifest.OutputRule != ContinuationMetrics.OutputRule) throw new InvalidOperationException($"not a net of the other T-spin quantities: {value.Manifest.OutputRule}");
            if (value.RulesId != RulesId) throw new InvalidOperationException("the metrics net has other rules");
            _metricsModel = value;
        }
    }

    /// <summary>Below this P_5 counts as hopeless.</summary>
    private const float Hopeless = 0.02f;

    /// <summary>
    /// The move of the player whose values the net gives (m6_evals.Player), per bag hypothesis: the best one for P_5; if P_5 is hopeless
    /// for P_3; if that is too for P_1. -1 = no move.
    /// </summary>
    private static int[] Moves(float[][] total, int[][] choice) =>
        choice.Select((c, h) => total[h][4] >= Hopeless ? c[4] : total[h][2] >= Hopeless ? c[2] : c[0]).ToArray();

    /// <summary>choice[bag hypothesis]: the chosen root child, -1 = none. fp32: these are few positions.</summary>
    private ContinuationMetrics? EvaluateMetrics(Session s, ContinuationRootRequest request, int[] known, List<Child> children, int[] choice)
    {
        if (s.Metrics is not { } net) return null;
        const int t = ContinuationValueConstants.TIndex;
        // After HOLD the request does not say whether the piece in play was drawn on this turn (stored into an empty hold) or before (swap).
        var nextTKnown = !request.HoldUsed || request.Current != t && request.Hold != t;
        var bags = request.RemainingBagHypotheses;
        var sums = bags.Select(_ => new double[ContinuationMetrics.Count]).ToArray();
        var states = new List<State>();
        var of = new List<(int Bag, double Weight)>();
        for (var h = 0; h < bags.Count; h++) if (choice[h] >= 0) Complete(h, known, bags[h], 1.0);
        if (states.Count > 0)
        {
            var int8 = s.Int8;
            s.Int8 = false;
            var z = net.Evaluate(s, states, out _);
            s.Int8 = int8;
            for (var i = 0; i < states.Count; i++)
            {
                var child = children[choice[of[i].Bag]];
                var v = ContinuationMetrics.AfterMove(ContinuationMetrics.Decode(z.AsSpan(i * ContinuationMetrics.Count, ContinuationMetrics.Count)),
                    child.Kind, child.Kind == 1 && Lines(s, child.Board) == 2, request.Current == t);
                for (var k = 0; k < v.Length; k++) sums[of[i].Bag][k] += of[i].Weight * v[k];
            }
        }
        var after = bags.Select(b => known.Aggregate(b, ContinuationQueueModel.BagAfter)).ToArray();
        int[] pieces = [request.Current, .. known];
        var mean = Enumerable.Range(0, ContinuationMetrics.Count).Select(k => sums.Average(v => v[k])).ToArray();
        return Result(mean, after) with { PerBag = bags.Count == 1 ? [] : sums.Select((v, h) => Result(v, [after[h]])).ToArray() };

        ContinuationMetrics Result(double[] v, int[] left) =>
            ContinuationMetrics.From(v, nextTKnown).ClampByArrival(pieces, request.Hold == t, left) with { VisibleT = Array.IndexOf(pieces, t) + 1 };

        void Complete(int h, int[] queue, int bag, double weight)
        {
            if (queue.Length == MaxN)
            {
                var c = children[choice[h]];
                states.Add(new State(c.Board, c.Hold, s.ContextId(new Context(bag, queue[0], queue[1], queue[2], queue[3], queue[4]))));
                of.Add((h, weight));
                return;
            }
            var g = queue.Aggregate(bag, ContinuationQueueModel.BagAfter);
            for (var p = 0; p < 7; p++) if ((g >> p & 1) != 0) Complete(h, [.. queue, p], bag, weight / int.PopCount(g));
        }
    }

    /// <summary>Lines cleared by a T placed on the root board.</summary>
    private static int Lines(Session s, int board)
    {
        static int Cells(ContinuationStateKey k) => System.Numerics.BitOperations.PopCount(k.A) + System.Numerics.BitOperations.PopCount(k.B)
            + System.Numerics.BitOperations.PopCount(k.C) + System.Numerics.BitOperations.PopCount(k.D & 0xFFFFF);
        return (Cells(s.Boards[0]) + 4 - Cells(s.Boards[board])) / 10;
    }
}
