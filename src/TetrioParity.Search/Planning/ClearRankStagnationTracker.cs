using TetrioParity.Search.Ranking;

namespace TetrioParity.Search.Planning;

/// <summary>
/// Tracks only the semantic CLEAR rank vector. Presentation tie breaks, path counts,
/// and additional lower-ranked candidates do not count as ranking improvement.
/// </summary>
internal sealed class ClearRankStagnationTracker(long threshold)
{
    private ParityRank[] _previous = [];

    internal long Threshold { get; } = threshold > 0
        ? threshold
        : throw new ArgumentOutOfRangeException(nameof(threshold));
    internal long WorkSinceImprovement { get; private set; }

    internal void Initialize(IReadOnlyList<ParityRank> ranks)
    {
        ArgumentNullException.ThrowIfNull(ranks);
        _previous = ranks.ToArray();
        WorkSinceImprovement = 0;
    }

    internal bool Observe(IReadOnlyList<ParityRank> ranks, long workDelta)
    {
        ArgumentNullException.ThrowIfNull(ranks);
        if (workDelta < 0) throw new ArgumentOutOfRangeException(nameof(workDelta));
        if (SemanticImprovement(ranks, _previous)) WorkSinceImprovement = 0;
        else WorkSinceImprovement = SaturatingAdd(WorkSinceImprovement, workDelta);
        _previous = ranks.ToArray();
        return WorkSinceImprovement >= Threshold;
    }

    internal static bool SemanticImprovement(IReadOnlyList<ParityRank> current, IReadOnlyList<ParityRank> previous)
    {
        ArgumentNullException.ThrowIfNull(current);
        ArgumentNullException.ThrowIfNull(previous);
        if (previous.Count == 0) return current.Count > 0;
        var comparer = LineClearFirstParityRankComparer.Instance;
        for (var index = 0; index < Math.Min(current.Count, previous.Count); index++)
        {
            var comparison = comparer.Compare(current[index], previous[index]);
            if (comparison != 0) return comparison < 0;
        }
        return false;
    }

    private static long SaturatingAdd(long left, long right) =>
        right > 0 && left > long.MaxValue - right ? long.MaxValue : left + right;
}
