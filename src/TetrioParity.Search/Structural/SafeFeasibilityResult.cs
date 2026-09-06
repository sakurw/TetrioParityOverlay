namespace TetrioParity.Search.Structural;

/// <summary>Possible is only a necessary-condition witness, not an SRS proof.</summary>
public enum SafeFeasibilityStatus
{
    Inconclusive,
    Possible,
    Impossible,
}

/// <summary>Only a complete impossibility proof authorizes a hard prune.</summary>
public readonly record struct SafeFeasibilityResult(SafeFeasibilityStatus Status, long VisitedStates)
{
    public bool CanPrune => Status == SafeFeasibilityStatus.Impossible;
    public bool IsComplete => Status != SafeFeasibilityStatus.Inconclusive;
}

internal sealed class FeasibilityWork(long limit, CancellationToken cancellationToken)
{
    private readonly long _limit = limit >= 0 ? limit : throw new ArgumentOutOfRangeException(nameof(limit));
    public long Visited { get; private set; }

    public bool TryVisit()
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (Visited >= _limit) return false;
        Visited++;
        return true;
    }

    public SafeFeasibilityResult Result(SafeFeasibilityStatus status) => new(status, Visited);
}
