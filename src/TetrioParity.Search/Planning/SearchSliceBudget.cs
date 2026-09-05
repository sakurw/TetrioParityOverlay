namespace TetrioParity.Search.Planning;

/// <summary>A resumable work quantum, not the lifetime of a search session.</summary>
public sealed record SearchSliceBudget(
    TimeSpan TimeQuantum,
    long StructuralStateQuantum,
    int StructuralResultQuantum,
    long OrderedVerificationQuantum)
{
    public SearchSliceBudget Validate()
    {
        if (TimeQuantum <= TimeSpan.Zero || StructuralStateQuantum <= 0 ||
            StructuralResultQuantum <= 0 || OrderedVerificationQuantum <= 0)
            throw new ArgumentOutOfRangeException(nameof(TimeQuantum), "Every slice allowance must be positive.");
        return this;
    }

    public static SearchSliceBudget Unlimited { get; } = new(TimeSpan.MaxValue, long.MaxValue, int.MaxValue, long.MaxValue);
}
