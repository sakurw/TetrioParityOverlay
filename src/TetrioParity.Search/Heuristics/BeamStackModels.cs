using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Ordering;

namespace TetrioParity.Search.Heuristics;

/// <summary>Operational auxiliary limits; width only postpones a range, never deletes it.</summary>
public sealed record BeamStackOptions(int Width = 4, long MaxWorkStates = 250_000,
    long MaxEstimatedFrontierBytes = 16L * 1024 * 1024)
{
    public BeamStackOptions Validate()
    {
        if (Width is < 1 or > 1024 || MaxWorkStates < 1 || MaxEstimatedFrontierBytes < 1)
            throw new ArgumentOutOfRangeException(nameof(Width));
        return this;
    }
}

public readonly record struct BeamStackPartitionKey(int TotalPieceCount, int TargetClearCount,
    FirstMoveKey FirstMove, RotationState TerminalOrientation, int PivotBand);

public sealed record BeamStackPartitionMetrics(BeamStackPartitionKey Key, long States,
    long DeferredNodes, long Backtracks, long Results, bool IsExhausted);

public sealed record BeamStackMetrics(string Status = "Disabled", long States = 0, long Goals = 0,
    long ExpandedNodes = 0, long DeferredNodes = 0, long Backtracks = 0, long StructuralResults = 0,
    long OrderedCalls = 0, long ExactVerifiedCandidates = 0, long NewVerifiedPaths = 0,
    long NewFirstMoves = 0, long DuplicatePaths = 0, long EmptyRejects = 0, long CoverageRejects = 0,
    long RotationRejects = 0, long IntermediateClearRejects = 0, long PieceFlowRejects = 0,
    long EstimatedResidentBytes = 0, long PeakEstimatedFrontierBytes = 0,
    bool IsExhausted = false, bool IsProvisional = true)
{
    public IReadOnlyList<BeamStackPartitionMetrics> Partitions { get; init; } = [];
    public int ImportedFrontiers { get; init; }
    public long ImportedPrefixLocks { get; init; }
    public long ImportedOrderedCalls { get; init; }
    public long ImportedVerifiedPaths { get; init; }
    public long ImportedExactVerifiedCandidates { get; init; }
}

/// <summary>A sorted finite layer and its resumable half-open beam boundary.</summary>
internal sealed class BeamStackWindow<T>(IReadOnlyList<T> sorted, int width)
{
    internal IReadOnlyList<T> Items { get; } = sorted;
    internal int Start { get; private set; }
    internal int End => Math.Min(Items.Count, Start + width);
    internal int DeferredCount => Items.Count - End;
    internal bool AdvanceBand()
    {
        if (End >= Items.Count) return false;
        Start = End;
        return true;
    }
}
