using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;

namespace TetrioParity.Tetrio.Vision;

internal readonly record struct RenderedPiecePixels(
    int OrientationIndex,
    int OriginX,
    int OriginY,
    int Height,
    int[] Indices);

internal readonly record struct RenderedActiveGhostPair(
    RenderedPiecePixels Active,
    RenderedPiecePixels Ghost,
    int VerticalSeparation);
internal readonly record struct BootstrapBoardHypothesis(
    CellKind[] Cells,
    TetrominoKind CurrentKind,
    int[] RemovedIndices,
    bool CurrentKindConsistent,
    bool MotionObserved);
internal readonly record struct PlacementOutcome(
    CellKind[] Cells,
    int[] ClearedRows);

internal readonly record struct SequenceSelection(
    CellKind[] Cells,
    double Quality,
    int[] ClearedRows,
    int PlacementCount,
    int GarbageRowsAdded,
    IReadOnlyList<VisualPlacementProvenance> PlacementCandidates);
internal readonly record struct SequenceCandidate(
    CellKind[] Cells,
    int[] LatestClearedRows);

internal readonly record struct CandidateMatch(
    CellKind[] Cells,
    int[] ClearedRows,
    int Missing,
    int WrongColor,
    int Extra,
    int UnexpectedExtra,
    double Score,
    int GarbageRowsAdded = 0,
    bool DiscardsVisibleTop = false,
    PlacementProvenanceGroup? PlacementCandidates = null);

internal sealed class PlacementProvenanceGroup
{
    private readonly List<PlacementProvenanceDraft> _candidates = [];

    internal void Add(
        TetrominoKind piece,
        int orientationIndex,
        int originX,
        int originY,
        IReadOnlyList<(int X, int Y)> orientation,
        CellKind[] beforeBottom,
        CellKind[] afterCollapseBottom,
        int[] clearedRows)
    {
        var placedCells = orientation
            .Select(point => new VisualPlacementCell(
                originX + point.X,
                originY + point.Y))
            .OrderBy(static point => point.Y)
            .ThenBy(static point => point.X)
            .ToArray();
        _candidates.Add(new PlacementProvenanceDraft(
            piece,
            orientationIndex,
            originX,
            originY,
            placedCells,
            beforeBottom,
            afterCollapseBottom,
            clearedRows));
    }

    internal IReadOnlyList<VisualPlacementProvenance> Publish()
    {
        if (_candidates.Count == 0)
        {
            return Array.Empty<VisualPlacementProvenance>();
        }

        var published = _candidates
            .Select(static candidate => candidate.Publish())
            .ToArray();
        return VisualPlacementProvenanceGrouping.CanonicalizeSamePostCandidates(
            published);
    }
}

internal readonly record struct PlacementProvenanceDraft(
    TetrominoKind Piece,
    int OrientationIndex,
    int OriginX,
    int OriginY,
    VisualPlacementCell[] PlacedCells,
    CellKind[] BeforeBottom,
    CellKind[] AfterCollapseBottom,
    int[] ClearedRows)
{
    internal VisualPlacementProvenance Publish() => new(
        Piece,
        OrientationIndex,
        OriginX,
        OriginY,
        PlacedCells,
        BeforeBottom,
        AfterCollapseBottom,
        ClearedRows,
        garbageRowsAdded: 0);
}

internal enum TemporalHoldBoundaryHint
{
    Unknown,
    Empty,
    Occupied,
}

internal readonly record struct PendingLockBoundary(
    TetrominoKind Kind,
    long InputBoundaryId,
    long BoundaryTimestampTicks,
    long InferenceTokenId);

internal readonly record struct RawFrameSample(
    long TimestampTicks,
    CellKind[] Cells);

internal sealed class AmbiguousQueueHypothesis
{
    internal AmbiguousQueueHypothesis(
        TetrominoKind[] kinds,
        long[] segmentObservedAtTicks,
        bool[] explicitLocks)
    {
        if (kinds.Length != segmentObservedAtTicks.Length ||
            kinds.Length != explicitLocks.Length)
        {
            throw new ArgumentException("Ambiguous queue hypothesis arrays must have equal lengths.");
        }

        Kinds = kinds;
        SegmentObservedAtTicks = segmentObservedAtTicks;
        ExplicitLocks = explicitLocks;
    }

    internal TetrominoKind[] Kinds { get; }

    internal long[] SegmentObservedAtTicks { get; }

    internal bool[] ExplicitLocks { get; }

    internal int NextCommitCount
    {
        get
        {
            var explicitIndex = Array.IndexOf(ExplicitLocks, true);
            return explicitIndex > 0
                ? explicitIndex
                : Kinds.Length;
        }
    }

    internal AmbiguousQueueHypothesis Clone() => new(
        (TetrominoKind[])Kinds.Clone(),
        (long[])SegmentObservedAtTicks.Clone(),
        (bool[])ExplicitLocks.Clone());

    internal int FindDelayedBoundaryIndex(long boundaryTimestampTicks)
    {
        for (var index = 0; index < Kinds.Length; index++)
        {
            if (!ExplicitLocks[index] &&
                SegmentObservedAtTicks[index] >= boundaryTimestampTicks)
            {
                return index;
            }
        }

        return -1;
    }

    internal AmbiguousQueueHypothesis RemoveAt(int index)
    {
        var kinds = RemoveAt(Kinds, index);
        var timestamps = RemoveAt(SegmentObservedAtTicks, index);
        var explicitLocks = RemoveAt(ExplicitLocks, index);
        return new AmbiguousQueueHypothesis(kinds, timestamps, explicitLocks);
    }

    internal AmbiguousQueueHypothesis RemovePrefix(int count)
    {
        if ((uint)count > Kinds.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(count));
        }

        return new AmbiguousQueueHypothesis(
            Kinds[count..],
            SegmentObservedAtTicks[count..],
            ExplicitLocks[count..]);
    }

    internal static AmbiguousQueueHypothesis Concat(
        AmbiguousQueueHypothesis left,
        AmbiguousQueueHypothesis right) => new(
            [.. left.Kinds, .. right.Kinds],
            [.. left.SegmentObservedAtTicks, .. right.SegmentObservedAtTicks],
            [.. left.ExplicitLocks, .. right.ExplicitLocks]);

    private static T[] RemoveAt<T>(T[] source, int index)
    {
        if ((uint)index >= source.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(index));
        }

        var result = new T[source.Length - 1];
        source.AsSpan(0, index).CopyTo(result);
        source.AsSpan(index + 1).CopyTo(result.AsSpan(index));
        return result;
    }
}

internal sealed record InferredQueueBoundary(
    long TokenId,
    long FrameTimestampTicks)
{
    internal bool IsMatched { get; set; }
}
