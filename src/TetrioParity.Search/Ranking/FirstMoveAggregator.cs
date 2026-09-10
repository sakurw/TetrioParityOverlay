using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;

namespace TetrioParity.Search.Ranking;

public interface IFirstMoveAggregator
{
    FirstMoveAggregationResult Aggregate(IEnumerable<RankedTerminalPath> paths);
}

/// <summary>Groups terminal paths without allowing path multiplicity to affect rank.</summary>
public sealed class FirstMoveAggregator : IFirstMoveAggregator
{
    public FirstMoveAggregationResult Aggregate(IEnumerable<RankedTerminalPath> paths)
    {
        ArgumentNullException.ThrowIfNull(paths);
        var groups = new Dictionary<FirstMoveKey, Accumulator>();
        foreach (var path in paths)
        {
            ArgumentNullException.ThrowIfNull(path);
            if (!groups.TryGetValue(path.FirstMove, out var group))
            {
                groups.Add(path.FirstMove, new Accumulator(path));
                continue;
            }

            group.Add(path);
        }

        return new FirstMoveAggregationResult(
            groups.Select(static pair => pair.Value.Build(pair.Key))
                .OrderBy(static item => item.BestPath, TerminalPathPresentationComparer.Instance)
                .ToArray());
    }

    private sealed class Accumulator
    {
        private RankedTerminalPath _bestPath;
        private long _totalPathCount;
        private int _terminalCandidateCount;

        public Accumulator(RankedTerminalPath first)
        {
            _bestPath = first;
            _totalPathCount = first.PathMultiplicity;
            _terminalCandidateCount = 1;
        }

        public void Add(RankedTerminalPath path)
        {
            _totalPathCount = SaturatingAdd(_totalPathCount, path.PathMultiplicity);
            _terminalCandidateCount = _terminalCandidateCount == int.MaxValue
                ? int.MaxValue
                : _terminalCandidateCount + 1;
            if (TerminalPathPresentationComparer.Instance.Compare(path, _bestPath) < 0)
            {
                _bestPath = path;
            }
        }

        public RankedFirstMove Build(FirstMoveKey key) =>
            new(key, _bestPath, _totalPathCount, _terminalCandidateCount);

        private static long SaturatingAdd(long left, long right) =>
            left > long.MaxValue - right ? long.MaxValue : left + right;
    }
}

/// <summary>Certainty, fewer post-spin holes, clears, quality, Full over Mini, then fewer pieces.</summary>
public sealed class LineClearFirstParityRankComparer : IComparer<ParityRank>
{
    public static LineClearFirstParityRankComparer Instance { get; } = new();

    public int Compare(ParityRank left, ParityRank right)
    {
        var confirmed = right.IsQualityConfirmed.CompareTo(left.IsQualityConfirmed);
        if (confirmed != 0) return confirmed;

        var holes = left.PostSpinHoleCount.CompareTo(right.PostSpinHoleCount);
        if (holes != 0) return holes;

        var roughness = left.TerrainRoughness.CompareTo(right.TerrainRoughness);
        if (roughness != 0) return roughness;

        var clears = right.LineClearCount.CompareTo(left.LineClearCount);
        if (clears != 0) return clears;

        var quality = right.Quality.CompareTo(left.Quality);
        if (quality != 0) return quality;

        var mini = left.IsMini.CompareTo(right.IsMini);
        return mini != 0 ? mini : left.TotalPieceCount.CompareTo(right.TotalPieceCount);
    }
}

/// <summary>
/// Adds display-only tie-breaks after the sole CLEAR rank. None of these
/// fields can establish an optimality certificate.
/// </summary>
public sealed class TerminalPathPresentationComparer : IComparer<RankedTerminalPath>
{
    public static TerminalPathPresentationComparer Instance { get; } = new();

    public int Compare(RankedTerminalPath? left, RankedTerminalPath? right)
    {
        if (ReferenceEquals(left, right))
        {
            return 0;
        }

        if (left is null)
        {
            return 1;
        }

        if (right is null)
        {
            return -1;
        }

        var rank = LineClearFirstParityRankComparer.Instance.Compare(left.Rank, right.Rank);
        if (rank != 0)
        {
            return rank;
        }

        var hold = left.HoldUseCount.CompareTo(right.HoldUseCount);
        var orientation = OrientationPriority(left.FirstMove.Rotation)
            .CompareTo(OrientationPriority(right.FirstMove.Rotation));
        if (orientation != 0)
        {
            return orientation;
        }

        if (hold != 0)
        {
            return hold;
        }

        var input = CompareNullableCost(left.InputCost, right.InputCost);
        if (input != 0)
        {
            return input;
        }

        var first = CompareFirstMove(left.FirstMove, right.FirstMove);
        return first != 0
            ? first
            : StringComparer.Ordinal.Compare(left.StableKey, right.StableKey);
    }

    private static int CompareFirstMove(FirstMoveKey left, FirstMoveKey right)
    {
        var hold = left.UsesHoldBeforePlacement.CompareTo(right.UsesHoldBeforePlacement);
        if (hold != 0)
        {
            return hold;
        }

        var piece = left.Piece.CompareTo(right.Piece);
        if (piece != 0)
        {
            return piece;
        }

        var rotation = OrientationPriority(left.Rotation).CompareTo(OrientationPriority(right.Rotation));
        if (rotation != 0)
        {
            return rotation;
        }

        var y = left.OriginY.CompareTo(right.OriginY);
        return y != 0 ? y : left.OriginX.CompareTo(right.OriginX);
    }

    private static int CompareNullableCost(int? left, int? right)
    {
        if (left is null)
        {
            return right is null ? 0 : 1;
        }

        return right is null ? -1 : left.Value.CompareTo(right.Value);
    }

    // Display preference only. Left and right share a tier; neither can change
    // the parity rank or certify a better search result.
    private static int OrientationPriority(RotationState rotation) => PracticalRotationOrder.Priority(rotation);
}
