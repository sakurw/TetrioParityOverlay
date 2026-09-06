using System.Collections.ObjectModel;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;

namespace TetrioParity.Search.Oracle;

/// <summary>One setup placement produced by the independent small-N oracle.</summary>
public sealed record OraclePlacedPiece(
    int OccurrenceIndex,
    CellKind Piece,
    RotationState Rotation,
    int OriginX,
    int OriginY,
    SearchBitboard Mask)
{
    public string PlacementKey => StructuralOracleKeys.Placement(Piece, Mask);
}

/// <summary>A complete unordered setup-piece structure.</summary>
public sealed class OracleStructuralConstruction
{
    private readonly IReadOnlyList<OraclePlacedPiece> _placements;

    public OracleStructuralConstruction(
        IEnumerable<OraclePlacedPiece> placements,
        SearchBoard setupBoard)
    {
        ArgumentNullException.ThrowIfNull(placements);
        _placements = new ReadOnlyCollection<OraclePlacedPiece>(
            placements
                .OrderBy(static placement => placement.Piece)
                .ThenBy(static placement => placement.PlacementKey, StringComparer.Ordinal)
                .ToArray());
        SetupBoard = setupBoard;
        StableKey = StructuralOracleKeys.Construction(_placements);
    }

    public IReadOnlyList<OraclePlacedPiece> Placements => _placements;

    public SearchBoard SetupBoard { get; }

    public string StableKey { get; }
}

/// <summary>Exhaustive oracle output and an informational traversal count.</summary>
public sealed class StructuralOracleResult
{
    public StructuralOracleResult(
        IEnumerable<OracleStructuralConstruction> constructions,
        long visitedCombinations)
    {
        ArgumentNullException.ThrowIfNull(constructions);
        if (visitedCombinations < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(visitedCombinations));
        }

        Constructions = new ReadOnlyCollection<OracleStructuralConstruction>(
            constructions.OrderBy(static item => item.StableKey, StringComparer.Ordinal).ToArray());
        VisitedCombinations = visitedCombinations;
    }

    public IReadOnlyList<OracleStructuralConstruction> Constructions { get; }

    public long VisitedCombinations { get; }
}

public interface IForwardStructuralOracle
{
    StructuralOracleResult Enumerate(
        SearchBoard board,
        TSpinGoal goal,
        int maxSetupPieces = 2,
        CancellationToken cancellationToken = default);
}

/// <summary>
/// Deliberately simple forward Cartesian enumerator for differential tests.
/// It does not use the goal-first solver's exact-cover, MRV, memoization, or
/// scaffold decomposition, so matching result sets provide independent evidence.
/// </summary>
public sealed class ForwardStructuralOracle : IForwardStructuralOracle
{
    public StructuralOracleResult Enumerate(
        SearchBoard board,
        TSpinGoal goal,
        int maxSetupPieces = 2,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(goal);
        if (maxSetupPieces is < 0 or > 2)
        {
            throw new ArgumentOutOfRangeException(
                nameof(maxSetupPieces),
                maxSetupPieces,
                "The exhaustive structural oracle is intentionally limited to 0..2 setup pieces.");
        }

        var occurrences = GetSetupOccurrences(goal);
        if (occurrences.Length > maxSetupPieces)
        {
            throw new ArgumentException(
                $"The goal has {occurrences.Length} setup pieces; the oracle limit is {maxSetupPieces}.",
                nameof(goal));
        }

        if (board.HasFullRows || board.Occupancy.Intersects(goal.RequiredEmpty))
        {
            return new StructuralOracleResult([], visitedCombinations: 0);
        }

        var terminalMask = ToMask(goal.TerminalT.Cells);
        if (board.Occupancy.Intersects(terminalMask))
        {
            return new StructuralOracleResult([], visitedCombinations: 0);
        }

        var candidatesByPiece = occurrences
            .Select(static occurrence => occurrence.Piece)
            .Distinct()
            .ToDictionary(
                static piece => piece,
                piece => GeneratePlacements(
                    piece,
                    board,
                    goal,
                    terminalMask,
                    cancellationToken));

        var results = new Dictionary<string, OracleStructuralConstruction>(StringComparer.Ordinal);
        var selected = new List<EnumeratedPlacement>(occurrences.Length);
        long visitedCombinations = 0;

        Visit(
            depth: 0,
            occupied: board.Occupancy,
            previousSamePieceOrdinal: -1);

        return new StructuralOracleResult(results.Values, visitedCombinations);

        void Visit(int depth, SearchBitboard occupied, int previousSamePieceOrdinal)
        {
            cancellationToken.ThrowIfCancellationRequested();
            visitedCombinations++;
            if (depth == occurrences.Length)
            {
                if (!IsCompleteStructure(board, goal, selected, occupied))
                {
                    return;
                }

                var placements = selected.Select(item => new OraclePlacedPiece(
                    occurrences[item.OccurrenceDepth].OriginalIndex,
                    item.Candidate.Piece,
                    item.Candidate.Rotation,
                    item.Candidate.OriginX,
                    item.Candidate.OriginY,
                    item.Candidate.Mask));
                var construction = new OracleStructuralConstruction(
                    placements,
                    new SearchBoard(occupied));
                results.TryAdd(construction.StableKey, construction);
                return;
            }

            var occurrence = occurrences[depth];
            var sameAsPrevious = depth > 0 && occurrences[depth - 1].Piece == occurrence.Piece;
            var minimumOrdinal = sameAsPrevious ? previousSamePieceOrdinal + 1 : 0;
            var candidates = candidatesByPiece[occurrence.Piece];
            for (var candidateOrdinal = minimumOrdinal;
                 candidateOrdinal < candidates.Count;
                 candidateOrdinal++)
            {
                var candidate = candidates[candidateOrdinal];
                if (occupied.Intersects(candidate.Mask))
                {
                    continue;
                }

                var nextOccupied = occupied | candidate.Mask;
                if (HasFullRow(nextOccupied))
                {
                    continue;
                }

                selected.Add(new EnumeratedPlacement(depth, candidate));
                Visit(depth + 1, nextOccupied, candidateOrdinal);
                selected.RemoveAt(selected.Count - 1);
            }
        }
    }

    private static SetupOccurrence[] GetSetupOccurrences(TSpinGoal goal) =>
        goal.PieceFlowPlan.Turns
            .Select((turn, planIndex) => new { Turn = turn, PlanIndex = planIndex })
            .Where(item => item.PlanIndex != goal.PieceFlowPlan.TerminalTurnIndex)
            .Select((item, setupIndex) => new SetupOccurrence(
                setupIndex,
                item.Turn.Piece))
            .OrderBy(static occurrence => occurrence.Piece)
            .ThenBy(static occurrence => occurrence.OriginalIndex)
            .ToArray();

    private static IReadOnlyList<PlacementCandidate> GeneratePlacements(
        CellKind piece,
        SearchBoard board,
        TSpinGoal goal,
        SearchBitboard terminalMask,
        CancellationToken cancellationToken)
    {
        var byMask = new Dictionary<SearchBitboard, PlacementCandidate>();
        foreach (var rotation in Enum.GetValues<RotationState>())
        {
            var local = TetrominoGeometry.GetLocalCells(piece, rotation);
            var minLocalX = local.Min(static cell => cell.X);
            var maxLocalX = local.Max(static cell => cell.X);
            var minLocalY = local.Min(static cell => cell.Y);
            var maxLocalY = local.Max(static cell => cell.Y);
            var minOriginX = goal.Envelope.MinX - minLocalX;
            var maxOriginX = goal.Envelope.MaxXExclusive - 1 - maxLocalX;
            var minOriginY = goal.Envelope.MinY - minLocalY;
            var maxOriginY = goal.Envelope.MaxYExclusive - 1 - maxLocalY;

            for (var originY = minOriginY; originY <= maxOriginY; originY++)
            {
                for (var originX = minOriginX; originX <= maxOriginX; originX++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    var cells = TetrominoGeometry.GetAbsoluteCells(
                        piece,
                        rotation,
                        originX,
                        originY);
                    var mask = ToMask(cells);
                    if (board.Occupancy.Intersects(mask) ||
                        goal.RequiredEmpty.Intersects(mask) ||
                        terminalMask.Intersects(mask))
                    {
                        continue;
                    }

                    var candidate = new PlacementCandidate(
                        piece,
                        rotation,
                        originX,
                        originY,
                        mask,
                        StructuralOracleKeys.Mask(mask));
                    if (!byMask.TryGetValue(mask, out var existing) ||
                        ComparePose(candidate, existing) < 0)
                    {
                        byMask[mask] = candidate;
                    }
                }
            }
        }

        return new ReadOnlyCollection<PlacementCandidate>(
            byMask.Values
                .OrderBy(static candidate => candidate.MaskKey, StringComparer.Ordinal)
                .ThenBy(static candidate => candidate.Rotation)
                .ThenBy(static candidate => candidate.OriginY)
                .ThenBy(static candidate => candidate.OriginX)
                .ToArray());
    }

    private static int ComparePose(PlacementCandidate left, PlacementCandidate right)
    {
        var rotation = left.Rotation.CompareTo(right.Rotation);
        if (rotation != 0)
        {
            return rotation;
        }

        var y = left.OriginY.CompareTo(right.OriginY);
        return y != 0 ? y : left.OriginX.CompareTo(right.OriginX);
    }

    private static bool IsCompleteStructure(
        SearchBoard initialBoard,
        TSpinGoal goal,
        IReadOnlyList<EnumeratedPlacement> selected,
        SearchBitboard finalOccupied)
    {
        var dependencyAnchor = goal.CoreMask | ExpandOrthogonally(goal.RequiredEmpty);
        // Independently collect the declared final-rotation dependency cells;
        // do not call the production relevance helper or either solver.
        if (goal.Core.FinalRotationAlternatives is { } rotations)
            foreach (var alternative in rotations.Alternatives)
            {
                dependencyAnchor |= alternative.RequiredEmptyBefore | alternative.SupportAny;
                foreach (var blocker in alternative.EarlierKickMustHit) dependencyAnchor |= blocker;
            }
        if (!finalOccupied.ContainsAll(goal.Core.LineRequiredMask) ||
            !finalOccupied.ContainsAll(goal.RequiredOccupied) ||
            HasFullRow(finalOccupied) ||
            !IsCoreConnected(dependencyAnchor, selected) ||
            !HasStaticSupportOrder(initialBoard.Occupancy, selected))
        {
            return false;
        }

        var selectedOptionalCore = SearchBitboard.Empty;
        foreach (var placement in selected)
        {
            selectedOptionalCore |= placement.Candidate.Mask &
                dependencyAnchor &
                ~goal.RequiredOccupied;
        }

        for (var removed = 0; removed < selected.Count; removed++)
        {
            var remaining = selected
                .Where((_, index) => index != removed)
                .ToArray();
            var remainingOccupied = initialBoard.Occupancy;
            foreach (var placement in remaining)
            {
                remainingOccupied |= placement.Candidate.Mask;
            }

            var removalPreservesEverything =
                remainingOccupied.ContainsAll(goal.Core.LineRequiredMask) &&
                remainingOccupied.ContainsAll(goal.RequiredOccupied) &&
                remainingOccupied.ContainsAll(selectedOptionalCore) &&
                IsCoreConnected(dependencyAnchor, remaining) &&
                HasStaticSupportOrder(initialBoard.Occupancy, remaining);
            if (removalPreservesEverything)
            {
                return false;
            }
        }

        return true;
    }

    private static bool IsCoreConnected(
        SearchBitboard coreMask,
        IReadOnlyList<EnumeratedPlacement> placements)
    {
        if (placements.Count == 0)
        {
            return true;
        }

        var connectedMask = coreMask;
        var connected = new bool[placements.Count];
        var connectedCount = 0;
        var changed = true;
        while (changed)
        {
            changed = false;
            for (var index = 0; index < placements.Count; index++)
            {
                if (connected[index] ||
                    !TouchesOrIntersects(placements[index].Candidate.Mask, connectedMask))
                {
                    continue;
                }

                connected[index] = true;
                connectedCount++;
                connectedMask |= placements[index].Candidate.Mask;
                changed = true;
            }
        }

        return connectedCount == placements.Count;
    }

    private static bool HasStaticSupportOrder(
        SearchBitboard initialOccupied,
        IReadOnlyList<EnumeratedPlacement> placements)
    {
        var support = initialOccupied;
        var placed = new bool[placements.Count];
        var placedCount = 0;
        var changed = true;
        while (changed)
        {
            changed = false;
            for (var index = 0; index < placements.Count; index++)
            {
                if (placed[index] || !IsSupported(placements[index].Candidate.Mask, support))
                {
                    continue;
                }

                placed[index] = true;
                placedCount++;
                support |= placements[index].Candidate.Mask;
                changed = true;
            }
        }

        return placedCount == placements.Count;
    }

    private static bool IsSupported(SearchBitboard placement, SearchBitboard support)
    {
        foreach (var cell in placement.GetOccupiedCells())
        {
            if (cell.Y == 0 || support.IsOccupied(cell.X, cell.Y - 1))
            {
                return true;
            }
        }

        return false;
    }

    private static bool TouchesOrIntersects(SearchBitboard left, SearchBitboard right)
    {
        if (left.Intersects(right))
        {
            return true;
        }

        foreach (var cell in left.GetOccupiedCells())
        {
            if ((cell.X > 0 && right.IsOccupied(cell.X - 1, cell.Y)) ||
                (cell.X + 1 < SearchBitboard.Width && right.IsOccupied(cell.X + 1, cell.Y)) ||
                (cell.Y > 0 && right.IsOccupied(cell.X, cell.Y - 1)) ||
                (cell.Y + 1 < SearchBitboard.Height && right.IsOccupied(cell.X, cell.Y + 1)))
            {
                return true;
            }
        }

        return false;
    }

    private static SearchBitboard ExpandOrthogonally(SearchBitboard source)
    {
        var result = source;
        foreach (var cell in source.GetOccupiedCells())
        {
            if (cell.X > 0)
            {
                result = result.WithCell(cell.X - 1, cell.Y);
            }

            if (cell.X + 1 < SearchBitboard.Width)
            {
                result = result.WithCell(cell.X + 1, cell.Y);
            }

            if (cell.Y > 0)
            {
                result = result.WithCell(cell.X, cell.Y - 1);
            }

            if (cell.Y + 1 < SearchBitboard.Height)
            {
                result = result.WithCell(cell.X, cell.Y + 1);
            }
        }

        return result;
    }

    private static bool HasFullRow(SearchBitboard occupied)
    {
        for (var y = 0; y < SearchBitboard.Height; y++)
        {
            if (occupied.IsRowFull(y))
            {
                return true;
            }
        }

        return false;
    }

    private static SearchBitboard ToMask(IEnumerable<GameplayGridPoint> cells)
    {
        var result = SearchBitboard.Empty;
        foreach (var cell in cells)
        {
            if ((uint)cell.X >= SearchBitboard.Width ||
                (uint)cell.Y >= SearchBitboard.Height)
            {
                throw new ArgumentException("A structural mask contains an out-of-board cell.", nameof(cells));
            }

            result = result.WithCell(cell.X, cell.Y);
        }

        return result;
    }

    private readonly record struct SetupOccurrence(int OriginalIndex, CellKind Piece);

    private sealed record PlacementCandidate(
        CellKind Piece,
        RotationState Rotation,
        int OriginX,
        int OriginY,
        SearchBitboard Mask,
        string MaskKey);

    private readonly record struct EnumeratedPlacement(
        int OccurrenceDepth,
        PlacementCandidate Candidate);
}

/// <summary>Canonical keys shared only by oracle results and differential tests.</summary>
public static class StructuralOracleKeys
{
    public static string Construction(IEnumerable<OraclePlacedPiece> placements)
    {
        ArgumentNullException.ThrowIfNull(placements);
        return string.Join('|', placements
            .Select(static placement => placement.PlacementKey)
            .Order(StringComparer.Ordinal));
    }

    public static string Placement(CellKind piece, SearchBitboard mask) =>
        $"{(int)piece}:{Mask(mask)}";

    public static string Mask(SearchBitboard mask)
    {
        Span<ulong> words = stackalloc ulong[SearchBitboard.WordCount];
        mask.CopyWordsTo(words);
        return string.Join('.', words.ToArray().Select(static word => word.ToString("X16")));
    }
}
