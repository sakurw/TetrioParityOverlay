using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;

namespace TetrioParity.Search.Structural;

public enum ConstructionRelevanceStatus
{
    Valid,
    MissingRequiredCells,
    FullRowBeforeTerminal,
    DisconnectedFromGoalCore,
    NoStaticSupportOrder,
    RedundantPlacement,
}

public readonly record struct ConstructionRelevanceResult(
    ConstructionRelevanceStatus Status,
    int? RedundantOccurrenceIndex = null)
{
    public bool IsValid => Status == ConstructionRelevanceStatus.Valid;
}

public interface IConstructionRelevanceValidator
{
    ConstructionRelevanceResult Validate(
        SearchBoard initialBoard,
        TSpinGoal goal,
        IReadOnlyList<PlacedPieceTemplate> placements);
}

/// <summary>
/// Applies the phase-5 construction model before expensive SRS ordering.
/// Static support is necessary but not sufficient for reachability; phase 6
/// remains authoritative for the actual NEXT/HOLD order and movement path.
/// </summary>
public sealed class ConstructionRelevanceValidator(bool requireMinimality = true) : IConstructionRelevanceValidator
{
    public ConstructionRelevanceResult Validate(
        SearchBoard initialBoard,
        TSpinGoal goal,
        IReadOnlyList<PlacedPieceTemplate> placements)
    {
        ArgumentNullException.ThrowIfNull(goal);
        ArgumentNullException.ThrowIfNull(placements);
        return ValidateCore(
            initialBoard,
            goal,
            placements.Select(StructuralPlacementHelpers.ToCanonical).ToArray(),
            placements.Select(static placement => placement.Occurrence.Index).ToArray());
    }

    internal ConstructionRelevanceResult ValidateCore(
        SearchBoard initialBoard,
        TSpinGoal goal,
        IReadOnlyList<CanonicalPlacement> placements,
        IReadOnlyList<int>? occurrenceIds = null)
    {
        var added = StructuralPlacementHelpers.Union(placements);
        var finalBoard = new SearchBoard(initialBoard.Occupancy | added);
        if (!finalBoard.Occupancy.ContainsAll(goal.RequiredOccupied))
        {
            return new ConstructionRelevanceResult(
                ConstructionRelevanceStatus.MissingRequiredCells);
        }

        if (finalBoard.HasFullRows)
        {
            return new ConstructionRelevanceResult(
                ConstructionRelevanceStatus.FullRowBeforeTerminal);
        }

        var localInfluence = ExpandOrthogonally(goal.RequiredEmpty);
        var dependencyAnchor = goal.CoreMask | localInfluence;
        if (!IsConnectedToAnchor(placements, dependencyAnchor))
        {
            return new ConstructionRelevanceResult(
                ConstructionRelevanceStatus.DisconnectedFromGoalCore);
        }

        if (!HasStaticSupportOrder(initialBoard, placements))
        {
            return new ConstructionRelevanceResult(
                ConstructionRelevanceStatus.NoStaticSupportOrder);
        }

        // The declared envelope/connectivity/support model remains in force.
        // Only removal/minimality is optional, both here and in the ordered proof.
        if (!requireMinimality) return new ConstructionRelevanceResult(ConstructionRelevanceStatus.Valid);

        var declaredLocalContribution =
            added &
            dependencyAnchor &
            ~goal.RequiredOccupied &
            ~goal.RequiredEmpty;
        for (var removedIndex = 0; removedIndex < placements.Count; removedIndex++)
        {
            var remaining = placements
                .Where((_, index) => index != removedIndex)
                .ToArray();
            var remainingAdded = StructuralPlacementHelpers.Union(remaining);
            var remainingBoard = new SearchBoard(
                initialBoard.Occupancy | remainingAdded);
            var losesRequired =
                !remainingBoard.Occupancy.ContainsAll(goal.RequiredOccupied);
            var losesDeclaredLocalGeometry =
                !remainingAdded.ContainsAll(declaredLocalContribution);
            var losesDependency =
                !IsConnectedToAnchor(remaining, dependencyAnchor);
            var losesSupport =
                !HasStaticSupportOrder(initialBoard, remaining);

            if (losesRequired ||
                losesDeclaredLocalGeometry ||
                losesDependency ||
                losesSupport)
            {
                continue;
            }

            var occurrenceId = occurrenceIds is not null &&
                removedIndex < occurrenceIds.Count
                    ? occurrenceIds[removedIndex]
                    : removedIndex;
            return new ConstructionRelevanceResult(
                ConstructionRelevanceStatus.RedundantPlacement,
                occurrenceId);
        }

        return new ConstructionRelevanceResult(ConstructionRelevanceStatus.Valid);
    }

    internal static bool HasStaticSupportOrder(
        SearchBoard initialBoard,
        IReadOnlyList<CanonicalPlacement> placements)
    {
        var supported = initialBoard.Occupancy;
        var remaining = Enumerable.Range(0, placements.Count).ToHashSet();
        while (remaining.Count != 0)
        {
            var next = remaining
                .Order()
                .FirstOrDefault(
                    index => IsGroundedAgainst(placements[index].Mask, supported),
                    -1);
            if (next < 0)
            {
                return false;
            }

            supported |= placements[next].Mask;
            remaining.Remove(next);
        }

        return true;
    }

    internal static bool IsConnectedToAnchor(
        IReadOnlyList<CanonicalPlacement> placements,
        SearchBitboard anchor)
    {
        if (placements.Count == 0)
        {
            return true;
        }

        var connected = new HashSet<int>();
        var frontier = new Queue<int>();
        for (var index = 0; index < placements.Count; index++)
        {
            if (!MasksTouch(placements[index].Mask, anchor))
            {
                continue;
            }

            connected.Add(index);
            frontier.Enqueue(index);
        }

        while (frontier.Count != 0)
        {
            var current = frontier.Dequeue();
            for (var candidate = 0; candidate < placements.Count; candidate++)
            {
                if (connected.Contains(candidate) ||
                    !MasksTouch(
                        placements[current].Mask,
                        placements[candidate].Mask))
                {
                    continue;
                }

                connected.Add(candidate);
                frontier.Enqueue(candidate);
            }
        }

        return connected.Count == placements.Count;
    }

    internal static SearchBitboard ExpandOrthogonally(SearchBitboard source)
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

    internal static bool MasksTouch(SearchBitboard left, SearchBitboard right)
    {
        if (left.Intersects(right))
        {
            return true;
        }

        foreach (var cell in left.GetOccupiedCells())
        {
            if (cell.X > 0 && right.IsOccupied(cell.X - 1, cell.Y) ||
                cell.X + 1 < SearchBitboard.Width &&
                right.IsOccupied(cell.X + 1, cell.Y) ||
                cell.Y > 0 && right.IsOccupied(cell.X, cell.Y - 1) ||
                cell.Y + 1 < SearchBitboard.Height &&
                right.IsOccupied(cell.X, cell.Y + 1))
            {
                return true;
            }
        }

        return false;
    }

    private static bool IsGroundedAgainst(
        SearchBitboard placement,
        SearchBitboard occupied)
    {
        foreach (var cell in placement.GetOccupiedCells())
        {
            if (cell.Y == 0 || occupied.IsOccupied(cell.X, cell.Y - 1))
            {
                return true;
            }
        }

        return false;
    }
}
