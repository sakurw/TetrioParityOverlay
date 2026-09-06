using TetrioParity.Core.Domain;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;

namespace TetrioParity.Search.Structural;

/// <summary>
/// Exact-cover search for the target-line cells that are still empty before
/// the terminal T. Piece counts are a multiset; equal-kind occurrence
/// assignments are materialized only after a geometry set is complete.
/// </summary>
public sealed class LineFillExactCoverSolver : ILineFillExactCoverSolver
{
    public IEnumerable<PartialConstruction> Solve(
        SearchBoard board,
        TSpinGoal goal,
        IReadOnlyList<PieceOccurrence> setupPieces,
        SearchBudget budget,
        CancellationToken cancellationToken)
    {
        var context = new StructuralSearchContext(
            budget ?? throw new ArgumentNullException(nameof(budget)),
            cancellationToken);
        var catalog = new CanonicalPlacementCatalog(
            board,
            goal.Envelope,
            goal.RequiredEmpty,
            context);
        return SolveCore(board, goal, setupPieces, context, catalog);
    }

    internal IReadOnlyList<PartialConstruction> SolveCore(
        SearchBoard board,
        TSpinGoal goal,
        IReadOnlyList<PieceOccurrence> setupPieces,
        StructuralSearchContext context,
        CanonicalPlacementCatalog catalog)
    {
        ArgumentNullException.ThrowIfNull(goal);
        ArgumentNullException.ThrowIfNull(setupPieces);
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(catalog);
        ValidateOccurrences(goal, setupPieces);
        context.CheckCancellation();

        if (board.HasFullRows || goal.RequiredEmpty.Intersects(board.Occupancy))
        {
            return [];
        }

        var missingRequired = goal.Core.LineRequiredMask & ~board.Occupancy;
        if (missingRequired.OccupiedCount == 0)
        {
            if (!context.VisitLineFill())
            {
                return [];
            }

            context.RecordLineFillPartial();
            return
            [
                new PartialConstruction(
                    [],
                    board,
                    setupPieces),
            ];
        }

        var candidatesByPiece = setupPieces
            .Select(static occurrence => occurrence.Piece)
            .Distinct()
            .Order()
            .ToDictionary(
                static piece => piece,
                piece => (IReadOnlyList<CanonicalPlacement>)catalog.Get(piece)
                    .Where(placement => placement.Mask.Intersects(missingRequired))
                    .ToArray());

        var remainingCounts = StructuralPieceCounts.From(setupPieces);
        var selected = new List<CanonicalPlacement>();
        var partials = new Dictionary<string, PartialConstruction>(StringComparer.Ordinal);
        var dead = new HashSet<LineFillStateKey>();
        Search(
            board,
            goal,
            setupPieces,
            candidatesByPiece,
            missingRequired,
            SearchBitboard.Empty,
            remainingCounts,
            selected,
            partials,
            dead,
            context,
            catalog);

        return partials
            .OrderBy(static pair => pair.Key, StringComparer.Ordinal)
            .Select(static pair => pair.Value)
            .ToArray();
    }

    private static bool Search(
        SearchBoard initialBoard,
        TSpinGoal goal,
        IReadOnlyList<PieceOccurrence> setupPieces,
        IReadOnlyDictionary<CellKind, IReadOnlyList<CanonicalPlacement>> candidatesByPiece,
        SearchBitboard remainingRequired,
        SearchBitboard addedOccupancy,
        StructuralPieceCounts remainingCounts,
        List<CanonicalPlacement> selected,
        Dictionary<string, PartialConstruction> partials,
        HashSet<LineFillStateKey> dead,
        StructuralSearchContext context,
        CanonicalPlacementCatalog catalog)
    {
        context.CheckCancellation();
        if (context.IsStopped)
        {
            return false;
        }

        if (!context.VisitLineFill())
        {
            return false;
        }

        if (StructuralFeasibilityPruning.SurvivingRotations(goal, initialBoard.Occupancy | addedOccupancy,
            StructuralFeasibilityPruning.InitialRotations(goal), context).IsZero)
            return false;

        if (remainingRequired.OccupiedCount == 0)
        {
            var key = StructuralPlacementHelpers.PlacementSetKey(selected);
            if (!partials.ContainsKey(key))
            {
                var assigned = StructuralPlacementHelpers.AssignOccurrences(
                    selected,
                    setupPieces);
                var remaining = StructuralPlacementHelpers.RemainingOccurrences(
                    setupPieces,
                    assigned);
                partials.Add(
                    key,
                    new PartialConstruction(
                        assigned,
                        new SearchBoard(initialBoard.Occupancy | addedOccupancy),
                        remaining));
                context.RecordLineFillPartial();
            }

            return true;
        }

        var state = new LineFillStateKey(
            remainingRequired,
            remainingCounts.Packed,
            addedOccupancy);
        if (context.IsMemoized(dead, state))
        {
            return false;
        }

        if (remainingCounts.Total == 0)
        {
            RememberDead(dead, state, context);
            return false;
        }

        if (!StructuralFeasibilityPruning.HasCapacity(remainingRequired, initialBoard.Occupancy | addedOccupancy,
            remainingCounts, catalog, context)) { RememberDead(dead, state, context); return false; }

        var choices = SelectMrvChoices(
            initialBoard,
            candidatesByPiece,
            remainingRequired,
            addedOccupancy,
            remainingCounts,
            context);
        if (choices.Count == 0)
        {
            RememberDead(dead, state, context);
            return false;
        }

        var found = false;
        foreach (var choice in choices)
        {
            context.CheckCancellation();
            if (context.IsStopped)
            {
                break;
            }

            var placement = choice.Placement;
            if (placement.Mask.Intersects(addedOccupancy))
            {
                continue;
            }

            var nextAdded = addedOccupancy | placement.Mask;
            if (new SearchBoard(initialBoard.Occupancy | nextAdded).HasFullRows)
            {
                context.RecordFullRowPrune();
                continue;
            }

            selected.Add(placement);
            found |= Search(
                initialBoard,
                goal,
                setupPieces,
                candidatesByPiece,
                remainingRequired & ~placement.Mask,
                nextAdded,
                remainingCounts.Remove(choice.Piece),
                selected,
                partials,
                dead,
                context,
                catalog);
            selected.RemoveAt(selected.Count - 1);
        }

        if (!found && !context.IsStopped)
        {
            RememberDead(dead, state, context);
        }

        return found;
    }

    internal static IReadOnlyList<LineFillChoice> SelectMrvChoices(
        SearchBoard initialBoard,
        IReadOnlyDictionary<CellKind, IReadOnlyList<CanonicalPlacement>> candidatesByPiece,
        SearchBitboard remainingRequired,
        SearchBitboard addedOccupancy,
        StructuralPieceCounts remainingCounts,
        StructuralSearchContext context)
    {
        LineFillChoice[]? best = null;
        foreach (var requiredCell in remainingRequired.GetOccupiedCells())
        {
            context.CheckCancellation();
            var choices = new List<LineFillChoice>();
            foreach (var piece in StructuralPlacementHelpers.PlayablePieces)
            {
                if (remainingCounts.Get(piece) == 0 ||
                    !candidatesByPiece.TryGetValue(piece, out var placements))
                {
                    continue;
                }

                foreach (var placement in placements)
                {
                    if (!placement.Mask.IsOccupied(requiredCell.X, requiredCell.Y) ||
                        placement.Mask.Intersects(addedOccupancy))
                    {
                        continue;
                    }

                    var occupied = initialBoard.Occupancy | addedOccupancy | placement.Mask;
                    if (new SearchBoard(occupied).HasFullRows)
                    {
                        continue;
                    }

                    choices.Add(new LineFillChoice(piece, placement));
                }
            }

            if (best is null || choices.Count < best.Length)
            {
                best = choices
                    .OrderBy(static choice => choice.Piece)
                    .ThenBy(static choice => choice.Placement.Key, StringComparer.Ordinal)
                    .ToArray();
                if (best.Length == 0)
                {
                    break;
                }
            }
        }

        return best ?? [];
    }

    private static void RememberDead(
        HashSet<LineFillStateKey> dead,
        LineFillStateKey state,
        StructuralSearchContext context)
    {
        if (!context.TryRemember(dead, state))
        {
            return;
        }
    }

    private static void ValidateOccurrences(
        TSpinGoal goal,
        IReadOnlyList<PieceOccurrence> setupPieces)
    {
        if (setupPieces.Count != goal.SetupPieceCount)
        {
            throw new ArgumentException(
                "Setup occurrences must match the goal's setup-piece count.",
                nameof(setupPieces));
        }

        if (setupPieces.Select(static occurrence => occurrence.Index).Distinct().Count() !=
            setupPieces.Count)
        {
            throw new ArgumentException("Occurrence indices must be unique.", nameof(setupPieces));
        }
    }

    internal readonly record struct LineFillChoice(
        CellKind Piece,
        CanonicalPlacement Placement);

    private readonly record struct LineFillStateKey(
        SearchBitboard RemainingRequired,
        ulong RemainingPieceCounts,
        SearchBitboard AddedOccupancy);
}
