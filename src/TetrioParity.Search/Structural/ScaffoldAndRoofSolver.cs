using TetrioParity.Core.Domain;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;

namespace TetrioParity.Search.Structural;

/// <summary>
/// Completes an exact line-fill with the remaining setup pieces. Search grows
/// an unordered contact dependency graph from the goal core; phase 6 later
/// proves the actual NEXT/HOLD order and SRS paths.
/// </summary>
public sealed class ScaffoldAndRoofSolver : IScaffoldAndRoofSolver
{
    private readonly ConstructionRelevanceValidator _relevanceValidator;

    internal ConstructionRelevanceValidator RelevanceValidator => _relevanceValidator;

    public ScaffoldAndRoofSolver(
        ConstructionRelevanceValidator? relevanceValidator = null)
    {
        _relevanceValidator = relevanceValidator ?? new ConstructionRelevanceValidator();
    }

    public IEnumerable<StructuralConstruction> Solve(
        SearchBoard board,
        TSpinGoal goal,
        PartialConstruction lineFill,
        IReadOnlyList<PieceOccurrence> setupPieces,
        SearchBudget budget,
        CancellationToken cancellationToken)
    {
        var context = new StructuralSearchContext(
            budget ?? throw new ArgumentNullException(nameof(budget)),
            cancellationToken);
        var results = new Dictionary<string, StructuralConstruction>(StringComparer.Ordinal);
        var catalog = new CanonicalPlacementCatalog(
            board,
            goal.Envelope,
            goal.RequiredEmpty,
            context);
        SolveCore(
            board,
            goal,
            lineFill,
            setupPieces,
            context,
            results,
            catalog);
        return results
            .OrderBy(static pair => pair.Key, StringComparer.Ordinal)
            .Select(static pair => pair.Value)
            .ToArray();
    }

    internal void SolveCore(
        SearchBoard board,
        TSpinGoal goal,
        PartialConstruction lineFill,
        IReadOnlyList<PieceOccurrence> setupPieces,
        StructuralSearchContext context,
        Dictionary<string, StructuralConstruction> results,
        CanonicalPlacementCatalog catalog)
    {
        ArgumentNullException.ThrowIfNull(goal);
        ArgumentNullException.ThrowIfNull(lineFill);
        ArgumentNullException.ThrowIfNull(setupPieces);
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(results);
        ArgumentNullException.ThrowIfNull(catalog);
        ValidateInputs(board, goal, lineFill, setupPieces);
        context.CheckCancellation();
        if (context.IsStopped ||
            lineFill.Placements.Count < goal.MinLineFillPieces ||
            lineFill.RemainingOccurrences.Count > goal.MaxRoofPieces)
        {
            return;
        }

        var selected = lineFill.Placements
            .Select(StructuralPlacementHelpers.ToCanonical)
            .ToList();
        var added = StructuralPlacementHelpers.Union(selected);
        var remainingCounts = StructuralPieceCounts.From(lineFill.RemainingOccurrences);
        var candidatesByPiece = lineFill.RemainingOccurrences
            .Select(static occurrence => occurrence.Piece)
            .Distinct()
            .Order()
            .ToDictionary(
                static piece => piece,
                piece => catalog.Get(piece));
        var baseDependencyAnchor =
            goal.CoreMask |
            ConstructionRelevanceValidator.ExpandOrthogonally(goal.RequiredEmpty);
        var seen = new HashSet<ScaffoldStateKey>();
        Search(
            board,
            goal,
            setupPieces,
            candidatesByPiece,
            added,
            remainingCounts,
            selected,
            baseDependencyAnchor,
            seen,
            results,
            context,
            catalog);
    }

    private void Search(
        SearchBoard initialBoard,
        TSpinGoal goal,
        IReadOnlyList<PieceOccurrence> setupPieces,
        IReadOnlyDictionary<CellKind, IReadOnlyList<CanonicalPlacement>> candidatesByPiece,
        SearchBitboard addedOccupancy,
        StructuralPieceCounts remainingCounts,
        List<CanonicalPlacement> selected,
        SearchBitboard baseDependencyAnchor,
        HashSet<ScaffoldStateKey> seen,
        Dictionary<string, StructuralConstruction> results,
        StructuralSearchContext context,
        CanonicalPlacementCatalog catalog)
    {
        if (!context.VisitScaffold())
        {
            return;
        }

        var currentBoard = new SearchBoard(initialBoard.Occupancy | addedOccupancy);
        if (StructuralFeasibilityPruning.SurvivingRotations(goal, currentBoard.Occupancy,
            StructuralFeasibilityPruning.InitialRotations(goal), context).IsZero)
            return;
        if (remainingCounts.Total == 0)
        {
            var placementSetKey = StructuralPlacementHelpers.PlacementSetKey(selected);
            if (results.ContainsKey(placementSetKey))
            {
                return;
            }

            if (!currentBoard.Occupancy.ContainsAll(goal.RequiredOccupied))
            {
                return;
            }

            var relevance = _relevanceValidator.ValidateCore(
                initialBoard,
                goal,
                selected);
            if (!relevance.IsValid)
            {
                context.RecordRelevancePrune(relevance.Status);
                return;
            }

            var assigned = StructuralPlacementHelpers.AssignOccurrences(
                selected,
                setupPieces);
            var construction = new StructuralConstruction(assigned, currentBoard);
            if (results.ContainsKey(construction.StableKey))
            {
                return;
            }

            if (!context.CanPublishResult(results.Count))
            {
                return;
            }

            results.Add(construction.StableKey, construction);
            context.RecordStructuralCandidate();
            return;
        }

        var state = new ScaffoldStateKey(
            remainingCounts.Packed,
            addedOccupancy,
            StructuralPlacementHelpers.PlacementSetKey(selected));
        if (!context.TryEnter(seen, state))
        {
            return;
        }

        var missingRequired = goal.RequiredOccupied & ~currentBoard.Occupancy;
        if (!StructuralFeasibilityPruning.HasCapacity(missingRequired, currentBoard.Occupancy,
            remainingCounts, catalog, context)) return;
        if (missingRequired.OccupiedCount > 4 * remainingCounts.Total ||
            !CanCoverEveryMissingCell(
                initialBoard,
                candidatesByPiece,
                missingRequired,
                addedOccupancy,
                remainingCounts,
                context))
        {
            return;
        }

        var dependencyAnchor = baseDependencyAnchor | addedOccupancy;
        foreach (var piece in StructuralPlacementHelpers.PlayablePieces)
        {
            if (remainingCounts.Get(piece) == 0 ||
                !candidatesByPiece.TryGetValue(piece, out var placements))
            {
                continue;
            }

            foreach (var placement in placements)
            {
                context.CheckCancellation();
                if (context.IsStopped)
                {
                    return;
                }

                if (placement.Mask.Intersects(addedOccupancy) ||
                    (remainingCounts.Total == 1 &&
                     !placement.Mask.ContainsAll(missingRequired)) ||
                    !ConstructionRelevanceValidator.MasksTouch(
                        placement.Mask,
                        dependencyAnchor))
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
                if (remainingCounts.Total == 1 &&
                    !ConstructionRelevanceValidator.HasStaticSupportOrder(
                        initialBoard,
                        selected))
                {
                    selected.RemoveAt(selected.Count - 1);
                    continue;
                }

                Search(
                    initialBoard,
                    goal,
                    setupPieces,
                    candidatesByPiece,
                    nextAdded,
                    remainingCounts.Remove(piece),
                    selected,
                    baseDependencyAnchor,
                    seen,
                    results,
                    context,
                    catalog);
                selected.RemoveAt(selected.Count - 1);
            }
        }
    }

    internal static bool CanCoverEveryMissingCell(
        SearchBoard initialBoard,
        IReadOnlyDictionary<CellKind, IReadOnlyList<CanonicalPlacement>> candidatesByPiece,
        SearchBitboard missingRequired,
        SearchBitboard addedOccupancy,
        StructuralPieceCounts remainingCounts,
        StructuralSearchContext context)
    {
        foreach (var missing in missingRequired.GetOccupiedCells())
        {
            context.CheckCancellation();
            var coverable = false;
            foreach (var piece in StructuralPlacementHelpers.PlayablePieces)
            {
                if (remainingCounts.Get(piece) == 0 ||
                    !candidatesByPiece.TryGetValue(piece, out var placements))
                {
                    continue;
                }

                foreach (var placement in placements)
                {
                    if (!placement.Mask.IsOccupied(missing.X, missing.Y) ||
                        placement.Mask.Intersects(addedOccupancy))
                    {
                        continue;
                    }

                    var occupied = initialBoard.Occupancy | addedOccupancy | placement.Mask;
                    if (!new SearchBoard(occupied).HasFullRows)
                    {
                        coverable = true;
                        break;
                    }
                }

                if (coverable)
                {
                    break;
                }
            }

            if (!coverable)
            {
                return false;
            }
        }

        return true;
    }

    private static void ValidateInputs(
        SearchBoard board,
        TSpinGoal goal,
        PartialConstruction lineFill,
        IReadOnlyList<PieceOccurrence> setupPieces)
    {
        if (setupPieces.Count != goal.SetupPieceCount ||
            setupPieces.Select(static occurrence => occurrence.Index).Distinct().Count() !=
            setupPieces.Count)
        {
            throw new ArgumentException(
                "Setup occurrences must be unique and match the goal.",
                nameof(setupPieces));
        }

        var partialMask = lineFill.Placements
            .Aggregate(
                SearchBitboard.Empty,
                static (mask, placement) => mask | placement.Mask);
        if (lineFill.Board != new SearchBoard(board.Occupancy | partialMask))
        {
            throw new ArgumentException(
                "The partial construction board is inconsistent.",
                nameof(lineFill));
        }

        var allIds = setupPieces.Select(static occurrence => occurrence.Index).ToHashSet();
        var partitionIds = lineFill.Placements
            .Select(static placement => placement.Occurrence.Index)
            .Concat(lineFill.RemainingOccurrences.Select(static occurrence => occurrence.Index))
            .ToArray();
        if (lineFill.Placements.Any(
                placement => !allIds.Contains(placement.Occurrence.Index)) ||
            lineFill.RemainingOccurrences.Any(
                occurrence => !allIds.Contains(occurrence.Index)) ||
            partitionIds.Distinct().Count() != partitionIds.Length ||
            lineFill.Placements.Count + lineFill.RemainingOccurrences.Count !=
            setupPieces.Count)
        {
            throw new ArgumentException(
                "The partial construction does not partition setup occurrences.",
                nameof(lineFill));
        }
    }

    private readonly record struct ScaffoldStateKey(
        ulong RemainingPieceCounts,
        SearchBitboard AddedOccupancy,
        string PlacementSetKey);
}
