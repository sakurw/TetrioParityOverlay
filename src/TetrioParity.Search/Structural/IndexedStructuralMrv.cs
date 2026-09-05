using TetrioParity.Search.Bitboards;

namespace TetrioParity.Search.Structural;

internal static class IndexedStructuralMrv
{
    public static IReadOnlyList<LineFillExactCoverSolver.LineFillChoice> LineFill(SearchBoard board,
        CanonicalPlacementCatalog catalog, SearchBitboard required, SearchBitboard added,
        StructuralPieceCounts counts, StructuralSearchContext context)
    {
        List<LineFillExactCoverSolver.LineFillChoice>? best = null;
        foreach (var cell in required.GetOccupiedCells())
        {
            context.CheckCancellation();
            var choices = new List<LineFillExactCoverSolver.LineFillChoice>();
            foreach (var piece in StructuralPlacementHelpers.PlayablePieces)
            {
                if (counts.Get(piece) == 0) continue;
                foreach (var placement in catalog.GetCovering(piece, cell.X, cell.Y))
                    if (Allowed(board, added, placement)) choices.Add(new(piece, placement));
            }
            if (best is null || choices.Count < best.Count) best = choices;
            if (best.Count == 0) break;
        }
        return best?.OrderBy(choice => choice.Piece)
            .ThenBy(choice => choice.Placement.Key, StringComparer.Ordinal).ToArray() ?? [];
    }

    public static IReadOnlyList<CanonicalPlacement> Roof(SearchBoard board, CanonicalPlacementCatalog catalog,
        SearchBitboard missing, SearchBitboard added, StructuralPieceCounts counts,
        SearchBitboard anchor, StructuralSearchContext context)
    {
        if (missing.OccupiedCount > 4 * counts.Total) return [];
        List<CanonicalPlacement>? best = null;
        // A missing cell and every remaining kind are mandatory domains. They need not
        // touch the current frontier yet: another selected piece may supply the bridge.
        // Connectivity/support are checked on the completed set, not assumed by order.
        foreach (var cell in missing.GetOccupiedCells())
        {
            context.CheckCancellation();
            var choices = new List<CanonicalPlacement>();
            foreach (var piece in StructuralPlacementHelpers.PlayablePieces)
            {
                if (counts.Get(piece) == 0) continue;
                choices.AddRange(catalog.GetCovering(piece, cell.X, cell.Y)
                    .Where(placement => Allowed(board, added, placement)));
            }
            if (choices.Count == 0) return [];
            if (best is null || choices.Count < best.Count) best = choices;
        }
        var frontier = new List<CanonicalPlacement>();
        foreach (var piece in StructuralPlacementHelpers.PlayablePieces)
        {
            if (counts.Get(piece) == 0) continue;
            context.CheckCancellation();
            var choices = catalog.Get(piece).Where(placement => Allowed(board, added, placement) &&
                (counts.Total != 1 || placement.Mask.ContainsAll(missing))).ToList();
            if (choices.Count == 0) return [];
            if (best is null || choices.Count < best.Count) best = choices;
            frontier.AddRange(catalog.GetTouching(piece, anchor | added)
                .Where(placement => Allowed(board, added, placement) &&
                    (counts.Total != 1 || placement.Mask.ContainsAll(missing))));
        }
        // In the strict scope each final component reaches the anchor. Hence at least
        // one not-yet-selected piece touches anchor|added in every extendable frame.
        if (frontier.Count == 0) return [];
        if (best is null || frontier.Count < best.Count) best = frontier;
        return best.OrderBy(placement => placement.Piece).ThenBy(placement => placement.Key, StringComparer.Ordinal).ToArray();
    }

    private static bool Allowed(SearchBoard board, SearchBitboard added, CanonicalPlacement placement) =>
        !placement.Mask.Intersects(added) && !new SearchBoard(board.Occupancy | added | placement.Mask).HasFullRows;
}
