using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;

namespace TetrioParity.Tetrio.Vision;

internal readonly record struct VisualPlacementCell(int X, int Y);

/// <summary>
/// A visually proven single locked placement. Board arrays and coordinates use
/// bottom-origin order so they can be passed to parity-transition analysis
/// without depending on screen scan order.
/// </summary>
internal sealed class VisualPlacementProvenance
{
    internal VisualPlacementProvenance(
        TetrominoKind piece,
        int orientationIndex,
        int originX,
        int originY,
        IEnumerable<VisualPlacementCell> placedCells,
        IEnumerable<CellKind> beforeBottomCells,
        IEnumerable<CellKind> afterCollapseBottomCells,
        IEnumerable<int> clearedRowsBeforeCollapse,
        int garbageRowsAdded)
    {
        ArgumentNullException.ThrowIfNull(placedCells);
        ArgumentNullException.ThrowIfNull(beforeBottomCells);
        ArgumentNullException.ThrowIfNull(afterCollapseBottomCells);
        ArgumentNullException.ThrowIfNull(clearedRowsBeforeCollapse);
        var orderedPlacedCells = placedCells
            .Distinct()
            .OrderBy(static point => point.Y)
            .ThenBy(static point => point.X)
            .ToArray();
        var before = beforeBottomCells.ToArray();
        var after = afterCollapseBottomCells.ToArray();
        var clearedRows = clearedRowsBeforeCollapse
            .Distinct()
            .Order()
            .ToArray();
        if (piece == TetrominoKind.Unknown || orderedPlacedCells.Length != 4)
        {
            throw new ArgumentException(
                "A placement provenance requires one known tetromino and four unique cells.");
        }

        if (before.Length != 200 || after.Length != 200)
        {
            throw new ArgumentException(
                "Placement provenance boards must contain exactly 200 cells.");
        }

        Piece = piece;
        OrientationIndex = orientationIndex;
        OriginX = originX;
        OriginY = originY;
        PlacedCells = Array.AsReadOnly(orderedPlacedCells);
        BeforeBottomCells = Array.AsReadOnly(before);
        AfterCollapseBottomCells = Array.AsReadOnly(after);
        ClearedRowsBeforeCollapse = Array.AsReadOnly(clearedRows);
        GarbageRowsAdded = garbageRowsAdded;
    }

    internal TetrominoKind Piece { get; }

    internal int OrientationIndex { get; }

    internal int OriginX { get; }

    internal int OriginY { get; }

    internal IReadOnlyList<VisualPlacementCell> PlacedCells { get; }

    internal IReadOnlyList<CellKind> BeforeBottomCells { get; }

    internal IReadOnlyList<CellKind> AfterCollapseBottomCells { get; }

    internal IReadOnlyList<int> ClearedRowsBeforeCollapse { get; }

    internal int GarbageRowsAdded { get; }
}

/// <summary>
/// Canonicalizes visual placement hypotheses without using enumeration order.
/// A fixed exact before board, clear-row set and post board normally determine
/// one legal four-cell placement, but keeping this boundary explicit prevents
/// future colour-tolerant recognizers from silently selecting the first of
/// several hypotheses that share a post board.
/// </summary>
internal static class VisualPlacementProvenanceGrouping
{
    private const int BoardWidth = 10;

    internal static IReadOnlyList<VisualPlacementProvenance>
        CanonicalizeSamePostCandidates(
            IEnumerable<VisualPlacementProvenance> candidates)
    {
        ArgumentNullException.ThrowIfNull(candidates);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var unique = new List<VisualPlacementProvenance>();
        foreach (var candidate in candidates)
        {
            ArgumentNullException.ThrowIfNull(candidate);
            if (seen.Add(CreateCanonicalKey(candidate)))
            {
                unique.Add(candidate);
            }
        }

        return unique.Count == 0
            ? Array.Empty<VisualPlacementProvenance>()
            : Array.AsReadOnly(unique.ToArray());
    }

    private static string CreateCanonicalKey(VisualPlacementProvenance candidate)
    {
        var length = 1 +
                     candidate.PlacedCells.Count + 1 +
                     candidate.ClearedRowsBeforeCollapse.Count + 1 +
                     candidate.AfterCollapseBottomCells.Count;
        return string.Create(
            length,
            candidate,
            static (characters, value) =>
            {
                var offset = 0;
                characters[offset++] = (char)((int)value.Piece + 1);
                foreach (var point in value.PlacedCells)
                {
                    characters[offset++] = (char)(
                        (point.Y * BoardWidth) + point.X + 1);
                }

                characters[offset++] = char.MaxValue;
                foreach (var row in value.ClearedRowsBeforeCollapse)
                {
                    characters[offset++] = (char)(row + 1);
                }

                characters[offset++] = (char)(char.MaxValue - 1);
                foreach (var cell in value.AfterCollapseBottomCells)
                {
                    characters[offset++] = (char)cell;
                }
            });
    }
}

internal sealed record TemporalBoardResult(
    CellKind[] Cells,
    double Confidence,
    string Mode,
    IReadOnlyList<int> ClearedRowsBeforeCollapse,
    long ParentBoardRevision,
    long BoardRevision,
    int PlacementCount,
    long ObservedAtTicks = 0,
    int GarbageRowsAdded = 0)
{
    private IReadOnlyList<VisualPlacementProvenance> _placementCandidates =
        Array.Empty<VisualPlacementProvenance>();

    internal IReadOnlyList<VisualPlacementProvenance> PlacementCandidates
    {
        get => _placementCandidates;
        init => _placementCandidates = value is null || value.Count == 0
            ? Array.Empty<VisualPlacementProvenance>()
            : Array.AsReadOnly(value.ToArray());
    }

    /// <summary>
    /// Gets the current piece only when this raw frame proved a complete
    /// active/ghost pair against the published structural board.
    /// </summary>
    internal TetrominoKind CurrentPieceKind { get; init; } = TetrominoKind.Unknown;
}
