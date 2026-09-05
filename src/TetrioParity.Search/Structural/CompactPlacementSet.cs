using TetrioParity.Core.Domain;
using TetrioParity.Search.Bitboards;

namespace TetrioParity.Search.Structural;

/// <summary>Four sorted 9-bit cell indices plus kind. This is an injective encoding, not a hash.</summary>
internal static class CompactPlacementKey
{
    public static ulong Create(CellKind piece, SearchBitboard mask)
    {
        var cells = mask.GetOccupiedCells();
        if (cells.Count != 4) throw new ArgumentException("A placement must have four cells.", nameof(mask));
        ulong key = (byte)piece;
        for (var index = 0; index < 4; index++)
            key |= (ulong)(cells[index].Y * SearchBitboard.Width + cells[index].X) << (4 + 9 * index);
        return key;
    }
}

/// <summary>Exact fixed-size set key avoids hot string joins and same-kind permutations.</summary>
internal readonly record struct CompactPlacementSet(ulong A, ulong B, ulong C, ulong D, ulong E, ulong F, int Count)
{
    public static CompactPlacementSet Create(IReadOnlyList<CanonicalPlacement> placements)
    {
        if (placements.Count > 6) throw new ArgumentOutOfRangeException(nameof(placements));
        Span<ulong> keys = stackalloc ulong[6];
        keys.Clear();
        for (var index = 0; index < placements.Count; index++)
            keys[index] = CompactPlacementKey.Create(placements[index].Piece, placements[index].Mask);
        keys[..placements.Count].Sort();
        return new(keys[0], keys[1], keys[2], keys[3], keys[4], keys[5], placements.Count);
    }
    public static CompactPlacementSet Create(StructuralConstruction construction) =>
        Create(construction.Placements.Select(StructuralPlacementHelpers.ToCanonical).ToArray());
}
