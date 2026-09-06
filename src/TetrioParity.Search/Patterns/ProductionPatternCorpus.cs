using System.Globalization;
using System.Numerics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;

namespace TetrioParity.Search.Patterns;

/// <summary>
/// A finite construction-input grammar, not an enumeration of arbitrary boards,
/// tetromino tilings, orders, or every TSD/TST. Every returned item is an unproved
/// candidate: the production compiler must prove its input order through Core.
/// </summary>
public static class ProductionPatternCorpus
{
    public const string GrammarId = "production-mother-subsets-roof4-v1";
    public const int DecorationVariantCount = 16;
    public const int DefaultCandidateCount = 5040;
    public const int ProvisionalCandidateCount = 2320;

    /// <summary>
    /// Three mother constructions have 5, 6, and 6 setups. Each missing-setup
    /// subset preserves mother order; its complement becomes existing cells.
    /// A four-bit, two-column left roof supplies exactly 16 existing-cell variants.
    /// Default: 16 * (31 + 63 + 63) strict plus 16 * (32 + 63 + 63) one-parking.
    /// Provisional: ONLY 16 * (31 + 57 + 57) two-parking inputs, in a separate pack.
    /// Total pieces always include the terminal T and stay within 2..7.
    /// Initial cells need not themselves have a historical construction proof.
    /// </summary>
    public static IReadOnlyList<PatternConstructionSeed> Create(bool provisionalTwoParking = false)
    {
        var result = new List<PatternConstructionSeed>(provisionalTwoParking
            ? ProvisionalCandidateCount : DefaultCandidateCount);
        foreach (var mother in Mothers())
        {
            var motherBoard = mother.Board;
            foreach (var placement in mother.Placements)
                motherBoard = new(motherBoard.Occupancy | placement.Mask);
            var roofY = Math.Max(motherBoard.GetSurfaceHeight(0), motherBoard.GetSurfaceHeight(1));
            for (var decoration = 0; decoration < DecorationVariantCount; decoration++)
            {
                var decoratedInitial = mother.Board;
                for (var bit = 0; bit < 4; bit++)
                    if ((decoration & (1 << bit)) != 0)
                        decoratedInitial = decoratedInitial.WithCell(bit % 2, roofY + bit / 2);
                var beforeTerminal = new SearchBoard(decoratedInitial.Occupancy | motherBoard.Occupancy);
                for (var subset = 0; subset < 1 << mother.Placements.Count; subset++)
                {
                    var selectedCount = BitOperations.PopCount((uint)subset);
                    if (provisionalTwoParking)
                    {
                        if (selectedCount <= 4)
                            Add(result, mother, decoratedInitial, beforeTerminal, decoration, subset, parkingCount: 2);
                    }
                    else
                    {
                        if (selectedCount > 0)
                            Add(result, mother, decoratedInitial, beforeTerminal, decoration, subset, parkingCount: 0);
                        if (selectedCount <= 5)
                            Add(result, mother, decoratedInitial, beforeTerminal, decoration, subset, parkingCount: 1);
                    }
                }
            }
        }
        return result.AsReadOnly();
    }

    private static void Add(List<PatternConstructionSeed> result, Mother mother, SearchBoard decoratedInitial,
        SearchBoard beforeTerminal, int decoration, int subset, int parkingCount)
    {
        var initial = decoratedInitial;
        var selected = new List<NormalizedPlacement>(6);
        for (var index = 0; index < mother.Placements.Count; index++)
        {
            var placement = mother.Placements[index];
            if ((subset & (1 << index)) == 0)
                initial = new(initial.Occupancy | placement.Mask);
            else
                selected.Add(new(selected.Count, placement.Piece, placement.Rotation,
                    placement.OriginX, placement.OriginY));
        }
        for (var parking = 0; parking < parkingCount; parking++)
        {
            var placement = LeftParking(beforeTerminal, mother.Terminal, selected.Count);
            selected.Add(placement);
            beforeTerminal = new(beforeTerminal.Occupancy | placement.Mask);
        }
        var policy = parkingCount switch { 0 => "strict", 1 => "one-parking", _ => "two-parking" };
        var id = string.Create(CultureInfo.InvariantCulture,
            $"{mother.Id}/d{decoration:x2}/s{subset:x2}/{policy}");
        result.Add(new(id, initial, selected.AsReadOnly(), mother.Terminal, mother.ClearRows));
    }

    private static NormalizedPlacement LeftParking(SearchBoard beforeTerminal,
        PlacementPoseEvidence terminal, int occurrence)
    {
        // O's right edge stays strictly left of every terminal cell. Compare the
        // leftmost three column pairs, settle above both surfaces, and resolve
        // ties to the left. This is a geometric input rule, not a reachability
        // or irrelevance proof. Re-evaluate the surfaces for the second O.
        var lastLeftColumn = Math.Min(2, terminal.Cells.Min(cell => cell.X) - 2);
        var candidates = Enumerable.Range(0, lastLeftColumn + 1)
            .Select(x => (X: x, Y: Math.Max(beforeTerminal.GetSurfaceHeight(x), beforeTerminal.GetSurfaceHeight(x + 1))))
            .OrderBy(candidate => candidate.Y).ThenBy(candidate => candidate.X);
        var best = candidates.First();
        return new(occurrence, CellKind.O, RotationState.Spawn, best.X - 1, best.Y - 1, isParking: true);
    }

    private static IReadOnlyList<Mother> Mothers() =>
    [
        new("tsd-six", SearchBoard.Empty,
        [
            new(0, CellKind.I, RotationState.Spawn, 3, -2),
            new(1, CellKind.O, RotationState.Spawn, -1, -1),
            new(2, CellKind.L, RotationState.Reverse, 2, 0),
            new(3, CellKind.Z, RotationState.Right, 4, 1),
            new(4, CellKind.J, RotationState.Left, 8, 0),
        ], TetrominoGeometry.CreatePose(CellKind.T, RotationState.Reverse, 6, 0), Array.AsReadOnly(new[] { 0, 1 })),
        // Replacing the six-piece mother's left O with two vertical I pieces
        // adds a genuinely necessary setup: each I fills both target rows.
        new("tsd-seven", SearchBoard.Empty,
        [
            new(0, CellKind.I, RotationState.Right, -2, 0),
            new(1, CellKind.I, RotationState.Right, -1, 0),
            new(2, CellKind.I, RotationState.Spawn, 3, -2),
            new(3, CellKind.L, RotationState.Reverse, 2, 0),
            new(4, CellKind.Z, RotationState.Right, 4, 1),
            new(5, CellKind.J, RotationState.Left, 8, 0),
        ], TetrominoGeometry.CreatePose(CellKind.T, RotationState.Reverse, 6, 0), Array.AsReadOnly(new[] { 0, 1 })),
        // The O overhang is necessary to the real final SRS kick. It is NOT
        // parking merely because it contributes no cell to a cleared row.
        new("tst-seven", SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows(
            "####.#....", "..........", "#....#....")),
        [
            new(0, CellKind.I, RotationState.Spawn, 0, -1),
            new(1, CellKind.L, RotationState.Spawn, 1, 1),
            new(2, CellKind.I, RotationState.Spawn, 6, -2),
            new(3, CellKind.I, RotationState.Spawn, 6, -1),
            new(4, CellKind.I, RotationState.Spawn, 6, 0),
            new(5, CellKind.O, RotationState.Spawn, 2, 3),
        ], TetrominoGeometry.CreatePose(CellKind.T, RotationState.Right, 3, 0), Array.AsReadOnly(new[] { 0, 1, 2 })),
    ];

    private sealed record Mother(string Id, SearchBoard Board, IReadOnlyList<NormalizedPlacement> Placements,
        PlacementPoseEvidence Terminal, IReadOnlyList<int> ClearRows);
}
