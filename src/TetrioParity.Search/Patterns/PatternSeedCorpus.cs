using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;

namespace TetrioParity.Search.Patterns;

/// <summary>Deterministic finite seeds, not a claim to enumerate arbitrary boards.</summary>
public static class PatternSeedCorpus
{
    public static IReadOnlyList<PatternSeedBoard> Smoke() =>
    [
        new("ready-tss", SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows("####...###", "...#..#..."))),
        new("ready-tsd", SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows(
            "OOLIIII.JJ", "OOLLLZ...J", ".....ZZ..J", "......Z..."))),
        // This two-cell overhang forces the real SRS (-1,-2) final kick while
        // leaving a side route into the pre-rotation Spawn pose. Merely filling
        // three rows around a T-shaped cavity produces a sealed, unreachable well.
        new("ready-tst-kick", SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows(
            "####.#####", "####.#####", "####.#####", "####.#####",
            "####.#####", "####..####", "####.#####", "..........",
            "....#.....", "....#....."))),
        new("one-setup-fixed-well", SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows(
            "####.#####", "####.#####", "####.#####"))),
    ];

    public static IReadOnlyList<PatternSeedBoard> FixedWellVariants()
    {
        var result = Smoke().ToList();
        var seen = result.Select(seed => seed.Board).ToHashSet();
        foreach (var rotation in new[] { RotationState.Right, RotationState.Left })
        for (var originX = 0; originX <= 7; originX++)
        for (var roof = 0; roof < 16; roof++)
        {
            var cells = TetrominoGeometry.GetAbsoluteCells(CellKind.T, rotation, originX, 0);
            var terminal = SearchBitboard.Empty;
            foreach (var cell in cells) terminal = terminal.WithCell(cell.X, cell.Y);
            var board = SearchBoard.Empty;
            for (var y = 0; y < 3; y++)
            for (var x = 0; x < 10; x++)
                if (!terminal.IsOccupied(x, y)) board = board.WithCell(x, y);
            for (var bit = 0; bit < 4; bit++)
            {
                var x = originX + bit - 1;
                if ((roof & (1 << bit)) != 0 && (uint)x < 10) board = board.WithCell(x, 3);
            }
            if (!board.HasFullRows && seen.Add(board)) result.Add(new($"triple-well-{rotation}-{originX}-{roof}", board));
        }
        return result;
    }
}
