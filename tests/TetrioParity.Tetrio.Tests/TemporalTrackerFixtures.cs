using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;

namespace TetrioParity.Tetrio.Tests;

internal static class TemporalTrackerFixtures
{
    internal const int Columns = 10;
    internal const int Rows = 20;
    internal static void AddO(CellKind[] cells, int x)
        => AddO(cells, x, bottomY: 0);

    internal static void AddO(CellKind[] cells, int x, int bottomY)
    {
        Set(cells, x, bottomY, CellKind.O);
        Set(cells, x + 1, bottomY, CellKind.O);
        Set(cells, x, bottomY + 1, CellKind.O);
        Set(cells, x + 1, bottomY + 1, CellKind.O);
    }
    internal static TemporalBoardTracker SeedTracker(out CellKind[] settled)
    {
        var tracker = new TemporalBoardTracker();
        settled = Empty();
        Set(settled, 0, 0, CellKind.L);
        Set(settled, 1, 0, CellKind.L);
        Set(settled, 0, 1, CellKind.L);
        var queue = Queue(TetrominoKind.T, TetrominoKind.I, TetrominoKind.O,
            TetrominoKind.S, TetrominoKind.Z);
        Assert(tracker.Observe(settled, queue, 1) is null, "Seed first frame failed.");
        Assert(tracker.Observe(settled, queue, 1) is not null, "Seed consensus failed.");
        return tracker;
    }

    internal static CellKind[] AddStandardLPlacement(CellKind[] settled)
    {
        var locked = (CellKind[])settled.Clone();
        Set(locked, 2, 0, CellKind.L);
        Set(locked, 3, 0, CellKind.L);
        Set(locked, 4, 0, CellKind.L);
        Set(locked, 4, 1, CellKind.L);
        return locked;
    }

    internal static CellKind[] RiseWithGarbage(CellKind[] beforeRise, params int[] holeColumns)
    {
        Assert(beforeRise.Length == Columns * Rows,
            "Garbage-rise fixture has an invalid board size.");
        Assert(holeColumns.Length > 0 && holeColumns.Length < Rows,
            "Garbage-rise fixture has an invalid rise count.");
        Assert(holeColumns.All(static hole => hole >= 0 && hole < Columns),
            "Garbage-rise fixture has an invalid hole column.");

        var risen = Empty();
        var riseCount = holeColumns.Length;
        for (var y = 0; y < Rows - riseCount; y++)
        {
            for (var x = 0; x < Columns; x++)
            {
                var kind = Get(beforeRise, x, y);
                if (kind != CellKind.Empty)
                {
                    Set(risen, x, y + riseCount, kind);
                }
            }
        }

        for (var y = 0; y < riseCount; y++)
        {
            for (var x = 0; x < Columns; x++)
            {
                if (x != holeColumns[y])
                {
                    Set(risen, x, y, CellKind.Garbage);
                }
            }
        }

        return risen;
    }

    internal static TetrominoKind[] Queue(params TetrominoKind[] pieces) => pieces;

    internal static CellKind[] GarbageBoard(params string[] bottomRows)
    {
        var cells = Empty();
        for (var y = 0; y < bottomRows.Length; y++)
        {
            Assert(bottomRows[y].Length == Columns, "Garbage fixture width is invalid.");
            for (var x = 0; x < Columns; x++)
            {
                if (bottomRows[y][x] == '#')
                {
                    Set(cells, x, y, CellKind.Garbage);
                }
            }
        }

        return cells;
    }
    internal static CellKind[] Empty() => new CellKind[Columns * Rows];

    internal static void Set(CellKind[] cells, int x, int bottomY, CellKind kind) =>
        cells[((Rows - 1 - bottomY) * Columns) + x] = kind;

    internal static CellKind Get(CellKind[] cells, int x, int bottomY) =>
        cells[((Rows - 1 - bottomY) * Columns) + x];

    internal static CellKind[] ToBottomOrigin(CellKind[] screenOriginCells)
    {
        var bottom = Empty();
        for (var y = 0; y < Rows; y++)
        {
            for (var x = 0; x < Columns; x++)
            {
                bottom[(y * Columns) + x] = Get(screenOriginCells, x, y);
            }
        }

        return bottom;
    }

    internal static BoardSnapshot ToBoardSnapshot(
        IReadOnlyList<CellKind> bottomOriginCells)
    {
        Assert(bottomOriginCells.Count == Columns * Rows,
            "Visual provenance board size is invalid.");
        var rows = new string[Rows];
        for (var y = 0; y < Rows; y++)
        {
            var row = new char[Columns];
            for (var x = 0; x < Columns; x++)
            {
                row[x] = bottomOriginCells[(y * Columns) + x] switch
                {
                    CellKind.Empty => '.',
                    CellKind.Garbage => 'G',
                    CellKind.I => 'I',
                    CellKind.J => 'J',
                    CellKind.L => 'L',
                    CellKind.O => 'O',
                    CellKind.S => 'S',
                    CellKind.T => 'T',
                    CellKind.Z => 'Z',
                    _ => throw new InvalidOperationException(
                        "Visual provenance contains an unsupported cell kind."),
                };
            }

            rows[y] = new string(row);
        }

        return BoardSnapshot.FromBottomRows(rows);
    }

    internal static PtVector ToRaw(ParityAnalysis parity) => new(
        parity.EvenWidthSide.Difference,
        parity.OddWidthSide.Difference);

    internal static void AddHorizontal(CellKind[] cells, int x, int y, CellKind kind, int count)
    {
        for (var offset = 0; offset < count; offset++)
        {
            Set(cells, x + offset, y, kind);
        }
    }

    internal static void AddT(CellKind[] cells, int x, int y, CellKind kind)
    {
        Set(cells, x, y, kind);
        Set(cells, x + 1, y, kind);
        Set(cells, x + 2, y, kind);
        Set(cells, x + 1, y + 1, kind);
    }


    internal static int Occupied(CellKind[] cells) => cells.Count(cell => cell != CellKind.Empty);

    internal static void Same(CellKind[] expected, CellKind[] actual, string message) =>
        Assert(expected.AsSpan().SequenceEqual(actual), message);
    internal static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }
}
