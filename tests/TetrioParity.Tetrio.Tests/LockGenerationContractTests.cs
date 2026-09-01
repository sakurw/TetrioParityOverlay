using TetrioParity.Core.Domain;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;

namespace TetrioParity.Tetrio.Tests;

/// <summary>
/// Locks down the meaning of a TETR.IO NEXT transition. The preview excludes
/// the active piece: oldPreview[0] becomes the new active when the preview
/// shifts, while the piece added to the locked field must be inferred from the
/// board transition (or another independent active-piece tracker).
/// </summary>
internal static class LockGenerationContractTests
{
    private const int Columns = 10;
    private const int Rows = 20;

    internal static void RunAll()
    {
        var tests = new Action[]
        {
            CompleteLockUsesBoardDeltaNotNewActiveKind,
            PreviewLeadingBoardNeverCommitsPreviousGeneration,
            BoardLeadingPreviewCommitsAtBoundary,
            LineClearUsesActualLockedPiece,
            RapidLocksCommitEveryGenerationExactlyOnce,
        };
        var failures = new List<Exception>();
        foreach (var test in tests)
        {
            try
            {
                test();
            }
            catch (Exception exception)
            {
                failures.Add(new InvalidOperationException($"{test.Method.Name}: {exception.Message}"));
            }
        }

        if (failures.Count > 0)
        {
            throw new AggregateException(failures);
        }

        Console.WriteLine("PASS lock generation contract (5 scenarios)");
    }

    private static void CompleteLockUsesBoardDeltaNotNewActiveKind()
    {
        var tracker = Seed(out var settled);
        var postLock = AddLocked(settled, CellKind.L, 2);
        var raw = WithFloatingActive(postLock, CellKind.T, 12);

        var result = tracker.Observe(raw, Preview(CellKind.I, CellKind.O, CellKind.S,
            CellKind.Z, CellKind.J), 2);

        Assert(result is not null,
            "The first complete post-lock frame must be committable.");
        Assert(result!.Mode == "placement-reconciled",
            "A commit must be proved as one legal placement from the previous generation.");
        Same(postLock, result.Cells,
            "The new active T was confused with the actually locked L.");
    }

    private static void PreviewLeadingBoardNeverCommitsPreviousGeneration()
    {
        var tracker = Seed(out var settled);
        var shiftedPreview = Preview(CellKind.I, CellKind.O, CellKind.S,
            CellKind.Z, CellKind.J);

        // Mixed render: NEXT/new active are generation 1, locked pixels are 0.
        var mixed = WithFloatingActive(settled, CellKind.T, 12);
        Assert(tracker.Observe(mixed, shiftedPreview, 2) is null,
            "A mixed-generation frame must not publish stale parity.");

        var postLock = AddLocked(settled, CellKind.L, 2);
        var complete = WithFloatingActive(postLock, CellKind.T, 12);
        var result = tracker.Observe(complete, shiftedPreview, 2);

        Assert(result is not null, "The first complete board frame must commit immediately.");
        Same(postLock, result!.Cells,
            "Fallback consensus published the one-piece-old locked field.");
    }

    private static void BoardLeadingPreviewCommitsAtBoundary()
    {
        var tracker = Seed(out var settled);
        var postLock = AddLocked(settled, CellKind.L, 2);
        var complete = WithFloatingActive(postLock, CellKind.T, 12);
        var oldPreview = Preview(CellKind.T, CellKind.I, CellKind.O,
            CellKind.S, CellKind.Z);

        Assert(tracker.Observe(complete, oldPreview, 1) is null,
            "Board pixels without a NEXT generation boundary are not committable.");

        var result = tracker.Observe(complete, Preview(CellKind.I, CellKind.O,
            CellKind.S, CellKind.Z, CellKind.J), 2);
        Assert(result is not null,
            "A buffered board must commit when its NEXT boundary arrives.");
        Same(postLock, result!.Cells, "Board-leading order committed the wrong generation.");
    }

    private static void LineClearUsesActualLockedPiece()
    {
        var tracker = new TemporalBoardTracker();
        var almostFull = Empty();
        for (var x = 0; x < Columns; x++)
        {
            if (x is < 3 or > 6)
            {
                Set(almostFull, x, 0, CellKind.Garbage);
            }
        }

        // Active is I; NEXT starts with O.
        var oldPreview = Preview(CellKind.O, CellKind.S, CellKind.Z,
            CellKind.J, CellKind.L);
        Assert(tracker.Observe(almostFull, oldPreview, 1) is null, "Seed failed.");
        Assert(tracker.Observe(almostFull, oldPreview, 1) is not null, "Seed consensus failed.");

        var postClear = Empty();
        var raw = WithFloatingActive(postClear, CellKind.O, 10);
        var result = tracker.Observe(raw, Preview(CellKind.S, CellKind.Z,
            CellKind.J, CellKind.L, CellKind.T), 2);

        Assert(result is not null, "A complete line-clear frame must reconcile immediately.");
        Assert(result!.ClearedRowsBeforeCollapse.SequenceEqual([0]),
            "The row cleared by the actual I lock was not reported.");
        Same(postClear, result.Cells, "The post-clear committed field is wrong.");
    }

    private static void RapidLocksCommitEveryGenerationExactlyOnce()
    {
        var tracker = Seed(out var committed);
        var locks = new[]
        {
            new LockStep(CellKind.L, 2, CellKind.T,
                Preview(CellKind.I, CellKind.O, CellKind.S, CellKind.Z, CellKind.J)),
            new LockStep(CellKind.T, 5, CellKind.I,
                Preview(CellKind.O, CellKind.S, CellKind.Z, CellKind.J, CellKind.L)),
            new LockStep(CellKind.I, 2, CellKind.O,
                Preview(CellKind.S, CellKind.Z, CellKind.J, CellKind.L, CellKind.T)),
            new LockStep(CellKind.O, 6, CellKind.S,
                Preview(CellKind.Z, CellKind.J, CellKind.L, CellKind.T, CellKind.I)),
        };

        for (var index = 0; index < locks.Length; index++)
        {
            var step = locks[index];
            committed = AddLocked(committed, step.Locked, step.OriginX);
            var raw = WithFloatingActive(committed, step.NewActive, 12 - index);
            var result = tracker.Observe(raw, step.Preview, index + 2);

            Assert(result is not null, $"Generation {index + 1} was not committed.");
            Same(committed, result!.Cells,
                $"Generation {index + 1} was stale, speculative, or committed twice.");
        }
    }

    private static TemporalBoardTracker Seed(out CellKind[] settled)
    {
        var tracker = new TemporalBoardTracker();
        settled = Empty();
        Set(settled, 0, 0, CellKind.J);
        Set(settled, 1, 0, CellKind.J);
        Set(settled, 0, 1, CellKind.J);
        var preview = Preview(CellKind.T, CellKind.I, CellKind.O,
            CellKind.S, CellKind.Z);
        Assert(tracker.Observe(settled, preview, 1) is null, "Seed first frame failed.");
        Assert(tracker.Observe(settled, preview, 1) is not null, "Seed consensus failed.");
        return tracker;
    }

    private static CellKind[] AddLocked(CellKind[] board, CellKind kind, int x)
    {
        var result = (CellKind[])board.Clone();
        switch (kind)
        {
            case CellKind.L:
                Set(result, x + 2, 1, kind);
                Set(result, x, 0, kind);
                Set(result, x + 1, 0, kind);
                Set(result, x + 2, 0, kind);
                break;
            case CellKind.T:
                Set(result, x + 1, 1, kind);
                Set(result, x, 0, kind);
                Set(result, x + 1, 0, kind);
                Set(result, x + 2, 0, kind);
                break;
            case CellKind.I:
                for (var offset = 0; offset < 4; offset++)
                {
                    Set(result, x + offset, 2, kind);
                }

                break;
            case CellKind.O:
                Set(result, x, 2, kind);
                Set(result, x + 1, 2, kind);
                Set(result, x, 3, kind);
                Set(result, x + 1, 3, kind);
                break;
            default:
                throw new InvalidOperationException($"Unsupported locked fixture {kind}.");
        }

        return result;
    }

    private static CellKind[] WithFloatingActive(CellKind[] board, CellKind kind, int y)
    {
        var result = (CellKind[])board.Clone();
        switch (kind)
        {
            case CellKind.I:
                Set(result, 3, y, kind);
                Set(result, 4, y, kind);
                Set(result, 5, y, kind);
                Set(result, 6, y, kind);
                break;
            case CellKind.O:
                Set(result, 4, y, kind);
                Set(result, 5, y, kind);
                Set(result, 4, y + 1, kind);
                Set(result, 5, y + 1, kind);
                break;
            case CellKind.S:
                Set(result, 4, y + 1, kind);
                Set(result, 5, y + 1, kind);
                Set(result, 3, y, kind);
                Set(result, 4, y, kind);
                break;
            case CellKind.T:
                Set(result, 4, y + 1, kind);
                Set(result, 3, y, kind);
                Set(result, 4, y, kind);
                Set(result, 5, y, kind);
                break;
            default:
                throw new InvalidOperationException($"Unsupported active fixture {kind}.");
        }

        return result;
    }

    private static TetrominoKind[] Preview(params CellKind[] pieces) =>
        pieces.Select(ToTetromino).ToArray();

    private static TetrominoKind ToTetromino(CellKind kind) => kind switch
    {
        CellKind.I => TetrominoKind.I,
        CellKind.J => TetrominoKind.J,
        CellKind.L => TetrominoKind.L,
        CellKind.O => TetrominoKind.O,
        CellKind.S => TetrominoKind.S,
        CellKind.T => TetrominoKind.T,
        CellKind.Z => TetrominoKind.Z,
        _ => throw new InvalidOperationException($"Unsupported preview fixture {kind}."),
    };

    private static CellKind[] Empty() => new CellKind[Columns * Rows];

    private static void Set(CellKind[] cells, int x, int bottomY, CellKind kind) =>
        cells[((Rows - 1 - bottomY) * Columns) + x] = kind;

    private static void Same(CellKind[] expected, CellKind[] actual, string message) =>
        Assert(expected.AsSpan().SequenceEqual(actual), message);

    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    private sealed record LockStep(
        CellKind Locked,
        int OriginX,
        CellKind NewActive,
        TetrominoKind[] Preview);
}
