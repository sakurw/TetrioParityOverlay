using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoardLimits;
using static TetrioParity.Tetrio.Vision.TemporalRenderedExtrasNormalizer;
using static TetrioParity.Tetrio.Vision.TemporalBootstrapNormalizer;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the placement geometry stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalPlacementGeometry
{
    internal static bool HasDefiniteBoardDivergence(
        ReadOnlySpan<CellKind> accepted,
        ReadOnlySpan<CellKind> raw)
    {
        var extras = 0;
        for (var index = 0; index < CellCount; index++)
        {
            if (accepted[index] != CellKind.Empty && raw[index] != accepted[index])
            {
                return true;
            }

            if (accepted[index] == CellKind.Empty && raw[index] != CellKind.Empty)
            {
                extras++;
                if (extras > 8)
                {
                    return true;
                }
            }
        }

        if (extras <= 4)
        {
            return false;
        }

        // Eight extras are harmless only when the upper pose's exact hard-drop
        // projection against the accepted structural board is the lower pose.
        // Unlike the Retry bootstrap helper this remains valid after the active
        // piece has fallen below the spawn band.
        return !TryResolveRenderedActiveGhostKind(accepted, raw, out _);
    }
    internal static CandidateMatch ScoreCandidate(
        CellKind[] candidate,
        CellKind[] raw,
        TetrominoKind currentActiveKind)
    {
        if (HasOnlyUnsupportedRowAdditions(candidate, raw))
            return new CandidateMatch([], [], 0, 0, 0, 0, 0);
        var activeCellKind = ToCellKind(currentActiveKind);
        var activeKindIsKnown = activeCellKind != CellKind.Empty;
        var missing = 0;
        var wrongColor = 0;
        var extra = 0;
        var unexpectedExtra = 0;

        for (var index = 0; index < CellCount; index++)
        {
            var expected = candidate[index];
            var observed = raw[index];
            if (expected != CellKind.Empty && observed == CellKind.Empty)
            {
                missing++;
            }
            else if (expected != CellKind.Empty && observed != expected)
            {
                wrongColor++;
            }
            else if (expected == CellKind.Empty && observed != CellKind.Empty)
            {
                extra++;
                if (activeKindIsKnown && observed != activeCellKind)
                {
                    unexpectedExtra++;
                }
            }
        }

        var score = (missing * 24) + (wrongColor * 12) +
            (unexpectedExtra * 5) + (extra * 0.5);
        return new CandidateMatch([], [], missing, wrongColor, extra, unexpectedExtra, score);
    }

    internal static bool CanLockAt(
        CellKind[] board,
        (int X, int Y)[] orientation,
        int originX,
        int originY)
    {
        var supported = false;
        foreach (var point in orientation)
        {
            var x = originX + point.X;
            var y = originY + point.Y;
            if (board[(y * Columns) + x] != CellKind.Empty)
            {
                return false;
            }

            supported |= y == 0 || board[((y - 1) * Columns) + x] != CellKind.Empty;
        }

        return supported;
    }

    internal static (CellKind[] Cells, int[] ClearedRows) PlaceAndClear(
        CellKind[] board,
        (int X, int Y)[] orientation,
        int originX,
        int originY,
        TetrominoKind kind)
    {
        var placed = (CellKind[])board.Clone();
        var cellKind = ToCellKind(kind);
        foreach (var point in orientation)
        {
            placed[((originY + point.Y) * Columns) + originX + point.X] = cellKind;
        }

        var cleared = new CellKind[CellCount];
        var clearedRows = new List<int>(4);
        var destinationY = 0;
        for (var sourceY = 0; sourceY < Rows; sourceY++)
        {
            var full = true;
            for (var x = 0; x < Columns; x++)
            {
                full &= placed[(sourceY * Columns) + x] != CellKind.Empty;
            }

            if (full)
            {
                clearedRows.Add(sourceY);
                continue;
            }

            Array.Copy(placed, sourceY * Columns, cleared, destinationY * Columns, Columns);
            destinationY++;
        }

        return (cleared, clearedRows.ToArray());
    }

    internal static CellKind[] FlipToBottomOrigin(CellKind[] screen)
    {
        var bottom = new CellKind[CellCount];
        for (var screenY = 0; screenY < Rows; screenY++)
        {
            Array.Copy(screen, screenY * Columns, bottom, (Rows - 1 - screenY) * Columns, Columns);
        }

        return bottom;
    }

    internal static CellKind[] FlipToScreenOrigin(CellKind[] bottom)
    {
        var screen = new CellKind[CellCount];
        for (var y = 0; y < Rows; y++)
        {
            Array.Copy(bottom, y * Columns, screen, (Rows - 1 - y) * Columns, Columns);
        }

        return screen;
    }

    internal static IReadOnlyDictionary<TetrominoKind, (int X, int Y)[][]> CreateOrientations()
    {
        var seeds = new Dictionary<TetrominoKind, (int X, int Y)[]>
        {
            [TetrominoKind.I] = [(0, 0), (1, 0), (2, 0), (3, 0)],
            [TetrominoKind.J] = [(0, 1), (0, 0), (1, 0), (2, 0)],
            [TetrominoKind.L] = [(2, 1), (0, 0), (1, 0), (2, 0)],
            [TetrominoKind.O] = [(0, 0), (1, 0), (0, 1), (1, 1)],
            [TetrominoKind.S] = [(1, 1), (2, 1), (0, 0), (1, 0)],
            [TetrominoKind.T] = [(1, 1), (0, 0), (1, 0), (2, 0)],
            [TetrominoKind.Z] = [(0, 1), (1, 1), (1, 0), (2, 0)],
        };

        var result = new Dictionary<TetrominoKind, (int X, int Y)[][]>();
        foreach (var (kind, seed) in seeds)
        {
            var orientations = new List<(int X, int Y)[]>();
            var current = seed;
            for (var turn = 0; turn < 4; turn++)
            {
                var minimumX = current.Min(point => point.X);
                var minimumY = current.Min(point => point.Y);
                var normalized = current
                    .Select(point => (point.X - minimumX, point.Y - minimumY))
                    .OrderBy(point => point.Item2)
                    .ThenBy(point => point.Item1)
                    .ToArray();
                if (!orientations.Any(existing => existing.SequenceEqual(normalized)))
                {
                    orientations.Add(normalized);
                }

                current = normalized.Select(point => (-point.Item2, point.Item1)).ToArray();
            }

            result[kind] = orientations.ToArray();
        }

        return result;
    }

    internal static CellKind ToCellKind(TetrominoKind kind) => kind switch
    {
        TetrominoKind.I => CellKind.I,
        TetrominoKind.J => CellKind.J,
        TetrominoKind.L => CellKind.L,
        TetrominoKind.O => CellKind.O,
        TetrominoKind.S => CellKind.S,
        TetrominoKind.T => CellKind.T,
        TetrominoKind.Z => CellKind.Z,
        _ => CellKind.Empty,
    };

}
