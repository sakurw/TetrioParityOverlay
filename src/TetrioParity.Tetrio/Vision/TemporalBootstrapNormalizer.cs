using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoardLimits;
using static TetrioParity.Tetrio.Vision.TemporalRenderedExtrasNormalizer;
using static TetrioParity.Tetrio.Vision.TemporalPlacementGeometry;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the bootstrap normalizer stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalBootstrapNormalizer
{
    internal static CellKind[] IntersectStableCells(CellKind[] first, CellKind[] second)
    {
        var stable = new CellKind[CellCount];
        for (var index = 0; index < CellCount; index++)
        {
            stable[index] = first[index] == second[index] ? first[index] : CellKind.Empty;
        }

        return stable;
    }

    internal static void RemoveNewActiveColor(
        CellKind[] stable,
        CellKind[] accepted,
        TetrominoKind activeKind)
    {
        var kind = ToCellKind(activeKind);
        if (kind == CellKind.Empty)
        {
            return;
        }

        var additions = new List<int>(4);
        for (var index = 0; index < CellCount; index++)
        {
            if (accepted[index] == CellKind.Empty && stable[index] == kind)
            {
                additions.Add(index);
            }
        }

        if (additions.Count <= 4)
        {
            foreach (var index in additions)
            {
                stable[index] = CellKind.Empty;
            }
        }
    }

    internal static CellKind[] NormalizeHistoryCandidate(ReadOnlySpan<CellKind> raw)
    {
        return NormalizeHistoryCandidate(raw, out _);
    }

    internal static CellKind[] NormalizeHistoryCandidate(
        ReadOnlySpan<CellKind> raw,
        out TetrominoKind currentKind)
        => NormalizeHistoryCandidate(raw, out currentKind, out _);

    internal static CellKind[] NormalizeHistoryCandidate(
        ReadOnlySpan<CellKind> raw,
        out TetrominoKind currentKind,
        out bool unsupportedCurrentProven)
    {
        var normalized = raw.ToArray();
        currentKind = StripAlignedActiveAndGhost(normalized);
        var emptyRowStart = LowestEmptyRowStart(raw);
        unsupportedCurrentProven = false;
        if (currentKind != TetrominoKind.Unknown)
        {
            for (var index = 0; index < emptyRowStart; index++)
            {
                unsupportedCurrentProven |= raw[index] != CellKind.Empty && normalized[index] == CellKind.Empty;
            }
        }
        StripRowsAboveEmptyRow(normalized);
        return normalized;
    }

    // Screen order is top to bottom. Settled terrain cannot span a completely
    // empty row: even an overhang must have some occupied cell in each lower row.
    // This is a whole-row rule, not a per-column gravity/solid-surface assumption.
    internal static int LowestEmptyRowStart(ReadOnlySpan<CellKind> cells)
    {
        for (var row = Rows - 1; row >= 0; row--)
        {
            var occupied = false;
            for (var column = 0; column < Columns; column++)
                occupied |= cells[row * Columns + column] != CellKind.Empty;
            if (!occupied) return row * Columns;
        }
        return 0;
    }

    internal static void StripRowsAboveEmptyRow(Span<CellKind> cells)
        => cells[..LowestEmptyRowStart(cells)].Clear();

    internal static bool HasOnlyUnsupportedRowAdditions(ReadOnlySpan<CellKind> candidate,
        ReadOnlySpan<CellKind> raw)
    {
        var gap = LowestEmptyRowStart(raw);
        if (gap == 0) return false;
        var hasExtras = false;
        for (var index = 0; index < CellCount; index++)
        {
            // Never "repair" a missing row by deleting already-proven terrain.
            if (candidate[index] != CellKind.Empty &&
                (index < gap || candidate[index] != raw[index])) return false;
            if (candidate[index] != CellKind.Empty || raw[index] == CellKind.Empty) continue;
            if (index >= gap) return false;
            hasExtras = true;
        }
        return hasExtras;
    }

    internal static TetrominoKind StripAlignedActiveAndGhost(CellKind[] cells)
    {
        RenderedActiveGhostPair? best = null;
        var bestKind = TetrominoKind.Unknown;
        var ambiguousBestKind = false;
        foreach (var kind in TetrominoKindExtensions.All)
        {
            var cellKind = ToCellKind(kind);
            var placements = new List<RenderedPiecePixels>();
            var orientations = Orientations[kind];
            for (var orientationIndex = 0;
                 orientationIndex < orientations.Length;
                 orientationIndex++)
            {
                var bottomOrientation = orientations[orientationIndex];
                var width = bottomOrientation.Max(static point => point.X) + 1;
                var height = bottomOrientation.Max(static point => point.Y) + 1;
                var screenOrientation = bottomOrientation
                    .Select(point => (point.X, (height - 1) - point.Y))
                    .ToArray();
                for (var originY = 0; originY <= Rows - height; originY++)
                {
                    for (var originX = 0; originX <= Columns - width; originX++)
                    {
                        var indices = screenOrientation
                            .Select(point =>
                                ((originY + point.Item2) * Columns) +
                                originX + point.Item1)
                            .ToArray();
                        var allMatch = true;
                        foreach (var index in indices)
                        {
                            if ((uint)index < (uint)cells.Length &&
                                cells[index] == cellKind)
                            {
                                continue;
                            }

                            allMatch = false;
                            break;
                        }

                        if (allMatch)
                        {
                            placements.Add(new RenderedPiecePixels(
                                orientationIndex,
                                originX,
                                originY,
                                height,
                                indices));
                        }
                    }
                }
            }

            foreach (var active in placements)
            {
                foreach (var ghost in placements)
                {
                    if (active.OrientationIndex != ghost.OrientationIndex ||
                        active.OriginX != ghost.OriginX ||
                        ghost.OriginY - active.OriginY <= active.Height ||
                        active.Indices.Any(ghost.Indices.Contains) ||
                        HasExternalVerticalSupport(cells, active.Indices, ghost.Indices) ||
                        !HasExternalVerticalSupport(cells, ghost.Indices, active.Indices) ||
                        !IsExactHardDropProjection(
                            cells,
                            active,
                            ghost,
                            boardContainsRenderedPair: true))
                    {
                        continue;
                    }

                    var separation = ghost.OriginY - active.OriginY;
                    if (best is null || separation < best.Value.VerticalSeparation)
                    {
                        best = new RenderedActiveGhostPair(
                            active,
                            ghost,
                            separation);
                        bestKind = kind;
                        ambiguousBestKind = false;
                    }
                    else if (separation == best.Value.VerticalSeparation &&
                             (bestKind != kind ||
                              !best.Value.Active.Indices.AsSpan().SequenceEqual(
                                  active.Indices) ||
                              !best.Value.Ghost.Indices.AsSpan().SequenceEqual(
                                  ghost.Indices)))
                    {
                        ambiguousBestKind = true;
                    }
                }
            }
        }

        if (best is null || ambiguousBestKind)
        {
            return TetrominoKind.Unknown;
        }

        foreach (var index in best.Value.Active.Indices)
        {
            cells[index] = CellKind.Empty;
        }

        foreach (var index in best.Value.Ghost.Indices)
        {
            cells[index] = CellKind.Empty;
        }

        return bestKind;
    }

    internal static bool HasExternalVerticalSupport(
        CellKind[] cells,
        int[] candidate,
        int[] pairedCandidate)
    {
        foreach (var index in candidate)
        {
            var screenY = index / Columns;
            if (screenY == Rows - 1)
            {
                return true;
            }

            var below = index + Columns;
            if (cells[below] != CellKind.Empty &&
                !candidate.Contains(below) &&
                !pairedCandidate.Contains(below))
            {
                return true;
            }
        }

        return false;
    }
    internal static void StripObviousFloatingTetromino(CellKind[] cells)
    {
        var visited = new bool[CellCount];
        var work = new int[CellCount];
        for (var start = 0; start < CellCount; start++)
        {
            if (visited[start] || cells[start] == CellKind.Empty)
            {
                continue;
            }

            var head = 0;
            var tail = 0;
            var component = new List<int>(4);
            var kind = cells[start];
            var sameKind = true;
            var touchesFloor = false;
            work[tail++] = start;
            visited[start] = true;

            while (head < tail)
            {
                var index = work[head++];
                component.Add(index);
                sameKind &= cells[index] == kind;
                var screenY = index / Columns;
                var x = index % Columns;
                touchesFloor |= screenY == Rows - 1;
                Visit(x - 1, screenY);
                Visit(x + 1, screenY);
                Visit(x, screenY - 1);
                Visit(x, screenY + 1);

                void Visit(int nextX, int nextY)
                {
                    if ((uint)nextX >= Columns || (uint)nextY >= Rows)
                    {
                        return;
                    }

                    var next = (nextY * Columns) + nextX;
                    if (!visited[next] && cells[next] != CellKind.Empty)
                    {
                        visited[next] = true;
                        work[tail++] = next;
                    }
                }
            }

            if (component.Count <= 4 && sameKind && kind != CellKind.Garbage && !touchesFloor)
            {
                foreach (var index in component)
                {
                    cells[index] = CellKind.Empty;
                }
            }
        }
    }

}
