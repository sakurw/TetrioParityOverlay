using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoardLimits;
using static TetrioParity.Tetrio.Vision.TemporalPlacementGeometry;
using static TetrioParity.Tetrio.Vision.TemporalBootstrapNormalizer;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the rendered extras normalizer stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalRenderedExtrasNormalizer
{
    internal static bool TryResolveRenderedActiveGhostKind(
        ReadOnlySpan<CellKind> candidate,
        ReadOnlySpan<CellKind> raw,
        out TetrominoKind kind)
    {
        var extras = new CellKind[CellCount];
        var extraCount = 0;
        var onlyKind = CellKind.Empty;
        for (var index = 0; index < CellCount; index++)
        {
            if (candidate[index] != CellKind.Empty)
            {
                if (raw[index] != candidate[index])
                {
                    kind = TetrominoKind.Unknown;
                    return false;
                }

                continue;
            }

            if (raw[index] == CellKind.Empty)
            {
                continue;
            }

            var observed = raw[index];
            if (observed == CellKind.Garbage ||
                (onlyKind != CellKind.Empty && onlyKind != observed))
            {
                kind = TetrominoKind.Unknown;
                return false;
            }

            extras[index] = observed;
            onlyKind = observed;
            extraCount++;
        }

        kind = TetrominoKind.Unknown;
        foreach (var candidateKind in TetrominoKindExtensions.All)
        {
            if (ToCellKind(candidateKind) == onlyKind)
            {
                kind = candidateKind;
                break;
            }
        }
        if (extraCount != 8 ||
            kind == TetrominoKind.Unknown ||
            !Orientations.ContainsKey(kind))
        {
            kind = TetrominoKind.Unknown;
            return false;
        }

        var placements = FindRenderedExtraPlacements(extras, kind);
        foreach (var active in placements)
        {
            foreach (var ghost in placements)
            {
                if (active.OrientationIndex == ghost.OrientationIndex &&
                    active.OriginX == ghost.OriginX &&
                    active.OriginY < ghost.OriginY &&
                    !active.Indices.Any(ghost.Indices.Contains) &&
                    IsExactHardDropProjection(candidate, active, ghost))
                {
                    return true;
                }
            }
        }

        kind = TetrominoKind.Unknown;
        return false;
    }

    internal static bool HasOnlyTransientRenderedExtras(
        ReadOnlySpan<CellKind> candidate,
        ReadOnlySpan<CellKind> raw,
        bool allowSingleSpawnPieceExtras)
    {
        var extras = new CellKind[CellCount];
        var extraCount = 0;
        var onlyKind = CellKind.Empty;
        for (var index = 0; index < CellCount; index++)
        {
            if (candidate[index] == CellKind.Empty &&
                raw[index] != CellKind.Empty)
            {
                extras[index] = raw[index];
                extraCount++;
                if (raw[index] == CellKind.Garbage)
                {
                    return false;
                }

                if (onlyKind == CellKind.Empty)
                {
                    onlyKind = raw[index];
                }
                else if (onlyKind != raw[index])
                {
                    return false;
                }
            }
        }

        if (extraCount == 0)
        {
            return true;
        }

        if (extraCount is not (4 or 8))
        {
            return false;
        }

        var kind = TetrominoKind.Unknown;
        foreach (var candidateKind in TetrominoKindExtensions.All)
        {
            if (ToCellKind(candidateKind) == onlyKind)
            {
                kind = candidateKind;
                break;
            }
        }

        if (kind == TetrominoKind.Unknown || !Orientations.ContainsKey(kind))
        {
            return false;
        }

        var placements = FindRenderedExtraPlacements(extras, kind);
        if (extraCount == 4)
        {
            // A lone floor ghost and a locked piece are visually identical. It is
            // transient only when it is both in the normal spawn band and still
            // able to fall against the reconciled structural board. A grounded
            // four-cell shape can already be a lock whose input/NEXT boundary is
            // late; discarding it here would commit a permanently incomplete board.
            // Pending-rise recovery can disable even this exception when a lock is
            // already outstanding.
            if (!allowSingleSpawnPieceExtras)
            {
                return false;
            }

            foreach (var placement in placements)
            {
                if (placement.Indices.Any(static index =>
                        index / Columns < TransientSinglePieceTopBandRows) &&
                    CanRenderedPlacementFall(candidate, placement))
                {
                    return true;
                }
            }

            return false;
        }

        // Each candidate contains four of the eight same-colour extras;
        // disjoint matching placements therefore cover the set exactly. The
        // shared resolver also supplies CURRENT to callers without weakening
        // the board-normalization proof.
        return TryResolveRenderedActiveGhostKind(candidate, raw, out _);
    }

    /// <summary>
    /// Validates the only rendered cells a completed lock candidate may omit.
    /// Eight cells require a known active kind and two complete, disjoint poses
    /// with identical orientation/x; the lower pose must be the upper pose's
    /// exact hard-drop projection against the structural candidate.
    /// Four cells are accepted only when NEXT/hold tracking identifies their
    /// colour as the current piece. Anything else leaves the lock ambiguous.
    /// </summary>
    internal static bool HasOnlyCanonicalActiveExtras(
        ReadOnlySpan<CellKind> candidate,
        ReadOnlySpan<CellKind> raw,
        TetrominoKind currentActiveKind)
    {
        if (HasOnlyUnsupportedRowAdditions(candidate, raw)) return true;
        var extraCount = 0;
        var activeCellKind = ToCellKind(currentActiveKind);
        for (var index = 0; index < CellCount; index++)
        {
            if (candidate[index] != CellKind.Empty || raw[index] == CellKind.Empty)
            {
                continue;
            }

            extraCount++;
            if (activeCellKind != CellKind.Empty && raw[index] != activeCellKind)
            {
                return false;
            }
        }

        return extraCount switch
        {
            0 => true,
            4 when currentActiveKind != TetrominoKind.Unknown =>
                HasCompleteRenderedExtraPose(candidate, raw, currentActiveKind),
            8 when currentActiveKind != TetrominoKind.Unknown =>
                HasOnlyTransientRenderedExtras(
                    candidate,
                    raw,
                    allowSingleSpawnPieceExtras: false),
            _ => false,
        };
    }

    internal static bool HasCompleteRenderedExtraPose(
        ReadOnlySpan<CellKind> candidate,
        ReadOnlySpan<CellKind> raw,
        TetrominoKind kind)
    {
        if (!Orientations.ContainsKey(kind))
        {
            return false;
        }

        var extras = new CellKind[CellCount];
        var extraCount = 0;
        for (var index = 0; index < CellCount; index++)
        {
            if (candidate[index] == CellKind.Empty && raw[index] != CellKind.Empty)
            {
                extras[index] = raw[index];
                extraCount++;
            }
        }

        return extraCount == 4 && FindRenderedExtraPlacements(extras, kind).Count > 0;
    }

    internal static bool CanRenderedPlacementFall(
        ReadOnlySpan<CellKind> structuralBoard,
        RenderedPiecePixels placement)
    {
        foreach (var index in placement.Indices)
        {
            var screenY = index / Columns;
            if (screenY >= Rows - 1)
            {
                return false;
            }

            var below = index + Columns;
            if (placement.Indices.Contains(below))
            {
                continue;
            }

            if (structuralBoard[below] != CellKind.Empty)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Proves that the lower rendered pose is exactly where the upper pose
    /// lands under hard drop against the candidate structural field. Merely
    /// sharing colour, orientation and x is insufficient: a stale or locked
    /// second shape must never be removed as a ghost.
    /// </summary>
    internal static bool IsExactHardDropProjection(
        ReadOnlySpan<CellKind> structuralBoard,
        RenderedPiecePixels active,
        RenderedPiecePixels ghost,
        bool boardContainsRenderedPair = false)
    {
        if (active.OrientationIndex != ghost.OrientationIndex ||
            active.OriginX != ghost.OriginX ||
            active.OriginY >= ghost.OriginY ||
            active.Indices.Any(ghost.Indices.Contains))
        {
            return false;
        }

        var dropRows = 0;
        while (CanOccupyRenderedDrop(
            structuralBoard,
            active,
            dropRows + 1,
            boardContainsRenderedPair ? active.Indices : null,
            boardContainsRenderedPair ? ghost.Indices : null))
        {
            dropRows++;
        }

        if (dropRows <= 0 || active.OriginY + dropRows != ghost.OriginY)
        {
            return false;
        }

        var shifted = active.Indices
            .Select(index => index + (dropRows * Columns))
            .ToHashSet();
        return shifted.SetEquals(ghost.Indices);
    }

    internal static bool CanOccupyRenderedDrop(
        ReadOnlySpan<CellKind> structuralBoard,
        RenderedPiecePixels active,
        int dropRows,
        int[]? ignoredActive,
        int[]? ignoredGhost)
    {
        foreach (var index in active.Indices)
        {
            var target = index + (dropRows * Columns);
            if ((uint)target >= (uint)CellCount)
            {
                return false;
            }

            if (structuralBoard[target] == CellKind.Empty ||
                ignoredActive?.Contains(target) == true ||
                ignoredGhost?.Contains(target) == true)
            {
                continue;
            }

            return false;
        }

        return true;
    }

    internal static List<RenderedPiecePixels> FindRenderedExtraPlacements(
        ReadOnlySpan<CellKind> extras,
        TetrominoKind kind)
    {
        var placements = new List<RenderedPiecePixels>();
        var cellKind = ToCellKind(kind);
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
                    // Keep this hot bootstrap path allocation-predictable and
                    // avoid allocating one selector closure per board origin.
                    var indices = new int[screenOrientation.Length];
                    for (var pointIndex = 0;
                         pointIndex < screenOrientation.Length;
                         pointIndex++)
                    {
                        var point = screenOrientation[pointIndex];
                        indices[pointIndex] =
                            ((originY + point.Item2) * Columns) +
                            originX + point.Item1;
                    }
                    var allMatch = true;
                    foreach (var index in indices)
                    {
                        if (extras[index] == cellKind)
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

        return placements;
    }

}
