using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoardLimits;
using static TetrioParity.Tetrio.Vision.TemporalPlacementEnumeration;
using static TetrioParity.Tetrio.Vision.TemporalRenderedExtrasNormalizer;
using static TetrioParity.Tetrio.Vision.TemporalPlacementGeometry;
using static TetrioParity.Tetrio.Vision.TemporalBootstrapNormalizer;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the bootstrap hypotheses stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalBootstrapHypotheses
{
    internal static bool TryResolveBootstrapBoardConsensus(
        ReadOnlySpan<CellKind> previous,
        ReadOnlySpan<CellKind> current,
        out CellKind[] board,
        out TetrominoKind currentKind)
    {
        var previousHypotheses = BuildBootstrapBoardHypotheses(
            previous,
            allowCollapsedCurrent: true);
        var currentHypotheses = BuildBootstrapBoardHypotheses(
            current,
            allowCollapsedCurrent: true);
        var intersection = IntersectBootstrapBoardHypotheses(
            previousHypotheses,
            currentHypotheses);
        if (intersection.Count == 0 &&
            previousHypotheses.Count == 1 &&
            currentHypotheses.Count == 1)
        {
            // Neither frame contains a grounded four-cell ambiguity. Preserve
            // the established moving/flickering-pixel bootstrap behavior by
            // retaining only stable pixels; the caller subsequently strips a
            // complete floating tetromino component.
            board = IntersectStableCells(previous.ToArray(), current.ToArray());
            currentKind = TetrominoKind.Unknown;
            return true;
        }

        if (intersection.Count != 1)
        {
            board = [];
            currentKind = TetrominoKind.Unknown;
            return false;
        }

        var selected = intersection[0];
        if (selected.CurrentKindConsistent && !selected.MotionObserved)
        {
            board = [];
            currentKind = TetrominoKind.Unknown;
            return false;
        }

        board = (CellKind[])selected.Cells.Clone();
        currentKind = selected.CurrentKindConsistent && selected.MotionObserved
            ? selected.CurrentKind
            : TetrominoKind.Unknown;
        return true;
    }

    internal static List<BootstrapBoardHypothesis> BuildBootstrapBoardHypotheses(
        ReadOnlySpan<CellKind> cells,
        bool allowCollapsedCurrent,
        TetrominoKind currentKindFilter = TetrominoKind.Unknown)
    {
        var hypotheses = new Dictionary<string, BootstrapBoardHypothesis>(
            StringComparer.Ordinal);
        AddBootstrapHypothesis(
            hypotheses,
            new BootstrapBoardHypothesis(
                cells.ToArray(),
                TetrominoKind.Unknown,
                [],
                CurrentKindConsistent: false,
                MotionObserved: false));
        if (!allowCollapsedCurrent)
        {
            return hypotheses.Values.ToList();
        }

        foreach (var kind in TetrominoKindExtensions.All)
        {
            if (currentKindFilter != TetrominoKind.Unknown && kind != currentKindFilter) continue;
            foreach (var placement in FindRenderedExtraPlacements(cells, kind))
            {
                var withoutPlacement = cells.ToArray();
                foreach (var index in placement.Indices)
                {
                    withoutPlacement[index] = CellKind.Empty;
                }

                // active==ghost can only occur at the exact hard-drop resting
                // pose. A complete tetromino that can still fall is ordinary
                // rendered motion and is handled by stable-frame filtering.
                if (CanRenderedPlacementFall(withoutPlacement, placement))
                {
                    continue;
                }

                AddBootstrapHypothesis(
                    hypotheses,
                    new BootstrapBoardHypothesis(
                        withoutPlacement,
                        kind,
                        placement.Indices,
                        CurrentKindConsistent: true,
                        MotionObserved: false));
                if (hypotheses.Count > MaxBootstrapBoardHypotheses)
                {
                    // An incomplete candidate set must never be intersected as
                    // though it were exhaustive: an omitted board might also
                    // survive the next frame. Empty is the explicit fail-closed
                    // overflow marker and can never satisfy the one-candidate
                    // acceptance condition.
                    return [];
                }
            }
        }

        return hypotheses.Values.ToList();
    }

    internal static bool UnsupportedCurrentMatchesHint(ReadOnlySpan<CellKind> raw, TetrominoKind knownCurrent)
    {
        if (knownCurrent == TetrominoKind.Unknown) return false;
        var expected = ToCellKind(knownCurrent);
        var seen = false;
        // Require a visible current-colour fragment above a whole empty row.
        // A hint alone cannot prove CURRENT is rendered inside the board.
        foreach (var cell in raw[..LowestEmptyRowStart(raw)])
        {
            if (cell == CellKind.Empty) continue;
            if (cell != expected) return false;
            seen = true;
        }
        return seen;
    }

    internal static List<BootstrapBoardHypothesis> IntersectBootstrapBoardHypotheses(
        IReadOnlyList<BootstrapBoardHypothesis> previous,
        IReadOnlyList<BootstrapBoardHypothesis> current)
    {
        var previousByKey = previous.ToDictionary(
            static hypothesis => CreateBoardKey(hypothesis.Cells, []),
            StringComparer.Ordinal);
        var intersection = new Dictionary<string, BootstrapBoardHypothesis>(
            StringComparer.Ordinal);
        foreach (var currentHypothesis in current)
        {
            var key = CreateBoardKey(currentHypothesis.Cells, []);
            if (!previousByKey.TryGetValue(key, out var previousHypothesis))
            {
                continue;
            }

            if (previousHypothesis.CurrentKindConsistent !=
                    currentHypothesis.CurrentKindConsistent ||
                (previousHypothesis.CurrentKindConsistent &&
                 previousHypothesis.CurrentKind != currentHypothesis.CurrentKind))
            {
                // A board that only stays equal by reinterpreting newly appeared
                // cells as CURRENT is not a continuing consensus hypothesis. It
                // starts a new temporal epoch; otherwise A,A,B could commit A by
                // silently deleting B''s newly visible tetromino.
                continue;
            }

            var kindIsConsistent =
                previousHypothesis.CurrentKindConsistent &&
                currentHypothesis.CurrentKindConsistent &&
                previousHypothesis.CurrentKind == currentHypothesis.CurrentKind;
            var motionWasObserved = kindIsConsistent &&
                (previousHypothesis.MotionObserved ||
                 !previousHypothesis.RemovedIndices.AsSpan().SequenceEqual(
                     currentHypothesis.RemovedIndices));
            AddBootstrapHypothesis(
                intersection,
                currentHypothesis with
                {
                    CurrentKind = kindIsConsistent
                        ? currentHypothesis.CurrentKind
                        : TetrominoKind.Unknown,
                    CurrentKindConsistent = kindIsConsistent,
                    MotionObserved = motionWasObserved,
                });
        }

        return intersection.Values.ToList();
    }

    internal static void AddBootstrapHypothesis(
        IDictionary<string, BootstrapBoardHypothesis> hypotheses,
        BootstrapBoardHypothesis candidate)
    {
        var key = CreateBoardKey(candidate.Cells, []);
        if (!hypotheses.TryGetValue(key, out var existing))
        {
            hypotheses.Add(key, candidate);
            return;
        }

        var sameCurrent = existing.CurrentKindConsistent &&
                          candidate.CurrentKindConsistent &&
                          existing.CurrentKind == candidate.CurrentKind;
        hypotheses[key] = candidate with
        {
            CurrentKind = sameCurrent
                ? candidate.CurrentKind
                : TetrominoKind.Unknown,
            CurrentKindConsistent = sameCurrent,
            MotionObserved = sameCurrent &&
                             existing.MotionObserved &&
                             candidate.MotionObserved,
        };
    }

}
