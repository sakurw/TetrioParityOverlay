using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoardLimits;
using static TetrioParity.Tetrio.Vision.TemporalGarbageRiseResolver;
using static TetrioParity.Tetrio.Vision.TemporalRenderedExtrasNormalizer;
using static TetrioParity.Tetrio.Vision.TemporalPlacementGeometry;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the single placement resolver stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalSinglePlacementResolver
{
    internal static bool TryReconcileLockedPiece(
        CellKind[] acceptedScreen,
        CellKind[] rawScreen,
        TetrominoKind lockedKind,
        TetrominoKind currentActiveKind,
        long recoveryDeadlineTicks,
        out CellKind[] reconciledScreen,
        out double quality,
        out int[] clearedRows,
        out int garbageRowsAdded,
        out bool hiddenRowsLost,
        out IReadOnlyList<VisualPlacementProvenance> placementCandidates)
    {
        reconciledScreen = [];
        quality = 0;
        clearedRows = [];
        garbageRowsAdded = 0;
        hiddenRowsLost = false;
        placementCandidates = Array.Empty<VisualPlacementProvenance>();
        var acceptedBottom = FlipToBottomOrigin(acceptedScreen);
        CandidateMatch? best = null;
        CandidateMatch? runnerUp = null;
        var seen = new HashSet<(string BoardKey, int GarbageRowsAdded)>();
        var candidateGroups = new Dictionary<
            (string BoardKey, int GarbageRowsAdded),
            PlacementProvenanceGroup>();
        var maximumObservedGarbageRise = CountObservedGarbageRiseRows(rawScreen);

        Span<TetrominoKind> candidateKinds = stackalloc TetrominoKind[7];
        var candidateKindCount = 0;
        if (lockedKind != TetrominoKind.Unknown && Orientations.ContainsKey(lockedKind))
        {
            candidateKinds[candidateKindCount++] = lockedKind;
        }

        foreach (var kind in TetrominoKindExtensions.All)
        {
            if (kind != lockedKind)
            {
                candidateKinds[candidateKindCount++] = kind;
            }
        }

        for (var kindIndex = 0; kindIndex < candidateKindCount; kindIndex++)
        {
            var candidateKind = candidateKinds[kindIndex];
            var orientations = Orientations[candidateKind];
            for (var orientationIndex = 0;
                 orientationIndex < orientations.Length;
                 orientationIndex++)
            {
                var orientation = orientations[orientationIndex];
                var width = orientation.Max(point => point.X) + 1;
                var height = orientation.Max(point => point.Y) + 1;
                for (var y = 0; y <= Rows - height; y++)
                {
                    for (var x = 0; x <= Columns - width; x++)
                    {
                        if (Stopwatch.GetTimestamp() >= recoveryDeadlineTicks)
                        {
                            return false;
                        }

                        if (!CanLockAt(acceptedBottom, orientation, x, y))
                        {
                            continue;
                        }

                        var placement = PlaceAndClear(acceptedBottom, orientation, x, y, candidateKind);
                        var placedScreen = FlipToScreenOrigin(placement.Cells);
                        for (var rise = 0;
                             rise <= maximumObservedGarbageRise;
                             rise++)
                        {
                            if (Stopwatch.GetTimestamp() >= recoveryDeadlineTicks)
                            {
                                return false;
                            }

                            var key = (
                                BoardKey: CreateObservedGarbageRiseBoardKey(
                                    placedScreen,
                                    rawScreen,
                                    rise,
                                    placement.ClearedRows),
                                GarbageRowsAdded: rise);
                            if (!seen.Add(key))
                            {
                                if (rise == 0 &&
                                    candidateGroups.TryGetValue(key, out var existingGroup))
                                {
                                    existingGroup.Add(
                                        candidateKind,
                                        orientationIndex,
                                        x,
                                        y,
                                        orientation,
                                        acceptedBottom,
                                        placement.Cells,
                                        placement.ClearedRows);
                                }

                                continue;
                            }

                            PlacementProvenanceGroup? candidateGroup = null;
                            if (rise == 0)
                            {
                                candidateGroup = new PlacementProvenanceGroup();
                                candidateGroups.Add(key, candidateGroup);
                                candidateGroup.Add(
                                    candidateKind,
                                    orientationIndex,
                                    x,
                                    y,
                                    orientation,
                                    acceptedBottom,
                                    placement.Cells,
                                    placement.ClearedRows);
                            }

                            var match = ScoreObservedGarbageRiseCandidate(
                                placedScreen,
                                rawScreen,
                                rise,
                                currentActiveKind,
                                out var discardsVisibleTop);
                            if (match.Missing != 0 ||
                                match.WrongColor != 0 ||
                                match.Extra > 8)
                            {
                                continue;
                            }

                            if (!TryApplyObservedGarbageRise(
                                    placedScreen,
                                    rawScreen,
                                    rise,
                                    out var candidateScreen,
                                    out _))
                            {
                                return false;
                            }

                            if (!HasOnlyCanonicalActiveExtras(
                                    candidateScreen,
                                    rawScreen,
                                    currentActiveKind))
                            {
                                continue;
                            }

                            match = match with
                            {
                                Cells = candidateScreen,
                                ClearedRows = placement.ClearedRows,
                                GarbageRowsAdded = rise,
                                DiscardsVisibleTop = discardsVisibleTop,
                                PlacementCandidates = candidateGroup,
                            };
                            var becomesBest = best is null ||
                                match.Score < best.Value.Score;
                            var becomesRunnerUp = !becomesBest &&
                                (runnerUp is null ||
                                 match.Score < runnerUp.Value.Score);
                            if (!becomesBest && !becomesRunnerUp)
                            {
                                continue;
                            }

                            if (becomesBest)
                            {
                                runnerUp = best;
                                best = match;
                            }
                            else
                            {
                                runnerUp = match;
                            }
                        }
                    }
                }
            }
        }
        if (best is null || best.Value.Missing != 0 || best.Value.WrongColor != 0 ||
            best.Value.UnexpectedExtra > 2 || best.Value.Extra > 8)
        {
            return false;
        }

        if (best.Value.DiscardsVisibleTop)
        {
            hiddenRowsLost = true;
            return false;
        }

        var separation = runnerUp is null ? 20 : runnerUp.Value.Score - best.Value.Score;
        if (separation < 4)
        {
            hiddenRowsLost = runnerUp is { DiscardsVisibleTop: true };
            return false;
        }

        reconciledScreen = best.Value.Cells;
        clearedRows = best.Value.ClearedRows;
        garbageRowsAdded = best.Value.GarbageRowsAdded;
        placementCandidates = best.Value.GarbageRowsAdded == 0
            ? best.Value.PlacementCandidates?.Publish() ??
              Array.Empty<VisualPlacementProvenance>()
            : Array.Empty<VisualPlacementProvenance>();
        quality = Math.Clamp(0.96 - (best.Value.Score / 40.0), 0.72, 0.96);
        return true;
    }

}
