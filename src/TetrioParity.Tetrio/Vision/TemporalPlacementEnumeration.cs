using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoardLimits;
using static TetrioParity.Tetrio.Vision.TemporalRenderedExtrasNormalizer;
using static TetrioParity.Tetrio.Vision.TemporalPlacementGeometry;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the placement enumeration stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalPlacementEnumeration
{
    internal static bool TrySelectSequenceCandidate(
        IReadOnlyList<SequenceCandidate> candidates,
        CellKind[] rawScreen,
        TetrominoKind currentActiveKind,
        long recoveryDeadlineTicks,
        out CellKind[] reconciledScreen,
        out double quality,
        out int[] clearedRows)
    {
        reconciledScreen = [];
        quality = 0;
        clearedRows = [];
        CandidateMatch? best = null;
        CandidateMatch? runnerUp = null;
        foreach (var candidate in candidates)
        {
            if (Stopwatch.GetTimestamp() >= recoveryDeadlineTicks)
            {
                return false;
            }

            var match = ScoreCandidate(candidate.Cells, rawScreen, currentActiveKind) with
            {
                Cells = candidate.Cells,
                ClearedRows = candidate.LatestClearedRows,
            };
            if (match.Missing != 0 ||
                match.WrongColor != 0 ||
                !HasOnlyCanonicalActiveExtras(
                    candidate.Cells,
                    rawScreen,
                    currentActiveKind))
            {
                continue;
            }

            if (best is null || match.Score < best.Value.Score)
            {
                runnerUp = best;
                best = match;
            }
            else if (runnerUp is null || match.Score < runnerUp.Value.Score)
            {
                runnerUp = match;
            }
        }

        if (best is null || best.Value.Missing != 0 || best.Value.WrongColor != 0 ||
            best.Value.UnexpectedExtra > 2 || best.Value.Extra > 8)
        {
            return false;
        }

        var separation = runnerUp is null ? 20 : runnerUp.Value.Score - best.Value.Score;
        if (separation < 4)
        {
            return false;
        }

        reconciledScreen = best.Value.Cells;
        clearedRows = best.Value.ClearedRows;
        quality = Math.Clamp(0.95 - (best.Value.Score / 40.0), 0.70, 0.95);
        return true;
    }

    internal static bool TryEnumeratePlacementOutcomes(
        CellKind[] acceptedScreen,
        TetrominoKind lockedKind,
        long recoveryDeadlineTicks,
        ref int remainingExpansionBudget,
        out IReadOnlyList<PlacementOutcome> outcomes)
    {
        var acceptedBottom = FlipToBottomOrigin(acceptedScreen);
        var collected = new List<PlacementOutcome>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var kinds = lockedKind != TetrominoKind.Unknown && Orientations.ContainsKey(lockedKind)
            ? new[] { lockedKind }
            : TetrominoKindExtensions.All.ToArray();

        foreach (var candidateKind in kinds)
        {
            foreach (var orientation in Orientations[candidateKind])
            {
                var width = orientation.Max(point => point.X) + 1;
                var height = orientation.Max(point => point.Y) + 1;
                for (var y = 0; y <= Rows - height; y++)
                {
                    for (var x = 0; x <= Columns - width; x++)
                    {
                        if (Stopwatch.GetTimestamp() >= recoveryDeadlineTicks)
                        {
                            outcomes = Array.Empty<PlacementOutcome>();
                            return false;
                        }

                        if (!CanLockAt(acceptedBottom, orientation, x, y))
                        {
                            continue;
                        }

                        var placement = PlaceAndClear(
                            acceptedBottom,
                            orientation,
                            x,
                            y,
                            candidateKind);
                        var candidateScreen = FlipToScreenOrigin(placement.Cells);
                        var key = CreateBoardKey(candidateScreen, placement.ClearedRows);
                        if (!seen.Add(key))
                        {
                            continue;
                        }

                        if (remainingExpansionBudget <= 0)
                        {
                            outcomes = Array.Empty<PlacementOutcome>();
                            return false;
                        }

                        remainingExpansionBudget--;
                        collected.Add(new PlacementOutcome(
                            candidateScreen,
                            placement.ClearedRows));
                    }
                }
            }
        }

        outcomes = collected;
        return true;
    }

    internal static string SequenceKey(SequenceCandidate candidate) =>
        CreateBoardKey(candidate.Cells, candidate.LatestClearedRows);

    internal static string CreateBoardKey(CellKind[] cells, int[] clearedRows) =>
        string.Create(
            cells.Length + 1 + clearedRows.Length,
            (Cells: cells, ClearedRows: clearedRows),
            static (characters, state) =>
            {
                for (var index = 0; index < state.Cells.Length; index++)
                {
                    characters[index] = (char)state.Cells[index];
                }

                characters[state.Cells.Length] = char.MaxValue;
                for (var index = 0; index < state.ClearedRows.Length; index++)
                {
                    characters[state.Cells.Length + 1 + index] =
                        (char)(state.ClearedRows[index] + 1);
                }
            });
}
