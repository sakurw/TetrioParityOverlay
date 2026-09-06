using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoardLimits;
using static TetrioParity.Tetrio.Vision.TemporalRenderedExtrasNormalizer;
using static TetrioParity.Tetrio.Vision.TemporalPlacementGeometry;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the garbage rise resolver stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalGarbageRiseResolver
{
    internal static bool TryReconcileGarbageRiseOnly(
        CellKind[] acceptedScreen,
        CellKind[] rawScreen,
        long recoveryDeadlineTicks,
        out CellKind[] reconciledScreen,
        out double quality,
        out int garbageRowsAdded,
        out bool hiddenRowsLost,
        bool allowSingleSpawnPieceExtras = true)
    {
        reconciledScreen = [];
        quality = 0;
        garbageRowsAdded = 0;
        hiddenRowsLost = false;
        CandidateMatch? best = null;
        CandidateMatch? runnerUp = null;
        var maximumObservedGarbageRise =
            CountObservedGarbageRiseRows(rawScreen);
        for (var rise = 1; rise <= maximumObservedGarbageRise; rise++)
        {
            if (Stopwatch.GetTimestamp() >= recoveryDeadlineTicks)
            {
                return false;
            }

            if (!TryApplyObservedGarbageRise(
                    acceptedScreen,
                    rawScreen,
                    rise,
                    out var candidateScreen,
                    out var discardsVisibleTop))
            {
                continue;
            }

            var match = ScoreCandidate(
                candidateScreen,
                rawScreen,
                TetrominoKind.Unknown) with
            {
                Cells = candidateScreen,
                GarbageRowsAdded = rise,
                DiscardsVisibleTop = discardsVisibleTop,
            };
            if (match.Missing != 0 ||
                match.WrongColor != 0 ||
                !HasOnlyTransientRenderedExtras(
                    candidateScreen,
                    rawScreen,
                    allowSingleSpawnPieceExtras))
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

        if (best is null)
        {
            return false;
        }

        if (best.Value.DiscardsVisibleTop)
        {
            hiddenRowsLost = true;
            return false;
        }

        var separation = runnerUp is null
            ? 20
            : runnerUp.Value.Score - best.Value.Score;
        if (separation < 4)
        {
            hiddenRowsLost = runnerUp is { DiscardsVisibleTop: true };
            return false;
        }

        reconciledScreen = best.Value.Cells;
        garbageRowsAdded = best.Value.GarbageRowsAdded;
        quality = Math.Clamp(0.97 - (best.Value.Score / 40.0), 0.78, 0.97);
        return true;
    }

    internal static int CountObservedGarbageRiseRows(ReadOnlySpan<CellKind> rawScreen)
    {
        var rows = 0;
        for (var screenY = Rows - 1;
             screenY >= 0 && rows < MaxGarbageRiseRows;
             screenY--)
        {
            var garbageCells = 0;
            for (var x = 0; x < Columns; x++)
            {
                garbageCells += rawScreen[(screenY * Columns) + x] ==
                    CellKind.Garbage
                        ? 1
                        : 0;
            }

            // A TETR.IO garbage row has one hole. The hole may temporarily contain
            // an active/ghost pixel, so only the nine grey cells are structural.
            if (garbageCells != Columns - 1)
            {
                break;
            }

            rows++;
        }

        return rows;
    }

    internal static bool TryApplyObservedGarbageRise(
        CellKind[] placedScreen,
        CellKind[] rawScreen,
        int garbageRowsAdded,
        out CellKind[] risenScreen,
        out bool discardsVisibleTop)
    {
        discardsVisibleTop = false;
        if (garbageRowsAdded == 0)
        {
            risenScreen = placedScreen;
            return true;
        }

        if (garbageRowsAdded < 0 ||
            garbageRowsAdded > MaxGarbageRiseRows)
        {
            risenScreen = [];
            return false;
        }

        var placedBottom = FlipToBottomOrigin(placedScreen);
        for (var y = Rows - garbageRowsAdded; y < Rows; y++)
        {
            for (var x = 0; x < Columns; x++)
            {
                if (placedBottom[(y * Columns) + x] != CellKind.Empty)
                {
                    discardsVisibleTop = true;
                }
            }
        }

        var risenBottom = new CellKind[CellCount];
        for (var sourceY = 0;
             sourceY < Rows - garbageRowsAdded;
             sourceY++)
        {
            Array.Copy(
                placedBottom,
                sourceY * Columns,
                risenBottom,
                (sourceY + garbageRowsAdded) * Columns,
                Columns);
        }

        for (var bottomY = 0; bottomY < garbageRowsAdded; bottomY++)
        {
            var rawScreenY = Rows - 1 - bottomY;
            var garbageCells = 0;
            for (var x = 0; x < Columns; x++)
            {
                var observed = rawScreen[(rawScreenY * Columns) + x];
                if (observed == CellKind.Garbage)
                {
                    risenBottom[(bottomY * Columns) + x] = CellKind.Garbage;
                    garbageCells++;
                }
            }

            if (garbageCells != Columns - 1)
            {
                risenScreen = [];
                return false;
            }
        }

        risenScreen = FlipToScreenOrigin(risenBottom);
        return true;
    }

    internal static CandidateMatch ScoreObservedGarbageRiseCandidate(
        CellKind[] placedScreen,
        CellKind[] rawScreen,
        int garbageRowsAdded,
        TetrominoKind currentActiveKind,
        out bool discardsVisibleTop)
    {
        var activeCellKind = ToCellKind(currentActiveKind);
        var activeKindIsKnown = activeCellKind != CellKind.Empty;
        var missing = 0;
        var wrongColor = 0;
        var extra = 0;
        var unexpectedExtra = 0;
        discardsVisibleTop = false;

        var retainedScreenRows = Rows - garbageRowsAdded;
        for (var index = 0; index < CellCount; index++)
        {
            var screenY = index / Columns;
            if (screenY < garbageRowsAdded &&
                placedScreen[index] != CellKind.Empty)
            {
                discardsVisibleTop = true;
            }

            var expected = screenY < retainedScreenRows
                ? placedScreen[index + (garbageRowsAdded * Columns)]
                : rawScreen[index] == CellKind.Garbage
                    ? CellKind.Garbage
                    : CellKind.Empty;
            var observed = rawScreen[index];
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
        return new CandidateMatch(
            [],
            [],
            missing,
            wrongColor,
            extra,
            unexpectedExtra,
            score,
            GarbageRowsAdded: garbageRowsAdded,
            DiscardsVisibleTop: discardsVisibleTop);
    }

    internal static string CreateObservedGarbageRiseBoardKey(
        CellKind[] placedScreen,
        CellKind[] rawScreen,
        int garbageRowsAdded,
        int[] clearedRows) =>
        string.Create(
            CellCount + 1 + clearedRows.Length,
            (
                Placed: placedScreen,
                Raw: rawScreen,
                Rise: garbageRowsAdded,
                ClearedRows: clearedRows),
            static (characters, state) =>
            {
                var retainedScreenRows = Rows - state.Rise;
                for (var index = 0; index < CellCount; index++)
                {
                    var screenY = index / Columns;
                    var expected = screenY < retainedScreenRows
                        ? state.Placed[index + (state.Rise * Columns)]
                        : state.Raw[index] == CellKind.Garbage
                            ? CellKind.Garbage
                            : CellKind.Empty;
                    characters[index] = (char)expected;
                }

                characters[CellCount] = char.MaxValue;
                for (var index = 0; index < state.ClearedRows.Length; index++)
                {
                    characters[CellCount + 1 + index] =
                        (char)(state.ClearedRows[index] + 1);
                }
            });

}
