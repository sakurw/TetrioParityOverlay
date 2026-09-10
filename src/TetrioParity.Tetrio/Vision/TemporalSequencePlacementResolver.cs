using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoardLimits;
using static TetrioParity.Tetrio.Vision.TemporalExactPlacementResolver;
using static TetrioParity.Tetrio.Vision.TemporalPlacementEnumeration;
using static TetrioParity.Tetrio.Vision.TemporalSinglePlacementResolver;
using static TetrioParity.Tetrio.Vision.TemporalGarbageRiseResolver;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the sequence placement resolver stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalSequencePlacementResolver
{
    internal static bool TryReconcileLockedSequence(
        CellKind[] acceptedScreen,
        CellKind[] rawScreen,
        IReadOnlyList<TetrominoKind> lockedKinds,
        TetrominoKind currentActiveKind,
        long recoveryDeadlineTicks,
        out CellKind[] reconciledScreen,
        out double quality,
        out int[] clearedRows,
        out int placementCount,
        out int garbageRowsAdded,
        out bool hiddenRowsLost,
        out IReadOnlyList<VisualPlacementProvenance> placementCandidates,
        IReadOnlyList<int>? allowedPlacementCounts = null)
    {
        reconciledScreen = [];
        quality = 0;
        clearedRows = [];
        placementCount = 0;
        garbageRowsAdded = 0;
        hiddenRowsLost = false;
        placementCandidates = Array.Empty<VisualPlacementProvenance>();
        if (lockedKinds.Count == 0)
        {
            return false;
        }

        var restrictPlacementCount = allowedPlacementCounts is { Count: > 0 };
        var observedGarbageRows = CountObservedGarbageRiseRows(rawScreen);
        if (restrictPlacementCount && observedGarbageRows == 0)
        {
            foreach (var exactDepth in allowedPlacementCounts!
                         .Where(depth => depth > 0 && depth <= MaxRecoveryDepth)
                         .Distinct()
                         .Order())
            {
                if (exactDepth > lockedKinds.Count)
                {
                    continue;
                }

                CellKind[] exactCells;
                IReadOnlyList<VisualPlacementProvenance> exactCandidates =
                    Array.Empty<VisualPlacementProvenance>();
                var exactMatched = exactDepth == 1
                    ? TryReconcileExactSingleNoClearPlacement(
                        acceptedScreen,
                        rawScreen,
                        lockedKinds[0],
                        recoveryDeadlineTicks,
                        out exactCells,
                        out exactCandidates)
                    : TryReconcileExactNoClearSequence(
                        acceptedScreen,
                        rawScreen,
                        lockedKinds,
                        exactDepth,
                        recoveryDeadlineTicks,
                        out exactCells);
                if (!exactMatched)
                {
                    continue;
                }

                if (HasUnsearchedOccupancyEquivalentDepth(
                        exactDepth,
                        lockedKinds.Count,
                        allowedPlacementCounts))
                {
                    return false;
                }

                reconciledScreen = exactCells;
                quality = 0.96;
                clearedRows = [];
                placementCount = exactDepth;
                placementCandidates = exactDepth == 1
                    ? exactCandidates
                    : Array.Empty<VisualPlacementProvenance>();
                return true;
            }
        }

        SequenceSelection? selection = null;
        var allowOnePlacement =
            !restrictPlacementCount || allowedPlacementCounts!.Contains(1);
        CellKind[] oneCells = [];
        var oneQuality = 0d;
        int[] oneClearedRows = [];
        var oneGarbageRowsAdded = 0;
        var oneHiddenRowsLost = false;
        IReadOnlyList<VisualPlacementProvenance> onePlacementCandidates =
            Array.Empty<VisualPlacementProvenance>();
        var onePlacementMatched = false;
        if (allowOnePlacement)
        {
            onePlacementMatched = TryReconcileLockedPiece(
                acceptedScreen,
                rawScreen,
                lockedKinds[0],
                currentActiveKind,
                recoveryDeadlineTicks,
                out oneCells,
                out oneQuality,
                out oneClearedRows,
                out oneGarbageRowsAdded,
                out oneHiddenRowsLost,
                out onePlacementCandidates);
        }

        if (oneHiddenRowsLost)
        {
            hiddenRowsLost = true;
            return false;
        }

        if (onePlacementMatched)
        {
            if (oneGarbageRowsAdded > 0 && lockedKinds.Count > 1)
            {
                // Without an intermediate frame, later locked pieces can look like
                // active/ghost extras around a one-lock garbage hypothesis. History
                // recovery must prove this transition one boundary at a time.
                return false;
            }

            if (!restrictPlacementCount)
            {
                if (HasUnsearchedOccupancyEquivalentDepth(
                        selectedDepth: 1,
                        lockedKinds.Count,
                        allowedPlacementCounts: null))
                {
                    return false;
                }

                reconciledScreen = oneCells;
                quality = oneQuality;
                clearedRows = oneClearedRows;
                placementCount = 1;
                garbageRowsAdded = oneGarbageRowsAdded;
                placementCandidates = oneGarbageRowsAdded == 0
                    ? onePlacementCandidates
                    : Array.Empty<VisualPlacementProvenance>();
                return true;
            }

            selection = new SequenceSelection(
                oneCells,
                oneQuality,
                oneClearedRows,
                PlacementCount: 1,
                oneGarbageRowsAdded,
                oneGarbageRowsAdded == 0
                    ? onePlacementCandidates
                    : Array.Empty<VisualPlacementProvenance>());
        }

        var maximumDepth = Math.Min(MaxRecoveryDepth, lockedKinds.Count);
        if (restrictPlacementCount)
        {
            maximumDepth = Math.Min(
                maximumDepth,
                allowedPlacementCounts!.Max());
        }
        var layers = new List<List<SequenceCandidate>>(maximumDepth);
        var states = new List<SequenceCandidate>
        {
            new((CellKind[])acceptedScreen.Clone(), []),
        };
        var remainingExpansionBudget = MaxRecoveryStates;

        for (var step = 0; step < maximumDepth; step++)
        {
            var nextByKey = new Dictionary<string, SequenceCandidate>(StringComparer.Ordinal);
            foreach (var state in states)
            {
                if (!TryEnumeratePlacementOutcomes(
                        state.Cells,
                        lockedKinds[step],
                        recoveryDeadlineTicks,
                        ref remainingExpansionBudget,
                        out var outcomes))
                {
                    // A truncated candidate set cannot prove uniqueness. Fail closed
                    // instead of discarding competitors and committing a false path.
                    return false;
                }

                foreach (var outcome in outcomes)
                {
                    if (outcome.ClearedRows.Length == 0 &&
                        !IsBoardSubsetOfRaw(outcome.Cells, rawScreen))
                    {
                        continue;
                    }

                    var latestClear = outcome.ClearedRows.Length > 0
                        ? outcome.ClearedRows
                        : state.LatestClearedRows;
                    var candidate = new SequenceCandidate(outcome.Cells, latestClear);
                    nextByKey.TryAdd(SequenceKey(candidate), candidate);
                }
            }

            states = nextByKey.Values.ToList();
            if (states.Count == 0)
            {
                return false;
            }

            layers.Add(states);
            var completedDepth = step + 1;
            if (restrictPlacementCount &&
                allowedPlacementCounts!.Contains(completedDepth))
            {
                SequenceCandidate? exactSelection = null;
                foreach (var exact in states)
                {
                    if (!exact.Cells.AsSpan().SequenceEqual(rawScreen))
                    {
                        continue;
                    }

                    if (exactSelection is not null)
                    {
                        // SequenceKey intentionally keeps equal final boards separate
                        // when their clear histories differ. Pixels alone cannot select
                        // one of those histories, so parity must remain uncommitted.
                        return false;
                    }

                    exactSelection = exact;
                }

                if (exactSelection is not null)
                {
                    var selectedExact = exactSelection.Value;
                    if (completedDepth > 1 &&
                        selectedExact.LatestClearedRows.Length > 0)
                    {
                        // The current result contract cannot preserve ordered clear
                        // events from several placements. Committing only the latest
                        // event would corrupt the parity reference row.
                        return false;
                    }

                    if (HasUnsearchedOccupancyEquivalentDepth(
                            completedDepth,
                            lockedKinds.Count,
                            allowedPlacementCounts))
                    {
                        return false;
                    }

                    reconciledScreen = selectedExact.Cells;
                    quality = 0.96;
                    clearedRows = selectedExact.LatestClearedRows;
                    placementCount = completedDepth;
                    return true;
                }
            }
        }

        if (restrictPlacementCount &&
            allowedPlacementCounts!.Any(count => count > maximumDepth))
        {
            // An unsearched deeper hypothesis could be the rendered four-cell
            // "extra" accepted by a shallower score. Only an exact proof above may
            // commit while such a hypothesis remains.
            return false;
        }
        for (var depth = 2; depth <= maximumDepth; depth++)
        {
            if (restrictPlacementCount && !allowedPlacementCounts!.Contains(depth))
            {
                continue;
            }

            if (!TrySelectSequenceCandidate(
                    layers[depth - 1],
                    rawScreen,
                    currentActiveKind,
                    recoveryDeadlineTicks,
                    out var selectedCells,
                    out var selectedQuality,
                    out var selectedClears))
            {
                continue;
            }

            if (selection is not null)
            {
                // The pixels do not prove how many queued boundaries have rendered.
                // Advancing the deepest match would consume a possibly future edge.
                return false;
            }

            selection = new SequenceSelection(
                selectedCells,
                selectedQuality,
                selectedClears,
                depth,
                GarbageRowsAdded: 0,
                Array.Empty<VisualPlacementProvenance>());
        }

        if (selection is null)
        {
            return false;
        }

        if (selection.Value.PlacementCount > 1 &&
            selection.Value.ClearedRows.Length > 0)
        {
            return false;
        }
        if (HasUnsearchedOccupancyEquivalentDepth(
                selection.Value.PlacementCount,
                lockedKinds.Count,
                allowedPlacementCounts))
        {
            return false;
        }

        reconciledScreen = selection.Value.Cells;
        quality = selection.Value.Quality;
        clearedRows = selection.Value.ClearedRows;
        placementCount = selection.Value.PlacementCount;
        garbageRowsAdded = selection.Value.GarbageRowsAdded;
        placementCandidates = selection.Value.PlacementCount == 1 &&
                              selection.Value.GarbageRowsAdded == 0
            ? selection.Value.PlacementCandidates
            : Array.Empty<VisualPlacementProvenance>();
        return true;
    }

    internal static bool HasUnsearchedOccupancyEquivalentDepth(
        int selectedDepth,
        int lockedKindCount,
        IReadOnlyList<int>? allowedPlacementCounts)
    {
        var firstEquivalentDepth = selectedDepth + 5;
        if (firstEquivalentDepth > lockedKindCount)
        {
            return false;
        }

        if (allowedPlacementCounts is not { Count: > 0 })
        {
            return true;
        }

        return allowedPlacementCounts.Any(candidateDepth =>
            candidateDepth >= firstEquivalentDepth &&
            candidateDepth <= lockedKindCount &&
            candidateDepth > MaxRecoveryDepth &&
            (candidateDepth - selectedDepth) % 5 == 0);
    }
}
