using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoardLimits;
using static TetrioParity.Tetrio.Vision.TemporalHistoryRecovery;
using static TetrioParity.Tetrio.Vision.TemporalQueueHypotheses;
using static TetrioParity.Tetrio.Vision.TemporalBoundaryReconciler;
using static TetrioParity.Tetrio.Vision.TemporalRawFrameHistory;
using static TetrioParity.Tetrio.Vision.TemporalAcceptedBoardPublication;
using static TetrioParity.Tetrio.Vision.TemporalSequencePlacementResolver;
using static TetrioParity.Tetrio.Vision.TemporalExactPlacementResolver;
using static TetrioParity.Tetrio.Vision.TemporalGarbageRiseResolver;
using static TetrioParity.Tetrio.Vision.TemporalPlacementGeometry;
using static TetrioParity.Tetrio.Vision.TemporalBootstrapNormalizer;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the locked frame reconciler stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalLockedFrameReconciler
{
    internal static TemporalBoardResult? ObserveLocked(TemporalBoardHistory state, CellKind[] raw, long queueRevision, long frameTimestampTicks)
    {
        ArgumentNullException.ThrowIfNull(state._accepted);
        var definiteDivergence = HasDefiniteBoardDivergence(state._accepted, raw);
        var rawDiffersFromAccepted = !state._accepted.AsSpan().SequenceEqual(raw);
        var concreteOnlyCount =
            state._ambiguousQueueWasMaterialized ||
            state._ambiguousQueueHypotheses.Any(static hypothesis =>
                hypothesis.Kinds.Length == 0)
                ? Math.Min(state._ambiguousConcretePrefixCount, state._pendingLocks.Count)
                : state._pendingLocks.Count;
        if (state._ambiguousQueueEvidence &&
            state._ambiguousSyntheticLockCount == 0 &&
            concreteOnlyCount > 0 &&
            state._pendingLocks.Take(concreteOnlyCount).All(static pending =>
                pending.InferenceTokenId == 0))
        {
            var concreteDeadline =
                Stopwatch.GetTimestamp() + MaxRecoverySearchDurationTicks;
            var concreteKinds = state._pendingLocks
                .Take(concreteOnlyCount)
                .Select(static pending => pending.Kind)
                .ToArray();
            if (TryReconcileLockedSequence(
                    state._accepted,
                    raw,
                    concreteKinds,
                    state._activeKind,
                    concreteDeadline,
                    out var concreteOnly,
                    out var concreteQuality,
                    out var concreteClears,
                    out var concreteCount,
                    out var concreteGarbageRows,
                    out var concreteHiddenRowsLost,
                    out var concretePlacementCandidates) &&
                concreteCount == concreteOnlyCount &&
                concreteOnly.AsSpan().SequenceEqual(raw))
            {
                return AcceptReconciled(state,
                    concreteOnly,
                    raw,
                    concreteQuality,
                    concreteClears,
                    concreteCount,
                    frameTimestampTicks,
                    concreteGarbageRows,
                    concretePlacementCandidates);
            }

            if (concreteHiddenRowsLost)
            {
                return EnterHiddenRowsLost(state, frameTimestampTicks);
            }
        }

        if (state._ambiguousQueueEvidence &&
            state._ambiguousSyntheticLockCount == 0 &&
            (definiteDivergence ||
             (rawDiffersFromAccepted &&
              (state._pendingLocks.Count > 0 ||
               state._ambiguousQueueShiftCandidates.Min() > 0))))
        {
            var existingPendingCount = Math.Min(
                state._ambiguousConcretePrefixCount,
                state._pendingLocks.Count);
            state._allowedAmbiguousPlacementCounts =
                state._ambiguousQueueShiftCandidates
                    .Select(count => existingPendingCount + count)
                    .Where(static count => count > 0)
                    .Distinct()
                    .Order()
                    .ToArray();
            if (state._allowedAmbiguousPlacementCounts.Length == 0)
            {
                ClearAmbiguousQueueHypotheses(state);
            }
            else
            {
                state._ambiguousSyntheticLockStartIndex = existingPendingCount;
                state._ambiguousSyntheticLockCount =
                    state._ambiguousQueueShiftCandidates.Max();
                state._ambiguousQueueWasMaterialized = true;
                for (var index = 0;
                     index < state._ambiguousSyntheticLockCount;
                     index++)
                {
                    AddInferredQueueBoundaryAt(state,
                        state._ambiguousSyntheticLockStartIndex + index,
                        state._ambiguousQueueLockedAtTicks[index],
                        state._ambiguousQueueLockedKinds[index]);
                }

            }
        }

        if (state._pendingLocks.Count == 0)
        {
            if (definiteDivergence &&
                CountObservedGarbageRiseRows(raw) > 0)
            {
                var garbageDeadlineTicks =
                    Stopwatch.GetTimestamp() + MaxRecoverySearchDurationTicks;
                if (TryReconcileGarbageRiseOnly(
                        state._accepted,
                        raw,
                        garbageDeadlineTicks,
                        out var risen,
                        out var riseQuality,
                        out var pureRiseRowsAdded,
                        out var pureRiseHiddenRowsLost))
                {
                    return AcceptGarbageRise(state,
                        risen,
                        raw,
                        riseQuality,
                        pureRiseRowsAdded,
                        frameTimestampTicks);
                }

                if (pureRiseHiddenRowsLost)
                {
                    return EnterHiddenRowsLost(state, frameTimestampTicks);
                }
            }

            state._previousRaw = raw;
            state._transitionFrames = 0;
            if (!definiteDivergence)
            {
                if (state._unresolvedFrames > 0 &&
                    TrackPersistentUnresolvedAdditions(state, state._accepted, raw) >= 4)
                {
                    return ShouldEnterHistoryRebootstrap(state, frameTimestampTicks)
                        ? EnterHistoryRebootstrap(state, raw, frameTimestampTicks)
                        : null;
                }

                ResetUnresolvedFailureTracking(state);
                return TryPublishCurrentPieceObservation(state,
                    raw,
                    queueRevision,
                    frameTimestampTicks);
            }

            _ = TrackPersistentUnresolvedAdditions(state, state._accepted, raw);
            return ShouldEnterHistoryRebootstrap(state, frameTimestampTicks)
                ? EnterHistoryRebootstrap(state, raw, frameTimestampTicks)
                : null;
        }
        // Queue-only inference waits one capture frame for a causally earlier
        // HardDrop/HOLD callback. Input-driven boundaries still use the first
        // complete frame with no artificial delay.
        if (IsFirstPendingInferenceImmature(state, frameTimestampTicks))
        {
            state._previousRaw = raw;
            return null;
        }

        // All recovery branches for one observation share one wall-clock budget.
        // A history scan, a delayed pure rise, and the pending placement must not
        // each consume a separate 35 ms slice on the capture thread.
        var recoveryDeadlineTicks =
            Stopwatch.GetTimestamp() + MaxRecoverySearchDurationTicks;
        var historicalGarbage =
            TryRecoverGarbageRiseBeforeOldestPendingFromHistory(state,
                recoveryDeadlineTicks);
        if (historicalGarbage is not null)
        {
            return historicalGarbage;
        }

        // A later Hard Drop can already be pending while the capture still shows
        // only the structural rise caused by the preceding lock. Prove that rise
        // before testing the pending placement, otherwise its supported ghost can
        // be mistaken for the locked piece. Four-cell extras stay disallowed here:
        // away from a causal pre-boundary history sample they are indistinguishable
        // from one newly locked tetromino.
        if (definiteDivergence &&
            CountObservedGarbageRiseRows(raw) > 0)
        {
            if (TryReconcileGarbageRiseOnly(
                    state._accepted,
                    raw,
                    recoveryDeadlineTicks,
                    out var pendingRisen,
                    out var pendingRiseQuality,
                    out var pendingRiseRowsAdded,
                    out var pendingRiseHiddenRowsLost,
                    allowSingleSpawnPieceExtras: false))
            {
                return AcceptGarbageRise(state,
                    pendingRisen,
                    raw,
                    pendingRiseQuality,
                    pendingRiseRowsAdded,
                    frameTimestampTicks);
            }

            if (pendingRiseHiddenRowsLost)
            {
                return EnterHiddenRowsLost(state, frameTimestampTicks);
            }
        }

        state._transitionFrames++;
        var pendingKinds = PendingKinds(state);
        if (state._allowedAmbiguousPlacementCounts.Length == 0 &&
            CountObservedGarbageRiseRows(raw) == 0)
        {
            var exactDepthLimit = Math.Min(MaxRecoveryDepth, pendingKinds.Length);
            for (var exactDepth = 1; exactDepth <= exactDepthLimit; exactDepth++)
            {
                if (exactDepth == 1)
                {
                    if (!TryReconcileExactSingleNoClearPlacement(
                            state._accepted,
                            raw,
                            pendingKinds[0],
                            recoveryDeadlineTicks,
                            out var exactSingle,
                            out var exactSingleCandidates))
                    {
                        continue;
                    }

                    if (HasUnsearchedOccupancyEquivalentDepth(
                            exactDepth,
                            pendingKinds.Length,
                            allowedPlacementCounts: null))
                    {
                        break;
                    }

                    return AcceptReconciled(state,
                        exactSingle,
                        raw,
                        quality: 0.96,
                        clearedRows: [],
                        exactDepth,
                        frameTimestampTicks,
                        placementCandidates: exactSingleCandidates);
                }

                if (!TryReconcileExactNoClearSequence(
                        state._accepted,
                        raw,
                        pendingKinds,
                        exactDepth,
                        recoveryDeadlineTicks,
                        out var exactCurrent))
                {
                    continue;
                }

                if (HasUnsearchedOccupancyEquivalentDepth(
                        exactDepth,
                        pendingKinds.Length,
                        allowedPlacementCounts: null))
                {
                    break;
                }

                return AcceptReconciled(state,
                    exactCurrent,
                    raw,
                    quality: 0.96,
                    clearedRows: [],
                    exactDepth,
                    frameTimestampTicks);
            }
        }

        var historical = state._allowedAmbiguousPlacementCounts.Length == 0
            ? TryRecoverOldestPendingFromHistory(state, recoveryDeadlineTicks)
            : null;
        if (historical is not null)
        {
            return historical;
        }

        if (TryReconcileLockedSequence(
                state._accepted,
                raw,
                pendingKinds,
                state._activeKind,
                recoveryDeadlineTicks,
                out var reconciled,
                out var quality,
                out var clearedRows,
                out var placementCount,
                out var garbageRowsAdded,
                out var hiddenRowsLost,
                out var placementCandidates,
                state._allowedAmbiguousPlacementCounts))
        {
            return AcceptReconciled(state,
                reconciled,
                raw,
                quality,
                clearedRows,
                placementCount,
                frameTimestampTicks,
                garbageRowsAdded,
                placementCandidates);
        }

        if (hiddenRowsLost)
        {
            return EnterHiddenRowsLost(state, frameTimestampTicks);
        }

        if (state._previousRaw is null)
        {
            state._previousRaw = raw;
            return ShouldEnterHistoryRebootstrap(state, frameTimestampTicks)
                ? EnterHistoryRebootstrap(state, raw, frameTimestampTicks)
                : null;
        }

        // Intersect two frames to remove animation and active-piece pixels, then
        // run the same legal-placement proof again. Stable pixels alone never
        // advance the accepted parent; otherwise vision and parity can fork.
        var stable = IntersectStableCells(state._previousRaw, raw);
        RemoveNewActiveColor(stable, state._accepted, state._activeKind);
        state._previousRaw = raw;

        if (state._transitionFrames < 2)
        {
            return null;
        }

        pendingKinds = PendingKinds(state);
        if (TryReconcileLockedSequence(
                state._accepted,
                stable,
                pendingKinds,
                state._activeKind,
                recoveryDeadlineTicks,
                out var stableReconciled,
                out var stableQuality,
                out var stableClearedRows,
                out var stablePlacementCount,
                out var stableGarbageRowsAdded,
                out var stableHiddenRowsLost,
                out var stablePlacementCandidates,
                state._allowedAmbiguousPlacementCounts))
        {
            return AcceptReconciled(state,
                stableReconciled,
                raw,
                stableQuality,
                stableClearedRows,
                stablePlacementCount,
                frameTimestampTicks,
                stableGarbageRowsAdded,
                stablePlacementCandidates);
        }

        if (stableHiddenRowsLost)
        {
            return EnterHiddenRowsLost(state, frameTimestampTicks);
        }

        // Keep unresolved boundaries armed while new causal evidence can still
        // arrive. If the evidence is information-theoretically insufficient, stop
        // repeating the same search and explicitly rebootstrap from visual consensus.
        state._transitionFrames = 1;
        return ShouldEnterHistoryRebootstrap(state, frameTimestampTicks)
            ? EnterHistoryRebootstrap(state, raw, frameTimestampTicks)
            : null;
    }
}
