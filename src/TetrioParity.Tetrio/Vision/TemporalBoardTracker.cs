using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;

namespace TetrioParity.Tetrio.Vision;

/// <summary>
/// Reconciles screen samples with the previous locked field. A normal NEXT shift
/// identifies the tetromino that has just locked, so every legal final placement
/// can be tested against the new pixels while treating the newly spawned active
/// piece as extra evidence rather than part of the field.
/// </summary>
internal sealed class TemporalBoardTracker
{
    private const int Columns = 10;
    private const int Rows = 20;
    private const int CellCount = Columns * Rows;
    private const int MaxRecoveryDepth = 3;
    private const int MaxRecoveryStates = 8192;
    private const int MaxRawHistoryFrames = 360;
    private const int MaxInferenceJournalEntries = 64;
    private const int MaxUnresolvedFramesBeforeRebootstrap = 8;
    private const int RebootstrapConsensusFrames = 3;
    private const int MaxRebootstrapPendingLocks = 16;
    private const int MaxGarbageRiseRows = Rows - 1;
    private const int TransientSinglePieceTopBandRows = 6;
    private const int MaxBootstrapBoardHypotheses = 256;

    private static readonly IReadOnlyDictionary<TetrominoKind, (int X, int Y)[][]> Orientations =
        CreateOrientations();

    private CellKind[]? _accepted;
    private CellKind[]? _previousRaw;
    private TetrominoKind[] _lastQueue = [];
    private readonly List<PendingLockBoundary> _pendingLocks = [];
    private readonly List<InferredQueueBoundary> _inferredQueueJournal = [];
    private readonly List<RawFrameSample> _rawHistory = [];
    private readonly HashSet<long> _seenBoundaryIds = [];
    private TetrominoKind _activeKind = TetrominoKind.Unknown;
    private long _observedRevision = -1;
    private long _boardRevision;
    private long _nextInferenceTokenId;
    private int _transitionFrames;
    private int _unacknowledgedLockInputs;
    private bool _queueInferenceArmed;
    private HoldSlotState _holdSlotState;
    private long _pendingFirstHoldTimestampTicks = long.MinValue;
    private bool _pendingFirstHoldWasKnownEmpty;
    private bool _activeKindOverriddenByHold;
    private bool _ambiguousQueueEvidence;
    private int[] _ambiguousQueueShiftCandidates = [];
    private TetrominoKind[] _ambiguousQueueLockedKinds = [];
    private long[] _ambiguousQueueLockedAtTicks = [];
    private readonly List<AmbiguousQueueHypothesis> _ambiguousQueueHypotheses = [];
    private long _ambiguousQueueEvidenceAtTicks = long.MinValue;
    private int _ambiguousConcretePrefixCount;
    private bool _ambiguousQueueWasMaterialized;
    private int[] _allowedAmbiguousPlacementCounts = [];
    private int _ambiguousSyntheticLockCount;
    private int _ambiguousSyntheticLockStartIndex;
    private bool _historyRebootstrap;
    private CellKind[]? _rebootstrapCandidate;
    private List<BootstrapBoardHypothesis>? _rebootstrapHypotheses;
    private int _rebootstrapCandidateFrames;
    private TetrominoKind _rebootstrapCurrentKind = TetrominoKind.Unknown;
    private bool _rebootstrapCurrentKindConsistent;
    // True for observed movement OR a complete empty-row support proof.
    private bool _rebootstrapCurrentMotionObserved;
    private bool _resetRebootstrapCandidateForCausalChange;
    private int _unresolvedFrames;
    private long _firstUnresolvedAtTicks = long.MinValue;
    private CellKind[]? _persistentUnresolvedAdditions;
    private bool _hiddenRowsUnrecoverable;
    private long _acceptedAtTicks = long.MinValue;
    private TetrominoKind _publishedCurrentKind = TetrominoKind.Unknown;
    private long _publishedCurrentQueueRevision = -1;

    internal TemporalBoardTracker(
        bool startsFromKnownEmpty = false,
        bool startsInHistoryRebootstrap = false,
        CellKind[]? historyRebootstrapSeed = null)
    {
        if (startsFromKnownEmpty && startsInHistoryRebootstrap)
        {
            throw new ArgumentException(
                "A tracker cannot start both known-empty and in history recovery.");
        }

        if (historyRebootstrapSeed is not null &&
            (!startsInHistoryRebootstrap || historyRebootstrapSeed.Length != CellCount))
        {
            throw new ArgumentException(
                "A history recovery seed requires exactly 200 cells and history mode.",
                nameof(historyRebootstrapSeed));
        }

        _queueInferenceArmed = !startsFromKnownEmpty;
        _holdSlotState = startsFromKnownEmpty
            ? HoldSlotState.Empty
            : HoldSlotState.Unknown;
        _historyRebootstrap = startsInHistoryRebootstrap;
        if (startsFromKnownEmpty)
        {
            _accepted = new CellKind[CellCount];
            _observedRevision = 0;
            _boardRevision = 1;
        }
        else if (historyRebootstrapSeed is not null)
        {
            _previousRaw = (CellKind[])historyRebootstrapSeed.Clone();
            _rebootstrapCandidate = NormalizeHistoryCandidate(
                historyRebootstrapSeed,
                out _rebootstrapCurrentKind,
                out _rebootstrapCurrentMotionObserved);
            _rebootstrapHypotheses = BuildBootstrapBoardHypotheses(
                _rebootstrapCandidate,
                allowCollapsedCurrent: _rebootstrapCurrentKind ==
                    TetrominoKind.Unknown);
            _rebootstrapCurrentKindConsistent =
                _rebootstrapCurrentKind != TetrominoKind.Unknown;
            _rebootstrapCandidateFrames = 1;
        }
    }

    internal TemporalBoardResult? Observe(
        ReadOnlySpan<CellKind> rawScreenCells,
        ReadOnlySpan<TetrominoKind> queue,
        long queueRevision,
        VisualBoundaryHint boundaryHint = VisualBoundaryHint.Unknown)
    {
        IReadOnlyList<VisualBoundaryHint> hints = boundaryHint == VisualBoundaryHint.Unknown
            ? Array.Empty<VisualBoundaryHint>()
            : new[] { boundaryHint };
        return Observe(rawScreenCells, queue, queueRevision, hints);
    }

    internal TemporalBoardResult? Observe(
        ReadOnlySpan<CellKind> rawScreenCells,
        ReadOnlySpan<TetrominoKind> queue,
        long queueRevision,
        IReadOnlyList<VisualBoundaryHint> boundaryHints)
    {
        ArgumentNullException.ThrowIfNull(boundaryHints);
        var events = new VisualBoundaryEvent[boundaryHints.Count];
        for (var index = 0; index < boundaryHints.Count; index++)
        {
            events[index] = new VisualBoundaryEvent(
                Id: 0,
                boundaryHints[index],
                TimestampTicks: 0);
        }

        return Observe(
            rawScreenCells,
            queue,
            queueRevision,
            events,
            frameTimestampTicks: 0);
    }

    internal TemporalBoardResult? Observe(
        ReadOnlySpan<CellKind> rawScreenCells,
        ReadOnlySpan<TetrominoKind> queue,
        long queueRevision,
        IReadOnlyList<VisualBoundaryEvent> boundaryEvents,
        long frameTimestampTicks,
        TetrominoKind knownCurrentKind = TetrominoKind.Unknown)
    {
        if (rawScreenCells.Length != CellCount)
        {
            throw new ArgumentException($"Expected {CellCount} cells.", nameof(rawScreenCells));
        }

        // A visible-only capture cannot reconstruct cells that were proven to have
        // risen above row 20. The owning vision session creates a new tracker at
        // Retry/reset; until then, never re-seed a silently cropped board.
        if (_hiddenRowsUnrecoverable)
        {
            return null;
        }

        ArgumentNullException.ThrowIfNull(boundaryEvents);
        var raw = rawScreenCells.ToArray();
        if (_accepted is not null && HasOnlyUnsupportedRowAdditions(_accepted, raw))
        {
            StripRowsAboveEmptyRow(raw);
        }
        AddRawHistory(raw, frameTimestampTicks);

        var revisionChanged = queueRevision != _observedRevision;
        if (_ambiguousSyntheticLockCount > 0 &&
            (revisionChanged || boundaryEvents.Count > 0))
        {
            RollbackAmbiguousSyntheticLocks();
        }

        foreach (var boundary in boundaryEvents)
        {
            ProcessBoundary(boundary);
        }

        if (revisionChanged)
        {
            var establishesQueueBaseline = _lastQueue.Length == 0 && queue.Length > 0;
            var shiftCandidates = FindQueueShiftDistances(_lastQueue, queue);
            var shiftDistance = shiftCandidates.Length == 1 ? shiftCandidates[0] : 0;
            if (establishesQueueBaseline)
            {
                // The first visible queue may already be post-lock (notably when a
                // Retry first lock was recovered with NEXT quarantined). Its older
                // lock intents are represented by this baseline and must not remain
                // as permanent acknowledgement debt.
                _unacknowledgedLockInputs = 0;
                ClearPendingFirstHold();
                _activeKind = TetrominoKind.Unknown;
                ClearAmbiguousQueueHypotheses();
            }
            else
            {
                var queueHypotheses = BuildQueueRemainderHypotheses(
                    shiftCandidates,
                    frameTimestampTicks,
                    out var consumedAcknowledgements,
                    out var clearPendingHold,
                    out var holdExplainedShift,
                    out var holdOffsetIsAmbiguous);
                if (queueHypotheses.Count > 0)
                {
                    if (_ambiguousQueueHypotheses.Count > 0 &&
                        consumedAcknowledgements > 0)
                    {
                        FoldAcknowledgedFutureLocksIntoAmbiguity(
                            consumedAcknowledgements);
                    }

                    _unacknowledgedLockInputs -= consumedAcknowledgements;
                    if (clearPendingHold)
                    {
                        ClearPendingFirstHold();
                    }

                    if (_queueInferenceArmed)
                    {
                        if (_ambiguousQueueHypotheses.Count > 0)
                        {
                            AccumulateAmbiguousQueueHypotheses(
                                queueHypotheses,
                                frameTimestampTicks);
                        }
                        else if (queueHypotheses.Count == 1)
                        {
                            var hypothesis = queueHypotheses.Single();
                            for (var index = 0; index < hypothesis.Kinds.Length; index++)
                            {
                                AddInferredQueueBoundary(
                                    frameTimestampTicks,
                                    hypothesis.Kinds[index]);
                            }
                        }
                        else
                        {
                            _ambiguousConcretePrefixCount = _pendingLocks.Count;
                            _ambiguousQueueWasMaterialized = false;
                            ReplaceAmbiguousQueueHypotheses(
                                queueHypotheses,
                                frameTimestampTicks);
                        }
                    }
                }

                if (shiftCandidates.Length == 1 &&
                    shiftDistance > 0 &&
                    _queueInferenceArmed &&
                    (!_activeKindOverriddenByHold || holdExplainedShift) &&
                    !holdOffsetIsAmbiguous)
                {
                    _activeKind = PromotedPiece(_lastQueue, shiftDistance);
                }
                else if (_lastQueue.Length > 0 &&
                         !_lastQueue.AsSpan().SequenceEqual(queue))
                {
                    _activeKind = TetrominoKind.Unknown;
                }
            }
            if (_historyRebootstrap &&
                !establishesQueueBaseline &&
                !_lastQueue.AsSpan().SequenceEqual(queue))
            {
                _resetRebootstrapCandidateForCausalChange = true;
            }

            _observedRevision = queueRevision;
            _activeKindOverriddenByHold = false;
            if (!_historyRebootstrap)
            {
                _previousRaw = null;
            }

            _transitionFrames = 0;
        }

        _lastQueue = queue.ToArray();

        if (_accepted is null)
        {
            var wasHistoryRebootstrap = _historyRebootstrap;
            CellKind[] initial;
            var consensusCurrentKind = TetrominoKind.Unknown;
            if (wasHistoryRebootstrap)
            {
                if (_resetRebootstrapCandidateForCausalChange)
                {
                    _rebootstrapCandidate = null;
                    _rebootstrapHypotheses = null;
                    _rebootstrapCandidateFrames = 0;
                    _rebootstrapCurrentKind = TetrominoKind.Unknown;
                    _rebootstrapCurrentKindConsistent = false;
                    _rebootstrapCurrentMotionObserved = false;
                    _resetRebootstrapCandidateForCausalChange = false;
                }

                // Compare locked-field candidates, not complete rendered frames.
                // The active piece and its aligned ghost can move every capture even
                // while the locked field is unchanged. Geometry normalization removes
                // that pair before the three-frame causal consensus is counted.
                initial = NormalizeHistoryCandidate(
                    raw,
                    out var frameCurrentKind,
                    out var unsupportedCurrentProven);
                var previousRaw = _previousRaw;
                _previousRaw = raw;
                var frameHypotheses = BuildBootstrapBoardHypotheses(
                    initial,
                    allowCollapsedCurrent: frameCurrentKind ==
                        TetrominoKind.Unknown,
                    currentKindFilter: UnsupportedCurrentMatchesHint(raw, knownCurrentKind)
                        ? knownCurrentKind : TetrominoKind.Unknown);
                var startsNewRenderedPairEpoch =
                    frameCurrentKind != TetrominoKind.Unknown &&
                    (!_rebootstrapCurrentKindConsistent ||
                     frameCurrentKind != _rebootstrapCurrentKind);
                var intersected = _rebootstrapHypotheses is null ||
                                  startsNewRenderedPairEpoch
                    ? null
                    : IntersectBootstrapBoardHypotheses(
                        _rebootstrapHypotheses,
                        frameHypotheses);
                if (intersected is { Count: > 0 })
                {
                    _rebootstrapHypotheses = intersected;
                    _rebootstrapCandidateFrames++;
                    _rebootstrapCurrentMotionObserved |= unsupportedCurrentProven;
                    if (_rebootstrapCurrentKindConsistent &&
                        frameCurrentKind == _rebootstrapCurrentKind &&
                        previousRaw is not null &&
                        !previousRaw.AsSpan().SequenceEqual(raw))
                    {
                        // The normalized locked field stayed identical while
                        // rendered pixels moved. This temporal change proves
                        // that the stripped upper pose was not another stable
                        // locked tetromino.
                        _rebootstrapCurrentMotionObserved = true;
                    }

                    if (!_rebootstrapCurrentKindConsistent ||
                        frameCurrentKind == TetrominoKind.Unknown ||
                        frameCurrentKind != _rebootstrapCurrentKind)
                    {
                        _rebootstrapCurrentKind = TetrominoKind.Unknown;
                        _rebootstrapCurrentKindConsistent = false;
                    }
                }
                else
                {
                    _rebootstrapCandidate = initial;
                    _rebootstrapHypotheses = frameHypotheses;
                    _rebootstrapCandidateFrames = 1;
                    _rebootstrapCurrentKind = frameCurrentKind;
                    _rebootstrapCurrentKindConsistent =
                        frameCurrentKind != TetrominoKind.Unknown;
                    _rebootstrapCurrentMotionObserved = unsupportedCurrentProven;
                }

                if (_pendingLocks.Count > MaxRebootstrapPendingLocks)
                {
                    _pendingLocks.RemoveRange(
                        0,
                        _pendingLocks.Count - MaxRebootstrapPendingLocks);
                }

                if (_rebootstrapCandidateFrames < RebootstrapConsensusFrames ||
                    _rebootstrapHypotheses is not { Count: 1 })
                {
                    return null;
                }

                // Movement is unnecessary when the upper pose is separated by
                // a fully empty row: it cannot be locked terrain. Without that
                // structural proof, retain the original motion requirement.
                if (_rebootstrapCurrentKindConsistent &&
                    !_rebootstrapCurrentMotionObserved)
                {
                    return null;
                }

                var selectedBootstrap = _rebootstrapHypotheses[0];
                if (selectedBootstrap.CurrentKindConsistent &&
                    !selectedBootstrap.MotionObserved)
                {
                    // A stationary four-cell grounded pose is equally compatible
                    // with locked terrain and an active piece whose ghost overlaps
                    // it. Never resolve that ambiguity by elapsed frame count.
                    return null;
                }

                initial = (CellKind[])selectedBootstrap.Cells.Clone();
                consensusCurrentKind = _rebootstrapCurrentKindConsistent &&
                                       _rebootstrapCurrentMotionObserved
                    ? _rebootstrapCurrentKind
                    : selectedBootstrap.CurrentKindConsistent &&
                      selectedBootstrap.MotionObserved
                        ? selectedBootstrap.CurrentKind
                        : TetrominoKind.Unknown;
                _pendingLocks.Clear();
                _inferredQueueJournal.Clear();
                _rawHistory.Clear();
                _unacknowledgedLockInputs = 0;
                ClearAmbiguousQueueHypotheses();
                _allowedAmbiguousPlacementCounts = [];
                _ambiguousSyntheticLockCount = 0;
                _ambiguousSyntheticLockStartIndex = 0;
                _activeKind = TetrominoKind.Unknown;
                _holdSlotState = HoldSlotState.Unknown;
                _queueInferenceArmed = true;
                ClearPendingFirstHold();
                _historyRebootstrap = false;
                _rebootstrapCandidate = null;
                _rebootstrapHypotheses = null;
                _rebootstrapCandidateFrames = 0;
                _rebootstrapCurrentKind = TetrominoKind.Unknown;
                _rebootstrapCurrentKindConsistent = false;
                _rebootstrapCurrentMotionObserved = false;
                _resetRebootstrapCandidateForCausalChange = false;
                ResetUnresolvedFailureTracking();
            }
            else
            {
                if (_previousRaw is null)
                {
                    _previousRaw = raw;
                    return null;
                }

                // Normalize the same exact active/ghost proof on both seed
                // frames before intersecting them. Otherwise an unmoved ghost
                // is stable across both captures and can be mistaken for locked
                // terrain, which also prevents CURRENT from being recovered.
                var previousNormalized = NormalizeHistoryCandidate(
                    _previousRaw,
                    out var previousCurrentKind,
                    out var previousUnsupportedProven);
                var currentNormalized = NormalizeHistoryCandidate(
                    raw,
                    out var currentFrameKind,
                    out var currentUnsupportedProven);

                var currentWasProvedByMotion =
                    previousCurrentKind != TetrominoKind.Unknown &&
                    previousCurrentKind == currentFrameKind &&
                    previousNormalized.AsSpan().SequenceEqual(currentNormalized) &&
                    ((previousUnsupportedProven && currentUnsupportedProven) ||
                     !_previousRaw.AsSpan().SequenceEqual(raw));
                if ((previousCurrentKind != TetrominoKind.Unknown ||
                     currentFrameKind != TetrominoKind.Unknown) &&
                    !currentWasProvedByMotion)
                {
                    // Repeated identical pixels cannot distinguish a rendered
                    // active/ghost pair from two stable locked shapes. Keep
                    // waiting instead of deleting cells from the seed board.
                    _previousRaw = raw;
                    return null;
                }

                if (currentWasProvedByMotion)
                {
                    initial = IntersectStableCells(
                        previousNormalized,
                        currentNormalized);
                }
                else if (!TryResolveBootstrapBoardConsensus(
                             previousNormalized,
                             currentNormalized,
                             out initial,
                             out var collapsedCurrentKind))
                {
                    _previousRaw = raw;
                    return null;
                }
                else if (collapsedCurrentKind != TetrominoKind.Unknown)
                {
                    consensusCurrentKind = collapsedCurrentKind;
                }

                StripObviousFloatingTetromino(initial);
                _previousRaw = raw;
                if (currentWasProvedByMotion)
                {
                    consensusCurrentKind = currentFrameKind;
                }
            }

            _accepted = initial;
            _acceptedAtTicks = frameTimestampTicks;
            _transitionFrames = _pendingLocks.Count > 0 ? 1 : 0;
            var parentRevision = _boardRevision;
            _boardRevision++;
            RememberPublishedCurrent(consensusCurrentKind, queueRevision);
            return new TemporalBoardResult(
                (CellKind[])initial.Clone(),
                wasHistoryRebootstrap ? 0.72 : 0.82,
                wasHistoryRebootstrap
                    ? "history-resync-consensus"
                    : "initial-consensus",
                [],
                parentRevision,
                _boardRevision,
                PlacementCount: 0,
                ObservedAtTicks: frameTimestampTicks)
            {
                CurrentPieceKind = consensusCurrentKind,
            };
        }
        var definiteDivergence = HasDefiniteBoardDivergence(_accepted, raw);
        var rawDiffersFromAccepted = !_accepted.AsSpan().SequenceEqual(raw);
        var concreteOnlyCount =
            _ambiguousQueueWasMaterialized ||
            _ambiguousQueueHypotheses.Any(static hypothesis =>
                hypothesis.Kinds.Length == 0)
                ? Math.Min(_ambiguousConcretePrefixCount, _pendingLocks.Count)
                : _pendingLocks.Count;
        if (_ambiguousQueueEvidence &&
            _ambiguousSyntheticLockCount == 0 &&
            concreteOnlyCount > 0 &&
            _pendingLocks.Take(concreteOnlyCount).All(static pending =>
                pending.InferenceTokenId == 0))
        {
            var concreteDeadline =
                Stopwatch.GetTimestamp() + MaxRecoverySearchDurationTicks;
            var concreteKinds = _pendingLocks
                .Take(concreteOnlyCount)
                .Select(static pending => pending.Kind)
                .ToArray();
            if (TryReconcileLockedSequence(
                    _accepted,
                    raw,
                    concreteKinds,
                    _activeKind,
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
                return AcceptReconciled(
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
                return EnterHiddenRowsLost(frameTimestampTicks);
            }
        }

        if (_ambiguousQueueEvidence &&
            _ambiguousSyntheticLockCount == 0 &&
            (definiteDivergence ||
             (rawDiffersFromAccepted &&
              (_pendingLocks.Count > 0 ||
               _ambiguousQueueShiftCandidates.Min() > 0))))
        {
            var existingPendingCount = Math.Min(
                _ambiguousConcretePrefixCount,
                _pendingLocks.Count);
            _allowedAmbiguousPlacementCounts =
                _ambiguousQueueShiftCandidates
                    .Select(count => existingPendingCount + count)
                    .Where(static count => count > 0)
                    .Distinct()
                    .Order()
                    .ToArray();
            if (_allowedAmbiguousPlacementCounts.Length == 0)
            {
                ClearAmbiguousQueueHypotheses();
            }
            else
            {
                _ambiguousSyntheticLockStartIndex = existingPendingCount;
                _ambiguousSyntheticLockCount =
                    _ambiguousQueueShiftCandidates.Max();
                _ambiguousQueueWasMaterialized = true;
                for (var index = 0;
                     index < _ambiguousSyntheticLockCount;
                     index++)
                {
                    AddInferredQueueBoundaryAt(
                        _ambiguousSyntheticLockStartIndex + index,
                        _ambiguousQueueLockedAtTicks[index],
                        _ambiguousQueueLockedKinds[index]);
                }

            }
        }

        if (_pendingLocks.Count == 0)
        {
            if (definiteDivergence &&
                CountObservedGarbageRiseRows(raw) > 0)
            {
                var garbageDeadlineTicks =
                    Stopwatch.GetTimestamp() + MaxRecoverySearchDurationTicks;
                if (TryReconcileGarbageRiseOnly(
                        _accepted,
                        raw,
                        garbageDeadlineTicks,
                        out var risen,
                        out var riseQuality,
                        out var pureRiseRowsAdded,
                        out var pureRiseHiddenRowsLost))
                {
                    return AcceptGarbageRise(
                        risen,
                        raw,
                        riseQuality,
                        pureRiseRowsAdded,
                        frameTimestampTicks);
                }

                if (pureRiseHiddenRowsLost)
                {
                    return EnterHiddenRowsLost(frameTimestampTicks);
                }
            }

            _previousRaw = raw;
            _transitionFrames = 0;
            if (!definiteDivergence)
            {
                if (_unresolvedFrames > 0 &&
                    TrackPersistentUnresolvedAdditions(_accepted, raw) >= 4)
                {
                    return ShouldEnterHistoryRebootstrap(frameTimestampTicks)
                        ? EnterHistoryRebootstrap(raw, frameTimestampTicks)
                        : null;
                }

                ResetUnresolvedFailureTracking();
                return TryPublishCurrentPieceObservation(
                    raw,
                    queueRevision,
                    frameTimestampTicks);
            }

            _ = TrackPersistentUnresolvedAdditions(_accepted, raw);
            return ShouldEnterHistoryRebootstrap(frameTimestampTicks)
                ? EnterHistoryRebootstrap(raw, frameTimestampTicks)
                : null;
        }
        // Queue-only inference waits one capture frame for a causally earlier
        // HardDrop/HOLD callback. Input-driven boundaries still use the first
        // complete frame with no artificial delay.
        if (IsFirstPendingInferenceImmature(frameTimestampTicks))
        {
            _previousRaw = raw;
            return null;
        }

        // All recovery branches for one observation share one wall-clock budget.
        // A history scan, a delayed pure rise, and the pending placement must not
        // each consume a separate 35 ms slice on the capture thread.
        var recoveryDeadlineTicks =
            Stopwatch.GetTimestamp() + MaxRecoverySearchDurationTicks;
        var historicalGarbage =
            TryRecoverGarbageRiseBeforeOldestPendingFromHistory(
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
                    _accepted,
                    raw,
                    recoveryDeadlineTicks,
                    out var pendingRisen,
                    out var pendingRiseQuality,
                    out var pendingRiseRowsAdded,
                    out var pendingRiseHiddenRowsLost,
                    allowSingleSpawnPieceExtras: false))
            {
                return AcceptGarbageRise(
                    pendingRisen,
                    raw,
                    pendingRiseQuality,
                    pendingRiseRowsAdded,
                    frameTimestampTicks);
            }

            if (pendingRiseHiddenRowsLost)
            {
                return EnterHiddenRowsLost(frameTimestampTicks);
            }
        }

        _transitionFrames++;
        var pendingKinds = PendingKinds();
        if (_allowedAmbiguousPlacementCounts.Length == 0 &&
            CountObservedGarbageRiseRows(raw) == 0)
        {
            var exactDepthLimit = Math.Min(MaxRecoveryDepth, pendingKinds.Length);
            for (var exactDepth = 1; exactDepth <= exactDepthLimit; exactDepth++)
            {
                if (exactDepth == 1)
                {
                    if (!TryReconcileExactSingleNoClearPlacement(
                            _accepted,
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

                    return AcceptReconciled(
                        exactSingle,
                        raw,
                        quality: 0.96,
                        clearedRows: [],
                        exactDepth,
                        frameTimestampTicks,
                        placementCandidates: exactSingleCandidates);
                }

                if (!TryReconcileExactNoClearSequence(
                        _accepted,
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

                return AcceptReconciled(
                    exactCurrent,
                    raw,
                    quality: 0.96,
                    clearedRows: [],
                    exactDepth,
                    frameTimestampTicks);
            }
        }

        var historical = _allowedAmbiguousPlacementCounts.Length == 0
            ? TryRecoverOldestPendingFromHistory(recoveryDeadlineTicks)
            : null;
        if (historical is not null)
        {
            return historical;
        }

        if (TryReconcileLockedSequence(
                _accepted,
                raw,
                pendingKinds,
                _activeKind,
                recoveryDeadlineTicks,
                out var reconciled,
                out var quality,
                out var clearedRows,
                out var placementCount,
                out var garbageRowsAdded,
                out var hiddenRowsLost,
                out var placementCandidates,
                _allowedAmbiguousPlacementCounts))
        {
            return AcceptReconciled(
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
            return EnterHiddenRowsLost(frameTimestampTicks);
        }

        if (_previousRaw is null)
        {
            _previousRaw = raw;
            return ShouldEnterHistoryRebootstrap(frameTimestampTicks)
                ? EnterHistoryRebootstrap(raw, frameTimestampTicks)
                : null;
        }

        // Intersect two frames to remove animation and active-piece pixels, then
        // run the same legal-placement proof again. Stable pixels alone never
        // advance the accepted parent; otherwise vision and parity can fork.
        var stable = IntersectStableCells(_previousRaw, raw);
        RemoveNewActiveColor(stable, _accepted, _activeKind);
        _previousRaw = raw;

        if (_transitionFrames < 2)
        {
            return null;
        }

        pendingKinds = PendingKinds();
        if (TryReconcileLockedSequence(
                _accepted,
                stable,
                pendingKinds,
                _activeKind,
                recoveryDeadlineTicks,
                out var stableReconciled,
                out var stableQuality,
                out var stableClearedRows,
                out var stablePlacementCount,
                out var stableGarbageRowsAdded,
                out var stableHiddenRowsLost,
                out var stablePlacementCandidates,
                _allowedAmbiguousPlacementCounts))
        {
            return AcceptReconciled(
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
            return EnterHiddenRowsLost(frameTimestampTicks);
        }

        // Keep unresolved boundaries armed while new causal evidence can still
        // arrive. If the evidence is information-theoretically insufficient, stop
        // repeating the same search and explicitly rebootstrap from visual consensus.
        _transitionFrames = 1;
        return ShouldEnterHistoryRebootstrap(frameTimestampTicks)
            ? EnterHistoryRebootstrap(raw, frameTimestampTicks)
            : null;
    }

    private bool ShouldEnterHistoryRebootstrap(long frameTimestampTicks)
    {
        if (_unresolvedFrames == 0)
        {
            _firstUnresolvedAtTicks = frameTimestampTicks;
        }

        _unresolvedFrames++;
        var requiredFrames = _pendingLocks.Count > MaxRecoveryDepth
            ? 2
            : MaxUnresolvedFramesBeforeRebootstrap;
        if (_unresolvedFrames < requiredFrames)
        {
            return false;
        }

        if (frameTimestampTicks <= 0 || _firstUnresolvedAtTicks <= 0)
        {
            return true;
        }

        return frameTimestampTicks - _firstUnresolvedAtTicks >=
               MinimumUnresolvedDurationTicks;
    }

    private TemporalBoardResult EnterHistoryRebootstrap(
        CellKind[] raw,
        long frameTimestampTicks)
    {
        if (_accepted is null)
        {
            throw new InvalidOperationException(
                "History rebootstrap requires an accepted parent board.");
        }

        var previousBoard = (CellKind[])_accepted.Clone();
        var previousRevision = _boardRevision;
        _accepted = null;
        _previousRaw = raw;
        _boardRevision = 0;
        _historyRebootstrap = true;
        _rebootstrapCandidate = NormalizeHistoryCandidate(
            raw,
            out _rebootstrapCurrentKind,
            out _rebootstrapCurrentMotionObserved);
        _rebootstrapHypotheses = BuildBootstrapBoardHypotheses(
            _rebootstrapCandidate,
            allowCollapsedCurrent: _rebootstrapCurrentKind ==
                TetrominoKind.Unknown);
        _rebootstrapCurrentKindConsistent =
            _rebootstrapCurrentKind != TetrominoKind.Unknown;
        _rebootstrapCandidateFrames = 1;
        _resetRebootstrapCandidateForCausalChange = false;
        // These boundaries belong to the lost lineage and are already reflected in
        // the visual state used for reseeding. Clear them now so only later inputs
        // can participate in the new lineage.
        _pendingLocks.Clear();
        _inferredQueueJournal.Clear();
        _rawHistory.Clear();
        _unacknowledgedLockInputs = 0;
        _activeKind = TetrominoKind.Unknown;
        ClearAmbiguousQueueHypotheses();
        _allowedAmbiguousPlacementCounts = [];
        _ambiguousSyntheticLockCount = 0;
        _ambiguousSyntheticLockStartIndex = 0;
        ClearPendingFirstHold();
        ResetUnresolvedFailureTracking();
        return new TemporalBoardResult(
            previousBoard,
            0,
            "history-lost",
            [],
            previousRevision,
            previousRevision,
            PlacementCount: 0,
            ObservedAtTicks: frameTimestampTicks);
    }

    private TemporalBoardResult EnterHiddenRowsLost(long frameTimestampTicks)
    {
        if (_accepted is null)
        {
            throw new InvalidOperationException(
                "Hidden-row loss requires an accepted parent board.");
        }

        _hiddenRowsUnrecoverable = true;
        _pendingLocks.Clear();
        _inferredQueueJournal.Clear();
        _rawHistory.Clear();
        _unacknowledgedLockInputs = 0;
        _activeKind = TetrominoKind.Unknown;
        ClearAmbiguousQueueHypotheses();
        _allowedAmbiguousPlacementCounts = [];
        _ambiguousSyntheticLockCount = 0;
        _ambiguousSyntheticLockStartIndex = 0;
        ClearPendingFirstHold();
        ResetUnresolvedFailureTracking();
        return new TemporalBoardResult(
            (CellKind[])_accepted.Clone(),
            0,
            "history-lost-hidden-rows",
            [],
            _boardRevision,
            _boardRevision,
            PlacementCount: 0,
            ObservedAtTicks: frameTimestampTicks);
    }

    private void ResetUnresolvedFailureTracking()
    {
        _unresolvedFrames = 0;
        _firstUnresolvedAtTicks = long.MinValue;
        _persistentUnresolvedAdditions = null;
    }

    private int TrackPersistentUnresolvedAdditions(
        ReadOnlySpan<CellKind> accepted,
        ReadOnlySpan<CellKind> raw)
    {
        if (_persistentUnresolvedAdditions is null)
        {
            _persistentUnresolvedAdditions = new CellKind[CellCount];
            for (var index = 0; index < CellCount; index++)
            {
                if (accepted[index] == CellKind.Empty && raw[index] != CellKind.Empty)
                {
                    _persistentUnresolvedAdditions[index] = raw[index];
                }
            }
        }
        else
        {
            for (var index = 0; index < CellCount; index++)
            {
                if (_persistentUnresolvedAdditions[index] != raw[index] ||
                    accepted[index] != CellKind.Empty)
                {
                    _persistentUnresolvedAdditions[index] = CellKind.Empty;
                }
            }
        }

        return _persistentUnresolvedAdditions.Count(static cell =>
            cell != CellKind.Empty);
    }
    private List<AmbiguousQueueHypothesis> BuildQueueRemainderHypotheses(
        IReadOnlyList<int> shiftCandidates,
        long frameTimestampTicks,
        out int consumedAcknowledgements,
        out bool clearPendingHold,
        out bool holdExplainedShift,
        out bool holdOffsetIsAmbiguous)
    {
        var result = new List<AmbiguousQueueHypothesis>();
        var acknowledgedLocks = _unacknowledgedLockInputs;
        var pendingHoldCanExplain = PendingFirstHoldCanExplain(frameTimestampTicks);
        var pendingHoldWasKnownEmpty =
            pendingHoldCanExplain && _pendingFirstHoldWasKnownEmpty;
        var addedEmptyHoldHypothesis = false;
        var addedOccupiedHoldHypothesis = false;

        foreach (var distance in shiftCandidates)
        {
            if (distance < acknowledgedLocks)
            {
                continue;
            }

            var remaining = distance - acknowledgedLocks;
            if (!pendingHoldCanExplain)
            {
                AddOrMergeQueueHypothesis(
                    result,
                    CreateQueueRemainderHypothesis(
                        remaining,
                        acknowledgedLocks,
                        frameTimestampTicks));
                continue;
            }

            if (!pendingHoldWasKnownEmpty && shiftCandidates.Count > 1)
            {
                AddOrMergeQueueHypothesis(
                    result,
                    CreateQueueRemainderHypothesis(
                        remaining,
                        acknowledgedLocks,
                        frameTimestampTicks));
                addedOccupiedHoldHypothesis = true;
            }

            if (remaining > 0)
            {
                AddOrMergeQueueHypothesis(
                    result,
                    CreateQueueRemainderHypothesis(
                        remaining - 1,
                        acknowledgedLocks + 1,
                        frameTimestampTicks));
                addedEmptyHoldHypothesis = true;
            }
        }

        consumedAcknowledgements = result.Count > 0 ? acknowledgedLocks : 0;
        clearPendingHold = result.Count > 0 && pendingHoldCanExplain;
        holdExplainedShift = addedEmptyHoldHypothesis;
        holdOffsetIsAmbiguous =
            addedEmptyHoldHypothesis && addedOccupiedHoldHypothesis;
        return result;
    }

    private AmbiguousQueueHypothesis CreateQueueRemainderHypothesis(
        int count,
        int consumedQueueShiftOffset,
        long frameTimestampTicks)
    {
        var kinds = new TetrominoKind[count];
        for (var index = 0; index < count; index++)
        {
            kinds[index] = InferredQueueRemainderKind(
                index,
                consumedQueueShiftOffset,
                forceUnknown: false);
        }

        return new AmbiguousQueueHypothesis(
            kinds,
            Enumerable.Repeat(frameTimestampTicks, count).ToArray(),
            new bool[count]);
    }

    private static void AddOrMergeQueueHypothesis(
        ICollection<AmbiguousQueueHypothesis> target,
        AmbiguousQueueHypothesis hypothesis)
    {
        var existing = target.FirstOrDefault(candidate =>
            candidate.Kinds.Length == hypothesis.Kinds.Length &&
            candidate.SegmentObservedAtTicks.AsSpan().SequenceEqual(
                hypothesis.SegmentObservedAtTicks) &&
            candidate.ExplicitLocks.AsSpan().SequenceEqual(
                hypothesis.ExplicitLocks));
        if (existing is null)
        {
            target.Add(hypothesis.Clone());
            return;
        }

        for (var index = 0; index < existing.Kinds.Length; index++)
        {
            if (existing.Kinds[index] != hypothesis.Kinds[index])
            {
                existing.Kinds[index] = TetrominoKind.Unknown;
            }
        }
    }

    private void ReplaceAmbiguousQueueHypotheses(
        IReadOnlyCollection<AmbiguousQueueHypothesis> hypotheses,
        long frameTimestampTicks)
    {
        _ambiguousQueueHypotheses.Clear();
        foreach (var hypothesis in hypotheses)
        {
            AddOrMergeQueueHypothesis(
                _ambiguousQueueHypotheses,
                hypothesis);
        }

        _ambiguousQueueEvidenceAtTicks = frameTimestampTicks;
        RefreshAmbiguousQueueProjection();
    }

    private void AccumulateAmbiguousQueueHypotheses(
        IReadOnlyCollection<AmbiguousQueueHypothesis> next,
        long frameTimestampTicks)
    {
        var accumulated = new List<AmbiguousQueueHypothesis>();
        foreach (var previous in _ambiguousQueueHypotheses)
        {
            foreach (var current in next)
            {
                AddOrMergeQueueHypothesis(
                    accumulated,
                    AmbiguousQueueHypothesis.Concat(previous, current));
            }
        }

        ReplaceAmbiguousQueueHypotheses(accumulated, frameTimestampTicks);
    }

    private void FoldAcknowledgedFutureLocksIntoAmbiguity(int acknowledgedLocks)
    {
        var suffixStart = Math.Clamp(
            _ambiguousConcretePrefixCount,
            0,
            _pendingLocks.Count);
        var foldCount = Math.Min(
            acknowledgedLocks,
            _pendingLocks.Count - suffixStart);
        if (foldCount <= 0)
        {
            return;
        }

        var future = _pendingLocks
            .Skip(suffixStart)
            .Take(foldCount)
            .ToArray();
        var folded = new List<AmbiguousQueueHypothesis>();
        foreach (var hypothesis in _ambiguousQueueHypotheses)
        {
            var futureHypothesis = new AmbiguousQueueHypothesis(
                future.Select(static pending => pending.Kind).ToArray(),
                future.Select(static pending => pending.BoundaryTimestampTicks).ToArray(),
                Enumerable.Repeat(true, future.Length).ToArray());
            AddOrMergeQueueHypothesis(
                folded,
                AmbiguousQueueHypothesis.Concat(hypothesis, futureHypothesis));
        }

        for (var index = suffixStart; index < suffixStart + foldCount; index++)
        {
            var tokenId = _pendingLocks[index].InferenceTokenId;
            if (tokenId > 0)
            {
                _inferredQueueJournal.RemoveAll(candidate =>
                    candidate.TokenId == tokenId);
            }
        }

        _pendingLocks.RemoveRange(suffixStart, foldCount);
        ReplaceAmbiguousQueueHypotheses(
            folded,
            _ambiguousQueueEvidenceAtTicks);
    }

    private void RefreshAmbiguousQueueProjection()
    {
        _ambiguousQueueEvidence = _ambiguousQueueHypotheses.Count > 0;
        _ambiguousQueueShiftCandidates = _ambiguousQueueHypotheses
            .Select(static hypothesis => hypothesis.NextCommitCount)
            .Distinct()
            .Order()
            .ToArray();
        if (_ambiguousQueueHypotheses.Count == 0)
        {
            _ambiguousQueueLockedKinds = [];
            _ambiguousQueueLockedAtTicks = [];
            return;
        }

        var maximumCount = _ambiguousQueueShiftCandidates.Max();
        var commonKinds = new TetrominoKind[maximumCount];
        var latestObservedAtTicks = new long[maximumCount];
        for (var index = 0; index < maximumCount; index++)
        {
            var first = true;
            var common = TetrominoKind.Unknown;
            foreach (var hypothesis in _ambiguousQueueHypotheses)
            {
                if (index >= hypothesis.NextCommitCount)
                {
                    continue;
                }

                latestObservedAtTicks[index] = Math.Max(
                    latestObservedAtTicks[index],
                    hypothesis.SegmentObservedAtTicks[index]);
                if (first)
                {
                    common = hypothesis.Kinds[index];
                    first = false;
                }
                else if (common != hypothesis.Kinds[index])
                {
                    common = TetrominoKind.Unknown;
                }
            }

            commonKinds[index] = common;
        }

        _ambiguousQueueLockedKinds = commonKinds;
        _ambiguousQueueLockedAtTicks = latestObservedAtTicks;
    }

    private void ClearAmbiguousQueueHypotheses()
    {
        _ambiguousQueueHypotheses.Clear();
        _ambiguousQueueEvidenceAtTicks = long.MinValue;
        _ambiguousConcretePrefixCount = 0;
        _ambiguousQueueWasMaterialized = false;
        _ambiguousQueueEvidence = false;
        _ambiguousQueueShiftCandidates = [];
        _ambiguousQueueLockedKinds = [];
        _ambiguousQueueLockedAtTicks = [];
    }

    private void RollbackAmbiguousSyntheticLocks()
    {
        if (_ambiguousSyntheticLockCount <= 0)
        {
            return;
        }

        var start = Math.Clamp(
            _ambiguousSyntheticLockStartIndex,
            0,
            _pendingLocks.Count);
        var count = Math.Min(
            _ambiguousSyntheticLockCount,
            _pendingLocks.Count - start);
        for (var index = start; index < start + count; index++)
        {
            var tokenId = _pendingLocks[index].InferenceTokenId;
            if (tokenId > 0)
            {
                _inferredQueueJournal.RemoveAll(candidate =>
                    candidate.TokenId == tokenId);
            }
        }

        if (count > 0)
        {
            _pendingLocks.RemoveRange(start, count);
        }

        _allowedAmbiguousPlacementCounts = [];
        _ambiguousSyntheticLockCount = 0;
        _ambiguousSyntheticLockStartIndex = 0;
        _transitionFrames = _pendingLocks.Count > 0 ? 1 : 0;
        RefreshAmbiguousQueueProjection();
    }

    private bool TryApplyDelayedBoundaryToAmbiguousHypotheses(
        VisualBoundaryEvent boundary)
    {
        if (_ambiguousQueueHypotheses.Count == 0 ||
            boundary.TimestampTicks <= 0 ||
            _ambiguousQueueEvidenceAtTicks <= 0 ||
            boundary.TimestampTicks > _ambiguousQueueEvidenceAtTicks)
        {
            return false;
        }

        if (boundary.Hint == VisualBoundaryHint.Lock)
        {
            var claimed = new List<AmbiguousQueueHypothesis>();
            foreach (var hypothesis in _ambiguousQueueHypotheses)
            {
                var targetIndex = hypothesis.FindDelayedBoundaryIndex(
                    boundary.TimestampTicks);
                if (targetIndex < 0)
                {
                    continue;
                }

                var updated = hypothesis.Clone();
                updated.ExplicitLocks[targetIndex] = true;
                AddOrMergeQueueHypothesis(claimed, updated);
            }

            if (claimed.Count == 0)
            {
                return false;
            }

            ReplaceAmbiguousQueueHypotheses(
                claimed,
                _ambiguousQueueEvidenceAtTicks);
            _activeKind = TetrominoKind.Unknown;
            _activeKindOverriddenByHold = false;
            _previousRaw = null;
            _transitionFrames = 0;
            if (_historyRebootstrap)
            {
                _resetRebootstrapCandidateForCausalChange = true;
            }

            return true;
        }

        if (boundary.Hint != VisualBoundaryHint.Hold ||
            _holdSlotState == HoldSlotState.Occupied)
        {
            return false;
        }

        var holdResidual = new List<AmbiguousQueueHypothesis>();
        foreach (var hypothesis in _ambiguousQueueHypotheses)
        {
            if (_holdSlotState == HoldSlotState.Unknown)
            {
                AddOrMergeQueueHypothesis(holdResidual, hypothesis);
            }

            var targetIndex = hypothesis.FindDelayedBoundaryIndex(
                boundary.TimestampTicks);
            if (targetIndex >= 0)
            {
                AddOrMergeQueueHypothesis(
                    holdResidual,
                    hypothesis.RemoveAt(targetIndex));
            }
        }

        if (holdResidual.Count == 0)
        {
            return false;
        }

        ReplaceAmbiguousQueueHypotheses(
            holdResidual,
            _ambiguousQueueEvidenceAtTicks);
        _holdSlotState = HoldSlotState.Occupied;
        ClearPendingFirstHold();
        _activeKind = TetrominoKind.Unknown;
        _activeKindOverriddenByHold = true;
        _previousRaw = null;
        _transitionFrames = 0;
        return true;
    }
    private TetrominoKind InferredQueueRemainderKind(
        int remainderIndex,
        int consumedQueueShiftOffset,
        bool forceUnknown)
    {
        if (forceUnknown)
        {
            return TetrominoKind.Unknown;
        }

        var previousQueueIndex = consumedQueueShiftOffset + remainderIndex - 1;
        if ((uint)previousQueueIndex < _lastQueue.Length)
        {
            return _lastQueue[previousQueueIndex];
        }

        return remainderIndex == 0
            ? _activeKind
            : TetrominoKind.Unknown;
    }
    private void ProcessBoundary(VisualBoundaryEvent boundary)
    {
        if (boundary.Id > 0 && !_seenBoundaryIds.Add(boundary.Id))
        {
            return;
        }

        if (boundary.Hint is VisualBoundaryHint.Lock or VisualBoundaryHint.Hold)
        {
            // CURRENT can change without a visible queue-epoch change (notably
            // an occupied HOLD, including same-kind swaps). Allow the first
            // post-boundary exact frame to be published again. The consumer''s
            // CURRENT not-before timestamp rejects any pre-boundary capture.
            ForgetPublishedCurrent();
        }

        if (boundary.Hint == VisualBoundaryHint.Lock)
        {
            _queueInferenceArmed = true;
        }

        if (TryMergeDelayedInputIntoInference(boundary))
        {
            return;
        }

        if (TryApplyDelayedBoundaryToAmbiguousHypotheses(boundary))
        {
            return;
        }

        switch (boundary.Hint)
        {
            case VisualBoundaryHint.Lock:
                _activeKindOverriddenByHold = false;
                _pendingLocks.Add(new PendingLockBoundary(
                    _activeKind,
                    boundary.Id,
                    boundary.TimestampTicks,
                    InferenceTokenId: 0));
                _unacknowledgedLockInputs++;
                _activeKind = PromotedPiece(
                    _lastQueue,
                    _unacknowledgedLockInputs);
                if (_historyRebootstrap)
                {
                    _resetRebootstrapCandidateForCausalChange = true;
                }
                else
                {
                    _previousRaw = null;
                }

                _transitionFrames = 0;
                break;
            case VisualBoundaryHint.Hold:
                if (_holdSlotState != HoldSlotState.Occupied)
                {
                    _pendingFirstHoldTimestampTicks = boundary.TimestampTicks;
                    _pendingFirstHoldWasKnownEmpty =
                        _holdSlotState == HoldSlotState.Empty;
                }

                // After any successful HOLD input the slot is occupied, whether or
                // not this first use consumed NEXT.
                _holdSlotState = HoldSlotState.Occupied;
                _activeKind = TetrominoKind.Unknown;
                _activeKindOverriddenByHold = true;
                _previousRaw = null;
                _transitionFrames = 0;
                break;
        }
    }

    private bool TryMergeDelayedInputIntoInference(VisualBoundaryEvent boundary)
    {
        if (boundary.TimestampTicks <= 0 ||
            boundary.Hint is not (VisualBoundaryHint.Lock or VisualBoundaryHint.Hold))
        {
            return false;
        }

        // An occupied HOLD consumes no NEXT entry. It must not steal the queue
        // inference token belonging to a later lock whose callback arrived late.
        if (boundary.Hint == VisualBoundaryHint.Hold &&
            _holdSlotState == HoldSlotState.Occupied)
        {
            return false;
        }

        var inference = _inferredQueueJournal.FirstOrDefault(candidate =>
            !candidate.IsMatched &&
            candidate.FrameTimestampTicks > 0 &&
            boundary.TimestampTicks <= candidate.FrameTimestampTicks);
        if (inference is null)
        {
            return false;
        }

        if (boundary.Hint == VisualBoundaryHint.Hold &&
            _holdSlotState == HoldSlotState.Unknown &&
            inference.FrameTimestampTicks - boundary.TimestampTicks >
            UnknownHoldQueueWindowTicks)
        {
            // After live attach/history recovery, an arbitrarily old HOLD callback
            // must not cancel a later queue-derived lock.
            return false;
        }

        inference.IsMatched = true;
        var pendingIndex = _pendingLocks.FindIndex(
            pending => pending.InferenceTokenId == inference.TokenId);
        if (boundary.Hint == VisualBoundaryHint.Hold)
        {
            if (pendingIndex >= 0)
            {
                _pendingLocks.RemoveAt(pendingIndex);
                _transitionFrames = _pendingLocks.Count > 0 ? 1 : 0;
            }

            _holdSlotState = HoldSlotState.Occupied;
            ClearPendingFirstHold();
            _activeKind = TetrominoKind.Unknown;
            _activeKindOverriddenByHold = true;
            return true;
        }

        if (pendingIndex >= 0)
        {
            var pending = _pendingLocks[pendingIndex];
            _pendingLocks[pendingIndex] = pending with
            {
                InputBoundaryId = boundary.Id,
                BoundaryTimestampTicks = boundary.TimestampTicks,
            };
        }

        // The queue token may already have been visually committed. Keeping its
        // tombstone in this journal prevents the delayed callback from appending a
        // phantom second placement.
        return true;
    }

    private bool PendingFirstHoldCanExplain(long frameTimestampTicks)
    {
        if (_pendingFirstHoldTimestampTicks == long.MinValue)
        {
            return false;
        }

        if (_pendingFirstHoldWasKnownEmpty ||
            frameTimestampTicks <= 0 ||
            _pendingFirstHoldTimestampTicks <= 0)
        {
            return true;
        }

        return frameTimestampTicks >= _pendingFirstHoldTimestampTicks &&
               frameTimestampTicks - _pendingFirstHoldTimestampTicks <=
               UnknownHoldQueueWindowTicks;
    }

    private void ClearPendingFirstHold()
    {
        _pendingFirstHoldTimestampTicks = long.MinValue;
        _pendingFirstHoldWasKnownEmpty = false;
    }
    private void AddInferredQueueBoundary(
        long frameTimestampTicks,
        TetrominoKind kind = TetrominoKind.Unknown) =>
        AddInferredQueueBoundaryAt(
            _pendingLocks.Count,
            frameTimestampTicks,
            kind);

    private void AddInferredQueueBoundaryAt(
        int pendingIndex,
        long frameTimestampTicks,
        TetrominoKind kind)
    {
        var token = new InferredQueueBoundary(
            ++_nextInferenceTokenId,
            frameTimestampTicks);
        _inferredQueueJournal.Add(token);
        _pendingLocks.Insert(
            Math.Clamp(pendingIndex, 0, _pendingLocks.Count),
            new PendingLockBoundary(
                kind,
                InputBoundaryId: 0,
                BoundaryTimestampTicks: frameTimestampTicks,
                token.TokenId));

        while (_inferredQueueJournal.Count > MaxInferenceJournalEntries)
        {
            _inferredQueueJournal.RemoveAt(0);
        }
    }

    internal void RecordRawHistory(
        ReadOnlySpan<CellKind> rawScreenCells,
        long frameTimestampTicks)
    {
        if (rawScreenCells.Length != CellCount)
        {
            throw new ArgumentException(
                $"Expected {CellCount} cells.",
                nameof(rawScreenCells));
        }

        AddRawHistory(rawScreenCells.ToArray(), frameTimestampTicks);
    }
    private void AddRawHistory(CellKind[] raw, long frameTimestampTicks)
    {
        if (frameTimestampTicks <= 0)
        {
            return;
        }

        _rawHistory.Add(new RawFrameSample(
            frameTimestampTicks,
            (CellKind[])raw.Clone()));
        while (_rawHistory.Count > MaxRawHistoryFrames)
        {
            _rawHistory.RemoveAt(0);
        }
    }

    private bool IsFirstPendingInferenceImmature(long frameTimestampTicks)
    {
        var first = _pendingLocks[0];
        if (first.InferenceTokenId <= 0)
        {
            return false;
        }

        var inference = _inferredQueueJournal.FirstOrDefault(
            candidate => candidate.TokenId == first.InferenceTokenId);
        return inference is { IsMatched: false } &&
               frameTimestampTicks > 0 &&
               inference.FrameTimestampTicks == frameTimestampTicks;
    }

    private TemporalBoardResult? TryRecoverOldestPendingFromHistory(long recoveryDeadlineTicks)
    {
        if (_accepted is null || _pendingLocks.Count == 0)
        {
            return null;
        }

        var pending = _pendingLocks[0];
        if (pending.BoundaryTimestampTicks <= 0)
        {
            return null;
        }

        foreach (var sample in _rawHistory)
        {
            if (Stopwatch.GetTimestamp() >= recoveryDeadlineTicks)
            {
                return null;
            }

            if (sample.TimestampTicks < pending.BoundaryTimestampTicks)
            {
                continue;
            }

            // A sample at or after the next boundary is no longer evidence for
            // the oldest placement alone. In particular, depths separated by
            // five can have the same occupied-cell count after line clears.
            if (_pendingLocks.Count > 1 &&
                _pendingLocks[1].BoundaryTimestampTicks > 0 &&
                sample.TimestampTicks >= _pendingLocks[1].BoundaryTimestampTicks)
            {
                continue;
            }

            if (!TryReconcileLockedPiece(
                    _accepted,
                    sample.Cells,
                    pending.Kind,
                    TetrominoKind.Unknown,
                    recoveryDeadlineTicks,
                    out var reconciled,
                    out var quality,
                    out var clearedRows,
                    out var garbageRowsAdded,
                    out var hiddenRowsLost,
                    out var placementCandidates))
            {
                if (hiddenRowsLost)
                {
                    return EnterHiddenRowsLost(sample.TimestampTicks);
                }

                continue;
            }

            return AcceptReconciled(
                reconciled,
                sample.Cells,
                quality,
                clearedRows,
                placementCount: 1,
                sample.TimestampTicks,
                garbageRowsAdded,
                placementCandidates,
                allowCurrentEvidence: false);
        }

        return null;
    }

    private TemporalBoardResult? TryRecoverGarbageRiseBeforeOldestPendingFromHistory(
        long recoveryDeadlineTicks)
    {
        if (_accepted is null || _pendingLocks.Count == 0)
        {
            return null;
        }

        var firstBoundaryAtTicks = _pendingLocks[0].BoundaryTimestampTicks;
        if (firstBoundaryAtTicks <= 0)
        {
            return null;
        }

        foreach (var sample in _rawHistory)
        {
            if (Stopwatch.GetTimestamp() >= recoveryDeadlineTicks)
            {
                return null;
            }

            if (sample.TimestampTicks <= _acceptedAtTicks ||
                sample.TimestampTicks >= firstBoundaryAtTicks ||
                !HasDefiniteBoardDivergence(_accepted, sample.Cells) ||
                CountObservedGarbageRiseRows(sample.Cells) == 0)
            {
                continue;
            }

            if (TryReconcileGarbageRiseOnly(
                    _accepted,
                    sample.Cells,
                    recoveryDeadlineTicks,
                    out var risen,
                    out var quality,
                    out var garbageRowsAdded,
                    out var hiddenRowsLost,
                    allowSingleSpawnPieceExtras: true))
            {
                return AcceptGarbageRise(
                    risen,
                    sample.Cells,
                    quality,
                    garbageRowsAdded,
                    sample.TimestampTicks,
                    allowCurrentEvidence: false);
            }

            if (hiddenRowsLost)
            {
                return EnterHiddenRowsLost(sample.TimestampTicks);
            }
        }

        return null;
    }

    private TetrominoKind[] PendingKinds()
    {
        var count = _ambiguousSyntheticLockCount > 0
            ? Math.Min(
                _ambiguousSyntheticLockStartIndex + _ambiguousSyntheticLockCount,
                _pendingLocks.Count)
            : _pendingLocks.Count;
        return _pendingLocks
            .Take(count)
            .Select(static pending => pending.Kind)
            .ToArray();
    }

    private TemporalBoardResult AcceptReconciled(
        CellKind[] reconciled,
        CellKind[] raw,
        double quality,
        int[] clearedRows,
        int placementCount,
        long observedAtTicks,
        int garbageRowsAdded = 0,
        IReadOnlyList<VisualPlacementProvenance>? placementCandidates = null,
        bool allowCurrentEvidence = true)
    {
        if (placementCount <= 0 || placementCount > _pendingLocks.Count)
        {
            throw new InvalidOperationException("The reconciled placement span is invalid.");
        }

        var parentRevision = _boardRevision;
        var residualHypotheses = new List<AmbiguousQueueHypothesis>();
        var residualEvidenceAtTicks = _ambiguousQueueEvidenceAtTicks;
        var residualConcretePrefixCount = 0;
        var concretePrefixCount = Math.Min(
            _ambiguousConcretePrefixCount,
            _pendingLocks.Count);
        if (_ambiguousQueueWasMaterialized &&
            _ambiguousSyntheticLockCount > 0)
        {
            var consumedHypothesisCount = placementCount - concretePrefixCount;
            foreach (var hypothesis in _ambiguousQueueHypotheses)
            {
                if (consumedHypothesisCount >= 0 &&
                    hypothesis.NextCommitCount == consumedHypothesisCount)
                {
                    AddOrMergeQueueHypothesis(
                        residualHypotheses,
                        hypothesis.RemovePrefix(consumedHypothesisCount));
                }
            }
        }
        else if (_ambiguousQueueEvidence &&
                 _ambiguousSyntheticLockCount == 0 &&
                 placementCount <= concretePrefixCount)
        {
            foreach (var hypothesis in _ambiguousQueueHypotheses)
            {
                AddOrMergeQueueHypothesis(
                    residualHypotheses,
                    hypothesis);
            }

            residualConcretePrefixCount = concretePrefixCount - placementCount;
        }

        ResetUnresolvedFailureTracking();
        ClearAmbiguousQueueHypotheses();
        _accepted = reconciled;
        _acceptedAtTicks = observedAtTicks;
        _previousRaw = raw;
        var pendingLocksToRemove = placementCount;
        if (_ambiguousSyntheticLockCount > 0)
        {
            var ambiguousGroupEnd = Math.Min(
                _ambiguousSyntheticLockStartIndex + _ambiguousSyntheticLockCount,
                _pendingLocks.Count);
            for (var index = placementCount;
                 index < ambiguousGroupEnd;
                 index++)
            {
                var unusedTokenId = _pendingLocks[index].InferenceTokenId;
                if (unusedTokenId > 0)
                {
                    _inferredQueueJournal.RemoveAll(candidate =>
                        candidate.TokenId == unusedTokenId);
                }
            }

            pendingLocksToRemove = ambiguousGroupEnd;
        }

        _pendingLocks.RemoveRange(0, pendingLocksToRemove);
        _allowedAmbiguousPlacementCounts = [];
        _ambiguousSyntheticLockCount = 0;
        _ambiguousSyntheticLockStartIndex = 0;
        if (residualHypotheses.Any(static hypothesis => hypothesis.Kinds.Length > 0))
        {
            _ambiguousConcretePrefixCount = residualConcretePrefixCount;
            ReplaceAmbiguousQueueHypotheses(
                residualHypotheses,
                residualEvidenceAtTicks);
        }

        _transitionFrames = _pendingLocks.Count > 0 ? 1 : 0;
        _boardRevision += placementCount;
        var publishPlacementCandidates =
            placementCount == 1 && garbageRowsAdded == 0
                ? FreezePlacementCandidates(placementCandidates)
                : Array.Empty<VisualPlacementProvenance>();
        var currentKind = allowCurrentEvidence &&
                          TryResolveRenderedActiveGhostKind(
                              reconciled,
                              raw,
                              out var resolvedCurrent)
            ? resolvedCurrent
            : TetrominoKind.Unknown;
        if (currentKind != TetrominoKind.Unknown)
        {
            RememberPublishedCurrent(currentKind, _observedRevision);
        }

        return new TemporalBoardResult(
            (CellKind[])reconciled.Clone(),
            quality,
            garbageRowsAdded > 0
                ? "placement-garbage-reconciled"
                : placementCount == 1
                ? "placement-reconciled"
                : "placement-sequence-reconciled",
            clearedRows,
            parentRevision,
            _boardRevision,
            placementCount,
            observedAtTicks,
            garbageRowsAdded)
        {
            PlacementCandidates = publishPlacementCandidates,
            CurrentPieceKind = currentKind,
        };
    }

    private TemporalBoardResult AcceptGarbageRise(
        CellKind[] reconciled,
        CellKind[] raw,
        double quality,
        int garbageRowsAdded,
        long observedAtTicks,
        bool allowCurrentEvidence = true)
    {
        if (garbageRowsAdded <= 0)
        {
            throw new InvalidOperationException(
                "A garbage-only transition must add at least one row.");
        }

        var parentRevision = _boardRevision;
        ResetUnresolvedFailureTracking();
        _accepted = reconciled;
        _acceptedAtTicks = observedAtTicks;
        _previousRaw = raw;
        _transitionFrames = _pendingLocks.Count > 0 ? 1 : 0;
        _boardRevision++;
        var currentKind = allowCurrentEvidence &&
                          TryResolveRenderedActiveGhostKind(
                              reconciled,
                              raw,
                              out var resolvedCurrent)
            ? resolvedCurrent
            : TetrominoKind.Unknown;
        if (currentKind != TetrominoKind.Unknown)
        {
            RememberPublishedCurrent(currentKind, _observedRevision);
        }

        return new TemporalBoardResult(
            (CellKind[])reconciled.Clone(),
            quality,
            "garbage-rise-reconciled",
            [],
            parentRevision,
            _boardRevision,
            PlacementCount: 0,
            observedAtTicks,
            garbageRowsAdded)
        {
            CurrentPieceKind = currentKind,
        };
    }

    private static IReadOnlyList<VisualPlacementProvenance> FreezePlacementCandidates(
        IReadOnlyList<VisualPlacementProvenance>? candidates)
    {
        if (candidates is null || candidates.Count == 0)
        {
            return Array.Empty<VisualPlacementProvenance>();
        }

        return Array.AsReadOnly(candidates.ToArray());
    }

    private static bool TryReconcileLockedSequence(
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

    private static bool HasUnsearchedOccupancyEquivalentDepth(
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
    private static bool TryReconcileExactNoClearSequence(
        CellKind[] acceptedScreen,
        CellKind[] rawScreen,
        IReadOnlyList<TetrominoKind> lockedKinds,
        int placementCount,
        long recoveryDeadlineTicks,
        out CellKind[] reconciledScreen)
    {
        reconciledScreen = [];
        var acceptedOccupied = acceptedScreen.Count(static cell =>
            cell != CellKind.Empty);
        var rawOccupied = rawScreen.Count(static cell =>
            cell != CellKind.Empty);
        if (rawOccupied - acceptedOccupied != placementCount * 4)
        {
            return false;
        }

        var states = new List<CellKind[]>
        {
            (CellKind[])acceptedScreen.Clone(),
        };
        var remainingExpansionBudget = MaxRecoveryStates;
        for (var step = 0; step < placementCount; step++)
        {
            var nextByKey = new Dictionary<string, CellKind[]>(StringComparer.Ordinal);
            foreach (var state in states)
            {
                if (!TryEnumeratePlacementOutcomes(
                        state,
                        lockedKinds[step],
                        recoveryDeadlineTicks,
                        ref remainingExpansionBudget,
                        out var outcomes))
                {
                    return false;
                }

                foreach (var outcome in outcomes)
                {
                    if (outcome.ClearedRows.Length > 0 ||
                        !IsBoardSubsetOfRaw(outcome.Cells, rawScreen))
                    {
                        continue;
                    }

                    nextByKey.TryAdd(SequenceKey(
                        new SequenceCandidate(outcome.Cells, [])), outcome.Cells);
                }
            }

            states = nextByKey.Values.ToList();
            if (states.Count == 0)
            {
                return false;
            }
        }

        var exact = states.FirstOrDefault(candidate =>
            candidate.AsSpan().SequenceEqual(rawScreen));
        if (exact is null)
        {
            return false;
        }

        reconciledScreen = exact;
        return true;
    }

    private static bool TryReconcileExactSingleNoClearPlacement(
        CellKind[] acceptedScreen,
        CellKind[] rawScreen,
        TetrominoKind lockedKind,
        long recoveryDeadlineTicks,
        out CellKind[] reconciledScreen,
        out IReadOnlyList<VisualPlacementProvenance> placementCandidates)
    {
        reconciledScreen = [];
        placementCandidates = Array.Empty<VisualPlacementProvenance>();
        var acceptedOccupied = acceptedScreen.Count(static cell =>
            cell != CellKind.Empty);
        var rawOccupied = rawScreen.Count(static cell =>
            cell != CellKind.Empty);
        if (rawOccupied - acceptedOccupied != 4)
        {
            return false;
        }

        var acceptedBottom = FlipToBottomOrigin(acceptedScreen);
        var group = new PlacementProvenanceGroup();
        var kinds = lockedKind != TetrominoKind.Unknown && Orientations.ContainsKey(lockedKind)
            ? new[] { lockedKind }
            : TetrominoKindExtensions.All.ToArray();
        foreach (var candidateKind in kinds)
        {
            var orientations = Orientations[candidateKind];
            for (var orientationIndex = 0;
                 orientationIndex < orientations.Length;
                 orientationIndex++)
            {
                var orientation = orientations[orientationIndex];
                var width = orientation.Max(static point => point.X) + 1;
                var height = orientation.Max(static point => point.Y) + 1;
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

                        var placement = PlaceAndClear(
                            acceptedBottom,
                            orientation,
                            x,
                            y,
                            candidateKind);
                        if (placement.ClearedRows.Length != 0)
                        {
                            continue;
                        }

                        var candidateScreen = FlipToScreenOrigin(placement.Cells);
                        if (!candidateScreen.AsSpan().SequenceEqual(rawScreen))
                        {
                            continue;
                        }

                        group.Add(
                            candidateKind,
                            orientationIndex,
                            x,
                            y,
                            orientation,
                            acceptedBottom,
                            placement.Cells,
                            placement.ClearedRows);
                    }
                }
            }
        }

        placementCandidates = group.Publish();
        if (placementCandidates.Count == 0)
        {
            return false;
        }

        reconciledScreen = (CellKind[])rawScreen.Clone();
        return true;
    }

    private static bool IsBoardSubsetOfRaw(
        ReadOnlySpan<CellKind> candidate,
        ReadOnlySpan<CellKind> raw)
    {
        for (var index = 0; index < CellCount; index++)
        {
            if (candidate[index] != CellKind.Empty &&
                candidate[index] != raw[index])
            {
                return false;
            }
        }

        return true;
    }
    private static bool TrySelectSequenceCandidate(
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

    private static bool TryEnumeratePlacementOutcomes(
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

    private static string SequenceKey(SequenceCandidate candidate) =>
        CreateBoardKey(candidate.Cells, candidate.LatestClearedRows);

    private static string CreateBoardKey(CellKind[] cells, int[] clearedRows) =>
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
    private static bool TryReconcileLockedPiece(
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

    private static bool TryReconcileGarbageRiseOnly(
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

    private TemporalBoardResult? TryPublishCurrentPieceObservation(
        ReadOnlySpan<CellKind> raw,
        long queueRevision,
        long observedAtTicks)
    {
        if (_accepted is null ||
            !TryResolveRenderedActiveGhostKind(
                _accepted,
                raw,
                out var currentKind) ||
            (_publishedCurrentKind == currentKind &&
             _publishedCurrentQueueRevision == queueRevision))
        {
            return null;
        }

        RememberPublishedCurrent(currentKind, queueRevision);
        return new TemporalBoardResult(
            (CellKind[])_accepted.Clone(),
            0.96,
            "current-piece-observed",
            [],
            _boardRevision,
            _boardRevision,
            PlacementCount: 0,
            ObservedAtTicks: observedAtTicks)
        {
            CurrentPieceKind = currentKind,
        };
    }

    private void RememberPublishedCurrent(
        TetrominoKind kind,
        long queueRevision)
    {
        _publishedCurrentKind = kind;
        _publishedCurrentQueueRevision = queueRevision;
    }

    private void ForgetPublishedCurrent()
    {
        _publishedCurrentKind = TetrominoKind.Unknown;
        _publishedCurrentQueueRevision = -1;
    }

    private static bool TryResolveRenderedActiveGhostKind(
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

    private static bool HasOnlyTransientRenderedExtras(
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
    private static bool HasOnlyCanonicalActiveExtras(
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

    private static bool HasCompleteRenderedExtraPose(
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

    private static bool CanRenderedPlacementFall(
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
    private static bool IsExactHardDropProjection(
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

    private static bool CanOccupyRenderedDrop(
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

    private static List<RenderedPiecePixels> FindRenderedExtraPlacements(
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

    private static int CountObservedGarbageRiseRows(ReadOnlySpan<CellKind> rawScreen)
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

    private static bool TryApplyObservedGarbageRise(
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

    private static CandidateMatch ScoreObservedGarbageRiseCandidate(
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

    private static string CreateObservedGarbageRiseBoardKey(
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

    private static bool HasDefiniteBoardDivergence(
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
    private static CandidateMatch ScoreCandidate(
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

    private static bool CanLockAt(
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

    private static (CellKind[] Cells, int[] ClearedRows) PlaceAndClear(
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

    private static CellKind[] IntersectStableCells(CellKind[] first, CellKind[] second)
    {
        var stable = new CellKind[CellCount];
        for (var index = 0; index < CellCount; index++)
        {
            stable[index] = first[index] == second[index] ? first[index] : CellKind.Empty;
        }

        return stable;
    }

    private static void RemoveNewActiveColor(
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

    private static CellKind[] NormalizeHistoryCandidate(ReadOnlySpan<CellKind> raw)
    {
        return NormalizeHistoryCandidate(raw, out _);
    }

    private static CellKind[] NormalizeHistoryCandidate(
        ReadOnlySpan<CellKind> raw,
        out TetrominoKind currentKind)
        => NormalizeHistoryCandidate(raw, out currentKind, out _);

    private static CellKind[] NormalizeHistoryCandidate(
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
    private static int LowestEmptyRowStart(ReadOnlySpan<CellKind> cells)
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

    private static void StripRowsAboveEmptyRow(Span<CellKind> cells)
        => cells[..LowestEmptyRowStart(cells)].Clear();

    private static bool HasOnlyUnsupportedRowAdditions(ReadOnlySpan<CellKind> candidate,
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

    private static bool TryResolveBootstrapBoardConsensus(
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

    private static List<BootstrapBoardHypothesis> BuildBootstrapBoardHypotheses(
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

    private static bool UnsupportedCurrentMatchesHint(ReadOnlySpan<CellKind> raw, TetrominoKind knownCurrent)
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

    private static List<BootstrapBoardHypothesis> IntersectBootstrapBoardHypotheses(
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

    private static void AddBootstrapHypothesis(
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

    private static TetrominoKind StripAlignedActiveAndGhost(CellKind[] cells)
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

    private static bool HasExternalVerticalSupport(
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
    private static void StripObviousFloatingTetromino(CellKind[] cells)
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

    private static int[] FindQueueShiftDistances(
        ReadOnlySpan<TetrominoKind> previous,
        ReadOnlySpan<TetrominoKind> current)
    {
        var comparableLength = Math.Min(previous.Length, current.Length);
        var distances = new List<int>();
        for (var distance = 1; distance < comparableLength; distance++)
        {
            var overlapLength = comparableLength - distance;
            if (previous.Slice(distance, overlapLength)
                .SequenceEqual(current[..overlapLength]))
            {
                distances.Add(distance);
            }
        }

        return distances.ToArray();
    }

    private static TetrominoKind PromotedPiece(
        ReadOnlySpan<TetrominoKind> previousQueue,
        int shiftDistance)
    {
        var index = shiftDistance - 1;
        return (uint)index < previousQueue.Length
            ? previousQueue[index]
            : TetrominoKind.Unknown;
    }

    private static CellKind[] FlipToBottomOrigin(CellKind[] screen)
    {
        var bottom = new CellKind[CellCount];
        for (var screenY = 0; screenY < Rows; screenY++)
        {
            Array.Copy(screen, screenY * Columns, bottom, (Rows - 1 - screenY) * Columns, Columns);
        }

        return bottom;
    }

    private static CellKind[] FlipToScreenOrigin(CellKind[] bottom)
    {
        var screen = new CellKind[CellCount];
        for (var y = 0; y < Rows; y++)
        {
            Array.Copy(bottom, y * Columns, screen, (Rows - 1 - y) * Columns, Columns);
        }

        return screen;
    }

    private static IReadOnlyDictionary<TetrominoKind, (int X, int Y)[][]> CreateOrientations()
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

    private static CellKind ToCellKind(TetrominoKind kind) => kind switch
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

    private readonly record struct RenderedPiecePixels(
        int OrientationIndex,
        int OriginX,
        int OriginY,
        int Height,
        int[] Indices);

    private readonly record struct RenderedActiveGhostPair(
        RenderedPiecePixels Active,
        RenderedPiecePixels Ghost,
        int VerticalSeparation);
    private readonly record struct BootstrapBoardHypothesis(
        CellKind[] Cells,
        TetrominoKind CurrentKind,
        int[] RemovedIndices,
        bool CurrentKindConsistent,
        bool MotionObserved);
    private readonly record struct PlacementOutcome(
        CellKind[] Cells,
        int[] ClearedRows);

    private readonly record struct SequenceSelection(
        CellKind[] Cells,
        double Quality,
        int[] ClearedRows,
        int PlacementCount,
        int GarbageRowsAdded,
        IReadOnlyList<VisualPlacementProvenance> PlacementCandidates);
    private readonly record struct SequenceCandidate(
        CellKind[] Cells,
        int[] LatestClearedRows);

    private readonly record struct CandidateMatch(
        CellKind[] Cells,
        int[] ClearedRows,
        int Missing,
        int WrongColor,
        int Extra,
        int UnexpectedExtra,
        double Score,
        int GarbageRowsAdded = 0,
        bool DiscardsVisibleTop = false,
        PlacementProvenanceGroup? PlacementCandidates = null);

    private sealed class PlacementProvenanceGroup
    {
        private readonly List<PlacementProvenanceDraft> _candidates = [];

        internal void Add(
            TetrominoKind piece,
            int orientationIndex,
            int originX,
            int originY,
            IReadOnlyList<(int X, int Y)> orientation,
            CellKind[] beforeBottom,
            CellKind[] afterCollapseBottom,
            int[] clearedRows)
        {
            var placedCells = orientation
                .Select(point => new VisualPlacementCell(
                    originX + point.X,
                    originY + point.Y))
                .OrderBy(static point => point.Y)
                .ThenBy(static point => point.X)
                .ToArray();
            _candidates.Add(new PlacementProvenanceDraft(
                piece,
                orientationIndex,
                originX,
                originY,
                placedCells,
                beforeBottom,
                afterCollapseBottom,
                clearedRows));
        }

        internal IReadOnlyList<VisualPlacementProvenance> Publish()
        {
            if (_candidates.Count == 0)
            {
                return Array.Empty<VisualPlacementProvenance>();
            }

            var published = _candidates
                .Select(static candidate => candidate.Publish())
                .ToArray();
            return VisualPlacementProvenanceGrouping.CanonicalizeSamePostCandidates(
                published);
        }
    }

    private readonly record struct PlacementProvenanceDraft(
        TetrominoKind Piece,
        int OrientationIndex,
        int OriginX,
        int OriginY,
        VisualPlacementCell[] PlacedCells,
        CellKind[] BeforeBottom,
        CellKind[] AfterCollapseBottom,
        int[] ClearedRows)
    {
        internal VisualPlacementProvenance Publish() => new(
            Piece,
            OrientationIndex,
            OriginX,
            OriginY,
            PlacedCells,
            BeforeBottom,
            AfterCollapseBottom,
            ClearedRows,
            garbageRowsAdded: 0);
    }

    private enum HoldSlotState
    {
        Unknown,
        Empty,
        Occupied,
    }

    private static readonly long UnknownHoldQueueWindowTicks =
        (long)(Stopwatch.Frequency * 0.075);
    private static readonly long MinimumUnresolvedDurationTicks =
        (long)(Stopwatch.Frequency * 0.05);
    private static readonly long MaxRecoverySearchDurationTicks =
        (long)(Stopwatch.Frequency * 0.035);
    private readonly record struct PendingLockBoundary(
        TetrominoKind Kind,
        long InputBoundaryId,
        long BoundaryTimestampTicks,
        long InferenceTokenId);

    private readonly record struct RawFrameSample(
        long TimestampTicks,
        CellKind[] Cells);

    private sealed class AmbiguousQueueHypothesis
    {
        internal AmbiguousQueueHypothesis(
            TetrominoKind[] kinds,
            long[] segmentObservedAtTicks,
            bool[] explicitLocks)
        {
            if (kinds.Length != segmentObservedAtTicks.Length ||
                kinds.Length != explicitLocks.Length)
            {
                throw new ArgumentException("Ambiguous queue hypothesis arrays must have equal lengths.");
            }

            Kinds = kinds;
            SegmentObservedAtTicks = segmentObservedAtTicks;
            ExplicitLocks = explicitLocks;
        }

        internal TetrominoKind[] Kinds { get; }

        internal long[] SegmentObservedAtTicks { get; }

        internal bool[] ExplicitLocks { get; }

        internal int NextCommitCount
        {
            get
            {
                var explicitIndex = Array.IndexOf(ExplicitLocks, true);
                return explicitIndex > 0
                    ? explicitIndex
                    : Kinds.Length;
            }
        }

        internal AmbiguousQueueHypothesis Clone() => new(
            (TetrominoKind[])Kinds.Clone(),
            (long[])SegmentObservedAtTicks.Clone(),
            (bool[])ExplicitLocks.Clone());

        internal int FindDelayedBoundaryIndex(long boundaryTimestampTicks)
        {
            for (var index = 0; index < Kinds.Length; index++)
            {
                if (!ExplicitLocks[index] &&
                    SegmentObservedAtTicks[index] >= boundaryTimestampTicks)
                {
                    return index;
                }
            }

            return -1;
        }

        internal AmbiguousQueueHypothesis RemoveAt(int index)
        {
            var kinds = RemoveAt(Kinds, index);
            var timestamps = RemoveAt(SegmentObservedAtTicks, index);
            var explicitLocks = RemoveAt(ExplicitLocks, index);
            return new AmbiguousQueueHypothesis(kinds, timestamps, explicitLocks);
        }

        internal AmbiguousQueueHypothesis RemovePrefix(int count)
        {
            if ((uint)count > Kinds.Length)
            {
                throw new ArgumentOutOfRangeException(nameof(count));
            }

            return new AmbiguousQueueHypothesis(
                Kinds[count..],
                SegmentObservedAtTicks[count..],
                ExplicitLocks[count..]);
        }

        internal static AmbiguousQueueHypothesis Concat(
            AmbiguousQueueHypothesis left,
            AmbiguousQueueHypothesis right) => new(
                [.. left.Kinds, .. right.Kinds],
                [.. left.SegmentObservedAtTicks, .. right.SegmentObservedAtTicks],
                [.. left.ExplicitLocks, .. right.ExplicitLocks]);

        private static T[] RemoveAt<T>(T[] source, int index)
        {
            if ((uint)index >= source.Length)
            {
                throw new ArgumentOutOfRangeException(nameof(index));
            }

            var result = new T[source.Length - 1];
            source.AsSpan(0, index).CopyTo(result);
            source.AsSpan(index + 1).CopyTo(result.AsSpan(index));
            return result;
        }
    }

    private sealed record InferredQueueBoundary(
        long TokenId,
        long FrameTimestampTicks)
    {
        internal bool IsMatched { get; set; }
    }
}

internal readonly record struct VisualPlacementCell(int X, int Y);

/// <summary>
/// A visually proven single locked placement. Board arrays and coordinates use
/// bottom-origin order so they can be passed to parity-transition analysis
/// without depending on screen scan order.
/// </summary>
internal sealed class VisualPlacementProvenance
{
    internal VisualPlacementProvenance(
        TetrominoKind piece,
        int orientationIndex,
        int originX,
        int originY,
        IEnumerable<VisualPlacementCell> placedCells,
        IEnumerable<CellKind> beforeBottomCells,
        IEnumerable<CellKind> afterCollapseBottomCells,
        IEnumerable<int> clearedRowsBeforeCollapse,
        int garbageRowsAdded)
    {
        ArgumentNullException.ThrowIfNull(placedCells);
        ArgumentNullException.ThrowIfNull(beforeBottomCells);
        ArgumentNullException.ThrowIfNull(afterCollapseBottomCells);
        ArgumentNullException.ThrowIfNull(clearedRowsBeforeCollapse);
        var orderedPlacedCells = placedCells
            .Distinct()
            .OrderBy(static point => point.Y)
            .ThenBy(static point => point.X)
            .ToArray();
        var before = beforeBottomCells.ToArray();
        var after = afterCollapseBottomCells.ToArray();
        var clearedRows = clearedRowsBeforeCollapse
            .Distinct()
            .Order()
            .ToArray();
        if (piece == TetrominoKind.Unknown || orderedPlacedCells.Length != 4)
        {
            throw new ArgumentException(
                "A placement provenance requires one known tetromino and four unique cells.");
        }

        if (before.Length != 200 || after.Length != 200)
        {
            throw new ArgumentException(
                "Placement provenance boards must contain exactly 200 cells.");
        }

        Piece = piece;
        OrientationIndex = orientationIndex;
        OriginX = originX;
        OriginY = originY;
        PlacedCells = Array.AsReadOnly(orderedPlacedCells);
        BeforeBottomCells = Array.AsReadOnly(before);
        AfterCollapseBottomCells = Array.AsReadOnly(after);
        ClearedRowsBeforeCollapse = Array.AsReadOnly(clearedRows);
        GarbageRowsAdded = garbageRowsAdded;
    }

    internal TetrominoKind Piece { get; }

    internal int OrientationIndex { get; }

    internal int OriginX { get; }

    internal int OriginY { get; }

    internal IReadOnlyList<VisualPlacementCell> PlacedCells { get; }

    internal IReadOnlyList<CellKind> BeforeBottomCells { get; }

    internal IReadOnlyList<CellKind> AfterCollapseBottomCells { get; }

    internal IReadOnlyList<int> ClearedRowsBeforeCollapse { get; }

    internal int GarbageRowsAdded { get; }
}

/// <summary>
/// Canonicalizes visual placement hypotheses without using enumeration order.
/// A fixed exact before board, clear-row set and post board normally determine
/// one legal four-cell placement, but keeping this boundary explicit prevents
/// future colour-tolerant recognizers from silently selecting the first of
/// several hypotheses that share a post board.
/// </summary>
internal static class VisualPlacementProvenanceGrouping
{
    private const int BoardWidth = 10;

    internal static IReadOnlyList<VisualPlacementProvenance>
        CanonicalizeSamePostCandidates(
            IEnumerable<VisualPlacementProvenance> candidates)
    {
        ArgumentNullException.ThrowIfNull(candidates);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var unique = new List<VisualPlacementProvenance>();
        foreach (var candidate in candidates)
        {
            ArgumentNullException.ThrowIfNull(candidate);
            if (seen.Add(CreateCanonicalKey(candidate)))
            {
                unique.Add(candidate);
            }
        }

        return unique.Count == 0
            ? Array.Empty<VisualPlacementProvenance>()
            : Array.AsReadOnly(unique.ToArray());
    }

    private static string CreateCanonicalKey(VisualPlacementProvenance candidate)
    {
        var length = 1 +
                     candidate.PlacedCells.Count + 1 +
                     candidate.ClearedRowsBeforeCollapse.Count + 1 +
                     candidate.AfterCollapseBottomCells.Count;
        return string.Create(
            length,
            candidate,
            static (characters, value) =>
            {
                var offset = 0;
                characters[offset++] = (char)((int)value.Piece + 1);
                foreach (var point in value.PlacedCells)
                {
                    characters[offset++] = (char)(
                        (point.Y * BoardWidth) + point.X + 1);
                }

                characters[offset++] = char.MaxValue;
                foreach (var row in value.ClearedRowsBeforeCollapse)
                {
                    characters[offset++] = (char)(row + 1);
                }

                characters[offset++] = (char)(char.MaxValue - 1);
                foreach (var cell in value.AfterCollapseBottomCells)
                {
                    characters[offset++] = (char)cell;
                }
            });
    }
}

internal sealed record TemporalBoardResult(
    CellKind[] Cells,
    double Confidence,
    string Mode,
    IReadOnlyList<int> ClearedRowsBeforeCollapse,
    long ParentBoardRevision,
    long BoardRevision,
    int PlacementCount,
    long ObservedAtTicks = 0,
    int GarbageRowsAdded = 0)
{
    private IReadOnlyList<VisualPlacementProvenance> _placementCandidates =
        Array.Empty<VisualPlacementProvenance>();

    internal IReadOnlyList<VisualPlacementProvenance> PlacementCandidates
    {
        get => _placementCandidates;
        init => _placementCandidates = value is null || value.Count == 0
            ? Array.Empty<VisualPlacementProvenance>()
            : Array.AsReadOnly(value.ToArray());
    }

    /// <summary>
    /// Gets the current piece only when this raw frame proved a complete
    /// active/ghost pair against the published structural board.
    /// </summary>
    internal TetrominoKind CurrentPieceKind { get; init; } = TetrominoKind.Unknown;
}
