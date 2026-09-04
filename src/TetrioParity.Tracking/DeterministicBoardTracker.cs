using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using GameplayKickOffset = TetrioParity.Core.Gameplay.KickOffset;
using GameplayMovementRuleProfile = TetrioParity.Core.Gameplay.MovementRuleProfile;
using GameplayRotationKickEvidence = TetrioParity.Core.Gameplay.RotationKickEvidence;
using GameplayRotationState = TetrioParity.Core.Gameplay.RotationState;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;
using SpinEvidence = TetrioParity.Core.ParityTracking.SpinEvidence;

namespace TetrioParity.Tracking;

/// <summary>
/// Updates a locked 10x40 board from accepted NEXT observations and logical input events.
/// Out-of-order observations are ignored by source timestamp. Key-down auto-repeat is
/// supported; held-key DAS/ARR, gravity and lock delay require a visual board resync.
/// </summary>
public sealed class DeterministicBoardTracker
{
    private readonly IRotationKickProvider _kickProvider;
    private readonly GameplayKickProviderAdapter? _gameplayKickProvider;
    private readonly CellKind[] _board = new CellKind[BoardSnapshot.StandardWidth * BoardSnapshot.StandardHeight];
    private readonly List<CellKind> _queue = [];

    private ActivePiece? _active;
    private CellKind? _held;
    private bool _holdContainsUnknown = true;
    private bool _holdSlotDefinitelyOccupied;
    private bool _holdAvailabilityKnown;
    private bool _holdAvailable;
    private bool _hasAuthoritativeBoard;
    private bool _awaitingQueueRefresh;
    private TrackerRecoveryProvenance _recoveryProvenance;
    private bool _unknownHoldPending;
    private bool _unknownHoldPendingPoseChanged;
    private bool _awaitingVisualCurrentAfterUnknownHeldSwap;
    private bool _lastSuccessfulActionWasRotation;
    private RotationState? _lastRotationFrom;
    private CoreGridPoint? _lastRotationEndOrigin;
    private int? _lastRotationKickIndex;
    private GameplayKickOffset? _lastRotationKickOffset;
    private GameplayRotationKickEvidence? _lastRotationKickEvidence;
    private InputSignal? _lastInput;
    private LockResult? _lastLock;
    private long _revision;
    private long _timestamp;
    private long _pieceFlowSessionId;
    private long _nextQueueEpoch;
    private long _nextObservationNotBeforeTicks = long.MinValue;
    private long _lastNextObservedAtTicks = long.MinValue;
    private CellKind? _currentKindWithoutPose;
    private CurrentPieceEvidence? _visualCurrentPiece;
    private long _currentPieceEvidenceNotBeforeTicks = long.MinValue;
    private long _visualCurrentObservedAtTicks = long.MinValue;
    private TrackerSyncState _syncState = TrackerSyncState.AwaitingBoardSeed;

    public DeterministicBoardTracker(
        IRotationKickProvider? kickProvider = null,
        GameplayMovementRuleProfile? movementRules = null)
    {
        if (kickProvider is not null && movementRules is not null)
        {
            throw new ArgumentException(
                "Specify either a legacy kick provider or a gameplay movement profile, not both.");
        }

        if (kickProvider is not null)
        {
            _kickProvider = kickProvider;
            return;
        }

        _gameplayKickProvider = new GameplayKickProviderAdapter(
            movementRules ?? GameplayMovementRuleProfile.TetrioSrsPlus);
        _kickProvider = _gameplayKickProvider;
    }

    public BoardTrackerSnapshot Snapshot => CreateSnapshot();

    public TrackingUpdate ResetForRetry(InputSignal signal)
    {
        ArgumentNullException.ThrowIfNull(signal);
        if (signal.Action != GameAction.Retry || signal.Transition != KeyTransition.Down)
        {
            throw new ArgumentException("A Retry key-down signal is required.", nameof(signal));
        }

        _lastInput = signal;
        _timestamp = signal.TimestampTicks;
        ResetStateForRetry();
        return Update(
            TrackingEventKind.Retried,
            "Board, hold, active piece and NEXT synchronization were hard-reset.");
    }

    public TrackingUpdate ApplyNext(NextObservation observation)
    {
        ArgumentNullException.ThrowIfNull(observation);
        var nextFreshnessBoundary = Math.Max(
            _nextObservationNotBeforeTicks,
            _lastNextObservedAtTicks);
        if (observation.TimestampTicks < nextFreshnessBoundary)
        {
            return Update(
                TrackingEventKind.Ignored,
                "Stale NEXT observation was ignored.",
                incrementRevision: false);
        }

        var incoming = ValidateQueue(observation.Pieces);
        if (_pieceFlowSessionId > 0 &&
            observation.SessionId > 0 &&
            observation.SessionId != _pieceFlowSessionId)
        {
            return Update(
                TrackingEventKind.Ignored,
                "NEXT belongs to a different vision session; Retry/reset is required.",
                incrementRevision: false);
        }

        if (_nextQueueEpoch > 0 &&
            observation.QueueEpoch > 0 &&
            observation.QueueEpoch < _nextQueueEpoch)
        {
            return Update(
                TrackingEventKind.Ignored,
                "Stale NEXT queue epoch was ignored.",
                incrementRevision: false);
        }

        var queueEpochChanged =
            _nextQueueEpoch > 0 &&
            observation.QueueEpoch > 0 &&
            observation.QueueEpoch != _nextQueueEpoch;
        _timestamp = Math.Max(_timestamp, observation.TimestampTicks);
        _lastNextObservedAtTicks = observation.TimestampTicks;
        if (observation.SessionId > 0)
        {
            _pieceFlowSessionId = observation.SessionId;
        }

        if (observation.QueueEpoch > 0)
        {
            _nextQueueEpoch = observation.QueueEpoch;
        }

        if (queueEpochChanged)
        {
            // CURRENT evidence is scoped to the exact queue epoch. Even if the
            // five visible kinds happen to repeat, a new epoch can represent
            // intervening locks and must invalidate the old visual proof.
            InvalidateVisualCurrent(observation.TimestampTicks);
        }

        if (_awaitingQueueRefresh)
        {
            if (!StartsWith(incoming, _queue))
            {
                _recoveryProvenance = TrackerRecoveryProvenance.None;
                _hasAuthoritativeBoard = false;
                _syncState = TrackerSyncState.Recovering;
                InvalidateVisualCurrent(observation.TimestampTicks);
                _currentKindWithoutPose = null;
                return Update(TrackingEventKind.Desynchronized, "NEXT refresh did not match the internally consumed queue.");
            }

            ReplaceQueue(incoming);
            _awaitingQueueRefresh = false;
            SetBestSyncState();
            return Update(TrackingEventKind.QueueObserved, "NEXT queue refresh matched the predicted promotion.");
        }

        if (_queue.Count == 0)
        {
            _queue.AddRange(incoming);
            if (!_holdContainsUnknown && _held is null)
            {
                _holdAvailabilityKnown = true;
                _holdAvailable = true;
            }

            _syncState = _hasAuthoritativeBoard
                ? TrackerSyncState.AwaitingNextShift
                : TrackerSyncState.AwaitingBoardSeed;
            return Update(TrackingEventKind.QueueObserved, "Initial NEXT queue accepted; active piece remains unknown.");
        }

        if (_active is null)
        {
            if (!IsSingleShift(_queue, incoming))
            {
                if (_queue.SequenceEqual(incoming))
                {
                    return Update(TrackingEventKind.None, "NEXT queue is unchanged.", incrementRevision: false);
                }

                // Once a proven-empty unknown-current HOLD is followed by an
                // unexpected queue transition, its one-shift attribution is no
                // longer safe. A later apparently valid shift must not revive
                // the pre-transition board as authoritative.
                if (_unknownHoldPending)
                {
                    _unknownHoldPending = false;
                    _unknownHoldPendingPoseChanged = false;
                    _hasAuthoritativeBoard = false;
                }

                _recoveryProvenance = TrackerRecoveryProvenance.None;
                _syncState = TrackerSyncState.Recovering;
                InvalidateVisualCurrent(observation.TimestampTicks);
                _currentKindWithoutPose = null;
                return Update(TrackingEventKind.Desynchronized, "NEXT changed without the expected one-piece shift.");
            }

            var promoted = _queue[0];
            var holdReplacementPoseIsUnknown =
                _unknownHoldPending && _unknownHoldPendingPoseChanged;
            var lockIsOnlyExplanation =
                _holdSlotDefinitelyOccupied ||
                (_holdAvailabilityKnown && !_holdAvailable);
            ReplaceQueue(incoming);
            InvalidateVisualCurrent(observation.TimestampTicks);
            if (holdReplacementPoseIsUnknown)
            {
                _currentKindWithoutPose = promoted;
                _active = null;
            }
            else
            {
                _active = Spawn(promoted);
            }

            ResetSpinAction();
            _holdAvailable = !_unknownHoldPending;
            _awaitingQueueRefresh = false;
            if (_unknownHoldPending)
            {
                _unknownHoldPending = false;
                _unknownHoldPendingPoseChanged = false;
                SetBestSyncState();
                return Update(
                    TrackingEventKind.Synchronized,
                    holdReplacementPoseIsUnknown
                        ? "First NEXT shift proved CURRENT after an unknown-piece hold; intervening movement left its pose unknown."
                        : "First NEXT shift followed the observed unknown-piece hold; the locked board remains authoritative.");
            }

            _recoveryProvenance = lockIsOnlyExplanation
                ? TrackerRecoveryProvenance.BoardResyncAfterProvenLockShift
                : TrackerRecoveryProvenance.BoardResyncAfterUnattributedCurrentShift;
            if (lockIsOnlyExplanation)
            {
                _holdAvailabilityKnown = true;
                _holdAvailable = true;
            }
            else
            {
                _holdContainsUnknown = true;
                _holdSlotDefinitelyOccupied = false;
                _holdAvailabilityKnown = false;
                _holdAvailable = false;
            }
            _hasAuthoritativeBoard = false;
            _syncState = TrackerSyncState.Recovering;
            return Update(
                TrackingEventKind.Synchronized,
                lockIsOnlyExplanation
                    ? "NEXT shift proved a lock and CURRENT; resync the locked board after the pose-free predecessor."
                    : "First NEXT shift identified CURRENT; resync the locked board after the unknown predecessor.");
        }

        if (_queue.SequenceEqual(incoming))
        {
            return Update(TrackingEventKind.None, "NEXT queue is unchanged.", incrementRevision: false);
        }

        if (IsSingleShift(_queue, incoming))
        {
            // A one-entry visual NEXT shift proves the newly promoted CURRENT
            // even when the Hard Drop/lock callback was missed. Do not claim the
            // locked board yet: the following visual commit must still re-seed
            // it before inputs/search resume as authoritative.
            var promoted = _queue[0];
            var lockIsOnlyExplanation =
                _holdSlotDefinitelyOccupied ||
                (_holdAvailabilityKnown && !_holdAvailable);
            ReplaceQueue(incoming);
            InvalidateVisualCurrent(observation.TimestampTicks);
            _active = Spawn(promoted);
            ResetSpinAction();
            _recoveryProvenance = lockIsOnlyExplanation
                ? TrackerRecoveryProvenance.BoardResyncAfterProvenLockShift
                : TrackerRecoveryProvenance.BoardResyncAfterUnattributedCurrentShift;
            if (lockIsOnlyExplanation)
            {
                _holdAvailabilityKnown = true;
                _holdAvailable = true;
            }
            else
            {
                // The same NEXT shift could be an empty HOLD. CURRENT is still
                // the promoted queue head, but HOLD contents/availability are
                // unknown and must not enable an empty-hold search branch.
                _held = null;
                _holdContainsUnknown = true;
                _holdSlotDefinitelyOccupied = false;
                _holdAvailabilityKnown = false;
                _holdAvailable = false;
            }

            _awaitingQueueRefresh = false;
            _hasAuthoritativeBoard = false;
            _syncState = TrackerSyncState.Recovering;
            return Update(
                TrackingEventKind.Synchronized,
                "A single visual NEXT shift proved CURRENT; the locked board still requires visual resync.");
        }

        _recoveryProvenance = TrackerRecoveryProvenance.None;
        _syncState = TrackerSyncState.Recovering;
        InvalidateVisualCurrent(observation.TimestampTicks);
        _currentKindWithoutPose = null;
        return Update(TrackingEventKind.Desynchronized, "Unexpected NEXT transition; board recognition resync is required.");
    }

    /// <summary>
    /// Reconciles CURRENT from an exact rendered active/ghost pair. The visual
    /// proof supplies a kind only; it never fabricates an input pose. Evidence
    /// from another session, queue epoch, or an older frame is ignored.
    /// </summary>
    public TrackingUpdate ApplyCurrentPieceEvidence(BoardObservation observation)
    {
        ArgumentNullException.ThrowIfNull(observation);
        var evidence = observation.CurrentPieceEvidence;
        if (evidence is null)
        {
            return Update(
                TrackingEventKind.None,
                "Board observation contains no CURRENT evidence.",
                incrementRevision: false);
        }

        if (!TetrominoGeometry.IsTetromino(evidence.Piece) ||
            evidence.Source != CurrentPieceEvidenceSource.RenderedActiveGhostPair ||
            !double.IsFinite(evidence.Confidence) ||
            evidence.Confidence is < 0.90 or > 1.0)
        {
            return Update(
                TrackingEventKind.Ignored,
                "CURRENT evidence is unsupported or below the exact-pair confidence threshold.",
                incrementRevision: false);
        }

        var currentFreshnessBoundary = Math.Max(
            _currentPieceEvidenceNotBeforeTicks,
            _visualCurrentObservedAtTicks);
        if (observation.TimestampTicks < currentFreshnessBoundary ||
            (_pieceFlowSessionId > 0 &&
             observation.SessionId != _pieceFlowSessionId) ||
            (_nextQueueEpoch > 0 &&
             observation.QueueEpoch != _nextQueueEpoch))
        {
            return Update(
                TrackingEventKind.Ignored,
                "Stale or foreign CURRENT evidence was ignored.",
                incrementRevision: false);
        }

        if (_pieceFlowSessionId == 0 && observation.SessionId > 0)
        {
            _pieceFlowSessionId = observation.SessionId;
        }

        if (_nextQueueEpoch == 0 && observation.QueueEpoch > 0)
        {
            _nextQueueEpoch = observation.QueueEpoch;
        }

        var wasRecovering = _syncState == TrackerSyncState.Recovering;
        _timestamp = Math.Max(_timestamp, observation.TimestampTicks);
        _currentKindWithoutPose = null;
        _visualCurrentPiece = evidence;
        _visualCurrentObservedAtTicks = observation.TimestampTicks;
        var conflictsWithTrackedPose =
            _active is not null && _active.Kind != evidence.Piece;
        if (conflictsWithTrackedPose)
        {
            // The visual kind is exact, but its pose was intentionally not
            // transported. Discard the contradictory simulated pose and retain
            // only the proven kind until the next queue promotion.
            _active = null;
            ResetSpinAction();
            _recoveryProvenance = TrackerRecoveryProvenance.None;
            _syncState = TrackerSyncState.Recovering;
        }
        else if (_awaitingVisualCurrentAfterUnknownHeldSwap &&
                 _hasAuthoritativeBoard &&
                 _recoveryProvenance == TrackerRecoveryProvenance.None)
        {
            // The board and queue never changed during an occupied HOLD. Only
            // the swapped-in kind was unknown; exact visual evidence resolves
            // that narrow condition without inventing a pose.
            _awaitingVisualCurrentAfterUnknownHeldSwap = false;
            SetBestSyncState();
        }
        else if (!wasRecovering)
        {
            SetBestSyncState();
        }
        return Update(
            TrackingEventKind.CurrentPieceObserved,
            $"CURRENT {evidence.Piece} confirmed by an exact rendered active/ghost pair.");
    }

    public TrackingUpdate ApplyInput(InputSignal signal)
    {
        ArgumentNullException.ThrowIfNull(signal);
        if (signal.TimestampTicks < _timestamp)
        {
            return Update(
                TrackingEventKind.Ignored,
                "Stale input signal was ignored.",
                incrementRevision: false);
        }

        _lastInput = signal;
        _timestamp = signal.TimestampTicks;

        if (signal.Transition == KeyTransition.Up)
        {
            return Update(TrackingEventKind.Ignored, "Key-up records state only; it does not move the piece.");
        }

        if (signal.Action == GameAction.Retry)
        {
            return ResetForRetry(signal);
        }

        if (signal.Transition == KeyTransition.Down &&
            signal.Action is GameAction.HardDrop or GameAction.Hold)
        {
            AdvanceNextObservationBoundary(signal.TimestampTicks);
        }

        if (!_hasAuthoritativeBoard)
        {
            // Board recovery invalidates the pose, but it does not invalidate
            // piece identity. CURRENT is advanced from accepted Hard Drop/HOLD
            // inputs and the already-confirmed NEXT lineage, never from moving
            // active-piece pixels.
            _currentKindWithoutPose ??= _active?.Kind;
            _active = null;
            ResetSpinAction();
            if (signal.Action == GameAction.HardDrop)
            {
                return AdvanceCurrentWithoutBoard();
            }

            if (signal.Action == GameAction.Hold)
            {
                return HoldWithoutPose();
            }

            _syncState = TrackerSyncState.Recovering;
            return Update(
                TrackingEventKind.Ignored,
                "Locked board is awaiting visual reseed; board-dependent input was not simulated.");
        }

        if (_active is null)
        {
            if (_unknownHoldPending &&
                signal.Action is GameAction.MoveLeft or
                    GameAction.MoveRight or
                    GameAction.SoftDrop or
                    GameAction.RotateClockwise or
                    GameAction.RotateCounterClockwise or
                    GameAction.Rotate180)
            {
                _unknownHoldPendingPoseChanged = true;
            }

            if (signal.Action == GameAction.Hold)
            {
                return HoldWithoutPose();
            }

            if (signal.Action == GameAction.HardDrop &&
                signal.Transition == KeyTransition.Down)
            {
                return AdvanceCurrentWithoutBoard();
            }

            return Update(
                TrackingEventKind.Ignored,
                "Active piece is unknown; wait for the first NEXT shift and resync the board.");
        }

        return signal.Action switch
        {
            GameAction.MoveLeft => Move(-1, 0, "left"),
            GameAction.MoveRight => Move(1, 0, "right"),
            GameAction.SoftDrop => Move(0, -1, "soft drop"),
            GameAction.HardDrop => HardDropAndLock(),
            GameAction.RotateClockwise => Rotate(1),
            GameAction.RotateCounterClockwise => Rotate(-1),
            GameAction.Rotate180 => Rotate(2),
            GameAction.Hold => Hold(),
            _ => Update(TrackingEventKind.Ignored, $"Unsupported action {signal.Action}."),
        };
    }

    /// <summary>
    /// Marks the locked board as non-authoritative while visual history is
    /// re-seeded. Piece flow is retained only for an independently proven
    /// board-only gap; no input may be simulated against the old cells.
    /// </summary>
    public TrackingUpdate BeginBoardRecovery(
        long timestampTicks,
        bool resetPieceFlow)
    {
        _timestamp = Math.Max(_timestamp, timestampTicks);
        _hasAuthoritativeBoard = false;
        _lastLock = null;
        if (resetPieceFlow)
        {
            ResetPieceFlowToUnknown(_timestamp);
            _recoveryProvenance = TrackerRecoveryProvenance.None;
        }
        else if (_active is { } active)
        {
            _currentKindWithoutPose = active.Kind;
            _active = null;
            ResetSpinAction();
        }

        _syncState = TrackerSyncState.Recovering;
        return Update(
            TrackingEventKind.Desynchronized,
            resetPieceFlow
                ? "Visual board history was lost; board and piece flow await a fresh seed."
                : "Visual board history was lost after a proven lock shift; piece flow is retained while board input simulation is suspended.");
    }

    public TrackingUpdate SeedBoard(
        BoardSnapshot board,
        long timestampTicks = 0,
        BoardResyncOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(board);
        if (board.Width != BoardSnapshot.StandardWidth || board.Height != BoardSnapshot.StandardHeight)
        {
            throw new ArgumentException("Tracking requires a 10x40 board.", nameof(board));
        }

        if (timestampTicks < _timestamp)
        {
            return Update(
                TrackingEventKind.Ignored,
                "Stale board observation was ignored.",
                incrementRevision: false);
        }

        options ??= new BoardResyncOptions();
        for (var y = 0; y < board.Height; y++)
        {
            for (var x = 0; x < board.Width; x++)
            {
                _board[Index(x, y)] = board[x, y];
            }
        }

        _timestamp = timestampTicks;
        _hasAuthoritativeBoard = true;
        _recoveryProvenance = TrackerRecoveryProvenance.None;
        _lastLock = null;

        if (options.ResetPieceFlow)
        {
            ResetPieceFlowToUnknown(timestampTicks);
        }
        else if (!options.PreserveActivePiece || (_active is not null && Collides(_active)))
        {
            _active = null;
            InvalidateVisualCurrent(timestampTicks);
            _currentKindWithoutPose = null;
            ResetSpinAction();
        }

        SetBestSyncState();
        return Update(TrackingEventKind.BoardResynced, "Authoritative 10x40 locked board accepted.");
    }

    public TrackingUpdate ForceLock(long timestampTicks = 0)
    {
        _timestamp = Math.Max(_timestamp, timestampTicks);
        AdvanceNextObservationBoundary(_timestamp);
        if (_active is null)
        {
            InvalidateVisualCurrent(_timestamp);
            _currentKindWithoutPose = null;
            _unknownHoldPending = false;
            _unknownHoldPendingPoseChanged = false;
            return Update(TrackingEventKind.Ignored, "No active piece is available to lock.");
        }

        return LockActive();
    }

    private TrackingUpdate Move(int deltaX, int deltaY, string label)
    {
        var candidate = _active! with
        {
            OriginX = _active.OriginX + deltaX,
            OriginY = _active.OriginY + deltaY,
        };

        if (Collides(candidate))
        {
            return Update(TrackingEventKind.Ignored, $"Blocked {label} input.");
        }

        _active = candidate;
        ResetSpinAction();
        return Update(TrackingEventKind.Moved, $"Applied {label} input.");
    }

    private TrackingUpdate Rotate(int turns)
    {
        var from = _active!.Rotation;
        var to = (RotationState)(((int)from + turns + 4) % 4);
        var kicks = _kickProvider.GetKicks(_active.Kind, from, to);
        for (var kickIndex = 0; kickIndex < kicks.Count; kickIndex++)
        {
            var kick = kicks[kickIndex];
            var candidate = _active with
            {
                Rotation = to,
                OriginX = _active.OriginX + kick.X,
                OriginY = _active.OriginY + kick.Y,
            };

            if (!Collides(candidate))
            {
                _active = candidate;
                _lastSuccessfulActionWasRotation = true;
                _lastRotationFrom = from;
                _lastRotationEndOrigin = new CoreGridPoint(
                    candidate.OriginX,
                    candidate.OriginY);
                _lastRotationKickIndex = kickIndex;
                _lastRotationKickOffset = new GameplayKickOffset(kick.X, kick.Y);
                _lastRotationKickEvidence = _gameplayKickProvider?
                    .GetEvidence(_active.Kind, from, to, kickIndex);
                return Update(TrackingEventKind.Rotated, $"Rotation {from}->{to} used kick ({kick.X},{kick.Y}).");
            }
        }

        return Update(TrackingEventKind.Ignored, $"Rotation {from}->{to} was blocked.");
    }

    private TrackingUpdate HardDropAndLock()
    {
        while (true)
        {
            var candidate = _active! with { OriginY = _active.OriginY - 1 };
            if (Collides(candidate))
            {
                break;
            }

            _active = candidate;
        }

        return LockActive();
    }

    private TrackingUpdate LockActive()
    {
        InvalidateVisualCurrent(_timestamp);
        _currentKindWithoutPose = null;
        var locked = _active!;
        var cells = GetAbsoluteCells(locked);
        foreach (var cell in cells)
        {
            _board[Index(cell.X, cell.Y)] = locked.Kind;
        }

        var clearedRows = ClearFullRows();
        var spinEvidence = locked.Kind == CellKind.T
            ? new SpinEvidence
            {
                LastSuccessfulActionWasRotation =
                    _lastSuccessfulActionWasRotation,
                FinalRotationQuarterTurns = (int)locked.Rotation,
                FinalOrigin = new CoreGridPoint(locked.OriginX, locked.OriginY),
                FromRotationQuarterTurns = _lastRotationFrom is { } from
                    ? (int)from
                    : null,
                RotationEndOrigin = _lastRotationEndOrigin,
                KickIndex = _lastRotationKickIndex,
                RotationKickOffset = _lastRotationKickOffset,
                DirectExcludedKickIndex =
                    _lastRotationKickEvidence?.DirectExcludedIndex,
                MovementRuleProfileId =
                    _lastRotationKickEvidence?.MovementProfileId,
                FinalRotationKick = _lastRotationKickEvidence,
            }
            : null;
        _lastLock = new LockResult(
            locked.Kind,
            cells,
            clearedRows,
            spinEvidence);
        PromoteNextPiece();
        var kind = clearedRows.Count == 0 ? TrackingEventKind.Locked : TrackingEventKind.LinesCleared;
        return Update(kind, clearedRows.Count == 0
            ? $"Locked {locked.Kind}."
            : $"Locked {locked.Kind} and cleared rows {string.Join(",", clearedRows)}.");
    }

    private TrackingUpdate Hold()
    {
        if (!_holdAvailable)
        {
            return Update(TrackingEventKind.Ignored, "Hold was already used for this active piece.");
        }

        InvalidateVisualCurrent(_timestamp);
        _currentKindWithoutPose = null;
        ResetSpinAction();
        var outgoing = _active!.Kind;
        if (_holdContainsUnknown)
        {
            _active = null;
            _held = outgoing;
            _holdContainsUnknown = false;
            _holdSlotDefinitelyOccupied = true;
            _holdAvailabilityKnown = true;
            _holdAvailable = false;
            _awaitingVisualCurrentAfterUnknownHeldSwap = true;
            _syncState = TrackerSyncState.Recovering;
            return Update(TrackingEventKind.Desynchronized, "Unknown held piece was swapped in; NEXT/board resync is required.");
        }

        if (_held is { } held)
        {
            _held = outgoing;
            _holdSlotDefinitelyOccupied = true;
            _active = Spawn(held);
        }
        else
        {
            _held = outgoing;
            _holdSlotDefinitelyOccupied = true;
            if (!TryConsumeQueueForSpawn(out var promoted))
            {
                _active = null;
                _syncState = TrackerSyncState.Recovering;
                return Update(TrackingEventKind.Desynchronized, "Empty hold consumed a piece but NEXT was unavailable.");
            }

            _active = promoted;
        }

        _holdAvailable = false;
        _holdAvailabilityKnown = true;
        return Update(TrackingEventKind.Held, $"Held {outgoing}.");
    }

    private TrackingUpdate HoldWithoutPose()
    {
        if (_holdAvailabilityKnown && !_holdAvailable)
        {
            return Update(TrackingEventKind.Ignored, "Hold was already used for this CURRENT.");
        }

        ResetSpinAction();
        _unknownHoldPending = false;
        _unknownHoldPendingPoseChanged = false;
        var outgoing = _currentKindWithoutPose;

        if (_holdContainsUnknown)
        {
            _unknownHoldPending = _currentKindWithoutPose is null && _queue.Count > 0;
            _held = outgoing;
            _holdContainsUnknown = outgoing is null;
            _holdSlotDefinitelyOccupied = true;
            _currentKindWithoutPose = null;
            _holdAvailabilityKnown = true;
            _holdAvailable = false;
            _syncState = TrackerSyncState.Recovering;
            return Update(
                TrackingEventKind.Held,
                "An unknown occupied HOLD was swapped in; CURRENT will be recovered by the next lock/NEXT promotion.");
        }

        if (_held is { } held)
        {
            _held = outgoing;
            _holdContainsUnknown = outgoing is null;
            _holdSlotDefinitelyOccupied = true;
            _currentKindWithoutPose = held;
        }
        else
        {
            _held = outgoing;
            _holdContainsUnknown = outgoing is null;
            _holdSlotDefinitelyOccupied = true;
            if (!TryConsumeQueueKind(out var promoted))
            {
                _currentKindWithoutPose = null;
                _syncState = TrackerSyncState.Recovering;
                return Update(
                    TrackingEventKind.Desynchronized,
                    "Empty HOLD consumed CURRENT but NEXT was unavailable.");
            }

            _currentKindWithoutPose = promoted;
        }

        _holdAvailabilityKnown = true;
        _holdAvailable = false;
        SetBestSyncState();
        return Update(
            TrackingEventKind.Held,
            outgoing is { } known
                ? $"Held {known}; CURRENT advanced without visual active-piece recognition."
                : "HOLD advanced CURRENT from deterministic HOLD/NEXT state.");
    }

    private TrackingUpdate AdvanceCurrentWithoutBoard()
    {
        // The locked cells cannot be predicted without a pose, but the next
        // CURRENT kind is exactly NEXT[0]. Keep that independent lineage alive
        // while the visual board is reseeded.
        _lastLock = null;
        _unknownHoldPending = false;
        _unknownHoldPendingPoseChanged = false;
        _awaitingVisualCurrentAfterUnknownHeldSwap = false;
        ResetSpinAction();
        if (!TryConsumeQueueKind(out var promoted))
        {
            _currentKindWithoutPose = null;
            _recoveryProvenance = TrackerRecoveryProvenance.None;
            _syncState = TrackerSyncState.Recovering;
            return Update(
                TrackingEventKind.Ignored,
                "Hard Drop occurred while board pose and NEXT were unavailable; CURRENT remains unknown.");
        }

        _currentKindWithoutPose = promoted;
        _hasAuthoritativeBoard = false;
        _recoveryProvenance = TrackerRecoveryProvenance.BoardResyncAfterProvenLockShift;
        _holdAvailabilityKnown = true;
        _holdAvailable = true;
        _syncState = TrackerSyncState.Recovering;
        return Update(
            TrackingEventKind.Synchronized,
            $"Hard Drop advanced CURRENT to {promoted} from NEXT while the locked board awaits visual reseed.");
    }

    private void PromoteNextPiece()
    {
        if (!TryConsumeQueueForSpawn(out var promoted))
        {
            _active = null;
            _syncState = TrackerSyncState.Recovering;
            return;
        }

        _active = promoted;
        _holdAvailable = true;
        _holdAvailabilityKnown = true;
        SetBestSyncState();
    }

    private bool TryConsumeQueueForSpawn(out ActivePiece? promoted)
    {
        ResetSpinAction();
        if (_queue.Count == 0)
        {
            promoted = null;
            return false;
        }

        promoted = Spawn(_queue[0]);
        _queue.RemoveAt(0);
        _awaitingQueueRefresh = true;
        if (Collides(promoted))
        {
            promoted = null;
            return false;
        }

        return true;
    }

    private bool TryConsumeQueueKind(out CellKind promoted)
    {
        if (_queue.Count == 0)
        {
            promoted = CellKind.Empty;
            return false;
        }

        promoted = _queue[0];
        _queue.RemoveAt(0);
        _awaitingQueueRefresh = true;
        return true;
    }

    private List<int> ClearFullRows()
    {
        var cleared = new List<int>();
        var targetY = 0;
        for (var sourceY = 0; sourceY < BoardSnapshot.StandardHeight; sourceY++)
        {
            var full = true;
            for (var x = 0; x < BoardSnapshot.StandardWidth; x++)
            {
                full &= _board[Index(x, sourceY)] != CellKind.Empty;
            }

            if (full)
            {
                cleared.Add(sourceY);
                continue;
            }

            if (targetY != sourceY)
            {
                for (var x = 0; x < BoardSnapshot.StandardWidth; x++)
                {
                    _board[Index(x, targetY)] = _board[Index(x, sourceY)];
                }
            }

            targetY++;
        }

        for (var y = targetY; y < BoardSnapshot.StandardHeight; y++)
        {
            for (var x = 0; x < BoardSnapshot.StandardWidth; x++)
            {
                _board[Index(x, y)] = CellKind.Empty;
            }
        }

        return cleared;
    }

    private bool Collides(ActivePiece piece)
    {
        foreach (var cell in GetAbsoluteCells(piece))
        {
            if (cell.X < 0 || cell.X >= BoardSnapshot.StandardWidth ||
                cell.Y < 0 || cell.Y >= BoardSnapshot.StandardHeight ||
                _board[Index(cell.X, cell.Y)] != CellKind.Empty)
            {
                return true;
            }
        }

        return false;
    }

    private static GridPoint[] GetAbsoluteCells(ActivePiece piece) =>
        TetrominoGeometry.GetLocalCells(piece.Kind, piece.Rotation)
            .Select(point => new GridPoint(point.X + piece.OriginX, point.Y + piece.OriginY))
            .ToArray();

    private static ActivePiece Spawn(CellKind kind) =>
        new(kind, RotationState.Spawn, TetrominoGeometry.SpawnX, TetrominoGeometry.SpawnY);

    private static CellKind[] ValidateQueue(IReadOnlyList<CellKind> pieces)
    {
        ArgumentNullException.ThrowIfNull(pieces);
        if (pieces.Count == 0)
        {
            throw new ArgumentException("NEXT observation must contain at least one piece.", nameof(pieces));
        }

        var result = pieces.ToArray();
        if (result.Any(piece => !TetrominoGeometry.IsTetromino(piece)))
        {
            throw new ArgumentException("NEXT observation contains a non-tetromino cell kind.", nameof(pieces));
        }

        return result;
    }

    private static bool IsSingleShift(IReadOnlyList<CellKind> previous, IReadOnlyList<CellKind> incoming)
    {
        if (previous.Count != incoming.Count || previous.Count < 2)
        {
            return false;
        }

        for (var index = 1; index < previous.Count; index++)
        {
            if (previous[index] != incoming[index - 1])
            {
                return false;
            }
        }

        return true;
    }

    private static bool StartsWith(IReadOnlyList<CellKind> incoming, IReadOnlyList<CellKind> expectedPrefix)
    {
        if (incoming.Count < expectedPrefix.Count)
        {
            return false;
        }

        for (var index = 0; index < expectedPrefix.Count; index++)
        {
            if (incoming[index] != expectedPrefix[index])
            {
                return false;
            }
        }

        return true;
    }

    private void ReplaceQueue(IEnumerable<CellKind> pieces)
    {
        _queue.Clear();
        _queue.AddRange(pieces);
    }

    private void ResetStateForRetry()
    {
        Array.Clear(_board);
        _queue.Clear();
        _active = null;
        _currentKindWithoutPose = null;
        _visualCurrentPiece = null;
        _visualCurrentObservedAtTicks = long.MinValue;
        _currentPieceEvidenceNotBeforeTicks = _timestamp;
        _held = null;
        _holdContainsUnknown = false;
        _holdSlotDefinitelyOccupied = false;
        _holdAvailabilityKnown = false;
        _holdAvailable = false;
        _hasAuthoritativeBoard = false;
        _awaitingQueueRefresh = false;
        _recoveryProvenance = TrackerRecoveryProvenance.None;
        _unknownHoldPending = false;
        _unknownHoldPendingPoseChanged = false;
        _awaitingVisualCurrentAfterUnknownHeldSwap = false;
        ResetSpinAction();
        _lastLock = null;
        _syncState = TrackerSyncState.AwaitingBoardSeed;
        _pieceFlowSessionId = 0;
        _nextQueueEpoch = 0;
        _lastNextObservedAtTicks = long.MinValue;
        _nextObservationNotBeforeTicks = _timestamp;
    }

    private void SetBestSyncState()
    {
        _syncState = !_hasAuthoritativeBoard ||
                     _recoveryProvenance != TrackerRecoveryProvenance.None
            ? TrackerSyncState.Recovering
            : _active is not null
                ? TrackerSyncState.Tracking
                : _queue.Count == 0
                    ? TrackerSyncState.AwaitingNextObservation
                    : TrackerSyncState.AwaitingNextShift;
    }

    private void ResetPieceFlowToUnknown(long timestampTicks)
    {
        _active = null;
        InvalidateVisualCurrent(timestampTicks);
        _currentKindWithoutPose = null;
        _held = null;
        _holdContainsUnknown = true;
        _holdSlotDefinitelyOccupied = false;
        _holdAvailabilityKnown = false;
        _holdAvailable = false;
        _queue.Clear();
        _awaitingQueueRefresh = false;
        _unknownHoldPending = false;
        _unknownHoldPendingPoseChanged = false;
        _pieceFlowSessionId = 0;
        _nextQueueEpoch = 0;
        _lastNextObservedAtTicks = long.MinValue;
        _nextObservationNotBeforeTicks = timestampTicks;
        ResetSpinAction();
    }

    private void InvalidateVisualCurrent(long notBeforeTicks)
    {
        _visualCurrentPiece = null;
        _visualCurrentObservedAtTicks = long.MinValue;
        _awaitingVisualCurrentAfterUnknownHeldSwap = false;
        _currentPieceEvidenceNotBeforeTicks = Math.Max(
            _currentPieceEvidenceNotBeforeTicks,
            notBeforeTicks);
    }

    private void AdvanceNextObservationBoundary(long notBeforeTicks)
    {
        _nextObservationNotBeforeTicks = Math.Max(
            _nextObservationNotBeforeTicks,
            notBeforeTicks);
    }

    private void ResetSpinAction()
    {
        _lastSuccessfulActionWasRotation = false;
        _lastRotationFrom = null;
        _lastRotationEndOrigin = null;
        _lastRotationKickIndex = null;
        _lastRotationKickOffset = null;
        _lastRotationKickEvidence = null;
    }

    private TrackingUpdate Update(TrackingEventKind kind, string detail, bool incrementRevision = true)
    {
        if (incrementRevision)
        {
            _revision++;
        }

        return new TrackingUpdate(kind, CreateSnapshot(), detail);
    }

    private BoardTrackerSnapshot CreateSnapshot()
    {
        ActivePieceSnapshot? active = null;
        if (_active is not null)
        {
            active = new ActivePieceSnapshot(
                _active.Kind,
                _active.Rotation,
                _active.OriginX,
                _active.OriginY,
                GetAbsoluteCells(_active));
        }

        return new BoardTrackerSnapshot(
            CreateBoardSnapshot(),
            active,
            _held,
            _holdContainsUnknown,
            _holdAvailable,
            _queue.ToArray(),
            _syncState,
            _hasAuthoritativeBoard,
            _awaitingQueueRefresh,
            _lastInput,
            _lastLock,
            _revision,
            _timestamp)
        {
            CurrentPieceKind =
                _active?.Kind ??
                _currentKindWithoutPose ??
                _visualCurrentPiece?.Piece,
            CurrentPieceIsDeterministic =
                _active is not null ||
                _currentKindWithoutPose is not null,
            RecoveryProvenance = _recoveryProvenance,
        };
    }

    private BoardSnapshot CreateBoardSnapshot()
    {
        var snapshot = new BoardSnapshot();
        for (var y = 0; y < BoardSnapshot.StandardHeight; y++)
        {
            for (var x = 0; x < BoardSnapshot.StandardWidth; x++)
            {
                var value = _board[Index(x, y)];
                if (value != CellKind.Empty)
                {
                    snapshot = snapshot.WithCell(x, y, value);
                }
            }
        }

        return snapshot;
    }

    private static int Index(int x, int y) => (y * BoardSnapshot.StandardWidth) + x;

    private sealed record ActivePiece(
        CellKind Kind,
        RotationState Rotation,
        int OriginX,
        int OriginY);

    private sealed class GameplayKickProviderAdapter : IRotationKickProvider
    {
        private readonly GameplayMovementRuleProfile _profile;

        internal GameplayKickProviderAdapter(GameplayMovementRuleProfile profile)
        {
            _profile = profile ?? throw new ArgumentNullException(nameof(profile));
        }

        public IReadOnlyList<KickOffset> GetKicks(
            CellKind piece,
            RotationState from,
            RotationState to) =>
            _profile.KickProvider
                .GetKickAttempts(
                    piece,
                    (GameplayRotationState)(int)from,
                    (GameplayRotationState)(int)to)
                .Select(static attempt =>
                    new KickOffset(attempt.Offset.X, attempt.Offset.Y))
                .ToArray();

        internal GameplayRotationKickEvidence? GetEvidence(
            CellKind piece,
            RotationState from,
            RotationState to,
            int overallAttemptIndex)
        {
            var attempts = _profile.KickProvider.GetKickAttempts(
                piece,
                (GameplayRotationState)(int)from,
                (GameplayRotationState)(int)to);
            if ((uint)overallAttemptIndex >= (uint)attempts.Count)
            {
                return null;
            }

            return new GameplayRotationKickEvidence(
                _profile.Id,
                new TetrioParity.Core.Gameplay.RotationTransition(
                    (GameplayRotationState)(int)from,
                    (GameplayRotationState)(int)to),
                attempts[overallAttemptIndex]);
        }
    }
}
