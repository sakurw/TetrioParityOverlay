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
    private bool _holdContainsUnknown;
    private bool _holdAvailable;
    private bool _hasAuthoritativeBoard;
    private bool _awaitingQueueRefresh;
    private bool _needsResyncAfterInitialShift;
    private bool _unknownHoldPending;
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
        if (observation.TimestampTicks < _timestamp)
        {
            return Update(
                TrackingEventKind.Ignored,
                "Stale NEXT observation was ignored.",
                incrementRevision: false);
        }

        var incoming = ValidateQueue(observation.Pieces);
        _timestamp = observation.TimestampTicks;

        if (_queue.Count == 0)
        {
            _queue.AddRange(incoming);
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

                _syncState = TrackerSyncState.Recovering;
                return Update(TrackingEventKind.Desynchronized, "NEXT changed without the expected one-piece shift.");
            }

            var promoted = _queue[0];
            ReplaceQueue(incoming);
            _active = Spawn(promoted);
            ResetSpinAction();
            _holdAvailable = !_unknownHoldPending;
            _awaitingQueueRefresh = false;
            if (_unknownHoldPending)
            {
                _unknownHoldPending = false;
                SetBestSyncState();
                return Update(
                    TrackingEventKind.Synchronized,
                    "First NEXT shift followed the observed unknown-piece hold; the locked board remains authoritative.");
            }

            _needsResyncAfterInitialShift = true;
            _hasAuthoritativeBoard = false;
            _syncState = TrackerSyncState.Recovering;
            return Update(
                TrackingEventKind.Synchronized,
                "First NEXT shift identified the active piece; resync the locked board after the unknown predecessor.");
        }

        if (_awaitingQueueRefresh)
        {
            if (!StartsWith(incoming, _queue))
            {
                _syncState = TrackerSyncState.Recovering;
                return Update(TrackingEventKind.Desynchronized, "NEXT refresh did not match the internally consumed queue.");
            }

            ReplaceQueue(incoming);
            _awaitingQueueRefresh = false;
            SetBestSyncState();
            return Update(TrackingEventKind.QueueObserved, "NEXT queue refresh matched the predicted promotion.");
        }

        if (_queue.SequenceEqual(incoming))
        {
            return Update(TrackingEventKind.None, "NEXT queue is unchanged.", incrementRevision: false);
        }

        _syncState = TrackerSyncState.Recovering;
        return Update(TrackingEventKind.Desynchronized, "Unexpected NEXT transition; board recognition resync is required.");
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

        if (_active is null)
        {
            if (signal.Action == GameAction.Hold && _queue.Count > 0)
            {
                _unknownHoldPending = true;
                _holdContainsUnknown = true;
                return Update(
                    TrackingEventKind.Held,
                    "Unknown active piece was held; the next NEXT shift will identify the replacement.");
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
        _needsResyncAfterInitialShift = false;
        _lastLock = null;

        if (options.ResetPieceFlow)
        {
            _active = null;
            _held = null;
            _holdContainsUnknown = false;
            _holdAvailable = false;
            _queue.Clear();
            _awaitingQueueRefresh = false;
            _unknownHoldPending = false;
            ResetSpinAction();
        }
        else if (!options.PreserveActivePiece || (_active is not null && Collides(_active)))
        {
            _active = null;
            ResetSpinAction();
        }

        SetBestSyncState();
        return Update(TrackingEventKind.BoardResynced, "Authoritative 10x40 locked board accepted.");
    }

    public TrackingUpdate ForceLock(long timestampTicks = 0)
    {
        _timestamp = timestampTicks;
        if (_active is null)
        {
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

        ResetSpinAction();
        var outgoing = _active!.Kind;
        if (_holdContainsUnknown)
        {
            _active = null;
            _held = outgoing;
            _holdContainsUnknown = false;
            _holdAvailable = false;
            _syncState = TrackerSyncState.Recovering;
            return Update(TrackingEventKind.Desynchronized, "Unknown held piece was swapped in; NEXT/board resync is required.");
        }

        if (_held is { } held)
        {
            _held = outgoing;
            _active = Spawn(held);
        }
        else
        {
            _held = outgoing;
            if (!TryConsumeQueueForSpawn(out var promoted))
            {
                _active = null;
                _syncState = TrackerSyncState.Recovering;
                return Update(TrackingEventKind.Desynchronized, "Empty hold consumed a piece but NEXT was unavailable.");
            }

            _active = promoted;
        }

        _holdAvailable = false;
        return Update(TrackingEventKind.Held, $"Held {outgoing}.");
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
        _held = null;
        _holdContainsUnknown = false;
        _holdAvailable = false;
        _hasAuthoritativeBoard = false;
        _awaitingQueueRefresh = false;
        _needsResyncAfterInitialShift = false;
        _unknownHoldPending = false;
        ResetSpinAction();
        _lastLock = null;
        _syncState = TrackerSyncState.AwaitingBoardSeed;
    }

    private void SetBestSyncState()
    {
        _syncState = !_hasAuthoritativeBoard || _needsResyncAfterInitialShift
            ? TrackerSyncState.Recovering
            : _active is not null
                ? TrackerSyncState.Tracking
                : _queue.Count == 0
                    ? TrackerSyncState.AwaitingNextObservation
                    : TrackerSyncState.AwaitingNextShift;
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
            _timestamp);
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
