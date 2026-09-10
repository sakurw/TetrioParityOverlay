using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Engine.Models;

namespace TetrioParity.Tracking.PieceFlow;

/// <summary>The single source-time authority for CURRENT/HOLD/NEXT and pending input intents.</summary>
public sealed class PieceFlowReconciler
{
    private readonly PieceFlowEventBuffer _buffer = new();
    private long _sessionId, _layoutRevision, _sequence, _gameEpoch;
    private long _epochAt = long.MinValue;
    private PieceFlowDiagnostics _diagnostics = new();
    public CausalPieceFlowSnapshot Snapshot => PieceFlowSnapshotProjector.Project(
        _buffer.State, _buffer.Entries.Count, _buffer.LatestTimestamp);
    public PieceFlowDiagnostics Diagnostics => _diagnostics with
    {
        ReplayPasses = _buffer.ReplayPasses, ReplayedEvents = _buffer.ReplayedEvents,
        PeakHypotheses = _buffer.PeakHypotheses, RepeatSuppressions = _buffer.State.RepeatSuppressions,
        HypothesisCollapses = _buffer.State.HypothesisCollapses,
    };

    public void Reset(long timestampTicks, bool knownEmptyHold, long sessionId = 0) =>
        BeginEpoch(GameEpochReason.Retry, timestampTicks, sessionId, knownEmptyHold: knownEmptyHold);

    public long BeginEpoch(GameEpochReason reason, long timestampTicks, long sessionId = 0,
        long layoutRevision = 0, bool knownEmptyHold = false,
        PieceFlowEpochPolicy policy = PieceFlowEpochPolicy.ResetAll)
    {
        if (sessionId < 0 || layoutRevision < 0) throw new ArgumentOutOfRangeException(nameof(sessionId));
        var previous = Snapshot;
        var keys = _buffer.State.Keys;
        var seed = PieceFlowHypothesisReducer.Initial(knownEmptyHold);
        var preserve = policy == PieceFlowEpochPolicy.PreserveConfirmedFacts &&
            reason is not (GameEpochReason.GameStart or GameEpochReason.Retry or GameEpochReason.LayoutOrPlayerChanged or GameEpochReason.OutsideGame) &&
            sessionId == _sessionId && layoutRevision == _layoutRevision;
        if (preserve)
            seed = seed with { ObservedNext = previous.Next.Count > 0 ? previous.Next.ToArray() : null,
                NextAt = previous.LastNextAtTicks, NextCompletedAt = _buffer.State.NextCompletedAt,
                Hypotheses = [new Hypothesis
            {
                Current = previous.Current, Held = previous.Held, Queue = previous.Next.ToArray(),
                HoldSlot = previous.HoldKnowledge switch
                {
                    PieceFlowHoldKnowledge.Empty => HoldSlotState.Empty,
                    PieceFlowHoldKnowledge.Piece => HoldSlotState.Occupied,
                    _ => HoldSlotState.Unknown,
                },
            }] };
        _sessionId = sessionId; _layoutRevision = layoutRevision; _epochAt = timestampTicks; _sequence = 0;
        _buffer.Reset(timestampTicks, seed with { GameEpoch = ++_gameEpoch,
            EpochReason = reason, EpochStartedAt = timestampTicks,
            SessionId = sessionId, LayoutRevision = layoutRevision, Keys = keys,
            Phase = reason == GameEpochReason.OutsideGame ? GameEpochPhase.OutsideGame :
                preserve ? GameEpochPhase.Recovering : GameEpochPhase.AwaitingInitialVisualState });
        _diagnostics = new(EpochBoundaries: _diagnostics.EpochBoundaries + 1);
        return _gameEpoch;
    }

    public bool ObserveInput(InputSignal signal)
    {
        ArgumentNullException.ThrowIfNull(signal);
        if (signal.Action is not (GameAction.HardDrop or GameAction.Hold)) return false;
        if (!AcceptTime(signal.TimestampTicks)) return false;
        if (signal.Transition == KeyTransition.Down && signal.TimestampTicks <= _epochAt)
        {
            _diagnostics = _diagnostics with { StaleRejections = _diagnostics.StaleRejections + 1 };
            return false;
        }
        if (Duplicate(_buffer.Entries.Any(item => item.Input == signal))) return false;
        _diagnostics = _diagnostics with { InputEvents = _diagnostics.InputEvents + 1 };
        return _buffer.Insert(new(signal.TimestampTicks, ++_sequence, PieceFlowEntryKind.Input) { Input = signal });
    }

    public bool ObserveNext(NextObservation observation)
    {
        ArgumentNullException.ThrowIfNull(observation);
        if (!AcceptTime(observation.TimestampTicks) || !AcceptIdentity(observation.SessionId, observation.LayoutRevision)) return false;
        if (observation.Pieces.Count == 0 || observation.Pieces.Any(piece => !TetrominoGeometry.IsTetromino(piece)) ||
            !double.IsFinite(observation.Confidence) || observation.Confidence is < 0 or > 1 ||
            observation.CaptureCompletedAtTicks != 0 && observation.CaptureCompletedAtTicks < observation.TimestampTicks) return false;
        if (Duplicate(_buffer.Entries.Any(item => item.Next is { } known &&
            known.TimestampTicks == observation.TimestampTicks && known.CaptureCompletedAtTicks == observation.CaptureCompletedAtTicks &&
            known.Pieces.SequenceEqual(observation.Pieces)))) return false;
        var frozen = observation with { Pieces = Array.AsReadOnly(observation.Pieces.ToArray()) };
        _diagnostics = _diagnostics with { NextObservations = _diagnostics.NextObservations + 1 };
        _buffer.Insert(new(observation.TimestampTicks, ++_sequence, PieceFlowEntryKind.Next) { Next = frozen });
        return true;
    }

    public bool ObserveHold(HoldObservation observation)
    {
        ArgumentNullException.ThrowIfNull(observation);
        if (!AcceptTime(observation.TimestampTicks) || !AcceptIdentity(observation.SessionId, observation.LayoutRevision, strict: true)) return false;
        if (Duplicate(_buffer.Entries.Any(item => item.Hold == observation))) return false;
        _diagnostics = _diagnostics with { HoldObservations = _diagnostics.HoldObservations + 1 };
        _buffer.Insert(new(observation.TimestampTicks, ++_sequence, PieceFlowEntryKind.Hold) { Hold = observation });
        return true;
    }

    public bool ObserveLock(PieceFlowLockObservation observation)
    {
        ArgumentNullException.ThrowIfNull(observation);
        if (!AcceptTime(observation.TimestampTicks) || !AcceptIdentity(observation.SessionId, observation.LayoutRevision, strict: true)) return false;
        if (observation.BoardRevision <= 0 || observation.PlacementCount is < 1 or > 16 ||
            observation.LockedPiece is { } piece && !TetrominoGeometry.IsTetromino(piece)) return false;
        if (Duplicate(_buffer.Entries.Any(item => item.Lock?.BoardRevision == observation.BoardRevision))) return false;
        if (observation.BoardRevision <= _buffer.State.LastAuthoritativeLockRevision &&
            observation.TimestampTicks >= _buffer.State.LastAuthoritativeLockAt) return false;
        _diagnostics = _diagnostics with { AuthoritativeLocks = _diagnostics.AuthoritativeLocks + 1 };
        _buffer.Insert(new(observation.TimestampTicks, ++_sequence, PieceFlowEntryKind.Lock) { Lock = observation });
        return true;
    }

    public bool ObserveVisualCurrent(long timestampTicks, long sessionId, long layoutRevision,
        CellKind visualCurrentPiece)
    {
        if (!AcceptTime(timestampTicks) || !AcceptIdentity(sessionId, layoutRevision, strict: true) ||
            !TetrominoGeometry.IsTetromino(visualCurrentPiece)) return false;
        if (Duplicate(_buffer.Entries.Any(item => item.Kind == PieceFlowEntryKind.VisualCurrent &&
            item.Timestamp == timestampTicks && item.VisualCurrentPiece == visualCurrentPiece))) return false;
        _buffer.Insert(new(timestampTicks, ++_sequence, PieceFlowEntryKind.VisualCurrent)
            { VisualCurrentPiece = visualCurrentPiece });
        return true;
    }

    public bool ConfirmInitialVisualState(long timestampTicks, long sessionId = 0, long layoutRevision = 0,
        CellKind? visualCurrentPiece = null)
    {
        if (!AcceptTime(timestampTicks) || !AcceptIdentity(sessionId, layoutRevision)) return false;
        if (visualCurrentPiece is { } currentPiece && !TetrominoGeometry.IsTetromino(currentPiece)) return false;
        if (Duplicate(_buffer.Entries.Any(item => item.Kind == PieceFlowEntryKind.InitialVisualState && item.Timestamp == timestampTicks))) return false;
        _buffer.Insert(new(timestampTicks, ++_sequence, PieceFlowEntryKind.InitialVisualState)
            { VisualCurrentPiece = visualCurrentPiece });
        return true;
    }

    private bool AcceptTime(long timestamp)
    {
        if (timestamp > _buffer.AnchorAt) return true;
        _diagnostics = _diagnostics with { StaleRejections = _diagnostics.StaleRejections + 1 };
        return false;
    }
    private bool AcceptIdentity(long sessionId, long layoutRevision, bool strict = false)
    {
        if (sessionId < 0 || layoutRevision < 0 || _sessionId != 0 && (strict || sessionId != 0) && sessionId != _sessionId ||
            _layoutRevision != 0 && (strict || layoutRevision != 0) && layoutRevision != _layoutRevision)
        {
            _diagnostics = _diagnostics with { ForeignRejections = _diagnostics.ForeignRejections + 1 };
            return false;
        }
        if (_sessionId == 0) _sessionId = sessionId;
        if (_layoutRevision == 0) _layoutRevision = layoutRevision;
        _buffer.AdoptIdentity(_sessionId, _layoutRevision);
        return true;
    }
    private bool Duplicate(bool duplicate)
    {
        if (duplicate) _diagnostics = _diagnostics with { DuplicateRejections = _diagnostics.DuplicateRejections + 1 };
        return duplicate;
    }
}
