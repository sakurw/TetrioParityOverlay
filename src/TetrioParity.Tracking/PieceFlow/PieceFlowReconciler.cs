using TetrioParity.Engine.Models;

namespace TetrioParity.Tracking.PieceFlow;

/// <summary>The one public CURRENT/HOLD/NEXT authority. Pose trackers consume, never replace, its consensus.</summary>
public sealed class PieceFlowReconciler
{
    private readonly PieceFlowEventBuffer _buffer = new();
    private long _sessionId;
    private long _sequence;
    private PieceFlowDiagnostics _diagnostics = new();
    public CausalPieceFlowSnapshot Snapshot => PieceFlowSnapshotProjector.Project(
        _buffer.State, _buffer.Entries.Count, _buffer.LatestTimestamp);
    public PieceFlowDiagnostics Diagnostics => _diagnostics with
    {
        ReplayPasses = _buffer.ReplayPasses, ReplayedEvents = _buffer.ReplayedEvents,
        PeakHypotheses = _buffer.PeakHypotheses,
    };

    public void Reset(long timestampTicks, bool knownEmptyHold, long sessionId = 0)
    {
        _buffer.Reset(timestampTicks, knownEmptyHold); _sessionId = sessionId; _sequence = 0;
        _diagnostics = new();
    }
    public bool ObserveInput(InputSignal signal)
    {
        ArgumentNullException.ThrowIfNull(signal);
        if (signal.TimestampTicks <= _buffer.AnchorAt)
        {
            _diagnostics = _diagnostics with { StaleRejections = _diagnostics.StaleRejections + 1 };
            return false;
        }
        if (signal.Transition != KeyTransition.Down || signal.Action is not (GameAction.HardDrop or GameAction.Hold)) return false;
        if (_buffer.Entries.Any(item => item.Timestamp == signal.TimestampTicks && item.Action == signal.Action))
        {
            _diagnostics = _diagnostics with { DuplicateRejections = _diagnostics.DuplicateRejections + 1 };
            return false;
        }
        _diagnostics = _diagnostics with { InputEvents = _diagnostics.InputEvents + 1 };
        _buffer.Insert(new(signal.TimestampTicks, ++_sequence, signal.Action, null));
        return true;
    }

    public bool ObserveNext(NextObservation observation)
    {
        ArgumentNullException.ThrowIfNull(observation);
        if (observation.TimestampTicks <= _buffer.AnchorAt)
        {
            _diagnostics = _diagnostics with { StaleRejections = _diagnostics.StaleRejections + 1 };
            return false;
        }
        if (observation.Pieces.Count == 0 || observation.Pieces.Any(piece => !TetrominoGeometry.IsTetromino(piece))) return false;
        if (_sessionId != 0 && observation.SessionId != 0 && observation.SessionId != _sessionId)
        {
            _diagnostics = _diagnostics with { ForeignRejections = _diagnostics.ForeignRejections + 1 };
            return false;
        }
        if (_sessionId == 0) _sessionId = observation.SessionId;
        var queue = observation.Pieces.ToArray();
        if (_buffer.Entries.Any(item => item.Timestamp == observation.TimestampTicks && item.Next is { } known &&
            known.SequenceEqual(queue)))
        {
            _diagnostics = _diagnostics with { DuplicateRejections = _diagnostics.DuplicateRejections + 1 };
            return false;
        }
        _diagnostics = _diagnostics with { NextObservations = _diagnostics.NextObservations + 1 };
        _buffer.Insert(new(observation.TimestampTicks, ++_sequence, null, queue));
        return true;
    }
}
