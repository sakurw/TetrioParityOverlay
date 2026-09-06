using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking.PieceFlow;

namespace TetrioParity.Tracking;

public sealed record CausalPieceFlowSnapshot(
    CellKind? Current, CellKind? Held, bool HoldUnknown, bool HoldAvailable,
    IReadOnlyList<CellKind> Next, bool AwaitingNext, long LastNextAtTicks,
    long LastLockAtTicks, int HypothesisCount, int BufferedEvents, long TimestampTicks);

/// <summary>
/// Bounded event-time replay of trusted NEXT observations and physical piece
/// changing inputs. Board/pose recovery is deliberately not an input here.
/// Only unanimous facts are published; unobserved initial HOLD is not guessed.
/// </summary>
public sealed class CausalPieceFlowHistory
{
    private const int Capacity = 384;
    private const int RetainedEvents = 256;
    private readonly List<Entry> _entries = [];
    private ReplayState _anchor = Initial(knownEmptyHold: false);
    private ReplayState _state = Initial(knownEmptyHold: false);
    private long _anchorAt = long.MinValue;
    private long _sessionId;
    private long _sequence;

    public PieceFlowDiagnostics Diagnostics { get; private set; } = new();

    public CausalPieceFlowSnapshot Snapshot
    {
        get
        {
            var hypotheses = _state.Hypotheses;
            var first = hypotheses[0];
            var current = hypotheses.All(item => item.Current == first.Current) ? first.Current : null;
            var holdKnown = hypotheses.All(item => !item.HoldUnknown && item.Held == first.Held);
            var count = hypotheses.Min(item => item.Queue.Length);
            for (var index = 0; index < count; index++)
                if (hypotheses.Any(item => item.Queue[index] != first.Queue[index])) { count = index; break; }
            return new(current, holdKnown ? first.Held : null, !holdKnown,
                hypotheses.All(item => item.HoldAvailable), first.Queue.Take(count).ToArray(),
                hypotheses.Any(item => item.PendingPromotions > 0), _state.NextAt,
                hypotheses.Max(item => item.LastLockAt), hypotheses.Length, _entries.Count,
                _entries.Count == 0 ? _anchorAt : _entries[^1].Timestamp);
        }
    }

    public void Reset(long timestampTicks, bool knownEmptyHold, long sessionId = 0)
    {
        _entries.Clear();
        _anchorAt = timestampTicks;
        _sessionId = sessionId;
        _anchor = _state = Initial(knownEmptyHold);
        Diagnostics = new();
    }

    public bool ObserveInput(InputSignal signal)
    {
        ArgumentNullException.ThrowIfNull(signal);
        if (signal.TimestampTicks <= _anchorAt)
        {
            Diagnostics = Diagnostics with { StaleRejections = Diagnostics.StaleRejections + 1 };
            return false;
        }
        if (signal.Transition != KeyTransition.Down || signal.Action is not (GameAction.HardDrop or GameAction.Hold)) return false;
        if (_entries.Any(item => item.Timestamp == signal.TimestampTicks && item.Action == signal.Action))
        {
            Diagnostics = Diagnostics with { DuplicateRejections = Diagnostics.DuplicateRejections + 1 };
            return false;
        }
        Diagnostics = Diagnostics with { InputEvents = Diagnostics.InputEvents + 1 };
        Insert(new(signal.TimestampTicks, ++_sequence, signal.Action, null));
        return true;
    }

    public bool ObserveNext(NextObservation observation)
    {
        ArgumentNullException.ThrowIfNull(observation);
        if (observation.TimestampTicks <= _anchorAt)
        {
            Diagnostics = Diagnostics with { StaleRejections = Diagnostics.StaleRejections + 1 };
            return false;
        }
        if (observation.Pieces.Count == 0 || observation.Pieces.Any(piece => !TetrominoGeometry.IsTetromino(piece))) return false;
        if (_sessionId != 0 && observation.SessionId != 0 && observation.SessionId != _sessionId)
        {
            Diagnostics = Diagnostics with { ForeignRejections = Diagnostics.ForeignRejections + 1 };
            return false;
        }
        if (_sessionId == 0) _sessionId = observation.SessionId;
        var queue = observation.Pieces.ToArray();
        if (_entries.Any(item => item.Timestamp == observation.TimestampTicks && item.Next is { } known &&
            known.SequenceEqual(queue)))
        {
            Diagnostics = Diagnostics with { DuplicateRejections = Diagnostics.DuplicateRejections + 1 };
            return false;
        }
        Diagnostics = Diagnostics with { NextObservations = Diagnostics.NextObservations + 1 };
        Insert(new(observation.TimestampTicks, ++_sequence, null, queue));
        return true;
    }

    private void Insert(Entry entry)
    {
        if (_entries.Count == 0 || CompareEntries(_entries[^1], entry) < 0)
        {
            _entries.Add(entry);
            _state = Apply(_state, entry);
        }
        else
        {
            // Only a late callback needs bounded replay. Ordinary 20 Hz NEXT
            // refreshes and ordered keys take one state transition each.
            var index = _entries.FindIndex(existing => CompareEntries(existing, entry) > 0);
            _entries.Insert(index, entry);
            _state = _anchor;
            foreach (var item in _entries) _state = Apply(_state, item);
            Diagnostics = Diagnostics with { ReplayPasses = Diagnostics.ReplayPasses + 1,
                ReplayedEvents = Diagnostics.ReplayedEvents + _entries.Count };
        }
        Diagnostics = Diagnostics with { PeakHypotheses = Math.Max(Diagnostics.PeakHypotheses, _state.Hypotheses.Length) };
        var trim = _entries.Count > Capacity ? _entries.Count - RetainedEvents : 0;
        while (trim > 0 && trim < _entries.Count &&
               _entries[trim].Timestamp == _entries[trim - 1].Timestamp) trim++;
        if (trim != 0)
        {
            for (var index = 0; index < trim; index++) _anchor = Apply(_anchor, _entries[index]);
            _anchorAt = _entries[trim - 1].Timestamp;
            _entries.RemoveRange(0, trim);
        }
    }

    private static int CompareEntries(Entry left, Entry right)
    {
        var time = left.Timestamp.CompareTo(right.Timestamp);
        if (time != 0) return time;
        // An equal-time capture observes the input first; stable sequence
        // resolves only genuinely identical kinds of event.
        var input = (left.Action is null).CompareTo(right.Action is null);
        return input != 0 ? input : left.Sequence.CompareTo(right.Sequence);
    }

    private static ReplayState Apply(ReplayState state, Entry entry)
    {
        if (entry.Action is { } action)
        {
            var next = new List<Hypothesis>();
            foreach (var item in state.Hypotheses)
            {
                if (action == GameAction.HardDrop)
                    next.Add(Promote(item) with { HoldAvailable = true, LastLockAt = entry.Timestamp });
                else if (!item.HoldAvailable)
                    next.Add(item); // A second HOLD before lock is ignored.
                else if (item.HoldUnknown)
                {
                    next.Add(item with { Current = null, Held = item.Current,
                        HoldUnknown = item.Current is null, HoldAvailable = false });
                    next.Add(Promote(item) with { Held = item.Current,
                        HoldUnknown = item.Current is null, HoldAvailable = false });
                }
                else if (item.Held is { } held)
                    next.Add(item with { Current = held, Held = item.Current,
                        HoldUnknown = item.Current is null, HoldAvailable = false });
                else
                    next.Add(Promote(item) with { Held = item.Current,
                        HoldUnknown = item.Current is null, HoldAvailable = false });
            }
            return state with { Hypotheses = Unique(next) };
        }

        var incoming = entry.Next!;
        var isPreviousImage = state.ObservedNext is not null && incoming.SequenceEqual(state.ObservedNext);
        var exact = new List<Hypothesis>();
        var advanced = new List<Hypothesis>();
        foreach (var item in state.Hypotheses)
        {
            // Do not acknowledge a consumed prefix using the pre-drop image.
            if (isPreviousImage && item.PendingPromotions > 0)
            {
                exact.Add(item);
                continue;
            }
            if (StartsWith(incoming, item.Queue))
            {
                exact.Add(item with { Queue = incoming, PendingPromotions = 0 });
                continue;
            }
            for (var shift = 1; shift <= item.Queue.Length - 2; shift++)
            {
                if (!StartsWith(incoming, item.Queue.AsSpan(shift))) continue;
                advanced.Add(item with { Current = item.Queue[shift - 1], Queue = incoming,
                    PendingPromotions = 0, HoldAvailable = true, LastLockAt = entry.Timestamp });
            }
        }

        // Prefer an explanation by the observed inputs. Otherwise the NEXT
        // overlap proves unlogged locks (e.g. lock delay); later HOLD/Drop
        // callbacks are inserted before this image and replayed, not doubled.
        var supported = exact.Count > 0 ? exact : advanced;
        if (supported.Count == 0)
        {
            // A skipped/changed queue rebases CURRENT, not independently known
            // HOLD. A later valid shift can recover without board movement.
            supported.AddRange(state.Hypotheses.Select(item => item with
                { Current = null, Queue = incoming, PendingPromotions = 0,
                  LastLockAt = state.ObservedNext is null ? item.LastLockAt : entry.Timestamp }));
        }
        return new(Unique(supported), incoming, entry.Timestamp);
    }

    private static Hypothesis Promote(Hypothesis item) => item with
    {
        Current = item.Queue.Length == 0 ? null : item.Queue[0],
        Queue = item.Queue.Length == 0 ? [] : item.Queue[1..],
        PendingPromotions = item.PendingPromotions + 1,
    };

    private static bool StartsWith(ReadOnlySpan<CellKind> queue, ReadOnlySpan<CellKind> prefix) =>
        queue.Length >= prefix.Length && queue[..prefix.Length].SequenceEqual(prefix);

    private static Hypothesis[] Unique(IEnumerable<Hypothesis> source)
    {
        var unique = source.DistinctBy(item =>
            (item.Current, item.Held, item.HoldUnknown, item.HoldAvailable,
                string.Concat(item.Queue), item.PendingPromotions, item.LastLockAt)).ToArray();
        // Branching occurs only for initially unknown HOLD and ambiguous
        // queue alignments. Bound it without choosing a speculative winner.
        if (unique.Length <= 32) return unique;
        var first = unique[0];
        var current = unique.All(item => item.Current == first.Current) ? first.Current : null;
        var holdKnown = unique.All(item => !item.HoldUnknown && item.Held == first.Held);
        return [new(current, holdKnown ? first.Held : null, !holdKnown, false, [], 0,
            unique.Max(item => item.LastLockAt))];
    }

    private static ReplayState Initial(bool knownEmptyHold) =>
        new([new(null, null, !knownEmptyHold, true, [], 0, long.MinValue)], null, long.MinValue);

    private sealed record Entry(long Timestamp, long Sequence, GameAction? Action, CellKind[]? Next);
    private sealed record Hypothesis(CellKind? Current, CellKind? Held, bool HoldUnknown,
        bool HoldAvailable, CellKind[] Queue, int PendingPromotions, long LastLockAt);
    private sealed record ReplayState(Hypothesis[] Hypotheses, CellKind[]? ObservedNext, long NextAt);
}
