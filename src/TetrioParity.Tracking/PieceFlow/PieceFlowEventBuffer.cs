using static TetrioParity.Tracking.PieceFlow.PieceFlowHypothesisReducer;

namespace TetrioParity.Tracking.PieceFlow;

/// <summary>Bounded source-time journal with a checkpoint. Only late callbacks replay retained events.</summary>
internal sealed class PieceFlowEventBuffer
{
    private const int Capacity = 384;
    private const int RetainedEvents = 256;
    private readonly List<Entry> _entries = [];
    private ReplayState _anchor = Initial(knownEmptyHold: false);
    private ReplayState _state = Initial(knownEmptyHold: false);
    private long _anchorAt = long.MinValue;
    private long _epochAt = long.MinValue;
    internal ReplayState State => _state;
    internal IReadOnlyList<Entry> Entries => _entries;
    internal long AnchorAt => _anchorAt;
    internal long LatestTimestamp => _entries.Count == 0 ? _epochAt : _entries[^1].Timestamp;
    internal long ReplayPasses { get; private set; }
    internal long ReplayedEvents { get; private set; }
    internal int PeakHypotheses { get; private set; } = 1;

    internal void Reset(long timestamp, ReplayState seed)
    {
        _entries.Clear(); _epochAt = timestamp;
        _anchorAt = timestamp == long.MinValue ? long.MinValue : timestamp - 1;
        _anchor = _state = seed;
        ReplayPasses = 0; ReplayedEvents = 0; PeakHypotheses = 1;
    }
    internal void AdoptIdentity(long sessionId, long layoutRevision)
    {
        _anchor = _anchor with { SessionId = sessionId, LayoutRevision = layoutRevision };
        _state = _state with { SessionId = sessionId, LayoutRevision = layoutRevision };
    }
    internal bool Insert(Entry entry)
    {
        var acceptedInput = entry.Input is null || entry.Input.Transition == TetrioParity.Engine.Models.KeyTransition.Up;
        if (_entries.Count == 0 || PieceFlowEventOrdering.Compare(_entries[^1], entry) < 0)
        {
            if (entry.Input is { } input) acceptedInput |= PieceFlowPhysicalKeys.Apply(_state.Keys, input).CreatesIntent;
            _entries.Add(entry);
            _state = Apply(_state, entry);
        }
        else
        {
            // Only a late callback needs bounded replay. Ordinary 20 Hz NEXT
            // refreshes and ordered keys take one state transition each.
            var index = _entries.FindIndex(existing => PieceFlowEventOrdering.Compare(existing, entry) > 0);
            _entries.Insert(index, entry);
            _state = _anchor;
            foreach (var item in _entries)
            {
                if (item.Sequence == entry.Sequence && item.Input is { } input)
                    acceptedInput |= PieceFlowPhysicalKeys.Apply(_state.Keys, input).CreatesIntent;
                _state = Apply(_state, item);
            }
            ReplayPasses++; ReplayedEvents += _entries.Count;
        }
        PeakHypotheses = Math.Max(PeakHypotheses, _state.Hypotheses.Length);
        var trim = _entries.Count > Capacity ? _entries.Count - RetainedEvents : 0;
        while (trim > 0 && trim < _entries.Count &&
               _entries[trim].Timestamp == _entries[trim - 1].Timestamp) trim++;
        if (trim != 0)
        {
            for (var index = 0; index < trim; index++) _anchor = Apply(_anchor, _entries[index]);
            _anchorAt = _entries[trim - 1].Timestamp;
            _entries.RemoveRange(0, trim);
        }
        return acceptedInput;
    }

}
