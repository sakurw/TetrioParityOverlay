// D1 runtime: 7-bag position tracker over the accepted NEXT stream (spec 4.2 / 4.3).
// Pieces are indices 0..6 = I J L O S T Z (the product maps CellKind -> index with (int)CellKind - 2).
namespace TetrioParity.ContinuationRuntime;

/// <summary>Epoch reasons that matter to the tracker (the product passes its GameEpochReason through this).</summary>
public enum SevenBagEpochReason
{
    Unknown,
    GameStart,
    Retry,
    Recovery,
}

/// <summary>
/// Queue: the NEXT strip the hypotheses are aligned to. RemainingBeforeNext: for every hypothesis, the set of pieces
/// (bit 0..6 = I J L O S T Z) of the current bag not yet dealt just before Queue[0]; 127 = Queue[0] opens a new bag.
/// Sorted ascending, no duplicates. Empty = no information yet.
/// </summary>
public sealed record SevenBagRemainderSnapshot(
    IReadOnlyList<int> Queue,
    IReadOnlyList<int> RemainingBeforeNext,
    long TimestampTicks,
    long ResetCount)
{
    public int HypothesisCount => RemainingBeforeNext.Count;
    public bool IsUnique => RemainingBeforeNext.Count == 1;
}

/// <summary>
/// Tracks the 7-bag position from the accepted NEXT observations. Not thread-safe: call it from the thread that
/// applies NEXT observations.
/// State: bool[128] possible used mask (0..126) after the last piece of the queue, and the last queue.
/// </summary>
public sealed class SevenBagRemainderTracker
{
    private const int Full = ContinuationValueConstants.FullBag;
    private bool[] _possibleUsedAtTail = AllUnknown();
    private int[] _queue = [];
    private long _timestamp = long.MinValue;
    private long _resetCount;
    private SevenBagEpochReason _epochReason = SevenBagEpochReason.Unknown;
    private SevenBagRemainderSnapshot? _snapshot;

    public SevenBagEpochReason EpochReason => _epochReason;

    public SevenBagRemainderSnapshot Snapshot => _snapshot ??= BuildSnapshot();

    private static bool[] AllUnknown()
    {
        var a = new bool[128];
        for (var u = 0; u < Full; u++) a[u] = true;
        return a;
    }

    private SevenBagRemainderSnapshot BuildSnapshot()
    {
        if (_queue.Length == 0) return new SevenBagRemainderSnapshot([], [], _timestamp, _resetCount);
        var set = new SortedSet<int>();
        for (var u = 0; u < Full; u++)
        {
            if (!_possibleUsedAtTail[u]) continue;
            set.Add(Full & ~UsedBeforeQueue(u));
        }
        return new SevenBagRemainderSnapshot(_queue.ToArray(), set.ToArray(), _timestamp, _resetCount);
    }

    /// <summary>Walks one tail hypothesis back over the queue: the used mask before Queue[0].</summary>
    private int UsedBeforeQueue(int usedAtTail)
    {
        var used = usedAtTail;
        for (var i = _queue.Length - 1; i >= 0; i--)
        {
            var bit = 1 << _queue[i];
            used = used == 0 ? Full & ~bit : used & ~bit;
        }
        return used;
    }

    /// <summary>
    /// Call next to every epoch start. Every reason resets to "unknown position" (all 127 proper subsets) and forgets
    /// the queue; the reason is kept for TrySeedFirstTurn.
    /// </summary>
    public void BeginEpoch(SevenBagEpochReason reason, long timestampTicks)
    {
        _possibleUsedAtTail = AllUnknown();
        _queue = [];
        _timestamp = timestampTicks;
        _epochReason = reason;
        _snapshot = null;
    }

    /// <summary>Applies one dealt piece to the tail hypotheses. False when no hypothesis allows it.</summary>
    private static bool Observe(bool[] possible, int piece)
    {
        var bit = 1 << piece;
        var next = new bool[128];
        var any = false;
        for (var u = 0; u < Full; u++)
        {
            if (!possible[u] || (u & bit) != 0) continue;
            var v = u | bit;
            if (v == Full) v = 0;
            next[v] = true;
            any = true;
        }
        if (!any) return false;
        Array.Copy(next, possible, 128);
        return true;
    }

    /// <summary>
    /// Call after the piece-flow history accepted a NEXT observation. Ignores observations older than the last one.
    /// First queue: observe every piece. Later: smallest shift s in 0..previous.Count - 1 such that
    /// previous[s ..) is a prefix of incoming: observe the pieces of incoming after that overlap. No such shift, or a
    /// piece that no hypothesis allows: reset to unknown, observe the whole incoming queue, ResetCount++.
    /// Returns true when the snapshot changed.
    /// </summary>
    public bool ObserveNext(IReadOnlyList<int> queue, long timestampTicks)
    {
        ArgumentNullException.ThrowIfNull(queue);
        if (queue.Any(p => (uint)p >= 7)) throw new ArgumentOutOfRangeException(nameof(queue));
        if (timestampTicks < _timestamp) return false;
        if (queue.Count == 0) return false;
        var before = Snapshot;
        _timestamp = timestampTicks;
        if (_queue.Length == 0)
        {
            ResetAndObserve(queue, countReset: false);
        }
        else
        {
            var start = -1;
            for (var s = 0; s < _queue.Length; s++)
            {
                var overlap = _queue.Length - s;
                if (overlap > queue.Count) continue;
                var ok = true;
                for (var i = 0; i < overlap && ok; i++) ok = queue[i] == _queue[s + i];
                if (ok) { start = overlap; break; }
            }
            if (start < 0)
            {
                ResetAndObserve(queue, countReset: true);
            }
            else
            {
                var trial = (bool[])_possibleUsedAtTail.Clone();
                var ok = true;
                for (var i = start; i < queue.Count && ok; i++) ok = Observe(trial, queue[i]);
                if (ok)
                {
                    _possibleUsedAtTail = trial;
                    _queue = queue.ToArray();
                }
                else
                {
                    ResetAndObserve(queue, countReset: true);
                }
            }
        }
        _snapshot = null;
        var after = Snapshot;
        return !after.Queue.SequenceEqual(before.Queue) || !after.RemainingBeforeNext.SequenceEqual(before.RemainingBeforeNext)
            || after.ResetCount != before.ResetCount;
    }

    private void ResetAndObserve(IReadOnlyList<int> queue, bool countReset)
    {
        if (countReset) _resetCount++;
        _possibleUsedAtTail = AllUnknown();
        foreach (var p in queue)
            if (!Observe(_possibleUsedAtTail, p))
            {
                // impossible even from an unknown position (e.g. the same piece twice within a bag of the strip):
                // keep no hypothesis
                Array.Clear(_possibleUsedAtTail);
                break;
            }
        _queue = queue.ToArray();
    }

    /// <summary>
    /// Optional (spec 4.3, needs the countdown check first): on the first turn of a GameStart / Retry epoch (no lock
    /// yet, hold known empty, current known, queue up to date) the only dealt piece is the current one, so
    /// "used before Queue[0]" = {current}. Keeps only the hypotheses that agree; returns false (and changes nothing)
    /// when none agrees.
    /// </summary>
    public bool TrySeedFirstTurn(int current)
    {
        if ((uint)current >= 7) throw new ArgumentOutOfRangeException(nameof(current));
        if (_queue.Length == 0) return false;
        var want = 1 << current;
        var next = new bool[128];
        var any = false;
        for (var u = 0; u < Full; u++)
        {
            if (!_possibleUsedAtTail[u]) continue;
            if (UsedBeforeQueue(u) != want) continue;
            next[u] = true;
            any = true;
        }
        if (!any) return false;
        _possibleUsedAtTail = next;
        _snapshot = null;
        return true;
    }
}
