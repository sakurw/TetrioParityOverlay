// Everything the T-spin core has told for one position. The view takes what it wants from it; nothing is thrown away here.
namespace TetrioParity.ContinuationRuntime;

/// <summary>Thread-safe. One unit once (see TSpinFind), with the fewest placements told for it.</summary>
public sealed class TSpinFindStore(TSpinRoot root) : ITSpinSink
{
    private readonly object _gate = new();
    private readonly Dictionary<ulong, TSpinFind> _finds = [];
    private readonly List<TSpinFind> _told = []; // in the order of telling, for Since
    private int _complete;

    public TSpinRoot Root { get; } = root;

    /// <summary>Every T-spin with at most this many placements is in here.</summary>
    public int CompleteTo => Volatile.Read(ref _complete);

    public int Count { get { lock (_gate) return _finds.Count; } }

    public int ToldCount { get { lock (_gate) return _told.Count; } }

    /// <summary>Raised by a thread of the core, outside the lock; must return at once. True: a number of placements is complete now.</summary>
    public event Action<bool>? Changed;

    /// <summary>First placement with its HOLD (16 bits), slot (14), Kind (2), Lines (2), Facts (4).</summary>
    public static ulong Unit(in TSpinFind f)
    {
        static ulong Step(TSpinWay w, int i) => (i < 4 ? w.Low : w.High) >> 16 * (i & 3) & 0xFFFF;
        return Step(f.Way, 0) | (Step(f.Way, f.Placements - 1) & 0x3FFF) << 16 | (ulong)(f.Kind & 3) << 30 | (ulong)(f.Lines & 3) << 32 | (ulong)((int)f.Facts & 15) << 34;
    }

    public void Found(ReadOnlySpan<TSpinFind> finds)
    {
        var changed = false;
        lock (_gate)
            foreach (ref readonly var f in finds)
            {
                ref var known = ref System.Runtime.InteropServices.CollectionsMarshal.GetValueRefOrAddDefault(_finds, Unit(f), out var exists);
                if (exists && known.Placements <= f.Placements) continue;
                known = f;
                _told.Add(f);
                changed = true;
            }
        if (changed) Changed?.Invoke(false);
    }

    public void Complete(int placements)
    {
        lock (_gate)
        {
            if (placements <= _complete) return;
            _complete = placements;
        }
        Changed?.Invoke(true);
    }

    /// <summary>Adds what was told since the last call with the same counter (0 at first). A unit told again with fewer placements comes again.</summary>
    public void Since(ref int read, List<TSpinFind> to)
    {
        lock (_gate)
        {
            to.EnsureCapacity(to.Count + _told.Count - read);
            for (; read < _told.Count; read++) to.Add(_told[read]);
        }
    }

    /// <summary>A copy, for sorting and filters.</summary>
    public TSpinFind[] ToArray()
    {
        lock (_gate)
        {
            var all = new TSpinFind[_finds.Count];
            _finds.Values.CopyTo(all, 0);
            return all;
        }
    }

    /// <summary>
    /// What stays right when the first `placed` step was made and `now` is the position after it: the rest of every way that began like that. Each is a way of `now`, but not all
    /// ways of `now` are among them (one T-spin was kept with one second step only), so CompleteTo starts at 0. Empty when the board does not fit.
    /// </summary>
    public TSpinFindStore After(TSpinRoot now)
    {
        var next = new TSpinFindStore(now);
        var fits = new Dictionary<ulong, bool>();
        var rest = new List<TSpinFind>();
        foreach (var f in ToArray())
        {
            if (f.Placements < 2) continue;
            var first = f.Way.Low & 0xFFFF;
            if (!fits.TryGetValue(first, out var fit)) fits[first] = fit = TSpinWays.Play(Root, f.Way, 1) is { } after && TSpinWays.Same(after, now);
            if (!fit) continue;
            var way = new TSpinWay(f.Way.Low >> 16 | f.Way.High << 48, f.Way.High >> 16);
            var placements = (byte)(f.Placements - 1);
            // HOLD can have been pressed for the next piece already
            if (now.HoldUsed)
            {
                if ((way.Low >> 14 & 1) == 0) continue;
                way = way with { Low = way.Low & ~(1UL << 14) };
            }
            rest.Add(new(way, placements, f.Kind, f.Lines, TSpinWays.Facts(now, way, placements)));
        }
        next.Found(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(rest));
        return next;
    }
}

/// <summary>Ways played on the board. No rule is checked here: ways come from a core, and the app checks what it shows with its own rules.</summary>
public static class TSpinWays
{
    private const int Empty = 7;

    /// <summary>
    /// The position after the first `count` placements; null when the pieces or the free cells do not fit. Next is shorter by what was drawn. A piece that is not visible any
    /// more can go into HOLD for the one that is there; it is not known afterwards what HOLD holds.
    /// </summary>
    public static TSpinRoot? Play(TSpinRoot root, TSpinWay way, int count)
    {
        var rows = (ushort[])root.Rows.Clone();
        var (current, hold, used, drawn) = ((int)root.Current, (int)root.Hold, root.HoldUsed || !root.HoldKnown, 0);
        int Draw() => drawn < root.Next.Length ? root.Next[drawn++] : -1;
        for (var i = 0; i < count; i++)
        {
            var (piece, rotation, x, y, usesHold, _) = way[i];
            if (usesHold)
            {
                if (used) return null;
                if (hold < 0) return null;
                (current, hold) = (hold == Empty ? current < 0 ? -1 : Draw() : hold, current);
            }
            if (current != piece) return null;
            foreach (var (dx, dy) in ContinuationMoveGenerator.LocalCells(piece, rotation))
            {
                if ((uint)(x + dx) >= 10 || (uint)(y + dy) >= 20 || (rows[y + dy] >> (x + dx) & 1) != 0) return null;
                rows[y + dy] |= (ushort)(1 << (x + dx));
            }
            var kept = 0;
            for (var r = 0; r < rows.Length; r++) if (rows[r] != 0x3FF) rows[kept++] = rows[r];
            Array.Clear(rows, kept, rows.Length - kept);
            used = !root.HoldKnown;
            current = i + 1 < count || drawn < root.Next.Length ? Draw() : -1;
        }
        return new(rows, current < 0 ? (byte)Empty : (byte)current, hold < 0 ? (byte)Empty : (byte)hold, false, root.HoldKnown && hold >= 0, root.Next[drawn..]);
    }

    /// <summary>The same position, as far as the pieces of both are known; `now` can have drawn further, and HOLD can have been pressed in it.</summary>
    public static bool Same(TSpinRoot played, TSpinRoot now)
    {
        if (!played.Rows.AsSpan().SequenceEqual(now.Rows) || played.HoldKnown && !now.HoldKnown) return false;
        var (current, hold) = (played.Current, played.Hold);
        ReadOnlySpan<byte> next = played.Next;
        if (now.HoldUsed && played.HoldKnown)
        {
            if (hold == Empty)
            {
                if (next.Length == 0) return false;
                (current, hold) = (next[0], current);
                next = next[1..];
            }
            else (current, hold) = (hold, current);
        }
        var shared = Math.Min(next.Length, now.Next.Length);
        return current == now.Current && (!played.HoldKnown || hold == now.Hold) && next[..shared].SequenceEqual(now.Next.AsSpan(0, shared));
    }

    /// <summary>The facts of a way from this position.</summary>
    public static TSpinFacts Facts(TSpinRoot root, TSpinWay way, int placements)
    {
        var facts = TSpinFacts.None;
        var rows = (ushort[])root.Rows.Clone();
        for (var i = 0; i < placements; i++)
        {
            var (piece, rotation, x, y, usesHold, _) = way[i];
            if (usesHold) facts |= TSpinFacts.Hold;
            if (i == placements - 1) break;
            if (piece == ContinuationValueConstants.TIndex) facts |= TSpinFacts.SetupT;
            foreach (var (dx, dy) in ContinuationMoveGenerator.LocalCells(piece, rotation))
            {
                // straight down: nothing above a cell of the piece
                for (var r = y + dy; r < 20; r++) if ((rows[r] >> (x + dx) & 1) != 0) { facts |= TSpinFacts.Tuck; break; }
            }
            foreach (var (dx, dy) in ContinuationMoveGenerator.LocalCells(piece, rotation)) rows[y + dy] |= (ushort)(1 << (x + dx));
            var kept = 0;
            for (var r = 0; r < rows.Length; r++) if (rows[r] != 0x3FF) rows[kept++] = rows[r];
            if (kept < rows.Length) facts |= TSpinFacts.SetupClear;
            Array.Clear(rows, kept, rows.Length - kept);
        }
        return facts;
    }
}
