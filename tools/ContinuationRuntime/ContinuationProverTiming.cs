// Upper bounds from the arrival of the T pieces, for tall boards where a T that comes late comes too late.
// Relaxed game: the player knows from the start when the next T pieces come, and chooses the kind of every other unseen piece when he
// places it (among the kinds left in the bag). Kinds and T positions are independent in a 7-bag, and extra knowledge and choice never hurt, so
//     P_n <= sum over the T positions of probability x [the relaxed player makes n T-spins].
// Each case is a search without chance: known pieces, `gap` free pieces, T, ... The hold lock is dropped. Cases share their positions
// through the table, and nothing depends on the kinds that are revealed later. No answer within the node limit counts as "he can".
using System.Numerics;

namespace TetrioParity.ContinuationRuntime;

internal sealed partial class ProverWorker
{
    /// <summary>TimingBound: nodes at the root and at the first plies below it.</summary>
    private const int RootNodes = 20_000, TimingNodes = 3000, TimingPlies = 3;
    private const int TallSlack = 3;
    private const int Free = 8; // a held piece whose kind is still open
    private const int AnyKind = ContinuationValueConstants.FullBag & ~(1 << T);
    private int _timingLeft;
    private bool _timingOpen;

    /// <summary>What comes: `Length` known pieces, `Gap` free ones, T, `Gap2` free ones, T (Ts = 2), then free pieces for ever.
    /// The first `Left` free pieces have a kind of `Kinds`.</summary>
    private struct Coming
    {
        public uint Window;
        public int Length, Gap, Gap2, Ts, Kinds, Left;

        /// <summary>Takes the next piece: 0..6 or Free.</summary>
        public int Take(out int kinds)
        {
            kinds = AnyKind;
            if (Length > 0)
            {
                var p = (int)(Window & 7);
                Window >>= 4;
                Length--;
                return p;
            }
            if (Ts > 0 && Gap == 0)
            {
                (Gap, Gap2) = (Gap2, 0);
                Ts--;
                return T;
            }
            if (Ts > 0) Gap--;
            if (Left > 0)
            {
                kinds = Kinds;
                if (--Left == 0) Kinds = 0;
            }
            return Free;
        }
    }

    /// <summary>Upper bound of P_n of the position; 1 = nothing found out. nodes: limit for all cases together.</summary>
    private double TimingBound(ref ProverBoard b, int hold, int n, uint window, int length, int bag, in ProverRoom room, int nodes)
    {
        var seen = (hold & 7) == T ? 1 : 0;
        for (var i = 0; i < length; i++) if ((window >> 4 * i & 7) == T) seen++;
        var missing = n - seen;
        if (missing <= 0) return 1;
        if (missing > 2) (n, missing) = (seen + 2, 2);
        _timingLeft = nodes;
        var others = bag & AnyKind;
        var count = BitOperations.PopCount((uint)others);
        var here = (bag >> T & 1) != 0; // the first unseen T is in this bag
        var cases = here ? count + 1 : 7;
        var lost = 0; // cases that are proven to fail, of cases or cases x 7
        for (var i = cases - 1; i >= 0; i--)
        {
            var coming = new Coming { Window = window, Length = length, Gap = here ? i : count + i, Ts = 1, Kinds = count == 6 ? 0 : others, Left = count == 6 ? 0 : count };
            if (missing == 1)
            {
                if (!CanReach(ref b, hold, n, coming, room)) lost++;
                else if (!_timingOpen) break; // with an earlier T the player can hold it and go on in the same way
                continue;
            }
            coming.Ts = 2;
            for (var j = 6; j >= 0; j--)
            {
                coming.Gap2 = (here ? count - i : 6 - i) + j;
                if (CanReach(ref b, hold, n, coming, room)) continue;
                lost++;
            }
        }
        var all = missing == 1 ? cases : cases * 7;
        return lost == all ? 0 : lost == 0 ? 1 : Math.BitIncrement((all - lost) / (double)all);
    }

    /// <summary>
    /// Lower bound of P_n when one T is missing among the visible pieces: probability that it comes after at most k other pieces, for the
    /// largest k for which the T-spin is proven to be ready then. Starts at the k that hi allows and tries `steps` values.
    /// </summary>
    private double EarlyT(ref ProverBoard b, int hold, int n, uint window, int bag, double hi, int budget, int steps)
    {
        var seen = (hold & 7) == T ? 1 : 0;
        for (var i = 0; i < 6; i++) if ((window >> 4 * i & 7) == T) seen++;
        if (n - seen != 1 || hi <= 0) return 0;
        var count = BitOperations.PopCount((uint)(bag & AnyKind));
        var here = (bag >> T & 1) != 0;
        var cases = here ? count + 1 : 7;
        for (var i = Math.Min(cases - 1, (int)Math.Floor(hi * cases + 1e-6) - 1); i >= 0 && steps > 0 && !_aborted; i--, steps--)
            if (Visible(ref b, hold, n, window, 6, bag, budget, i == cases - 1 ? NoLimit : here ? i : count + i)) return i == cases - 1 ? 1 : Math.BitDecrement((i + 1.0) / cases);
        return 0;
    }

    /// <summary>Tests: lower and upper bound from the T arrival alone.</summary>
    internal (double Lo, double Hi) Timing(in ProverState s, int n, ProverStop stop)
    {
        Begin(stop);
        ref var b = ref System.Runtime.CompilerServices.Unsafe.AsRef(in s.Board);
        var hi = TimingBound(ref b, s.Hold, n, s.Window, 6, s.Bag, ProverBounds.Room(ref b, false), RootNodes);
        return (EarlyT(ref b, s.Hold, n, s.Window, s.Bag, hi, WaitBudget, 12), hi);
    }

    private bool CanReach(ref ProverBoard b, int hold, int n, in Coming coming, in ProverRoom room)
    {
        _timingOpen = false;
        return InTime(room, hold & 7, n, coming) && Timed(ref b, hold & 7, n, coming);
    }

    /// <summary>Do the pieces that come before each needed T fit? As ProverBounds.Supply, for known positions of the T pieces.</summary>
    private static bool InTime(in ProverRoom room, int hold, int n, in Coming c)
    {
        var m = hold == T ? 1 : 0; // T-spins that the T pieces so far allow
        if (m >= n) return true;
        var extra = hold is not T and not None ? 1 : 0;
        var others = 0;
        for (var i = 0; i < c.Length; i++)
        {
            if ((c.Window >> 4 * i & 7) != T) { others++; continue; }
            if (others > room[m] + 1 - extra) return false;
            if (++m >= n) return true;
        }
        for (var i = 0; i < c.Ts; i++)
        {
            others += i == 0 ? c.Gap : c.Gap2;
            if (others > room[m] + 1 - extra) return false;
            if (++m >= n) return true;
        }
        return false;
    }

    /// <summary>
    /// Smallest number of pieces that still fit beyond those that come before a needed T in the worst case; negative = a late T is lost.
    /// </summary>
    private static int Slack(ref ProverBoard b, int hold, int n, uint window, int bag)
    {
        hold &= 7;
        var room = ProverBounds.Room(ref b, false);
        var m = hold == T ? 1 : 0;
        var extra = hold is not T and not None ? 1 : 0;
        var (others, slack) = (0, 99);
        for (var i = 0; i < 6 && m < n; i++)
        {
            if ((window >> 4 * i & 7) != T) { others++; continue; }
            slack = Math.Min(slack, room[m++] + 1 - extra - others);
        }
        for (others += LongestWait(bag); m < n; others += 6) slack = Math.Min(slack, room[m++] + 1 - extra - others);
        return slack;
    }

    private static int Effort(int nodes) => nodes <= 0 ? 0 : BitOperations.Log2((uint)nodes) + 1;

    /// <summary>Can the relaxed player make n T-spins? True also when the node limit is reached (_timingOpen).</summary>
    private bool Timed(ref ProverBoard b, int hold, int n, in Coming coming)
    {
        if (n == 0) return true;
        var key = ProverKey.Make(ref b, (uint)hold | (ulong)n << 4 | (ulong)(coming.Window + (coming.Length == 0 ? 0 : 0x111111u >> Empty - 4 * coming.Length)) << 7
            | (ulong)coming.Gap << 31 | (ulong)coming.Gap2 << 35 | (ulong)coming.Ts << 39 | (ulong)coming.Kinds << 41 | (ulong)coming.Left << 48 | 1UL << 53);
        if (_table.Find(key, out var known))
        {
            if (known.Hi(0) < 0.5) return false;
            if (known.Lo(0) > 0.5) return true;
            // searched before with at least as many nodes left
            if (known.Tried(0) >= Effort(_timingLeft)) { _timingOpen = true; return true; }
        }
        var effort = Effort(_timingLeft);
        Tick();
        if (_aborted || --_timingLeft < 0) { _timingOpen = true; return true; }
        var before = Nodes;
        var next = coming;
        var current = next.Take(out var kinds);
        if (n == 1 && (current == T || hold == T) && _moves.HasSpin(ref b)) return true;

        var from = _top;
        if (current == T)
        {
            if (n > 1) Add(ref b, T, hold, n - 1);
            if (hold == None) Store(ref b, T);
            else if (hold != T) AddHeld(ref b, T);
        }
        else
        {
            if (current == Free) AddKinds(ref b, kinds, hold); else Add(ref b, current, hold, n);
            if (hold == None) Store(ref b, current);
            else if (hold == T) { if (n > 1) Add(ref b, T, current, n - 1); }
            else if (hold != current) AddHeld(ref b, current);
        }
        var count = _top - from;
        // tidy boards first: a case that is possible is usually found at once
        for (var i = from + 1; i < _top; i++)
        {
            var m = _stack[i];
            var s = m.Order;
            var j = i - 1;
            for (; j >= from && _stack[j].Order < s; j--) _stack[j + 1] = _stack[j];
            _stack[j + 1] = m;
        }
        var r = false;
        for (var i = 0; i < count && !r; i++)
        {
            var m = _stack[from + i];
            r = InTime(m.Room, m.Hold, m.N, next) && Timed(ref m.Board, m.Hold, m.N, next);
        }
        _top = from;
        if (!r) _table.Put(key, 0, 0, 0, 0, Nodes - before + 1);
        else if (!_timingOpen) _table.Put(key, 0, 1, 1, 0, Nodes - before + 1);
        else if (!_aborted) _table.Put(key, 0, 0, 1, effort, Nodes - before + 1);
        return r;

        void AddHeld(ref ProverBoard b, int keep)
        {
            if (hold == Free) AddKinds(ref b, AnyKind, keep); else Add(ref b, hold, keep, n);
        }

        void AddKinds(ref ProverBoard b, int set, int keep)
        {
            for (var p = 0; p < 7; p++) if ((set >> p & 1) != 0) Add(ref b, p, keep, n);
        }

        void Store(ref ProverBoard b, int keep)
        {
            if (_top == _stack.Length) Array.Resize(ref _stack, _stack.Length * 2);
            ref var to = ref _stack[_top++];
            (to.Board, to.Hold, to.N) = (b, (byte)keep, (byte)n);
            to.Room = ProverBounds.Room(ref b, false);
            to.Order = Simple(ref b);
        }

        void Add(ref ProverBoard b, int piece, int keep, int left)
        {
            var g = Children(ref b, piece, left == 1, false, false, null);
            if (_top + g.Count > _stack.Length) Array.Resize(ref _stack, Math.Max(_top + g.Count, _stack.Length * 2));
            for (var i = 0; i < g.Count; i++)
            {
                ref var to = ref _stack[_top++];
                to = g.Children[i];
                (to.Hold, to.N) = ((byte)keep, (byte)left);
                to.Order = Simple(ref to.Board);
            }
        }
    }
}
