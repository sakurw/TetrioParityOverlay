// Search of one thread: bounds lo <= P_n <= hi of (board, hold, 6 visible pieces, bag). Port of benchmarks/exact_fullboard/src/solver.rs.
//   value(s, n) = max over the placements of the current piece (or the hold swap) of chance(child, n or n - 1)
//   chance      = mean over the piece that is revealed next of value(child, window shifted by it)
// Every number is a pair of bounds, so stopping early (time, or a result outside the window that matters) keeps it correct.
// First "value = 1" is tried with few deviations from the move order along every line (a failure proves nothing), then all moves are
// searched. Several threads run the same search on one table and take the revealed pieces in different orders.
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace TetrioParity.ContinuationRuntime;

/// <summary>Hold: 0..6, 7 = empty, + 8 = no hold for the current piece (hold already used). Window: 6 pieces, 4 bits each, current first.
/// Bag: set the next reveal is drawn from.</summary>
internal struct ProverState
{
    public ProverBoard Board;
    public int Hold, Bag;
    public uint Window;
}

/// <summary>A search shared by the threads: ends at the deadline, on cancellation, or when one thread has the answer.</summary>
internal sealed class ProverStop(long deadline, CancellationToken token, int threads = 1)
{
    private double _lo, _hi = 1;
    public volatile bool Done;

    /// <summary>Threads that work on it.</summary>
    public int Threads => threads;

    /// <summary>Smallest upper bound of the value that a thread has found.</summary>
    public double Hi => Volatile.Read(ref _hi);

    /// <summary>Largest lower bound of the value that a thread has found.</summary>
    public double Lo => Volatile.Read(ref _lo);

    public void Raise(double lo)
    {
        for (var old = Lo; lo > old;)
        {
            var seen = Interlocked.CompareExchange(ref _lo, lo, old);
            if (seen == old) return;
            old = seen;
        }
    }

    public void Lower(double hi)
    {
        for (var old = Hi; hi < old;)
        {
            var seen = Interlocked.CompareExchange(ref _hi, hi, old);
            if (seen == old) return;
            old = seen;
        }
    }

    public bool Expired => Done || token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline;
}

internal sealed partial class ProverWorker
{
    public const double Tolerance = 1e-6;
    private const int NoLimit = ProverParkingGame.NoLimit;
    private const int T = ProverMoves.T, None = 7, Locked = 8, Full = 255, Generations = 1 << 10, NetFrom = 3;
    /// <summary>
    /// Attempts to prove "value = 1" per thread, as (ahead, budget): ahead 0 = Prove (whole window), else Lazy. The threads differ
    /// because some positions are proven much faster in one of the ways.
    /// </summary>
    private static readonly (int Ahead, int Budget)[][] Attempts =
    [
        [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 6), (0, 8), (0, 11), (0, 15)],
        [(1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 6), (1, 9)],
        [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 6), (0, 8), (0, 11), (0, 15)],
        [(2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (2, 6), (2, 9)],
    ];

    /// <summary>
    /// Extra budget of a search among visible pieces only, and its limit while one or two T pieces are missing for the T-spins.
    /// </summary>
    private const int VisibleBonus = 2, WaitBudget = 3, MaxMissing = 2;

    private struct Move
    {
        public ProverBoard Board;
        public ProverRoom Room;
        public byte Hold, N;
        public float Order; // TimingBound only
    }

    /// <summary>Children of (board, piece); merged by Canonical when only one more T-spin counts.</summary>
    private sealed class Generation
    {
        public ProverKey Key;
        public int Count;
        public bool Summed;
        public Move[] Children = [];
        public float[] Sums = [];
    }

    private readonly ProverTable _table;
    private readonly ContinuationProverOrderNet? _net;
    private readonly int _id;
    private readonly ProverMoves _moves = new();
    private readonly ProverBoards _raw = new();
    private readonly Generation?[] _generations = new Generation?[Generations];
    private readonly int[] _seen = new int[512];
    private readonly byte[] _killer = new byte[64];
    private Move[] _stack = new Move[8192]; // moves of all open positions, one block per position
    private float[] _score = new float[256]; // moves being ordered
    private int[] _pick = new int[256];
    private int _top;
    private ProverStop _stop = null!;
    private bool _aborted, _proving;

    public ProverWorker(ProverTable table, ContinuationProverOrderNet? net, int id) => (_table, _net, _id) = (table, net, id);

    /// <summary>Positions looked at since the start.</summary>
    public long Nodes { get; private set; }

    /// <summary>Searches all moves at once instead of trying "value = 1" with few moves first.</summary>
    public bool Refute { get; init; }

    /// <summary>Tests only: no pruning, no merging of equivalent boards.</summary>
    public bool Plain { get; init; }

    private static int BagAfter(int bag, int piece)
    {
        var r = bag & ~(1 << piece);
        return r == 0 ? ContinuationValueConstants.FullBag : r;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Tick()
    {
        if ((++Nodes & 31) == 0 && (_stop.Expired || _proving && _stop.Hi < 1 - 1e-5)) _aborted = true;
    }

    // ------------------------------------------------------------------ entry points

    /// <summary>Bounds of P_n; exact (difference at most Tolerance) unless the search was stopped.</summary>
    public (double Lo, double Hi) Solve(in ProverState s, int n, ProverStop stop)
    {
        Begin(stop);
        ref var board = ref Unsafe.AsRef(in s.Board);
        // On a tall board one thread looks for an upper bound below 1 first. When it finds one, the others stop trying to prove 1.
        var tall = Slack(ref board, s.Hold, n, s.Window, s.Bag) <= TallSlack;
        if (Refute || tall && (_id % 4 == 3 || stop.Threads == 1))
            foreach (var nodes in (ReadOnlySpan<int>)[300, RootNodes])
            {
                stop.Lower(TimingBound(ref board, s.Hold, n, s.Window, 6, s.Bag, ProverBounds.Room(ref board, false), nodes));
                if (_aborted || stop.Hi < 1 - 1e-5) break;
            }
        if (tall && (Refute || _id % 4 == 3) && !_aborted) stop.Raise(EarlyT(ref board, s.Hold, n, s.Window, s.Bag, stop.Hi, WaitBudget, 12));
        if (!Refute && !(tall && _id % 4 == 3))
        {
            _proving = true;
            foreach (var (ahead, budget) in Attempts[_id % Attempts.Length])
            {
                if (_aborted || stop.Hi < 1 - 1e-5) break;
                if (ahead == 0 ? Prove(s, n, budget, 0) : Lazy(ref board, s.Hold, n, s.Window, 6, s.Bag, ahead, budget, 0)) return (1, 1);
            }
            _proving = false;
            _aborted = stop.Expired;
            _top = 0;
        }
        if (_aborted) return (stop.Lo, stop.Hi);
        var (lo, hi) = (stop.Lo, stop.Hi);
        if (hi >= 1 - 1e-5)
        {
            (lo, hi) = Decide(s, n, lo, hi, 1 - 1e-5, 1, 0);
            stop.Lower(hi);
            if (_aborted || lo >= 1 - 1e-5) return (lo, stop.Hi);
        }
        var (lo2, hi2) = Decide(s, n, lo, stop.Hi, -1, 2, 0);
        stop.Lower(hi2);
        return (Math.Max(Math.Max(lo, lo2), stop.Lo), stop.Hi);
    }

    /// <summary>Best bounds that follow from the table: `depth` moves are looked ahead.</summary>
    public (double Lo, double Hi) Collect(in ProverState s, int n, int depth, ProverStop stop)
    {
        Begin(stop);
        return Look(s, n, depth);
    }

    /// <summary>The positions after the best `moves` placements by the move order, for every revealed piece.</summary>
    public List<ProverState> Next(in ProverState s, int moves)
    {
        const int n = 2; // layer of the net that orders the moves
        _top = 0;
        var list = new List<ProverState>();
        var (from, count) = Moves(ref Unsafe.AsRef(in s.Board), s.Hold, n, s.Window, 6, s.Bag, Full);
        for (var i = 0; i < Math.Min(count, moves); i++)
            for (var p = 0; p < 7; p++)
                if ((s.Bag >> p & 1) != 0)
                    list.Add(new ProverState { Board = _stack[from + i].Board, Hold = _stack[from + i].Hold, Window = s.Window >> 4 | (uint)p << 20, Bag = BagAfter(s.Bag, p) });
        _top = 0;
        return list;
    }

    /// <summary>
    /// Tests: a placement after which "P_n = 1" is proven for every revealed piece; N = T-spins still to do after it. Null: not found.
    /// </summary>
    internal (ProverBoard Board, int Hold, int N)? ProvenMove(in ProverState s, int n, ProverStop stop)
    {
        Begin(stop);
        var (from, count) = Moves(ref Unsafe.AsRef(in s.Board), s.Hold, n, s.Window, 6, s.Bag, Full);
        for (var i = 0; i < count; i++) if (_stack[from + i].N == 0) return (_stack[from + i].Board, _stack[from + i].Hold, 0);
        foreach (var budget in (ReadOnlySpan<int>)[0, 1, 2, 3, 4, 6, 9, 15])
            for (var i = 0; i < count && !_aborted; i++)
            {
                var m = _stack[from + i];
                if (ProveChance(ref m, s.Window >> 4, s.Bag, budget, 0)) return (m.Board, m.Hold, m.N);
            }
        return null;
    }

    private void Begin(ProverStop stop)
    {
        (_stop, _aborted, _proving, _top) = (stop, stop.Expired, false, 0);
    }

    private (double Lo, double Hi) Look(in ProverState s, int n, int depth)
    {
        if (_stop.Expired) return (0, 1);
        if (!Possible(ref Unsafe.AsRef(in s.Board), s.Hold, n, s.Window, FirstChances(s.Window, 6, s.Hold), 0)) return (0, 0);
        var (from, count) = Moves(ref Unsafe.AsRef(in s.Board), s.Hold, n, s.Window, 6, s.Bag, Full);
        double lo = 0, hi = 0;
        for (var i = 0; i < count && lo < 1; i++)
        {
            var m = _stack[from + i];
            if (m.N == 0) { lo = hi = 1; break; }
            Known(ref m, s.Window >> 4, s.Bag, out var known);
            double l = 0, h = 0;
            for (var p = 0; p < 7; p++)
            {
                if ((s.Bag >> p & 1) == 0) continue;
                double a = known.Lo(p), b = known.Hi(p);
                if (depth > 1 && b - a > Tolerance)
                {
                    var (x, y) = Look(new ProverState { Board = m.Board, Hold = m.Hold, Window = s.Window >> 4 | (uint)p << 20, Bag = BagAfter(s.Bag, p) }, m.N, depth - 1);
                    (a, b) = (Math.Max(a, x), Math.Min(b, y));
                }
                l += a;
                h += b;
            }
            var k = BitOperations.PopCount((uint)s.Bag);
            lo = Math.Max(lo, l / k);
            hi = Math.Max(hi, h / k);
        }
        _top = from;
        return (Math.Min(lo, 1), Math.Min(hi, 1));
    }

    /// <summary>Bounds of a child for every revealed piece from the table and the piece supply.</summary>
    private void Known(ref Move m, uint window, int bag, out ProverRecord known)
    {
        if (!_table.Find(ChanceKey(ref m.Board, m.Hold, m.N, window, bag), out known)) known.Clear();
        ProverRecord fewer = default;
        var limited = m.N > 1 && _table.Find(ChanceKey(ref m.Board, m.Hold, m.N - 1, window, bag), out fewer);
        for (var p = 0; p < 7; p++)
        {
            if ((bag >> p & 1) == 0) continue;
            var u = Plain ? 1 : (float)ProverBounds.Supply(m.Room, m.Hold, window | (uint)p << 20, 6, BagAfter(bag, p), m.N);
            if (u is > 0 and < 1) u = MathF.BitIncrement(u);
            known.Merge(p, 0, limited ? Math.Min(u, fewer.Hi(p)) : u, 0);
        }
    }

    // ------------------------------------------------------------------ keys and tests

    private static ProverKey ChanceKey(ref ProverBoard b, int hold, int n, uint window, int bag) =>
        ProverKey.Make(ref b, (uint)hold | (ulong)n << 4 | (ulong)bag << 7 | (ulong)window << 14);

    /// <summary>
    /// Index of the arrival by which m more T-spins must be done (a T piece can only be spun or held); -1 = after the window.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Due(uint window, int length, int hold, int m)
    {
        var need = (hold & 7) == T ? m : m + 1;
        for (var i = 0; i < length; i++)
            if ((window >> 4 * i & 7) == T && --need == 0) return i;
        return -1;
    }

    /// <summary>Number of visible pieces up to the last chance for the first T-spin; 0 = not visible.</summary>
    private static int FirstChances(uint window, int length, int hold) => Due(window, length, hold, 1) + 1;

    /// <summary>May n T-spins still be possible? first / all = pieces up to the last chance for the first / n-th T-spin (0 = not known).</summary>
    private bool Possible(ref ProverBoard b, int hold, int n, uint window, int first, int all)
    {
        if (Plain) return true;
        int i = 0, j = 0, k = 0;
        if (first > 0) Count(first);
        var checkFirst = first > 0 && i + j + k <= 4;
        var checkAll = n >= 2 && all is > 0 and <= 7;
        if (!checkFirst && !checkAll) return true;
        Span<int> rows = stackalloc int[20];
        rows.Clear();
        var top = ProverBoard.Top(b);
        for (var x = 0; x < 10; x++)
            for (var v = ProverBoard.At(ref b, x); v != 0; v &= v - 1) rows[BitOperations.TrailingZeroCount(v)] |= 1 << x;
        if (checkFirst)
        {
            var x = ProverBounds.FeasibleIndex(i, j, k);
            uint m = ProverBounds.RowFeasible(0, x) ? ProverMoves.Full20 & ~((1u << top) - 1) : 0;
            for (var y = 0; y < top; y++) if (ProverBounds.RowFeasible(rows[y], x)) m |= 1u << y;
            if (m != 0)
            {
                var open = ProverBounds.OpenCells(ref b);
                uint closed = 0;
                for (var c = 0; c < 10; c++) closed |= ~ProverBoard.At(ref b, c) & ~ProverBoard.At(ref open, c);
                m &= ~closed;
            }
            if (m == 0) return false;
        }
        if (checkAll)
        {
            Count(all);
            var x = ProverBounds.FeasibleIndex(i, j + n - 1, k);
            Span<int> empty = stackalloc int[11];
            empty.Clear();
            var ok = 0;
            foreach (var r in rows)
            {
                empty[10 - BitOperations.PopCount((uint)r)]++;
                if (ProverBounds.RowFeasible(r, x)) ok++;
            }
            empty[10] += 20; // rows above the field can come down
            var (left, sum) = (n, 0);
            for (var c = 1; c < 11 && left > 0; c++)
            {
                var t = Math.Min(left, empty[c]);
                sum += t * c;
                left -= t;
            }
            if (ok < n && !ProverBounds.RowFeasible(0, x) || sum > 4 * all) return false;
        }
        return true;

        void Count(int length)
        {
            (i, j, k) = (0, 0, 0);
            for (var a = 0; a <= length; a++)
                switch (a < length ? window >> 4 * a & 7 : (uint)hold & 7)
                {
                    case 0: i++; break;
                    case 1 or 2: j++; break;
                    case 3 or 4 or 6: k++; break;
                }
        }
    }

    // ------------------------------------------------------------------ moves

    private Generation Children(ref ProverBoard b, int piece, bool last, bool raw, bool sums, Generation? inUse)
    {
        var key = ProverKey.Make(ref b, (uint)piece | (last ? 8UL : 0) | (raw ? 16UL : 0) | 32);
        ref var slot = ref _generations[(int)(key.Hash & (Generations - 1))];
        if (slot is null || slot == inUse && !slot.Key.Is(key)) slot = new Generation();
        var g = slot;
        if (!g.Key.Is(key))
        {
            _raw.Count = 0;
            _moves.Expand(ref b, piece, _raw);
            if (g.Children.Length < _raw.Count) g.Children = new Move[Math.Max(_raw.Count, 32)];
            if (last) _seen.AsSpan().Clear();
            var kept = 0;
            for (var i = 0; i < _raw.Count; i++)
            {
                ref var c = ref g.Children[kept];
                c.Board = _raw.Items[i];
                if (!raw) c.Room = ProverBounds.Room(ref c.Board, last);
                if (!last || IsNew(g.Children, kept)) kept++;
            }
            (g.Key, g.Count, g.Summed) = (key, kept, false);
        }
        if (sums && !g.Summed)
        {
            const int width = ContinuationProverOrderNet.Width;
            if (g.Sums.Length < g.Count * width) g.Sums = new float[g.Children.Length * width];
            Span<float> parent = stackalloc float[width];
            if (piece != T && g.Count > 0) _net!.Board(ref b, parent);
            for (var i = 0; i < g.Count; i++)
            {
                var to = g.Sums.AsSpan(i * width, width);
                if (piece == T) _net!.Board(ref g.Children[i].Board, to);
                else _net!.BoardFrom(ref b, parent, ref g.Children[i].Board, to);
            }
            g.Summed = true;
        }
        return g;
    }

    /// <summary>Is the board of moves[at] different from all before it? _seen is only a filter: a board kept twice costs time, not correctness.</summary>
    private bool IsNew(Move[] moves, int at)
    {
        ref var b = ref moves[at].Board;
        var h = (int)(ProverKey.Make(ref b, 0).Hash & 511);
        for (var tries = 0; tries < 64; tries++, h = (h + 1) & 511)
        {
            if (_seen[h] == 0) { _seen[h] = at + 1; return true; }
            if (ProverBoard.Same(moves[_seen[h] - 1].Board, b)) return false;
        }
        return true;
    }

    /// <summary>
    /// All moves of a decision as a block of _stack, best first; the caller resets _top. Order: net, or a simple rule near the end of
    /// the visible window. With a limited budget only the best budget + 1 moves are kept, and merged boards are made for these only.
    /// </summary>
    private (int From, int Count) Moves(ref ProverBoard b, int hold, int n, uint window, int length, int bag, int budget)
    {
        const int width = ContinuationProverOrderNet.Width, store = 2 << 16;
        var net = length > NetFrom ? _net : null;
        var raw = budget != Full;
        var current = (int)(window & 7);
        var rest = window >> 4;
        Span<float> context = stackalloc float[width];
        Generation? first = null, second = null;
        var count = 0;
        for (var i = 0; i < 2; i++)
        {
            if (i == 1 && (hold >= None || hold == current)) break;
            var (piece, keep) = i == 0 ? (current, hold >= Locked ? hold - Locked : hold) : (hold, current);
            var m = n - (piece == T ? 1 : 0);
            var g = Children(ref b, piece, m == 1 && !raw && !Plain, raw, net is not null && m > 0, first);
            if (i == 0) first = g; else second = g;
            if (count + g.Count + 1 > _score.Length) GrowScores(count + g.Count + 1);
            for (var c = 0; c < g.Count; c++) _pick[count + c] = i << 16 | c;
            var score = _score.AsSpan(count, g.Count);
            if (m == 0) score.Fill(float.MaxValue);
            else if (net is not null)
            {
                net.Context(keep, rest, length - 1, bag, context);
                net.Scores(g.Sums, context, m, score);
            }
            else for (var c = 0; c < g.Count; c++) score[c] = Simple(ref g.Children[c].Board);
            count += g.Count;
        }
        if (hold == None) // store the current piece; the next one has to be placed
        {
            _pick[count] = store;
            if (net is not null)
            {
                Span<float> sum = stackalloc float[width];
                net.Board(ref b, sum);
                net.Context(current, rest, length - 1, bag, context);
                net.Scores(sum, context, n, _score.AsSpan(count, 1));
            }
            else _score[count] = Simple(ref b);
            count++;
        }
        var kept = raw ? Math.Min(count, budget + 1) : count;
        Sort(count, kept);
        var from = _top;
        if (from + kept > _stack.Length) Array.Resize(ref _stack, Math.Max(from + kept, _stack.Length * 2));
        _top += kept;
        for (var i = 0; i < kept; i++)
        {
            ref var to = ref _stack[from + i];
            var pick = _pick[i];
            if (pick == store) (to.Board, to.Hold, to.N) = (b, (byte)(current + Locked), (byte)n);
            else if (pick < 1 << 16)
            {
                to = first!.Children[pick];
                (to.Hold, to.N) = ((byte)(hold >= Locked ? hold - Locked : hold), (byte)(current == T ? n - 1 : n));
            }
            else
            {
                to = second!.Children[pick & 0xFFFF];
                (to.Hold, to.N) = ((byte)current, (byte)(hold == T ? n - 1 : n));
            }
            if ((raw || pick == store) && to.N > 0) to.Room = ProverBounds.Room(ref to.Board, raw && to.N == 1 && !Plain);
        }
        return (from, kept);
    }

    /// <summary>Brings the `kept` best of _score / _pick to the front, best first: selection for a few, insertion sort for more.</summary>
    private void Sort(int count, int kept)
    {
        var score = _score.AsSpan(0, count);
        var pick = _pick.AsSpan(0, count);
        if (kept <= 3)
            for (var i = 0; i < kept; i++)
            {
                var best = i;
                for (var j = i + 1; j < score.Length; j++) if (score[j] > score[best]) best = j;
                (score[i], score[best]) = (score[best], score[i]);
                (pick[i], pick[best]) = (pick[best], pick[i]);
            }
        else
            for (var i = 1; i < score.Length; i++)
            {
                var (s, p) = (score[i], pick[i]);
                var j = i - 1;
                for (; j >= 0 && score[j] < s; j--) (score[j + 1], pick[j + 1]) = (score[j], pick[j]);
                (score[j + 1], pick[j + 1]) = (s, p);
            }
    }

    private void GrowScores(int needed)
    {
        Array.Resize(ref _score, Math.Max(needed, _score.Length * 2));
        Array.Resize(ref _pick, _score.Length);
    }

    /// <summary>Move ordering without a net: few holes, low and even surface.</summary>
    private static float Simple(ref ProverBoard b)
    {
        int holes = 0, bumps = 0, sum = 0, before = -1;
        for (var x = 0; x < 10; x++)
        {
            var v = ProverBoard.At(ref b, x);
            var h = 32 - BitOperations.LeadingZeroCount(v);
            holes += h - BitOperations.PopCount(v);
            if (before >= 0) bumps += Math.Min(Math.Abs(h - before), 4);
            sum += h;
            before = h;
        }
        return -(4 * holes + bumps) - 0.1f * sum;
    }

    // ------------------------------------------------------------------ search

    /// <summary>
    /// The visible pieces suffice for n T-spins whatever comes later (false with a limited budget: not found). With one or two T
    /// pieces too few among them the last T-spins have to be certain by ProverMoves.Wait; `bag` = set the pieces after the window come from.
    /// limit: the T may be late, only cases with at most so many other pieces between the window and the T count.
    /// </summary>
    private bool Visible(ref ProverBoard b, int hold, int n, uint window, int length, int bag, int budget, int limit = NoLimit)
    {
        if (n == 0) return true;
        var spins = (hold & 7) == T ? 1 : 0;
        for (var i = 0; i < length; i++) if ((window >> 4 * i & 7) == T) spins++;
        if (length == 0) return false;
        if (spins < n) return spins >= n - MaxMissing && !Plain && VisibleWait(ref b, hold, n, window, length, bag, n - spins, Math.Min(budget, WaitBudget), limit);
        var due = Due(window, length, hold, n);
        if (due >= 0) length = due + 1;
        if (length == 1) // last chance: only a T-spin now helps, and only one is possible
            return n == 1 && (hold == T || (window & 7) == T) && _moves.HasSpin(ref b);
        if (length == 2 && !Plain) return Possible(ref b, hold, n, window, 2, 2) && VisibleTwo(ref b, hold, n, window);
        // a last piece that is not T can only be swapped for a held T, so its kind does not matter
        var end = 4 * (length - 1);
        var kind = window >> end & 7;
        window = window & (1u << end) - 1 | (kind == T ? (uint)T : 3u) << end;
        var key = VisibleKey(ref b, hold, n, window, length, 0);
        if (_table.Find(key, out var known) && (known.Hi(0) < 0.5 || known.Lo(0) > 0.5 || known.Tried(0) > budget)) return known.Lo(0) > 0.5;
        Tick();
        if (_aborted) return false;
        var before = Nodes;
        var r = false;
        var first = FirstChances(window, length, hold);
        if (Possible(ref b, hold, n, window, first == 0 ? length : first, length))
        {
            var (from, count) = Moves(ref b, hold, n, window, length, ContinuationValueConstants.FullBag, budget);
            for (var i = 0; i < count && !r; i++) r = _stack[from + i].N == 0;
            for (var i = 0; i < count && !r && !_aborted; i++)
            {
                var m = _stack[from + i];
                if (!Plain && ProverBounds.Supply(m.Room, m.Hold, window >> 4, length - 1, 0, m.N) == 0) continue;
                r = Visible(ref m.Board, m.Hold, m.N, window >> 4, length - 1, bag, budget == Full ? Full : budget - i, limit);
            }
            _top = from;
        }
        if (_aborted && !r) return false;
        _table.Put(key, 0, r ? 1 : 0, r || budget != Full ? 1 : 0, r ? 0 : Math.Min(budget + 1, 255), Nodes - before + 1);
        return r;
    }

    private static ProverKey VisibleKey(ref ProverBoard b, int hold, int n, uint window, int length, int bag, int limit = 0) =>
        ProverKey.Make(ref b, (uint)hold | (ulong)n << 4 | (ulong)(window + (0x111111u >> 4 * (6 - length))) << 7 | (ulong)bag << 31 | (ulong)limit << 38 | 1UL << 55);

    /// <summary>Part of Visible with `missing` T pieces too few: never proves that something is impossible.</summary>
    private bool VisibleWait(ref ProverBoard b, int hold, int n, uint window, int length, int bag, int missing, int budget, int limit)
    {
        if (missing > 1 && limit < NoLimit) return false;
        var key = VisibleKey(ref b, hold, n, window, length, bag, limit);
        if (_table.Find(key, out var known) && (known.Lo(0) > 0.5 || known.Tried(0) > budget)) return known.Lo(0) > 0.5;
        Tick();
        if (_aborted) return false;
        var before = Nodes;
        var r = false;
        var current = (int)(window & 7);
        var games = _moves.GamesPlayed;
        // every placement that leaves only the T-spins to do whose T is missing; the pieces after this one are parked until it comes
        for (var i = 0; i < 2 && !r; i++)
        {
            if (i == 1 && (hold >= None || hold == current)) break;
            var piece = i == 0 ? current : hold;
            if (n - (piece == T ? 1 : 0) != missing) continue;
            var g = Children(ref b, piece, false, true, false, null);
            for (var c = 0; c < g.Count && !r && !_aborted; c++)
            {
                r = _moves.Wait(ref g.Children[c].Board, i == 1 ? current : hold >= Locked ? hold - Locked : hold, window >> 4, length - 1, bag, missing, limit);
                // boards with several T-spins and new parking games can take a millisecond each
                if (!r && ((c & 3) == 3 || _moves.GamesPlayed != games)) (games, _aborted) = (_moves.GamesPlayed, _stop.Expired);
            }
        }
        if (!r && length > 1)
        {
            var (from, count) = Moves(ref b, hold, n, window, length, ContinuationValueConstants.FullBag, budget);
            for (var i = 0; i < count && !r && !_aborted; i++)
            {
                var m = _stack[from + i];
                r = Visible(ref m.Board, m.Hold, m.N, window >> 4, length - 1, bag, budget - i, limit);
            }
            _top = from;
        }
        if (_aborted && !r) return false;
        _table.Put(key, 0, r ? 1 : 0, 1, r ? 0 : budget + 1, Nodes - before + 1);
        return r;
    }

    /// <summary>Most non-T pieces that can come before the next T when the bag set is `bag`.</summary>
    internal static int LongestWait(int bag) => BitOperations.PopCount((uint)bag) + ((bag >> T & 1) != 0 ? -1 : 6);

    /// <summary>Visible for two pieces, all moves: for one placement the T-spin test is faster than ordering and the table.</summary>
    private bool VisibleTwo(ref ProverBoard b, int hold, int n, uint window)
    {
        Tick();
        var (current, next) = ((int)(window & 7), (int)(window >> 4 & 7));
        for (var i = 0; i < 2; i++)
        {
            if (i == 1 && (hold >= None || hold == current)) break;
            var (piece, keep) = i == 0 ? (current, hold >= Locked ? hold - Locked : hold) : (hold, current);
            var m = n - (piece == T ? 1 : 0);
            if (m > 1 || m == 1 && keep != T && next != T) continue;
            var g = Children(ref b, piece, false, true, false, null);
            if (m == 0 && g.Count > 0) return true;
            for (var c = 0; c < g.Count; c++) if (_moves.HasSpin(ref g.Children[c].Board)) return true;
        }
        return hold == None && n == 1 && next == T && _moves.HasSpin(ref b);
    }

    /// <summary>
    /// Bounds of a decision, given bounds that are already known (lo0, hi0). The difference is at most Tolerance when the value lies
    /// inside (a, z) and nothing was stopped.
    /// </summary>
    private (double Lo, double Hi) Decide(in ProverState s, int n, double lo0, double hi0, double a, double z, int ply)
    {
        Tick();
        if (_aborted) return (lo0, hi0);
        ref var board = ref Unsafe.AsRef(in s.Board);
        var sure = Due(s.Window, 6, s.Hold, n) >= 0; // all chances for the T-spins are visible: the value is 0 or 1
        if (lo0 == 0 || sure)
        {
            if (Visible(ref board, s.Hold, n, s.Window, 6, s.Bag, Full)) return (1, 1);
            if (_aborted) return (lo0, hi0);
        }
        if (sure || !Possible(ref board, s.Hold, n, s.Window, FirstChances(s.Window, 6, s.Hold), 0)) return (0, 0);
        if (ply < TimingPlies && Slack(ref board, s.Hold, n, s.Window, s.Bag) <= TallSlack)
        {
            hi0 = Math.Min(hi0, TimingBound(ref board, s.Hold, n, s.Window, 6, s.Bag, ProverBounds.Room(ref board, false), TimingNodes));
            if (_aborted || hi0 <= Math.Max(a, lo0)) return (lo0, Math.Max(hi0, lo0));
            // the same for the player: certain whenever the T comes early enough
            lo0 = Math.Max(lo0, EarlyT(ref board, s.Hold, n, s.Window, s.Bag, hi0, 1, ply == 0 ? 12 : 1));
            if (_aborted || lo0 >= hi0 - Tolerance) return (Math.Min(lo0, hi0), hi0);
        }
        var (from, count) = Moves(ref board, s.Hold, n, s.Window, 6, s.Bag, Full);
        var (lo, hi) = (lo0, 0.0);
        for (var i = 0; i < count; i++)
        {
            var m = _stack[from + i];
            var (l, h) = Chance(ref m, s.Window >> 4, s.Bag, Math.Max(a, lo), Math.Min(z, hi0), ply);
            lo = Math.Max(lo, l);
            hi = Math.Max(hi, h);
            if (_aborted || lo >= z || lo >= hi0 - Tolerance) { hi = hi0; break; }
        }
        _top = from;
        return (lo, Math.Min(Math.Max(hi, lo), hi0));
    }

    /// <summary>Order in which a thread takes the revealed pieces: the piece that failed last, then from a different start per thread.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int Reveal(int i, int killer) => i == 0 ? killer : (i - 1 + 2 * _id) % 7;

    /// <summary>Mean over the revealed piece; window = 5 visible pieces, bag = set the reveal is drawn from.</summary>
    private (double Lo, double Hi) Chance(ref Move m, uint window, int bag, double a, double z, int ply)
    {
        if (m.N == 0) return (1, 1);
        var k = BitOperations.PopCount((uint)bag);
        a = a * k + 1e-9;
        z = z * k - 1e-9;
        Known(ref m, window, bag, out var known);
        double lo = 0, hi = 0;
        for (var p = 0; p < 7; p++)
        {
            if ((bag >> p & 1) == 0) continue;
            lo += known.Lo(p);
            hi += known.Hi(p);
        }
        var key = ChanceKey(ref m.Board, m.Hold, m.N, window, bag);
        ref var killer = ref _killer[Math.Min(ply, 63)];
        var last = (int)killer;
        for (var i = 0; i < 8; i++)
        {
            if (hi <= a || lo >= z || hi - lo <= Tolerance * 0.5) break;
            var p = Reveal(i, last);
            if ((bag >> p & 1) == 0 || i > 0 && p == last) continue;
            double l = known.Lo(p), h = known.Hi(p);
            if (h - l <= Tolerance) continue;
            if (_table.Find(key, out var now)) // another thread may have finished this piece
            {
                double nl = Math.Max(l, now.Lo(p)), nh = Math.Min(h, now.Hi(p));
                lo += nl - l;
                hi += nh - h;
                (l, h) = (nl, nh);
                if (h - l <= Tolerance || hi <= a || lo >= z) continue;
            }
            var before = Nodes;
            var t = new ProverState { Board = m.Board, Hold = m.Hold, Window = window | (uint)p << 20, Bag = BagAfter(bag, p) };
            var (x, y) = Decide(t, m.N, l, h, a - (hi - h), z - (lo - l), ply + 1);
            if (_aborted && x <= l) break;
            _table.Put(key, p, x, y, 0, Nodes - before);
            lo += x - l;
            hi += y - h;
            if (_aborted) break;
            if (hi <= a) killer = (byte)p;
        }
        return (Math.Max(lo, 0) / k, Math.Min(hi / k, 1));
    }

    /// <summary>Tries to prove "value = 1" looking only at the moves near the top of the order: the i-th best move costs i, `budget` in all along
    /// a line (a failure proves nothing).</summary>
    private bool Prove(in ProverState s, int n, int budget, int ply)
    {
        Tick();
        if (_aborted) return false;
        ref var board = ref Unsafe.AsRef(in s.Board);
        if (Visible(ref board, s.Hold, n, s.Window, 6, s.Bag, budget + VisibleBonus)) return true;
        if (_aborted || Due(s.Window, 6, s.Hold, n) >= 0) return false;
        if (!Possible(ref board, s.Hold, n, s.Window, FirstChances(s.Window, 6, s.Hold), 0)) return false;
        var (from, count) = Moves(ref board, s.Hold, n, s.Window, 6, s.Bag, Full);
        var r = false;
        // a move into a position that is already proven for every reveal ends the search at once
        for (var i = 0; i < count && !r; i++)
        {
            ref var m = ref _stack[from + i];
            if (m.N == 0) r = true;
            else if (n > 1 && _table.Find(ChanceKey(ref m.Board, m.Hold, m.N, s.Window >> 4, s.Bag), out var known))
            {
                r = true;
                for (var p = 0; p < 7 && r; p++) r = (s.Bag >> p & 1) == 0 || known.Lo(p) >= 1;
            }
            // found by a thread that proves with Lazy, or a fact about the board for any queue
            if (!r && n > 1) r = LazyKnown(ref m.Board, m.Hold, m.N, s.Window >> 4, 5, s.Bag);
        }
        for (var i = 0; i < Math.Min(count, budget + 1) && !r && !_aborted; i++)
        {
            var m = _stack[from + i];
            r = ProveChance(ref m, s.Window >> 4, s.Bag, budget - i, ply);
        }
        _top = from;
        return r;
    }

    private bool ProveChance(ref Move m, uint window, int bag, int budget, int ply)
    {
        if (m.N == 0) return true;
        if (!Plain)
            for (var p = 0; p < 7; p++)
                if ((bag >> p & 1) != 0 && ProverBounds.Supply(m.Room, m.Hold, window | (uint)p << 20, 6, BagAfter(bag, p), m.N) < 1) return false;
        var key = ChanceKey(ref m.Board, m.Hold, m.N, window, bag);
        ref var killer = ref _killer[Math.Min(ply, 63)];
        var last = (int)killer;
        for (var i = 0; i < 8; i++)
        {
            var p = Reveal(i, last);
            if ((bag >> p & 1) == 0 || i > 0 && p == last) continue;
            if (_table.Find(key, out var known))
            {
                for (var q = 0; q < 7; q++)
                    if ((bag >> q & 1) != 0 && (known.Hi(q) < 1 || known.Tried(q) > budget && known.Lo(q) < 1)) return false;
                if (known.Lo(p) >= 1) continue;
            }
            var before = Nodes;
            var t = new ProverState { Board = m.Board, Hold = m.Hold, Window = window | (uint)p << 20, Bag = BagAfter(bag, p) };
            var ok = Prove(t, m.N, budget, ply + 1);
            if (_aborted && !ok) return false;
            _table.Put(key, p, ok ? 1 : 0, 1, ok ? 0 : budget + 1, Nodes - before);
            if (ok) continue;
            killer = (byte)p;
            return false;
        }
        return true;
    }
}
