// Sound tests of the prover: each one can only show that n T-spins are impossible, or that two boards have the same value.
// Port of the "sound tests" of benchmarks/exact_fullboard/src/solver.rs (docs/EXACT_FULLBOARD_20261222.md, section 2).
using System.Numerics;
using System.Runtime.CompilerServices;

namespace TetrioParity.ContinuationRuntime;

/// <summary>Limit of the non-T pieces that still fit before the m-th T-spin, m = 1..5 (at most 100).</summary>
[InlineArray(5)]
internal struct ProverRoom
{
    private sbyte _pieces;
}

internal static class ProverBounds
{
    private const uint Full20 = ProverMoves.Full20;
    private const int T = ProverMoves.T;

    /// <summary>Extends the seeds f through the empty cells e (4-connected).</summary>
    private static void Grow(ref ProverBoard f, ref ProverBoard e)
    {
        bool more;
        do
        {
            more = false;
            for (var x = 0; x < 10; x++)
            {
                var side = (x > 0 ? ProverBoard.At(ref f, x - 1) : 0) | (x < 9 ? ProverBoard.At(ref f, x + 1) : 0);
                var ex = ProverBoard.At(ref e, x);
                ref var fx = ref ProverBoard.At(ref f, x);
                var s = side & ex & ~fx;
                if (s == 0) continue;
                fx |= Run(s, ex);
                more = true;
            }
        } while (more);

        // whole vertical runs of e that contain a seed
        static uint Run(uint s, uint e)
        {
            var g = (((e + s) ^ e) & e) | s; // upwards by carries
            // downwards by doubling, 20 bits
            var p = e;
            g |= p & (g >> 1); p &= p >> 1;
            g |= p & (g >> 2); p &= p >> 2;
            g |= p & (g >> 4); p &= p >> 4;
            g |= p & (g >> 8); p &= p >> 8;
            return g | (p & (g >> 16));
        }
    }

    /// <summary>Is there an empty cell below a filled one?</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool Covered(ref ProverBoard b)
    {
        uint c = 0;
        for (var x = 0; x < 10; x++) { var v = ProverBoard.At(ref b, x); c |= v & (v + 1); }
        return c != 0;
    }

    /// <summary>
    /// Empty cells that a piece could ever cover before the next line clear: 4-connected to the space above row 19, or in a closed
    /// cavity of at least 4 cells (a kick can jump into one). The other empty cells are "dead" until a clear.
    /// </summary>
    public static ProverBoard OpenCells(ref ProverBoard b) => OpenCells(ref b, Covered(ref b));

    private static ProverBoard OpenCells(ref ProverBoard b, bool covered)
    {
        Unsafe.SkipInit(out ProverBoard e);
        Unsafe.SkipInit(out ProverBoard f);
        for (var x = 0; x < 10; x++)
        {
            var v = ProverBoard.At(ref b, x);
            ProverBoard.At(ref e, x) = ~v & Full20;
            ProverBoard.At(ref f, x) = v == 0 ? Full20 : Full20 & ~((2u << BitOperations.Log2(v)) - 1);
        }
        if (!covered) return e;
        Grow(ref f, ref e);
        Unsafe.SkipInit(out ProverBoard rest);
        var n = 0;
        for (var x = 0; x < 10; x++)
        {
            var v = ProverBoard.At(ref e, x) & ~ProverBoard.At(ref f, x);
            ProverBoard.At(ref rest, x) = v;
            n += BitOperations.PopCount(v);
        }
        while (n >= 4)
        {
            // a cavity of 4 or more cells has a cell with two neighbours
            uint two = 0, left = 0;
            var at = -1;
            for (var x = 0; x < 10; x++)
            {
                var c = ProverBoard.At(ref rest, x);
                if (at < 0 && c != 0) at = x;
                var right = x < 9 ? ProverBoard.At(ref rest, x + 1) : 0;
                var (u, d) = (c << 1, c >> 1);
                two |= c & ((u & d) | (left & right) | ((u | d) & (left | right)));
                left = c;
            }
            if (two == 0) break;
            var part = new ProverBoard();
            var first = ProverBoard.At(ref rest, at);
            part[at] = first & ~(first + (first & (0 - first))); // lowest vertical run
            Grow(ref part, ref rest);
            var k = 0;
            for (var x = 0; x < 10; x++) k += BitOperations.PopCount(part[x]);
            for (var x = 0; x < 10; x++)
            {
                rest[x] &= ~part[x];
                if (k >= 4) f[x] |= part[x];
            }
            n -= k;
        }
        return f;
    }

    /// <summary>
    /// Room of the board: a row can never be completed without a T, so each row keeps one empty cell; a T-spin removes at most 3 rows.
    /// canonical: also replaces the board by its representative.
    /// </summary>
    public static ProverRoom Room(ref ProverBoard b, bool canonical)
    {
        Unsafe.SkipInit(out ProverRoom room);
        var empty = 200;
        for (var x = 0; x < 10; x++) empty -= BitOperations.PopCount(ProverBoard.At(ref b, x));
        for (var m = 1; m < 5; m++) room[m] = (sbyte)Math.Min(100, (empty - 20 + 26 * m) / 4);
        // with 8 empty rows on top at least 15 pieces fit, and at most 12 can come before the first T
        var free = ProverBoard.Top(b) <= 12;
        room[0] = 15;
        if (free && !canonical) return room;
        var covered = Covered(ref b);
        if (free && !covered) return room;
        var o = OpenCells(ref b, covered);
        var open = 0;
        uint closed = 0;
        for (var x = 0; x < 10; x++)
        {
            var e = ~ProverBoard.At(ref b, x) & Full20;
            var ox = ProverBoard.At(ref o, x);
            open += BitOperations.PopCount(ox);
            closed |= e & ~ox;
        }
        if (!free) room[0] = (sbyte)Math.Min(100, (open - (20 - BitOperations.PopCount(closed))) / 4);
        // the representative has the same open cells and the same closed rows, so room[0], the only one in use then, is the same
        if (canonical && closed != 0) Canonical(ref b, ref o, closed);
        return room;
    }

    /// <summary>
    /// One representative for all boards that are the same as long as only the first T-spin counts (n = 1). A dead cell can matter
    /// in two ways: its row can not be completed, and it is an empty corner of a T whose centre is an open cell diagonal to it.
    /// Dead cells without an open diagonal neighbour are filled; a row that loses its last dead cell that way gets one hole back
    /// at a fixed place where no piece, corner test or cavity can notice it.
    /// </summary>
    private static void Canonical(ref ProverBoard b, ref ProverBoard o, uint closed)
    {
        Unsafe.SkipInit(out ProverBoard r);
        Unsafe.SkipInit(out ProverBoard holes);
        Unsafe.SkipInit(out ProverBoard near);
        uint kept = 0;
        for (var x = 0; x < 10; x++)
        {
            var (v, ox) = (ProverBoard.At(ref b, x), ProverBoard.At(ref o, x));
            var dead = ~v & Full20 & ~ox;
            var side = (x > 0 ? ProverBoard.At(ref o, x - 1) : 0) | (x < 9 ? ProverBoard.At(ref o, x + 1) : 0);
            var diagonal = side << 1 | side >> 1;
            ProverBoard.At(ref near, x) = diagonal | side | ox | ox << 1 | ox >> 1;
            var hole = dead & diagonal;
            ProverBoard.At(ref holes, x) = hole;
            kept |= hole;
            ProverBoard.At(ref r, x) = (v | dead) & ~hole;
        }
        for (var m = closed & ~kept; m != 0; m &= m - 1) // blocked rows without a kept dead cell
        {
            var y = BitOperations.TrailingZeroCount(m);
            var at = -1;
            for (var x = 0; x < 10 && at < 0; x++)
            {
                var t = holes[x] << 1 | holes[x] >> 1 | near[x];
                if (x > 0) t |= holes[x - 1];
                if (x < 9) t |= holes[x + 1];
                if ((t >> y & 1) == 0) at = x;
            }
            if (at < 0) return;
            r[at] &= ~(1u << y);
            holes[at] |= 1u << y;
        }
        b = r;
    }

    /// <summary>
    /// Probability that the m-th T piece comes early enough for the room, minimum over m &lt;= n: an upper bound of the value.
    /// Non-T pieces drawn before it have to be placed, except one that may stay in hold. w = `length` visible pieces, 4 bits each; bag 0 = unknown: no piece after w.
    /// </summary>
    public static double Supply(in ProverRoom room, int hold, uint w, int length, int bag, int n)
    {
        hold &= 7;
        var have = hold == T ? 1 : 0;
        var extra = hold != T && hold != 7 ? 1 : 0;
        var best = 1.0;
        for (var m = have + 1; m <= n; m++)
        {
            var need = m - have; // draws of T needed
            var cap = room[m - 1] + 1 - extra; // non-T draws that fit
            int t = 0, other = 0;
            var p = 2.0;
            for (var i = 0; i < length; i++)
            {
                if ((w >> 4 * i & 7) != T) { other++; continue; }
                if (++t == need) { p = other <= cap ? 1 : 0; break; }
            }
            if (p > 1)
            {
                if (bag == 0) return 0;
                for (var g = bag; ; g = 127)
                {
                    var s = BitOperations.PopCount((uint)g);
                    if ((g >> T & 1) != 0)
                    {
                        if (++t == need)
                        {
                            // other + 0..s-1 non-T pieces before it, all equally likely
                            p = Math.Clamp(cap - other + 1, 0, s) / (double)s;
                            break;
                        }
                        other += s - 1;
                    }
                    else other += s;
                    if (other > cap) { p = 0; break; }
                }
            }
            best = Math.Min(best, p);
            if (best == 0) break;
        }
        return best;
    }

    /// <summary>
    /// Bit (i, j, k) of [row pattern]: the empty cells of the row can be covered by one T (at most 3 contiguous cells), i pieces I
    /// (4), j pieces J / L (3) and k pieces O / S / Z (2). Relaxed: only the footprint in this row counts.
    /// </summary>
    private static readonly ulong[] Feasible = BuildFeasible();

    public static int FeasibleIndex(int i, int j, int k) => (Math.Min(i, 3) * 6 + Math.Min(j, 5)) * 8 + Math.Min(k, 7);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool RowFeasible(int row, int index) => (Feasible[row * 3 + (index >> 6)] >> index & 1) != 0;

    private static ulong[] BuildFeasible()
    {
        var v = new ulong[1024 * 3];
        for (var row = 0; row < 1024; row++)
            for (var i = 0; i < 4; i++)
                for (var j = 0; j < 6; j++)
                    for (var k = 0; k < 8; k++)
                    {
                        if (!Cover(~row & 1023, 1, i, j, k)) continue;
                        var x = FeasibleIndex(i, j, k);
                        v[row * 3 + (x >> 6)] |= 1UL << x;
                    }
        return v;

        static bool Cover(int e, int t, int i, int j, int k)
        {
            if (e == 0) return true;
            var s = BitOperations.TrailingZeroCount(e);
            return t > 0 && Cover(Cut(3), t - 1, i, j, k) || i > 0 && Cover(Cut(4), t, i - 1, j, k)
                || j > 0 && Cover(Cut(3), t, i, j - 1, k) || k > 0 && Cover(Cut(2), t, i, j, k - 1);

            int Cut(int width)
            {
                var r = e;
                for (var x = s; x < Math.Min(s + width, 10) && (e >> x & 1) != 0; x++) r &= ~(1 << x);
                return r;
            }
        }
    }
}
