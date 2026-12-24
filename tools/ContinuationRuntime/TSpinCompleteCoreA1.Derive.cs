// A1: which placements of the last setup piece have to be made into boards. Everything is read from the board before that piece
// (the parent): its rows, the T's planes on it (free, candidates, and - only when a candidate is there - what the T reaches).
//
// A placement u of the last setup piece is made when
//   1. it clears a line (the board shifts; nothing is known then);
//   2. it gives a T place S what S lacks on the parent to be a candidate slot, or changes what S can be: u fills the rest of a row
//      of S, or (a row of S being complete already) u gives S its support, a corner, or the cells that take its ways out;
//   3. it covers every free earlier test of a turn of the T that would then end where the T does not come on the parent, or at a
//      candidate that is not yet a T-spin of its best kind (a kick only changes when an earlier test of it gets blocked);
//   4. a slot of the parent is full only through the upgrade kick: every placement (any of them can cut that way and leave the mini,
//      another unit);
//   5. witnesses: a T-spin that is there on the parent stays one in most children, and all of them tell the same unit per kind of
//      placement (straight / tuck). After the placements of 1 - 4, further placements are made only until each such unit is told.
// Every other child has only candidates the parent has, with the same lines and corners, reached by no new way: it can tell
// nothing but the units of 5. Not used for the first placement of a way (there every placement has units of its own).
//
// Why 3 is enough: a piece that clears no line only takes free places away. Follow a way of the T on the child that leaves what the
// T reaches on the parent: its first step out starts at a place reached on the parent and ends at a place free on the parent, so it
// is no move or drop (those would be steps on the parent too) but a turn whose test on the parent stopped earlier - at a test the
// piece now blocks. The same holds for a turn that newly ends at a reached place (spin and upgrade marks).
using System.Numerics;

namespace TetrioParity.ContinuationRuntime;

public sealed partial class TSpinCompleteCoreA1
{
    /// <summary>TSPIN_CORE_A1=0: every placement is made (as TSpinCompleteCoreNext), to compare.</summary>
    internal static bool UseA1 = Environment.GetEnvironmentVariable("TSPIN_CORE_A1") != "0";

    /// <summary>
    /// For the tests only (command "rules" of the check program): each bit switches one rule off, and units get lost.
    /// 1 = a witness of another kind counts; 2 = no rule 4 (upgrade kick); 4 = A1 also when the last setup is the first placement;
    /// 8 = places with a complete row are not looked at (corner, support, no way out); 16 = one witness try per kind of placement,
    /// no further ones; 32 = no turns into candidates that the T reaches by a move only; 64 = a candidate of the parent is taken as
    /// final (a piece on its second front corner is not looked at); 128 = no place becomes a slot by having no way out.
    /// </summary>
    internal static int TestOff;

    /// <summary>Last run: placements of the last setup piece, boards made of them, of these in the witness round, T searches on parents, ms of the derivation (profile on).</summary>
    public (long Placements, long Made, long WitnessMade, long ParentFloods, double DeriveMs) LastA1 { get; private set; }

    /// <summary>Profile of the derivation, summed over all runs of this object: ms for the parent, rows, near places, candidates; counts of near places, candidates, turns.</summary>
    public string DeriveProfile => string.Join(' ', new[] { _workers.Sum(w => w.A.TicksParent), _workers.Sum(w => w.A.TicksRows), _workers.Sum(w => w.A.TicksNear), _workers.Sum(w => w.A.TicksCands) }.Select(t => (t * 1000.0 / System.Diagnostics.Stopwatch.Frequency).ToString("F0")))
        + $" | near {_workers.Sum(w => w.A.NearCount)} with a complete row {_workers.Sum(w => w.A.NearDone)} cands {_workers.Sum(w => w.A.CandCount)} turns {_workers.Sum(w => w.A.OppCount)}";

    private static readonly (int X, int Y)[][][] PieceCells = Enumerable.Range(0, 7).Select(p => Enumerable.Range(0, 4).Select(r => ContinuationMoveGenerator.LocalCells(p, r)).ToArray()).ToArray();
    // rotations under which Ground keeps a placement (the lowest with these cells)
    private static readonly int[][] CanonRotations = Enumerable.Range(0, 7).Select(p => Enumerable.Range(0, 4).Where(r => !Enumerable.Range(0, r).Any(c => SameShape(PieceCells[p][r], PieceCells[p][c]))).ToArray()).ToArray();
    private static bool SameShape((int X, int Y)[] a, (int X, int Y)[] b)
    {
        var (x, y) = (a.OrderBy(c => c).ToArray(), b.OrderBy(c => c).ToArray());
        return Enumerable.Range(0, 4).All(i => x[i].X - y[i].X == x[0].X - y[0].X && x[i].Y - y[i].Y == x[0].Y - y[0].Y);
    }
    // the rows of a piece in its kept rotations: (rotation, dy, lowest x, width), by width
    private static readonly (int R, int Dy, int Min, int W)[][][] PieceRows = Enumerable.Range(0, 7).Select(p => Enumerable.Range(0, 5).Select(w =>
        CanonRotations[p].SelectMany(r => PieceCells[p][r].GroupBy(c => c.Y).Where(g => g.Count() == w).Select(g => (r, g.Key, g.Min(c => c.X), w))).ToArray()).ToArray()).ToArray();
    private static readonly (int Dy, int Min, int W)[][][] PieceShape = Enumerable.Range(0, 7).Select(p => Enumerable.Range(0, 4).Select(r =>
        PieceCells[p][r].GroupBy(c => c.Y).Select(g => (g.Key, g.Min(c => c.X), g.Count())).ToArray()).ToArray()).ToArray();
    private static readonly (int R, int Dy, int Min)[][] TRowsByWidth = Enumerable.Range(0, 4).Select(w =>
        Enumerable.Range(0, 4).SelectMany(r => PieceCells[T][r].GroupBy(c => c.Y).Where(g => g.Count() == w).Select(g => (r, g.Key, g.Min(c => c.X)))).ToArray()).ToArray();
    private static readonly int[] TTop = Enumerable.Range(0, 4).Select(r => PieceCells[T][r].Max(c => c.Y)).ToArray();
    // a row's missing cells -> the single run they form, if it is one of 1 to 4 cells: start | length << 4; else 0
    private static readonly byte[] OneRun = MakeRun();
    // a row's missing cells -> the T rows (start, width) that fit into them and leave nothing or one run of at most 4: start | width << 4 | run << 8
    private static readonly ushort[][] NearT = MakeNear();

    private static byte[] MakeRun()
    {
        var run = new byte[1024];
        for (var m = 1; m < 1024; m++)
        {
            var low = BitOperations.TrailingZeroCount(m);
            var n = BitOperations.PopCount((uint)m);
            if (n <= 4 && m >> low == (1 << n) - 1) run[m] = (byte)(low | n << 4);
        }
        return run;
    }

    private static ushort[][] MakeNear()
    {
        var run = MakeRun();
        var near = new ushort[1024][];
        for (var m = 0; m < 1024; m++)
        {
            var list = new List<ushort>();
            for (var w = 1; w <= 3; w++)
                for (var x = 0; x + w <= 10; x++)
                {
                    var t = ((1 << w) - 1) << x;
                    if ((m & t) != t) continue;
                    var rest = m & ~t;
                    if (rest == 0) list.Add((ushort)(x | w << 4));
                    else if (run[rest] != 0) list.Add((ushort)(x | w << 4 | run[rest] << 8));
                }
            near[m] = [.. list];
        }
        return near;
    }

    internal sealed class A1State
    {
        public readonly TSpinPlanesNext Parent = new();
        public readonly uint[] Mask = new uint[4 * TSpinPlanesNext.Stride];
        public readonly uint[] Static = new uint[4 * TSpinPlanesNext.Stride];
        public readonly int[] Rows = new int[30];          // missing cells per row (10 bits)
        public int Top;
        public bool Some, Flooded, Reached, OppsMade;
        public readonly List<(int R, int Lane, int Bit, int Lines, int Can, int Status)> Cands = [];
        public readonly List<(int R, int Lane, int Bit, int Y, int Start, int Len)> Near = [];
        public readonly List<(int R, int Lane, int Bit, int Around, int Before)> Done = []; // T places with a complete row, and what is around them
        public readonly uint[] NearRows = new uint[64];
        public readonly List<(int R, int Lane, int Bit)[]> Opps = [];
        public readonly List<int>[] Need = [[], []];
        public long TicksParent, TicksRows, TicksNear, TicksCands, NearCount, NearDone, CandCount, OppCount;       // per straight / tuck: candidates of the parent whose unit is not told yet
    }

    /// <summary>Once per parent board: rows, the T's planes and candidates, the T places with a row that is complete or one run short.</summary>
    private static void ParentPrepare(Worker w, ReadOnlySpan<uint> cols)
    {
        var a = w.A;
        var t0 = Profile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        uint any = 0;
        for (var c = 0; c < 10; c++) any |= cols[c];
        a.Top = Math.Min(32 - BitOperations.LeadingZeroCount(any), 20);
        // rows from columns, six rows at a time: bit y of a column goes to bit 10 * y + x of the word
        for (var y = 0; y < a.Top; y += 6)
        {
            ulong six = 0;
            for (var c = 0; c < 10; c++) six |= System.Runtime.Intrinsics.X86.Bmi2.X64.ParallelBitDeposit(~cols[c] >> y & 63, 0x0004010040100401UL) << c;
            for (var i = 0; i < 6; i++) a.Rows[y + i] = (int)(six >> (10 * i)) & 1023;
        }
        var par = a.Parent;
        a.Some = par.TSlots(cols, always: true);
        a.Cands.Clear(); a.Near.Clear(); a.Done.Clear(); a.Opps.Clear();
        (a.Flooded, a.Reached, a.OppsMade) = (false, false, false);
        if (a.Some)
        {
            Array.Copy(par._cand, a.Static, a.Static.Length);
            for (var r = 0; r < 4; r++)
                for (var xi = 0; xi < 13; xi++)
                {
                    var g = TSpinPlanesNext.At(a.Static, r, xi);
                    while (g != 0)
                    {
                        var b = BitOperations.TrailingZeroCount(g);
                        g &= g - 1;
                        a.Cands.Add((r, xi, b, par.TLines(r, xi, b), par.TStatic(cols, r, xi, b), -1));
                    }
                }
        }
        // per T row (start, width): the rows of the board that it completes, alone or with one more run of at most 4 cells
        var nm = a.NearRows;
        Array.Clear(nm);
        for (var y = 0; y < a.Top; y++)
            foreach (var e in NearT[a.Rows[y]]) nm[16 * ((e >> 4 & 15) - 1) + (e & 15) + 2] |= 1u << y;
        // the T places that are free and have such a row, per rotation on whole planes
        for (var r = 0; r < 4; r++)
        {
            var shape = PieceShape[T][r];
            var keep = (1u << (TSpinPlanesNext.Ceil + 3 - TTop[r])) - 1;
            for (var lane = 0; lane < 13; lane++)
            {
                var free = TSpinPlanesNext.At(par._free, r, lane) & keep;
                if (free == 0) continue;
                uint g = 0;
                foreach (var (dy, min, width) in shape) g |= nm[16 * (width - 1) + lane + min] << 3 >> dy;
                g &= free;
                while (g != 0)
                {
                    var bit = BitOperations.TrailingZeroCount(g);
                    g &= g - 1;
                    var complete = false;
                    foreach (var (dy, min, width) in shape)
                    {
                        var y = bit - 3 + dy;
                        if ((uint)y >= (uint)a.Top) continue;
                        var rest = a.Rows[y] & ~(((1 << width) - 1) << (lane - 2 + min));
                        if (rest == 0) complete = true;
                        else if (OneRun[rest] != 0) a.Near.Add((r, lane, bit, y, OneRun[rest] & 15, OneRun[rest] >> 4));
                    }
                    if (!complete) continue;
                    var around = Around(cols, lane, bit);
                    var before = a.Some && (TSpinPlanesNext.At(a.Static, r, lane) >> bit & 1) != 0 ? SlotClass(around, r) : -1;
                    if (before != 2) a.Done.Add((r, lane, bit, around, before)); // a slot with both front corners: nothing can change it
                }
            }
        }
        if (Profile) { a.TicksParent += System.Diagnostics.Stopwatch.GetTimestamp() - t0; a.NearCount += a.Near.Count + a.Done.Count; a.CandCount += a.Cands.Count; }
    }

    // The surroundings of a T place as bits of a 5 x 5 box (bit = (y - oy + 1) * 5 + (x - ox + 1), origin of the T at (ox, oy)):
    // its own cells, the cells below / left / right / above them, per rotation
    private static readonly int[] BoxSelf = Box(0, 0, true), BoxBelow = Box(0, -1, false), BoxLeft = Box(-1, 0, false), BoxRight = Box(1, 0, false), BoxUp = Box(0, 1, false);
    private const int CornerA = 1 << (3 * 5 + 1), CornerB = 1 << (3 * 5 + 3), CornerC = 1 << (1 * 5 + 1), CornerD = 1 << (1 * 5 + 3); // top left, top right, bottom left, bottom right
    private static int[] Box(int sx, int sy, bool self) => Enumerable.Range(0, 4).Select(r =>
    {
        var own = PieceCells[T][r].Aggregate(0, (m, c) => m | 1 << ((c.Y + 1) * 5 + c.X + 1));
        return self ? own : PieceCells[T][r].Aggregate(0, (m, c) => m | 1 << ((c.Y + sy + 1) * 5 + c.X + sx + 1)) & ~own;
    }).ToArray();

    /// <summary>What is filled around the T place on the board, as bits of its box (cells outside the board and below it count as filled).</summary>
    private static int Around(ReadOnlySpan<uint> cols, int lane, int bit, bool outsideFilled = true)
    {
        var (ox, oy) = (lane - 3, bit - 4); // the box's corner
        var m = 0;
        for (var gx = 0; gx < 5; gx++)
        {
            var x = ox + gx;
            uint five;
            if ((uint)x >= 10) five = outsideFilled ? 31u : 0;
            else if (oy >= 0) five = cols[x] >> oy & 31;
            else five = (cols[x] << -oy | (outsideFilled ? (1u << -oy) - 1 : 0)) & 31;
            m |= (int)System.Runtime.Intrinsics.X86.Bmi2.ParallelBitDeposit(five, 0x108421u) << gx;
        }
        return m;
    }

    /// <summary>The cells of a piece as bits of the box of the T place.</summary>
    private static int InBox(ReadOnlySpan<(int X, int Y)> u, int lane, int bit)
    {
        var (ox, oy) = (lane - 3, bit - 4);
        var m = 0;
        foreach (var (x, y) in u)
        {
            var (gx, gy) = (x - ox, y - oy);
            if ((uint)gx < 5 && (uint)gy < 5) m |= 1 << (gy * 5 + gx);
        }
        return m;
    }

    /// <summary>
    /// A T place in rotation r that is free on the parent and has a complete row: is it a candidate slot when `filled` is what is
    /// filled in its box? -1 = no; else what its corners make it: 0 fewer than three (no way out), 1 three, 2 both front ones.
    /// </summary>
    private static int SlotClass(int filled, int r)
    {
        if ((filled & BoxSelf[r]) != 0 || (filled & BoxBelow[r]) == 0) return -1;
        int ca = (filled & CornerA) != 0 ? 1 : 0, cb = (filled & CornerB) != 0 ? 1 : 0, cc = (filled & CornerC) != 0 ? 1 : 0, cd = (filled & CornerD) != 0 ? 1 : 0;
        if (ca + cb + cc + cd >= 3) return (r switch { 0 => ca + cb, 1 => cb + cd, 2 => cc + cd, _ => ca + cc }) == 2 ? 2 : 1;
        return (filled & BoxLeft[r]) != 0 && (filled & BoxRight[r]) != 0 && (filled & BoxUp[r]) != 0 ? 0 : -1;
    }

    private static void Cells(int p, int r, int lane, int bit, Span<(int X, int Y)> u)
    {
        var cells = PieceCells[p][r];
        for (var i = 0; i < 4; i++) u[i] = (lane - 2 + cells[i].X, bit - 3 + cells[i].Y);
    }

    private static bool Meets(ReadOnlySpan<(int X, int Y)> u, (int R, int Lane, int Bit) pose)
    {
        foreach (var (dx, dy) in PieceCells[T][pose.R])
        {
            var (x, y) = (pose.Lane - 2 + dx, pose.Bit - 3 + dy);
            foreach (var (ux, uy) in u) if (ux == x && uy == y) return true;
        }
        return false;
    }

    private bool AllKnown(Worker w, ReadOnlySpan<Node> group, int r, int lane, int bit, int kind, int lines, TSpinFacts facts)
    {
        foreach (ref readonly var node in group)
            if (!Known(w, Unit(node.First, r, lane, bit, kind, lines, facts))) return false;
        return true;
    }

    /// <summary>The placements of piece p (in the ground plane of w.Setup) that have to be made: w.A.Mask; and the units that wait for a witness: w.A.Need.</summary>
    private void DeriveMask(Worker w, ReadOnlySpan<uint> cols, int p, ReadOnlySpan<Node> group, TSpinFacts baseFacts)
    {
        var a = w.A;
        var mask = a.Mask;
        var ground = w.Setup._ground;
        Array.Clear(mask);
        a.Need[0].Clear(); a.Need[1].Clear();
        Span<(int X, int Y)> u = stackalloc (int, int)[4];
        var rows = PieceRows[p];
        var t0 = Profile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        // 1. a row whose missing cells are one run that a row of the piece fills
        for (var y = 0; y < a.Top; y++)
        {
            int run = OneRun[a.Rows[y]];
            if (run == 0) continue;
            foreach (var (r, dy, min, _) in rows[run >> 4])
            {
                var (lane, bit) = ((run & 15) - min + 2, y - dy + 3);
                if ((uint)lane < 13 && bit >= 0 && (TSpinPlanesNext.At(ground, r, lane) >> bit & 1) != 0) TSpinPlanesNext.At(mask, r, lane) |= 1u << bit;
            }
        }
        if (Profile) { var t1 = System.Diagnostics.Stopwatch.GetTimestamp(); a.TicksRows += t1 - t0; t0 = t1; }
        // 2. T places with a row that the piece completes: the placements with a row that is exactly the missing run
        foreach (var s in a.Near)
            foreach (var (r, dy, min, _) in rows[s.Len])
            {
                var (lane, bit) = (s.Start - min + 2, s.Y - dy + 3);
                if ((uint)lane >= 13 || bit < 0 || (TSpinPlanesNext.At(ground, r, lane) >> bit & 1) == 0 || (TSpinPlanesNext.At(mask, r, lane) >> bit & 1) != 0) continue;
                Cells(p, r, lane, bit, u);
                if (SlotClass(Around(cols, s.Lane, s.Bit) | InBox(u, s.Lane, s.Bit), s.R) >= ((TestOff & 128) != 0 ? 1 : 0)) TSpinPlanesNext.At(mask, r, lane) |= 1u << bit;
            }
        // ... and T places with a complete row that lack something else (support, a corner, a wall), or whose corners can change
        if (a.Done.Count > 0 && (TestOff & 8) == 0)
        {
            // the cells that some placement fills, from the ground planes
            Span<uint> covered = stackalloc uint[20];
            covered.Clear();
            foreach (var r in CanonRotations[p])
                for (var lane = 0; lane < 13; lane++)
                {
                    var g = TSpinPlanesNext.At(ground, r, lane);
                    if (g == 0) continue;
                    // column x at x + 3; bit y + 3 of the plane is the origin, which may lie below the floor when the piece's box is empty at the bottom
                    foreach (var (dx, dy) in PieceCells[p][r]) covered[lane + 1 + dx] |= dy >= 3 ? g << (dy - 3) : g >> (3 - dy);
                }
            Span<(int R, int Lane, int Bit)> list = stackalloc (int, int, int)[160];
            var count = -1;
            foreach (var s in a.Done)
            {
                if (Profile) a.NearDone++;
                if (s.Before >= 0 && (TestOff & 64) != 0) continue;
                // with every cell filled that any placement could fill (but not the place itself): still the same? Then no single placement changes it
                if (SlotClass(s.Around | Around(covered[3..13], s.Lane, s.Bit, false) & ~BoxSelf[s.R], s.R) == s.Before) continue;
                if (count < 0)
                {
                    count = 0;
                    foreach (var r in CanonRotations[p])
                        for (var lane = 0; lane < 13; lane++)
                        {
                            var g = TSpinPlanesNext.At(ground, r, lane);
                            while (g != 0)
                            {
                                var bit = BitOperations.TrailingZeroCount(g);
                                g &= g - 1;
                                if (count == list.Length) { Array.Copy(ground, mask, mask.Length); return; } // never seen; then every placement is made
                                list[count++] = (r, lane, bit);
                            }
                        }
                }
                // the placements with a cell beside the place (its 3 x 3 box and one cell around it): only they can give it support, a corner or a wall
                var (ox, oy) = (s.Lane - 2, s.Bit - 3);
                for (var i = 0; i < count; i++)
                {
                    var (r, lane, bit) = list[i];
                    // the piece's cells lie within 4 x 4 from its origin
                    if (lane - 2 > ox + 3 || lane - 2 + 3 < ox - 1 || bit - 3 > oy + 3 || bit - 3 + 3 < oy - 1) continue;
                    if ((TSpinPlanesNext.At(mask, r, lane) >> bit & 1) != 0) continue;
                    Cells(p, r, lane, bit, u);
                    var inBox = InBox(u, s.Lane, s.Bit);
                    if (inBox == 0) continue;
                    var after = SlotClass(s.Around | inBox, s.R);
                    if (after >= 0 && after != s.Before && (after != 0 || (TestOff & 128) == 0)) TSpinPlanesNext.At(mask, r, lane) |= 1u << bit;
                }
            }
        }
        if (Profile) { var t1 = System.Diagnostics.Stopwatch.GetTimestamp(); a.TicksNear += t1 - t0; t0 = t1; }
        if (a.Cands.Count == 0) return;
        try
        {
        // the candidates of the parent: is any unit they could make still untold, for a straight or a tucked last piece?
        var open = false;
        foreach (var c in a.Cands)
        {
            for (var tuck = 0; tuck < 2 && !open; tuck++)
            {
                var facts = baseFacts | (tuck == 1 ? TSpinFacts.Tuck : 0);
                open = (c.Can != 0 && !AllKnown(w, group, c.R, c.Lane, c.Bit, 2, c.Lines, facts)) || (c.Can != 2 && !AllKnown(w, group, c.R, c.Lane, c.Bit, 1, c.Lines, facts));
            }
            if (open) break;
        }
        if (!open) return;
        var par = a.Parent;
        if (!a.Flooded)
        {
            a.Flooded = true;
            w.ParentFloods++;
            a.Reached = par.Flood(cols, T);
            for (var i = 0; i < a.Cands.Count; i++)
            {
                var c = a.Cands[i];
                var spin = a.Reached && (TSpinPlanesNext.At(par._reach, c.R, c.Lane) & TSpinPlanesNext.At(par._spin, c.R, c.Lane) & 1u << c.Bit) != 0;
                a.Cands[i] = c with { Status = spin ? par.SpinKind(cols, c.R, c.Lane, c.Bit) : 0 };
            }
        }
        var lacking = false;
        for (var i = 0; i < a.Cands.Count; i++)
        {
            var c = a.Cands[i];
            if (c.Status == 2 && c.Can == 1 && (TestOff & 2) == 0)
            {
                // 4. full only by the upgrade kick: every placement is made
                Array.Copy(ground, mask, mask.Length);
                return;
            }
            if (c.Status < (c.Can == 0 ? 1 : 2)) lacking = true;
            if (c.Status == 0) continue;
            for (var tuck = 0; tuck < 2; tuck++)
                if (!AllKnown(w, group, c.R, c.Lane, c.Bit, c.Status, c.Lines, baseFacts | (tuck == 1 ? TSpinFacts.Tuck : 0))) a.Need[tuck].Add(i);
        }
        if (!lacking || !a.Reached) return;
        // 3. turns that the piece can send elsewhere
        if (!a.OppsMade)
        {
            a.OppsMade = true;
            for (var r = 0; r < 4; r++)
                for (var xi = 0; xi < 13; xi++)
                {
                    var g = TSpinPlanesNext.At(par._free, r, xi) & ~TSpinPlanesNext.At(par._reach, r, xi) & 0x00FFFFFF;
                    while (g != 0) { var b = BitOperations.TrailingZeroCount(g); g &= g - 1; Target(a, r, xi, b); }
                }
            if ((TestOff & 32) == 0)
            foreach (var c in a.Cands)
                if (c.Status < (c.Can == 0 ? 1 : 2) && (TSpinPlanesNext.At(par._reach, c.R, c.Lane) >> c.Bit & 1) != 0) Target(a, c.R, c.Lane, c.Bit);
        }
        foreach (var blockers in a.Opps)
            foreach (var (tx, ty) in PieceCells[T][blockers[0].R])
            {
                var (qx, qy) = (blockers[0].Lane - 2 + tx, blockers[0].Bit - 3 + ty);
                foreach (var r in CanonRotations[p])
                    foreach (var (dx, dy) in PieceCells[p][r])
                    {
                        var (lane, bit) = (qx - dx + 2, qy - dy + 3);
                        if ((uint)lane >= 13 || (uint)bit >= 32 || (TSpinPlanesNext.At(ground, r, lane) >> bit & 1) == 0 || (TSpinPlanesNext.At(mask, r, lane) >> bit & 1) != 0) continue;
                        Cells(p, r, lane, bit, u);
                        var all = true;
                        for (var i = 1; i < blockers.Length && all; i++) all = Meets(u, blockers[i]);
                        if (all) TSpinPlanesNext.At(mask, r, lane) |= 1u << bit;
                    }
            }
        }
        finally
        {
            if (Profile) { a.TicksCands += System.Diagnostics.Stopwatch.GetTimestamp() - t0; a.OppCount += a.Opps.Count; }
        }
    }

    /// <summary>The turns that end at the T place (r, lane, bit) by a later test, from a place reached on the parent: the free earlier tests are what a piece has to block.</summary>
    private static void Target(A1State a, int r, int lane, int bit)
    {
        var par = a.Parent;
        Span<(int, int, int)> blockers = stackalloc (int, int, int)[8];
        foreach (var (from, tests) in TSpinPlanesNext.TurnsIntoTable[r])
            for (var t = 1; t < tests.Length; t++)
            {
                var (sl, sb) = (lane - tests[t].X, bit - tests[t].Y);
                if ((uint)sl >= 13 || (uint)sb >= 31 || (TSpinPlanesNext.At(par._reach, from, sl) >> sb & 1) == 0) continue;
                var n = 0;
                for (var e = 0; e < t; e++)
                {
                    var (l2, b2) = (sl + tests[e].X, sb + tests[e].Y);
                    if ((uint)l2 < 13 && (uint)b2 < 31 && (TSpinPlanesNext.At(par._free, r, l2) >> b2 & 1) != 0) blockers[n++] = (r, l2, b2);
                }
                if (n > 0) a.Opps.Add(blockers[..n].ToArray());
            }
    }

    /// <summary>After a child without a cleared line was looked at: the waiting units of its kind of placement that are told now need no further witness.</summary>
    private void Witnessed(Worker w, ReadOnlySpan<Node> group, TSpinFacts baseFacts, int tuck)
    {
        var a = w.A;
        var need = a.Need[tuck];
        var facts = baseFacts | (tuck == 1 ? TSpinFacts.Tuck : 0);
        for (var i = need.Count - 1; i >= 0; i--)
        {
            var c = a.Cands[need[i]];
            var told = AllKnown(w, group, c.R, c.Lane, c.Bit, c.Status, c.Lines, facts);
            if (!told && (TestOff & 1) != 0 && c.Status == 1) told = AllKnown(w, group, c.R, c.Lane, c.Bit, 2, c.Lines, facts);
            if (told) need.RemoveAt(i);
        }
    }
}
