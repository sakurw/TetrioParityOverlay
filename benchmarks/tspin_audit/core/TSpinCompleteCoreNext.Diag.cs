// Diagnostics for the speed ideas of 2026-12-24 (environment variable TSPIN_CORE_DIAG = a1 | a2 | a3). They change nothing when the
// variable is not set. Results of the last run: LastDiag.
//   a1  "stop one layer earlier": the children of the last layer (board B + last setup piece at u) are only searched when u can
//       matter: it clears a line; or the child has a candidate slot that B does not have, or with other lines / other possible
//       kinds; or u blocks every free earlier test of a turn that would then end at a place the T does not reach (or not by a
//       turn, or not by the upgrade kick) on B; or a T-spin that is already there on B still needs a witness for u's kind of
//       placement (straight or tuck); or a slot is full on B only by the upgrade kick (then a piece anywhere can cut that way and
//       leave the mini, another unit). Everything else is skipped. The finds must be those of the full run.
//   a2  how often the same board is tested: slot tests per distinct board of the last layer, setup searches per distinct (board, piece).
//   a3  per board 1 and 2 setup pieces before the T: does any row pass the run bound (what is missing beside a T row falls into
//       runs that the pieces left can cover, each piece one run of at most its width)? And does the board lead to a new unit at all
//       (the most any exact "nothing untold can come" test could cut)?
using System.Collections.Concurrent;
using System.Numerics;

namespace TetrioParity.ContinuationRuntime;

public sealed partial class TSpinCompleteCoreNext
{
    private static readonly string? Diag = Environment.GetEnvironmentVariable("TSPIN_CORE_DIAG") is { Length: > 0 } v ? v : null;

    /// <summary>Counters of the diagnostic of the last run (names say what they count).</summary>
    public Dictionary<string, long> LastDiag { get; private set; } = [];

    private sealed class DiagState
    {
        public readonly TSpinPlanesNext Parent = new();
        public readonly uint[] Static = new uint[4 * 24];          // candidate planes of the parent board before the arrival test
        public readonly Dictionary<int, int> Index = [];           // r << 9 | lane << 5 | bit -> place in the lists below
        public readonly List<(int R, int Xi, int B, int Lines, int Can, int Status)> Cands = [];
        public readonly List<bool[]> Witnessed = [];               // per candidate: straight, tuck
        public readonly List<(int R, int Lane, int Bit)[]> Opportunities = [];
        public long Children, Line, NewSlot, Kick, Witness, Fall, Skipped, NoCand, Opps;
        public long SlotTests, SetupSearches;
        public readonly long[] Groups = new long[3], Bound = new long[3], Productive = new long[3];
    }

    private readonly ConcurrentDictionary<Board, byte> _a2Boards = new();
    private readonly ConcurrentDictionary<(Board, int), byte> _a2Setups = new();
    private readonly ConcurrentDictionary<int, byte> _a3Tags = new(), _a3Productive = new();
    private int _a3Tag;

    private void ResetDiag()
    {
        foreach (var w in _workers) { w.D = new DiagState(); w.NewUnits = 0; }
        _a2Boards.Clear(); _a2Setups.Clear(); _a3Tags.Clear(); _a3Productive.Clear();
        _a3Tag = 0;
    }

    private void CollectDiag()
    {
        var d = _workers.Select(w => w.D!).ToArray();
        LastDiag = new Dictionary<string, long>
        {
            ["a1 children of the last layer"] = d.Sum(x => x.Children),
            ["a1 pass: clears a line"] = d.Sum(x => x.Line),
            ["a1 pass: new or changed candidate slot"] = d.Sum(x => x.NewSlot),
            ["a1 pass: blocks the earlier tests of a turn"] = d.Sum(x => x.Kick),
            ["a1 pass: witness for a T-spin that is already there"] = d.Sum(x => x.Witness),
            ["a1 pass: full only by the upgrade kick, could fall to a mini"] = d.Sum(x => x.Fall),
            ["a1 skipped"] = d.Sum(x => x.Skipped),
            ["a1 skipped: no candidate slot at all (the full run stops there too)"] = d.Sum(x => x.NoCand),
            ["a1 T searches"] = _workers.Sum(w => w.TSearches),
            ["a1 turns that a piece could redirect (per parent and piece)"] = d.Sum(x => x.Opps),
            ["a2 slot tests of the last layer"] = d.Sum(x => x.SlotTests),
            ["a2 distinct boards of the last layer"] = _a2Boards.Count,
            ["a2 setup searches"] = d.Sum(x => x.SetupSearches),
            ["a2 distinct (board, piece)"] = _a2Setups.Count,
            ["a3 boards 2 setups before the T"] = d.Sum(x => x.Groups[2]),
            ["a3 of them pass the run bound"] = d.Sum(x => x.Bound[2]),
            ["a3 of them lead to a new unit"] = _a3Productive.Count,
            ["a3 boards 1 setup before the T"] = d.Sum(x => x.Groups[1]),
            ["a3 of them pass the run bound (1)"] = d.Sum(x => x.Bound[1]),
            ["a3 of them lead to a new unit (1)"] = d.Sum(x => x.Productive[1]),
        };
    }

    // ------------------------------------------------------------------ a2
    private void A2Setup(Worker w, in Board board, int p)
    {
        w.D!.SetupSearches++;
        _a2Setups.TryAdd((board, p), 0);
    }

    private void A2Child(Worker w, ReadOnlySpan<uint> child)
    {
        w.D!.SlotTests++;
        _a2Boards.TryAdd(Board.Pack(child), 0);
    }

    // ------------------------------------------------------------------ a3
    private static readonly int[] Width = [4, 3, 3, 2, 2, 3, 2]; // most cells of I J L O S T Z in one row

    /// <summary>Can some row be completed by a T row (1 to 3 adjacent cells) and at most `setups` pieces, each filling one run of at most `widest` cells?</summary>
    private static bool RunBound(ReadOnlySpan<uint> cols, int setups, int widest)
    {
        uint any = 0;
        for (var c = 0; c < 10; c++) any |= cols[c];
        var top = 32 - BitOperations.LeadingZeroCount(any);
        for (var y = 0; y <= Math.Min(top + 4 * setups, 19); y++)
        {
            uint missing = 0;
            for (var c = 0; c < 10; c++) missing |= (~cols[c] >> y & 1) << c;
            for (var width = 1; width <= 3; width++)
                for (var x = 0; x + width <= 10; x++)
                {
                    var t = ((1u << width) - 1) << x;
                    if ((missing & t) != t) continue;
                    var rest = missing & ~t;
                    var pieces = 0;
                    while (rest != 0)
                    {
                        var low = BitOperations.TrailingZeroCount(rest);
                        var run = BitOperations.TrailingZeroCount(~(rest >> low));
                        pieces += (run + widest - 1) / widest;
                        rest &= ~(((1u << run) - 1) << low);
                    }
                    if (pieces <= setups) return true;
                }
        }
        return false;
    }

    /// <summary>A group that is about to be expanded: counted by the setups that remain before the T; returns the tag for its children.</summary>
    private int A3Group(Worker w, ReadOnlySpan<uint> cols, in Node node, int k, int most)
    {
        var setups = most - k; // this placement and those after it, before the T
        if (setups is < 1 or > 2) return 0;
        // the pieces that can be placed before the T: the current one, the held one and as many of the queue as there are setups (one more for an empty hold)
        var widest = 2;
        if (node.Flow.Cur < 7) widest = Math.Max(widest, Width[node.Flow.Cur]);
        if (node.Flow.Hold < 7) widest = Math.Max(widest, Width[node.Flow.Hold]);
        for (var i = node.Flow.Qi; i < _nextPieces.Length && i <= node.Flow.Qi + setups; i++) widest = Math.Max(widest, Width[_nextPieces[i]]);
        var d = w.D!;
        d.Groups[setups]++;
        if (RunBound(cols, setups, widest)) d.Bound[setups]++;
        if (setups != 2) return 0;
        var tag = Interlocked.Increment(ref _a3Tag);
        return tag;
    }

    private void A3After(Worker w, in Node node, int k, int most, bool told)
    {
        if (!told) return;
        var setups = most - k;
        if (setups == 1)
        {
            w.D!.Productive[1]++;
            if (node.Tag != 0) _a3Productive.TryAdd(node.Tag, 0);
        }
    }

    // ------------------------------------------------------------------ a1
    /// <summary>What the last setup piece can change for the T, from the parent board alone.</summary>
    private void A1Parent(Worker w, ReadOnlySpan<uint> cols)
    {
        var d = w.D!;
        var par = d.Parent;
        d.Index.Clear(); d.Cands.Clear(); d.Witnessed.Clear(); d.Opportunities.Clear();
        Array.Clear(d.Static);
        var some = par.TSlots(cols);
        if (some) Array.Copy(par._cand, d.Static, d.Static.Length);
        var reached = par.Flood(cols, T); // free planes were made by TSlots (it leaves early without them only when no row is ready; then they are made here)
        if (!some) { par.Prepare(cols, T); reached = par.Flood(cols, T); }
        if (some)
            for (var r = 0; r < 4; r++)
                for (var xi = 0; xi < 13; xi++)
                {
                    var g = TSpinPlanesNext.At(d.Static, r, xi);
                    while (g != 0)
                    {
                        var b = BitOperations.TrailingZeroCount(g);
                        g &= g - 1;
                        var status = reached && (TSpinPlanesNext.At(par._reach, r, xi) & TSpinPlanesNext.At(par._spin, r, xi)) >> b != 0 && ((TSpinPlanesNext.At(par._reach, r, xi) & TSpinPlanesNext.At(par._spin, r, xi)) >> b & 1) != 0
                            ? par.SpinKind(cols, r, xi, b) : 0;
                        d.Index[r << 9 | xi << 5 | b] = d.Cands.Count;
                        d.Cands.Add((r, xi, b, par.TLines(r, xi, b), par.TStatic(cols, r, xi, b), status));
                        d.Witnessed.Add(new bool[2]);
                    }
                }
        if (!reached) return;
        // turns that a new piece could redirect: from a place the T reaches, to a free place that it does not reach (or a candidate
        // that is not yet a T-spin of its best kind), when every free earlier test of that turn gets blocked
        void Target(int r, int xi, int b)
        {
            foreach (var (from, tests) in TSpinPlanesNext.TurnsIntoTable[r])
                for (var a = 1; a < tests.Length; a++)
                {
                    var (sl, sb) = (xi - tests[a].X, b - tests[a].Y);
                    if ((uint)sl >= 13 || (uint)sb >= 31 || (TSpinPlanesNext.At(par._reach, from, sl) >> sb & 1) == 0) continue;
                    var blockers = new List<(int, int, int)>();
                    for (var e = 0; e < a; e++)
                    {
                        var (l2, b2) = (sl + tests[e].X, sb + tests[e].Y);
                        if ((uint)l2 < 13 && (uint)b2 < 31 && (TSpinPlanesNext.At(par._free, r, l2) >> b2 & 1) != 0) blockers.Add((r, l2, b2));
                    }
                    if (blockers.Count > 0) d.Opportunities.Add([.. blockers]);
                }
        }
        for (var r = 0; r < 4; r++)
            for (var xi = 0; xi < 13; xi++)
            {
                var g = TSpinPlanesNext.At(par._free, r, xi) & ~TSpinPlanesNext.At(par._reach, r, xi) & 0x00FFFFFF;
                while (g != 0) { var b = BitOperations.TrailingZeroCount(g); g &= g - 1; Target(r, xi, b); }
            }
        foreach (var c in d.Cands)
            if (c.Status < (c.Can == 0 ? 1 : 2) && ((TSpinPlanesNext.At(par._reach, c.R, c.Xi) >> c.B & 1) != 0)) Target(c.R, c.Xi, c.B);
        d.Opps += d.Opportunities.Count;
    }

    private static bool Covers(ReadOnlySpan<(int X, int Y)> piece, (int R, int Lane, int Bit) pose)
    {
        foreach (var (dx, dy) in ContinuationMoveGenerator.LocalCells(T, pose.R))
        {
            var (cx, cy) = (pose.Lane - 2 + dx, pose.Bit - 3 + dy);
            foreach (var (px, py) in piece) if (px == cx && py == cy) return true;
        }
        return false;
    }

    /// <summary>Does the child (parent + piece at (r, x, y)) have to be searched?</summary>
    private bool A1Pass(Worker w, ReadOnlySpan<uint> parent, ReadOnlySpan<uint> child, int p, int r, int x, int y, int lines, bool tuck)
    {
        var d = w.D!;
        d.Children++;
        if (lines > 0) { d.Line++; return true; }
        var planes = w.Spin;
        if (!planes.TSlots(child) || !planes.KeepArrivable()) { d.Skipped++; d.NoCand++; return false; }
        Span<(int X, int Y)> cells = stackalloc (int, int)[4];
        var n = 0;
        foreach (var (dx, dy) in ContinuationMoveGenerator.LocalCells(p, r)) cells[n++] = (x + dx, y + dy);
        var (fresh, kick, witness, fall) = (false, false, false, false);
        for (var rr = 0; rr < 4 && !fresh; rr++)
            for (var xi = 0; xi < 13 && !fresh; xi++)
            {
                var g = TSpinPlanesNext.At(planes._cand, rr, xi);
                while (g != 0 && !fresh)
                {
                    var b = BitOperations.TrailingZeroCount(g);
                    g &= g - 1;
                    if (!d.Index.TryGetValue(rr << 9 | xi << 5 | b, out var at)) { fresh = true; break; }
                    var c = d.Cands[at];
                    if (c.Lines != planes.TLines(rr, xi, b) || c.Can != planes.TStatic(child, rr, xi, b)) { fresh = true; break; }
                    if (c.Status > 0 && !d.Witnessed[at][tuck ? 1 : 0]) witness = true;
                    if (c.Status < (c.Can == 0 ? 1 : 2)) kick = true;
                    // full on the parent only by the upgrade kick: a piece far away can cut that way and leave the mini, which is another unit
                    if (c.Status == 2 && c.Can == 1) fall = true;
                }
            }
        if (fresh) { d.NewSlot++; return true; }
        if (kick)
        {
            var hit = false;
            foreach (var blockers in d.Opportunities)
            {
                var all = true;
                foreach (var pose in blockers) if (!Covers(cells, pose)) { all = false; break; }
                if (all) { hit = true; break; }
            }
            if (hit) { d.Kick++; return true; }
        }
        if (witness) { d.Witness++; return true; }
        if (fall) { d.Fall++; return true; }
        d.Skipped++;
        return false;
    }

    /// <summary>After the search of a child: the T-spins of the parent that are still there have their witness for this kind of placement.</summary>
    private void A1After(Worker w, ReadOnlySpan<uint> child, bool tuck, bool searched)
    {
        var d = w.D!;
        var planes = w.Spin;
        for (var at = 0; at < d.Cands.Count; at++)
        {
            var c = d.Cands[at];
            if (c.Status == 0 || d.Witnessed[at][tuck ? 1 : 0]) continue;
            if ((TSpinPlanesNext.At(planes._cand, c.R, c.Xi) >> c.B & 1) == 0) continue;
            // not searched = every unit of the child was told already; searched = the planes say what the T does there
            if (!searched || (((TSpinPlanesNext.At(planes._reach, c.R, c.Xi) & TSpinPlanesNext.At(planes._spin, c.R, c.Xi)) >> c.B & 1) != 0 && planes.SpinKind(child, c.R, c.Xi, c.B) == c.Status))
                d.Witnessed[at][tuck ? 1 : 0] = true;
        }
    }
}
