// Stage 1 of the T-spin search: the T-spins that need only a few of the pieces before the T (the essential ones). The other pieces
// only have to be put somewhere, so the size of the search grows with the essential pieces, not with the number of placements:
// at most 2 essential pieces up to 7 placements take some tens of milliseconds on one thread.
//
// A pattern = slot (T rotation, origin, lines, kind) + its essential placements. The relaxed search places at most `essential`
// pieces and lets every other piece pass in HOLD order without touching the board. A pattern is kept when no other pattern of
// the same slot uses only a part of its placements. Then it is made real: every passed piece gets a concrete place that keeps away
// from what is still to come and clears no line, and the whole way is replayed with the full rules. Only ways that replay are
// told, each pattern once, with the fewest placements.
//
// By design not here (the complete enumeration finds them): a T as a setup piece, a parked piece that clears a line, more
// essential pieces than asked. So this stage is not complete; it is the quick first answer.
using System.Numerics;

namespace TetrioParity.ContinuationRuntime;

/// <summary>
/// One pattern with a real way. Essential: bit i = placement i of the way is essential (the T always is). What it proves: the
/// T-spin is still there, by the full rules, when the other pieces stand where Way puts them - so for each parked piece there is
/// at least this one harmless place. It does NOT prove that a parked piece can go anywhere. Group: patterns with the same number here differ only in the exact place of an essential piece that
/// does the same job (same slot, same piece types, same rows of the slot filled, same corners of the T covered): one of them
/// is enough to show.
/// </summary>
public readonly record struct TSpinPattern(TSpinWay Way, byte Placements, byte Kind, byte Lines, byte Essential, TSpinFacts Facts, uint Group);

public interface ITSpinPatternSink
{
    void Found(ReadOnlySpan<TSpinPattern> patterns);

    /// <summary>Every pattern with at most this many placements (and at most the asked essential pieces) was told.</summary>
    void Complete(int placements);
}

public sealed class TSpinPatternSearch
{
    private const int T = TSpinPlanes.T, O = TSpinPlanes.O;
    private const ushort None = 0xFFFF;

    /// <summary>Patterns made real per slot and number of placements.</summary>
    public int MostPerSlot { get; set; } = 12;

    private readonly record struct Flow(byte Cur, byte Hold, byte Qi, bool Can)
    {
        public int Options(byte[] next, bool holdKnown, Span<(byte Piece, Flow After, bool Held)> o)
        {
            var n = 0;
            byte At(int i) => i < next.Length ? next[i] : (byte)8;
            if (Cur < 7) o[n++] = (Cur, new Flow(At(Qi), Hold, (byte)Math.Min(Qi + 1, 15), true), false);
            if (Can && holdKnown)
            {
                if (Hold < 7) { if (Hold != Cur) o[n++] = (Hold, new Flow(At(Qi), Cur, (byte)Math.Min(Qi + 1, 15), true), true); }
                else if (At(Qi) < 7 && At(Qi) != Cur) o[n++] = (At(Qi), new Flow(At(Qi + 1), Cur, (byte)Math.Min(Qi + 2, 15), true), true);
            }
            return n;
        }

        public int UntilT(byte[] next, bool holdKnown)
        {
            if (Cur == T) return 1;
            if (holdKnown && Hold == T) return Can ? 1 : 2;
            for (var i = Qi; i < next.Length; i++)
                if (next[i] == T)
                {
                    var ahead = i - Qi;
                    return holdKnown && Hold == 7 && Can && Cur < 7 ? Math.Max(1, ahead + 1) : ahead + 2;
                }
            return 99;
        }

        public uint Code => (uint)(Cur | Hold << 4 | Qi << 8 | (Can ? 1 << 12 : 0));
    }

    private readonly record struct Board(ulong A, ulong B, ulong C, ulong D)
    {
        public static Board Pack(ReadOnlySpan<uint> c) => new(c[0] | (ulong)c[1] << 20 | (ulong)c[2] << 40, c[3] | (ulong)c[4] << 20 | (ulong)c[5] << 40,
            c[6] | (ulong)c[7] << 20 | (ulong)c[8] << 40, c[9]);

        public void Unpack(Span<uint> c)
        {
            c[0] = (uint)A & 0xFFFFF; c[1] = (uint)(A >> 20) & 0xFFFFF; c[2] = (uint)(A >> 40) & 0xFFFFF;
            c[3] = (uint)B & 0xFFFFF; c[4] = (uint)(B >> 20) & 0xFFFFF; c[5] = (uint)(B >> 40) & 0xFFFFF;
            c[6] = (uint)C & 0xFFFFF; c[7] = (uint)(C >> 20) & 0xFFFFF; c[8] = (uint)(C >> 40) & 0xFFFFF;
            c[9] = (uint)D;
        }
    }

    /// <summary>A step of a relaxed way: piece (3 bits), rotation (2), x + 3 (4), y + 3 (5), bit 14 = passed (no place yet), bit 15 = HOLD pressed before it.</summary>
    private static ushort Step(int p, int r, int x, int y, bool passed, bool held) => (ushort)(p | r << 3 | x + 3 << 5 | y + 3 << 9 | (passed ? 1 << 14 : 0) | (held ? 1 << 15 : 0));
    private static (int P, int R, int X, int Y, bool Passed, bool Held) Read(ushort v) => (v & 7, v >> 3 & 3, (v >> 5 & 15) - 3, (v >> 9 & 31) - 3, (v >> 14 & 1) != 0, v >> 15 != 0);

    private struct Steps
    {
        public ushort S0, S1, S2, S3, S4, S5, S6, S7;
        public ushort this[int i]
        {
            readonly get => i switch { 0 => S0, 1 => S1, 2 => S2, 3 => S3, 4 => S4, 5 => S5, 6 => S6, _ => S7 };
            set { switch (i) { case 0: S0 = value; break; case 1: S1 = value; break; case 2: S2 = value; break; case 3: S3 = value; break; case 4: S4 = value; break; case 5: S5 = value; break; case 6: S6 = value; break; default: S7 = value; break; } }
        }
        public static Steps Empty => new() { S0 = None, S1 = None, S2 = None, S3 = None, S4 = None, S5 = None, S6 = None, S7 = None };
    }

    private readonly record struct Node(Board Board, Flow Flow, byte Placed, Steps Way);

    private sealed record Candidate(int R, int X, int Y, int Lines, int Kind, Steps Way, int K, ushort[] Essential);

    private readonly TSpinPlanes _setup = new(), _spin = new();
    private readonly List<TSpinPattern> _out = [];

    /// <summary>Counters of the last run: boards of the relaxed search, patterns found, of them minimal, of them real, replays.</summary>
    public (long Boards, long Found, long Minimal, long Real, long Replays) LastRun { get; private set; }

    /// <returns>Complete (in the sense of this stage) up to this many placements.</returns>
    public int Run(TSpinRoot root, int most, int essential, ITSpinPatternSink sink, CancellationToken token)
    {
        ArgumentNullException.ThrowIfNull(root);
        ArgumentNullException.ThrowIfNull(sink);
        most = Math.Clamp(most, 1, TSpinWay.Most);
        _out.Clear(); // a cancelled run leaves what it had not told yet: that is about another position
        var next = root.Next;
        var holdKnown = root.HoldKnown;
        Span<uint> cols = stackalloc uint[10], child = stackalloc uint[10];
        var start = new uint[10];
        for (var y = 0; y < 20; y++) for (var c = 0; c < 10; c++) start[c] |= (uint)(root.Rows[y] >> c & 1) << y;
        var layer = new List<Node> { new(Board.Pack(start), new Flow(root.Current, holdKnown ? root.Hold : (byte)7, 0, holdKnown && !root.HoldUsed), 0, Steps.Empty) };
        var told = new Dictionary<(int, int, int, int, int), List<ushort[]>>(); // slot -> essential sets told or shown to be covered
        Span<(byte Piece, Flow After, bool Held)> options = stackalloc (byte, Flow, bool)[2];
        long boards = 0, found = 0, minimal = 0, real = 0, replays = 0;
        var complete = 0;
        for (var d = 0; d < most; d++)
        {
            var nextLayer = new List<Node>();
            var seen = new HashSet<(Board, uint, byte)>();
            var candidates = new Dictionary<(int, int, int, int, int), List<Candidate>>();
            var sets = new HashSet<(int, int, int, int, int, ulong, ulong)>(); // slot + its essential set (at most 4 steps of 14 bits)
            foreach (var node in layer)
            {
                if (token.IsCancellationRequested) return Finish(complete);
                boards++;
                node.Board.Unpack(cols);
                var n = node.Flow.Options(next, holdKnown, options);
                for (var i = 0; i < n; i++)
                {
                    var (p, after, held) = options[i];
                    if (p == T)
                    {
                        // the T ends the way here
                        if (!_spin.TSlots(cols) || !_spin.KeepArrivable() || !_spin.Flood(cols, T)) continue;
                        for (var r = 0; r < 4; r++)
                            for (var xi = 0; xi < 13; xi++)
                            {
                                var g = TSpinPlanes.At(_spin._cand, r, xi) & TSpinPlanes.At(_spin._reach, r, xi) & TSpinPlanes.At(_spin._spin, r, xi);
                                while (g != 0)
                                {
                                    var b = BitOperations.TrailingZeroCount(g);
                                    g &= g - 1;
                                    var kind = _spin.SpinKind(cols, r, xi, b);
                                    if (kind == 0) continue;
                                    var slot = (r, xi - 2, b - 3, _spin.TLines(r, xi, b), kind);
                                    var set = new List<ushort>();
                                    for (var j = 0; j < d; j++) if ((node.Way[j] >> 14 & 1) == 0) set.Add((ushort)(node.Way[j] & 0x3FFF));
                                    set.Sort();
                                    var way = node.Way;
                                    way[d] = Step(T, r, xi - 2, b - 3, false, held);
                                    if (!candidates.TryGetValue(slot, out var list)) candidates[slot] = list = [];
                                    ulong lowKey = 0, highKey = (ulong)set.Count;
                                    for (var j = 0; j < set.Count; j++) { if (j < 4) lowKey |= (ulong)set[j] << 16 * j; else highKey |= (ulong)set[j] << 16 * (j - 3); }
                                    if (sets.Add((slot.Item1, slot.Item2, slot.Item3, slot.Item4, slot.Item5, lowKey, highKey))) { list.Add(new Candidate(r, xi - 2, b - 3, slot.Item4, kind, way, d + 1, [.. set])); found++; }
                                }
                            }
                        continue;
                    }
                    if (d + 1 >= most || after.UntilT(next, holdKnown) > most - (d + 1)) continue;
                    // the piece passes: the board stays
                    var passed = node.Way;
                    passed[d] = Step(p, 0, 0, 0, true, held);
                    if (seen.Add((node.Board, after.Code, node.Placed))) nextLayer.Add(new Node(node.Board, after, node.Placed, passed));
                    if (node.Placed >= essential) continue;
                    // or it is one of the essential ones
                    _setup.Prepare(cols, p);
                    if (!_setup.Flood(cols, p)) continue;
                    _setup.Ground(p);
                    var nr = p == O ? 1 : 4;
                    for (var r = 0; r < nr; r++)
                        for (var xi = 0; xi < 13; xi++)
                        {
                            var g = TSpinPlanes.At(_setup._ground, r, xi);
                            while (g != 0)
                            {
                                var b = BitOperations.TrailingZeroCount(g);
                                g &= g - 1;
                                TSpinPlanes.Apply(cols, p, r, xi - 2, b - 3, child);
                                var board = Board.Pack(child);
                                if (!seen.Add((board, after.Code, (byte)(node.Placed + 1)))) continue;
                                var placed = node.Way;
                                placed[d] = Step(p, r, xi - 2, b - 3, false, held);
                                nextLayer.Add(new Node(board, after, (byte)(node.Placed + 1), placed));
                            }
                        }
                }
            }
            // the patterns of this number of placements: minimal ones only, made real, told
            foreach (var (slot, list) in candidates)
            {
                if (!told.TryGetValue(slot, out var known)) told[slot] = known = [];
                // a slot can have very many patterns that differ in the exact place of a piece; at most MostPerSlot are made real per
                // number of placements (fewest essential pieces first), which keeps the time of this stage bounded
                var tries = 0;
                foreach (var c in list.OrderBy(c => c.Essential.Length))
                {
                    if (token.IsCancellationRequested) return Finish(complete);
                    if (tries >= MostPerSlot) break;
                    // a smaller or equal set for this slot, told before or in this round: this one is that pattern with a parked piece
                    if (known.Any(k => k.All(e => Array.IndexOf(c.Essential, e) >= 0))) continue;
                    minimal++;
                    tries++;
                    var way = default(TSpinWay);
                    var budget = 150;
                    start.AsSpan().CopyTo(cols);
                    if (!Realise(c, 0, cols, ref way, ref budget, ref replays, out var facts, TSpinFacts.None)) continue;
                    known.Add(c.Essential);
                    real++;
                    // essential placements and group as Describe gives them for this real way, so that a pattern and a find of the
                    // complete core with the same way always fold together (a piece the relaxed search let pass can be needed
                    // where it was parked, and the other way round)
                    var (bits, group) = Describe(root, new TSpinFind(way, (byte)c.K, (byte)c.Kind, (byte)c.Lines, facts));
                    _out.Add(new TSpinPattern(way, (byte)c.K, (byte)c.Kind, (byte)c.Lines, bits, facts, group));
                }
            }
            if (_out.Count > 0) { sink.Found(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_out)); _out.Clear(); }
            complete = d + 1;
            sink.Complete(complete);
            layer = nextLayer;
            if (layer.Count == 0)
            {
                for (var j = complete + 1; j <= most; j++) sink.Complete(j);
                complete = most;
                break;
            }
        }
        return Finish(complete);

        int Finish(int done)
        {
            LastRun = (boards, found, minimal, real, replays);
            return done;
        }
    }

    /// <summary>
    /// Patterns that do the same job get the same number: same slot, and for every essential piece its type, the rows of the slot
    /// (the rows the T clears) in which it has cells, and the corners of the T's centre it covers.
    /// </summary>
    private static uint Group(int tR, int tX, int tY, int lines, int kind, IEnumerable<(int P, int R, int X, int Y)> essential)
    {
        // the rows of the T (at most 3, counted from its lowest) and the four corners of its centre
        var rowLow = tY + ContinuationMoveGenerator.LocalCells(T, tR).Min(t => t.Y);
        var (px, py) = (tX + 1, tY + 1);
        var jobs = new List<uint>();
        foreach (var (p, r, x, y) in essential)
        {
            uint rows = 0, corners = 0;
            foreach (var (dx, dy) in ContinuationMoveGenerator.LocalCells(p, r))
            {
                var (cx, cy) = (x + dx, y + dy);
                if (cy >= rowLow && cy < rowLow + 3) rows |= 1u << (cy - rowLow);
                if (Math.Abs(cx - px) == 1 && Math.Abs(cy - py) == 1) corners |= 1u << ((cx > px ? 1 : 0) | (cy > py ? 2 : 0));
            }
            jobs.Add((uint)p | rows << 3 | corners << 6);
        }
        jobs.Sort();
        var h = (uint)(tR | tX + 3 << 2 | tY + 3 << 6 | lines << 11 | kind << 13);
        foreach (var j in jobs) h = (h ^ j) * 16777619u + 0x9E3779B9u;
        return h;
    }

    // for piece p in rotation r: the lowest rotation with the same four cells, and how the origin moves
    private static readonly (int R, int Ox, int Oy)[][] Same = Enumerable.Range(0, 7).Select(p => Enumerable.Range(0, 4).Select(r =>
    {
        var a = ContinuationMoveGenerator.LocalCells(p, r).OrderBy(c => c).ToArray();
        for (var other = 0; other < r; other++)
        {
            var b = ContinuationMoveGenerator.LocalCells(p, other).OrderBy(c => c).ToArray();
            var (ox, oy) = (a[0].X - b[0].X, a[0].Y - b[0].Y);
            if (Enumerable.Range(0, 4).All(i => a[i].X - b[i].X == ox && a[i].Y - b[i].Y == oy)) return (other, ox, oy);
        }
        return (r, 0, 0);
    }).ToArray()).ToArray();

    /// <summary>After _setup.Ground(p): does the piece rest on these cells (whatever rotation it is named by)?</summary>
    private bool Rests(int p, int r, int x, int y)
    {
        var (cr, ox, oy) = Same[p][r];
        var (lane, bit) = (x + 2 + ox, y + 3 + oy);
        return (uint)lane < 13 && (uint)bit < 32 && (TSpinPlanes.At(_setup._ground, cr, lane) >> bit & 1) != 0;
    }

    /// <summary>
    /// For a find of the complete core: which of its placements are essential, and its Group, so that it folds into the same row as
    /// the patterns of this search. A setup placement is not essential when the same T-spin (slot, lines, kind) is still there,
    /// by the full rules, after that piece is left out of the way (tried one after the other from the last, until nothing more
    /// goes; what stays is a set from which no single placement can be left out). Bit i = placement i is essential; the T always is.
    /// </summary>
    public (byte Essential, uint Group) Describe(TSpinRoot root, in TSpinFind find)
    {
        var n = find.Placements;
        var keep = (1 << n) - 1;
        // from the last to the first, and again while something still goes: a parked piece often stands on another parked piece
        for (var changed = true; changed;)
        {
            changed = false;
            for (var i = n - 2; i >= 0; i--)
                if ((keep >> i & 1) != 0 && Replays(root, find, keep & ~(1 << i))) { keep &= ~(1 << i); changed = true; }
        }
        var t = find.Way[n - 1];
        var way = find.Way;
        return ((byte)keep, Group(t.Rotation, t.X, t.Y, find.Lines, find.Kind, Enumerable.Range(0, n - 1).Where(i => (keep >> i & 1) != 0).Select(i => { var s = way[i]; return (s.Piece, s.Rotation, s.X, s.Y); })));
    }

    /// <summary>The way of the find with only the placements of `keep`: every kept setup rests where it did and clears as it did, and the T-spin is the same.</summary>
    private bool Replays(TSpinRoot root, in TSpinFind find, int keep)
    {
        Span<uint> cols = stackalloc uint[10], after = stackalloc uint[10];
        cols.Clear();
        for (var y = 0; y < 20; y++) for (var c = 0; c < 10; c++) cols[c] |= (uint)(root.Rows[y] >> c & 1) << y;
        for (var i = 0; i < find.Placements - 1; i++)
        {
            if ((keep >> i & 1) == 0) continue;
            var (p, r, x, y, _, clears) = find.Way[i];
            _setup.Prepare(cols, p);
            if (!_setup.Flood(cols, p)) return false;
            _setup.Ground(p);
            if (!Rests(p, r, x, y)) return false;
            if (TSpinPlanes.Apply(cols, p, r, x, y, after) > 0 != clears) return false;
            after.CopyTo(cols);
        }
        var t = find.Way[find.Placements - 1];
        var (xi, b) = (t.X + 2, t.Y + 3);
        if ((uint)xi >= 13 || (uint)b >= 31 || !_spin.TSlots(cols) || !_spin.Flood(cols, T)) return false;
        if (((TSpinPlanes.At(_spin._cand, t.Rotation, xi) & TSpinPlanes.At(_spin._reach, t.Rotation, xi) & TSpinPlanes.At(_spin._spin, t.Rotation, xi)) >> b & 1) == 0) return false;
        return _spin.SpinKind(cols, t.Rotation, xi, b) == find.Kind && _spin.TLines(t.Rotation, xi, b) == find.Lines;
    }

    /// <summary>
    /// The way of the pattern from step `at` on the real board: essential placements as they are, passed pieces at a concrete place
    /// that keeps away from what is still to come. True = the T-spin is there at the end, by the full rules.
    /// </summary>
    private bool Realise(Candidate c, int at, Span<uint> cols, ref TSpinWay way, ref int budget, ref long replays, out TSpinFacts facts, TSpinFacts sofar)
    {
        facts = sofar;
        if (budget-- <= 0) return false;
        replays++;
        var (p, r, x, y, passed, held) = Read(c.Way[at]);
        if (held) sofar |= TSpinFacts.Hold;
        if (at + 1 == c.K)
        {
            if (!_spin.TSlots(cols) || !_spin.Flood(cols, T)) return false;
            var (xi, b) = (x + 2, y + 3);
            if (((TSpinPlanes.At(_spin._cand, r, xi) & TSpinPlanes.At(_spin._reach, r, xi) & TSpinPlanes.At(_spin._spin, r, xi)) >> b & 1) == 0) return false;
            if (_spin.SpinKind(cols, r, xi, b) != c.Kind || _spin.TLines(r, xi, b) != c.Lines) return false;
            way = way.With(at, T, r, x, y, held, true);
            facts = sofar;
            return true;
        }
        _setup.Prepare(cols, p);
        if (!_setup.Flood(cols, p)) return false;
        _setup.Ground(p);
        Span<uint> after = stackalloc uint[10];
        if (!passed)
        {
            var (xi, b) = (x + 2, y + 3);
            if ((TSpinPlanes.At(_setup._ground, r, xi) >> b & 1) == 0) return false;
            var tuck = !_setup.Straight(r, xi, b);
            var (nameR, nameX, nameY) = _setup.Name(p, r, xi, b);
            var lines = TSpinPlanes.Apply(cols, p, r, x, y, after);
            way = way.With(at, p, nameR, nameX, nameY, held, lines > 0);
            return Realise(c, at + 1, after, ref way, ref budget, ref replays, out facts, sofar | (lines > 0 ? TSpinFacts.SetupClear : 0) | (tuck ? TSpinFacts.Tuck : 0));
        }
        // cells that are still needed: of the essential placements to come and of the T; one cell around them is kept free when there is a choice
        Span<uint> need = stackalloc uint[10], near = stackalloc uint[10];
        need.Clear();
        for (var later = at + 1; later < c.K; later++)
        {
            var (lp, lr, lx, ly, lpassed, _) = Read(c.Way[later]);
            if (lpassed) continue;
            foreach (var (dx, dy) in ContinuationMoveGenerator.LocalCells(lp, lr))
                if ((uint)(lx + dx) < 10 && (uint)(ly + dy) < 32) need[lx + dx] |= 1u << (ly + dy);
        }
        for (var col = 0; col < 10; col++) near[col] = need[col] | need[col] << 1 | need[col] >> 1 | (col > 0 ? need[col - 1] : 0) | (col < 9 ? need[col + 1] : 0);
        var places = new List<(int Cost, int R, int Xi, int B)>();
        var nr = p == O ? 1 : 4;
        for (var rr = 0; rr < nr; rr++)
            for (var xi = 0; xi < 13; xi++)
            {
                var g = TSpinPlanes.At(_setup._ground, rr, xi);
                while (g != 0)
                {
                    var b = BitOperations.TrailingZeroCount(g);
                    g &= g - 1;
                    var (hit, close, top) = (false, 0, 0);
                    foreach (var (dx, dy) in ContinuationMoveGenerator.LocalCells(p, rr))
                    {
                        var (cx, cy) = (xi - 2 + dx, b - 3 + dy);
                        hit |= (need[cx] >> cy & 1) != 0;
                        close += (int)(near[cx] >> cy & 1);
                        top = Math.Max(top, cy);
                    }
                    if (hit) continue;
                    places.Add((close * 100 + top, rr, xi, b));
                }
            }
        places.Sort();
        // what is needed of each choice is taken now: the planes of _setup are used again further down
        var count = Math.Min(places.Count, 8);
        Span<(int R, int Xi, int B, bool Tuck, int NameR, int NameX, int NameY)> choice = stackalloc (int, int, int, bool, int, int, int)[8];
        for (var j = 0; j < count; j++)
        {
            var (_, rr, xi, b) = places[j];
            var (nameR, nameX, nameY) = _setup.Name(p, rr, xi, b);
            choice[j] = (rr, xi, b, !_setup.Straight(rr, xi, b), nameR, nameX, nameY);
        }
        for (var j = 0; j < count; j++)
        {
            var ch = choice[j];
            if (TSpinPlanes.Apply(cols, p, ch.R, ch.Xi - 2, ch.B - 3, after) > 0) continue; // a parked piece does not clear a line
            way = way.With(at, p, ch.NameR, ch.NameX, ch.NameY, held, false);
            if (Realise(c, at + 1, after, ref way, ref budget, ref replays, out facts, sofar | (ch.Tuck ? TSpinFacts.Tuck : 0))) return true;
        }
        return false;
    }
}
