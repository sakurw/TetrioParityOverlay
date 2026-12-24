// Ground truth for the T-spin suggestion audit (2026-12-24). No window, no net.
//   truth  <states.tsv> <out.jsonl> <threads> [exact depth = 4] [beam width = 20000] [beam depth = 6]
//       Per position: every kind of T-spin (mini / full, 1-3 lines) that the visible pieces (current, hold, 5 next, HOLD rule) can make
//       with exactly k placements, k = 1..exact depth by complete enumeration, deeper by a beam (a lower bound).
//       Rules = tools/ContinuationRuntime (TETR.IO tables: SRS+, 180, all-mini+, spawn (3, 20), a cell at row >= 20 is a dead end).
//       Unlike the research rules, a setup placement may clear lines and a T may be a setup piece; three flags say what a route needs:
//       1 = a setup clears a line, 2 = a T is a setup piece, 4 = a setup is not a straight drop (tuck or spin).
//       "res"[k][kind] = bit set over the 8 flag combinations with which the kind is reachable (kind: 0 mini single, 1 mini double,
//       3 single, 4 double, 5 triple). "ex" = one route per (k, kind) with the fewest flags.
//   verify <states.tsv> <plans.jsonl> <out.jsonl>
//       Replays plans of another search: {"i":.., "plans":[{"steps":[{"p":piece,"hold":bool,"cells":[[x,y]..]}..],"lines":n,"mini":bool}]}
//   need   <states.tsv> <out.jsonl>
//       How many setup pieces the shape itself needs: the fewest setups (0, 1, 2; no line clear, no T) after which a T-spin of each
//       kind exists when the visible non-T pieces may come in any order. "s"[kind] = that number or 9.
// Input per line as benchmarks/acceptance_app "display": index, rows[20], current, hold (7 = none), hold used, next[5], ...
using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Text;
using System.Text.Json;
using TetrioParity.ContinuationRuntime;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
Process.GetCurrentProcess().PriorityClass = ProcessPriorityClass.BelowNormal;
var states = File.ReadLines(args[1]).Where(l => l.Length > 0).Select(State.Parse).ToArray();
if (args[0] == "truth")
{
    var threads = int.Parse(args[3]);
    var exact = args.Length > 4 ? int.Parse(args[4]) : 4;
    var width = args.Length > 5 ? int.Parse(args[5]) : 20000;
    var deep = args.Length > 6 ? int.Parse(args[6]) : 6;
    var done = File.Exists(args[2]) ? File.ReadLines(args[2]).Select(l => JsonDocument.Parse(l).RootElement.GetProperty("i").GetInt32()).ToHashSet() : [];
    using var output = new StreamWriter(args[2], append: true) { AutoFlush = true };
    var next = -1;
    var workers = Enumerable.Range(0, threads).Select(_ => new Thread(() =>
    {
        var engine = new Engine();
        while (true)
        {
            var j = Interlocked.Increment(ref next);
            if (j >= states.Length) return;
            if (done.Contains(states[j].Index)) continue;
            var line = new Truth(engine, states[j], exact, width, deep).Run();
            lock (output) output.WriteLine(line);
        }
    }, 64 << 20)).ToArray();
    foreach (var t in workers) t.Start();
    foreach (var t in workers) t.Join();
}
else if (args[0] == "verify")
{
    var byIndex = states.ToDictionary(s => s.Index);
    var engine = new Engine();
    using var output = new StreamWriter(args[3]);
    foreach (var l in File.ReadLines(args[2]))
    {
        var e = JsonDocument.Parse(l).RootElement;
        var s = byIndex[e.GetProperty("i").GetInt32()];
        var verdicts = new List<string>();
        foreach (var plan in e.GetProperty("plans").EnumerateArray()) verdicts.Add(Verify.Plan(engine, s, plan));
        output.WriteLine(JsonSerializer.Serialize(new { i = s.Index, verdicts }));
    }
}
else if (args[0] == "need")
{
    var engine = new Engine();
    using var output = new StreamWriter(args[2]);
    var moves = new List<Placement>();
    var finals = new List<Placement>();
    var rows = new ushort[Engine.H];
    foreach (var s in states)
    {
        var pieces = new[] { s.Current, s.Hold }.Concat(s.Next).Where(p => p < 7).ToArray();
        var best = Enumerable.Repeat(9, 6).ToArray();
        if (pieces.Contains(Engine.T))
        {
            var layer = new Dictionary<(K, int), bool> { [(K.Make(s.Rows), 0)] = true };
            for (var depth = 0; depth <= 2; depth++)
            {
                var next = new Dictionary<(K, int), bool>();
                foreach (var (board, used) in layer.Keys)
                {
                    board.Rows(rows);
                    if (Engine.Slot(rows))
                    {
                        finals.Clear();
                        engine.Enumerate(rows, Engine.T, finals);
                        foreach (var p in finals) if (p.Spin != 0 && p.Lines != 0) { var kind = (p.Spin == 2 ? 3 : 0) + p.Lines - 1; best[kind] = Math.Min(best[kind], depth); }
                    }
                    if (depth == 2) continue;
                    var tried = 0;
                    for (var j = 0; j < pieces.Length; j++)
                    {
                        if ((used >> j & 1) != 0 || pieces[j] == Engine.T || (tried >> pieces[j] & 1) != 0) continue;
                        tried |= 1 << pieces[j];
                        moves.Clear();
                        engine.Enumerate(rows, pieces[j], moves);
                        foreach (var p in moves) if (p.Lines == 0) next[(p.After, used | 1 << j)] = true;
                    }
                }
                layer = next;
            }
        }
        output.WriteLine($"{{\"i\":{s.Index},\"s\":[{string.Join(',', best)}]}}");
    }
}
else throw new ArgumentException(args[0]);

public sealed record State(int Index, ushort[] Rows, int Current, int Hold, bool HoldUsed, int[] Next)
{
    public static State Parse(string line)
    {
        var f = line.Split('\t');
        var rows = new ushort[Engine.H];
        var r = f[1].Split(',');
        for (var y = 0; y < r.Length; y++) rows[y] = ushort.Parse(r[y]);
        return new State(int.Parse(f[0]), rows, int.Parse(f[2]), int.Parse(f[3]), f[4] != "0", f[5].Split(',').Select(int.Parse).ToArray());
    }
}

public readonly record struct K(ulong A, ulong B, ulong C, ulong D)
{
    public static K Make(ReadOnlySpan<ushort> rows)
    {
        ulong a = 0, b = 0, c = 0, d = 0;
        for (var y = 0; y < 6; y++) { a |= (ulong)rows[y] << (10 * y); b |= (ulong)rows[y + 6] << (10 * y); c |= (ulong)rows[y + 12] << (10 * y); }
        d = rows[18] | (ulong)rows[19] << 10;
        return new K(a, b, c, d);
    }
    public void Rows(Span<ushort> rows)
    {
        rows.Clear();
        for (var y = 0; y < 6; y++) { rows[y] = (ushort)(A >> (10 * y) & 0x3FF); rows[y + 6] = (ushort)(B >> (10 * y) & 0x3FF); rows[y + 12] = (ushort)(C >> (10 * y) & 0x3FF); }
        rows[18] = (ushort)(D & 0x3FF); rows[19] = (ushort)(D >> 10 & 0x3FF);
    }
}

/// <summary>One grounded placement. After = board after the clear. T: Spin 0 none, 1 mini, 2 full (whatever the lines). Simple = straight drop.</summary>
public readonly record struct Placement(byte Piece, byte R, sbyte X, sbyte Y, byte Lines, byte Spin, bool Simple, K After, K Cells);

public sealed class Engine
{
    public const int W = 10, H = 40, Ceiling = 20, T = 5;
    private const int XOff = 4, YOff = 4, XSpan = 20, YSpan = 50;
    public static readonly (int X, int Y)[][][] Cells = Enumerable.Range(0, 7).Select(p => Enumerable.Range(0, 4).Select(r => ContinuationMoveGenerator.LocalCells(p, r)).ToArray()).ToArray();
    private static readonly (int To, (int X, int Y)[] Offsets)[][][] Kicks = Enumerable.Range(0, 7).Select(p => Enumerable.Range(0, 4).Select(r =>
        new[] { 1, -1, 2 }.Select(d => { var to = (r + d + 4) % 4; return (to, new[] { (0, 0) }.Concat(ContinuationMoveGenerator.KickOffsets(p, r, to, ContinuationRulesTable.TetrioCorrected)).ToArray()); }).ToArray()).ToArray()).ToArray();
    private readonly int[] _stamp = new int[4 * XSpan * YSpan], _queue = new int[4 * XSpan * YSpan];
    private readonly byte[] _spin = new byte[4 * XSpan * YSpan];
    private readonly HashSet<(K, K, byte)> _seen = [];
    private int _generation;
    public long Searches;

    private static int Index(int r, int x, int y) => (r * XSpan + x + XOff) * YSpan + y + YOff;

    public static bool Legal(ushort[] rows, (int X, int Y)[] cells, int x, int y)
    {
        foreach (var (dx, dy) in cells)
        {
            var cx = x + dx; var cy = y + dy;
            if ((uint)cx >= W || (uint)cy >= H || (rows[cy] >> cx & 1) != 0) return false;
        }
        return true;
    }

    private static bool Occupied(ushort[] rows, int x, int y) => (uint)x >= W || (uint)y >= H || (rows[y] >> x & 1) != 0;

    /// <summary>0 none, 1 mini, 2 full for a T at rest in (r, x, y); spin = bits of the search (1 reached by a rotation, 2 by the upgrade kick).</summary>
    private static byte SpinKind(ushort[] rows, int r, int x, int y, int spin)
    {
        if ((spin & 1) == 0) return 0;
        var px = x + 1; var py = y + 1;
        bool a = Occupied(rows, px - 1, py + 1), b = Occupied(rows, px + 1, py + 1), c = Occupied(rows, px - 1, py - 1), d = Occupied(rows, px + 1, py - 1);
        var corners = (a ? 1 : 0) + (b ? 1 : 0) + (c ? 1 : 0) + (d ? 1 : 0);
        if (corners >= 3)
        {
            var (f1, f2) = r switch { 0 => (a, b), 1 => (b, d), 2 => (c, d), _ => (a, c) };
            return (f1 && f2) || (spin & 2) != 0 ? (byte)2 : (byte)1;
        }
        var cells = Cells[T][r];
        return !Legal(rows, cells, x - 1, y) && !Legal(rows, cells, x + 1, y) && !Legal(rows, cells, x, y + 1) ? (byte)1 : (byte)0;
    }

    /// <summary>All grounded placements of the piece below the ceiling, one per (cells, spin kind of a T that clears).</summary>
    public void Enumerate(ushort[] rows, int p, List<Placement> destination)
    {
        Searches++;
        var gen = ++_generation;
        var stamp = _stamp; var spin = _spin; var queue = _queue;
        var cells = Cells[p];
        const int sx = 3, sy = 20;
        if (!Legal(rows, cells[0], sx, sy)) return;
        var head = 0; var tail = 0;
        var start = Index(0, sx, sy);
        stamp[start] = gen; spin[start] = 0; queue[tail++] = start;
        var isT = p == T;
        while (head < tail)
        {
            var cur = queue[head++];
            var y = cur % YSpan - YOff; var x = cur / YSpan % XSpan - XOff; var r = cur / (YSpan * XSpan);
            Visit(r, x - 1, y); Visit(r, x + 1, y); Visit(r, x, y - 1);
            if (p == 3) continue;
            for (var d = 0; d < 3; d++)
            {
                var (to, offsets) = Kicks[p][r][d];
                for (var a = 0; a < offsets.Length; a++)
                {
                    var tx = x + offsets[a].X; var ty = y + offsets[a].Y;
                    if (!Legal(rows, cells[to], tx, ty)) continue;
                    var ti = Index(to, tx, ty);
                    if (stamp[ti] != gen) { stamp[ti] = gen; spin[ti] = 0; queue[tail++] = ti; }
                    if (isT)
                    {
                        spin[ti] |= 1;
                        if (a == 4 && ContinuationMoveGenerator.UpgradeOffset(r, to) is { } u && u == offsets[a]) spin[ti] |= 2;
                    }
                    break;
                }
            }
        }
        Span<int> top = stackalloc int[W];
        for (var x = 0; x < W; x++) { var t = 0; for (var y = Ceiling + 3; y >= 0; y--) if ((rows[y] >> x & 1) != 0) { t = y + 1; break; } top[x] = t; }
        Span<ushort> after = stackalloc ushort[H], kept = stackalloc ushort[H], own = stackalloc ushort[H];
        _seen.Clear();
        for (var q = 0; q < tail; q++)
        {
            var i = queue[q];
            var y = i % YSpan - YOff; var x = i / YSpan % XSpan - XOff; var r = i / (YSpan * XSpan);
            if (Legal(rows, cells[r], x, y - 1)) continue;
            rows.CopyTo(after);
            own.Clear();
            var maxY = 0; var simple = true;
            foreach (var (dx, dy) in cells[r])
            {
                after[y + dy] |= (ushort)(1 << (x + dx));
                own[y + dy] |= (ushort)(1 << (x + dx));
                maxY = Math.Max(maxY, y + dy);
                if (y + dy < top[x + dx]) simple = false;
            }
            if (maxY >= Ceiling) continue;
            var full = 0;
            for (var row = 0; row < Ceiling; row++) if (after[row] == 0x3FF) full++;
            var kind = isT ? SpinKind(rows, r, x, y, spin[i]) : (byte)0;
            var result = after;
            if (full > 0)
            {
                kept.Clear();
                var k = 0;
                for (var row = 0; row < Ceiling; row++) if (after[row] != 0x3FF) kept[k++] = after[row];
                result = kept;
            }
            // one per cell set: two T placements that clear different rows can leave the same board, and both are kept
            var (key, cellsKey) = (K.Make(result), K.Make(own));
            if (_seen.Add((key, cellsKey, full > 0 ? kind : (byte)0)))
                destination.Add(new Placement((byte)p, (byte)r, (sbyte)x, (sbyte)y, (byte)full, kind, simple, key, cellsKey));
        }

        void Visit(int r, int x, int y)
        {
            if (!Legal(rows, cells[r], x, y)) return;
            var i = Index(r, x, y);
            if (stamp[i] == gen) return;
            stamp[i] = gen; spin[i] = 0; queue[tail++] = i;
        }
    }

    /// <summary>Necessary for a T-spin that clears: a resting T that fills a row and has three corners or cannot move.</summary>
    public static bool Slot(ushort[] rows)
    {
        for (var y = 0; y < Ceiling; y++)
        {
            var row = rows[y];
            if (BitOperations.PopCount(row) < 7) continue;
            var missing = ~row & 0x3FF;
            var low = BitOperations.TrailingZeroCount(missing);
            for (var r = 0; r < 4; r++)
            {
                var cells = Cells[T][r];
                for (var dy = 0; dy < 3; dy++)
                {
                    int mask = 0, min = 9;
                    foreach (var c in cells) if (c.Y == dy) { mask |= 1 << c.X; min = Math.Min(min, c.X); }
                    if (mask == 0) continue;
                    var x = low - min; var y0 = y - dy;
                    if (x < -1 || y0 < -1 || (x >= 0 ? mask << x : mask >> -x) != missing) continue;
                    if (!Legal(rows, cells, x, y0) || Legal(rows, cells, x, y0 - 1)) continue;
                    var px = x + 1; var py = y0 + 1;
                    var corners = (Occupied(rows, px - 1, py + 1) ? 1 : 0) + (Occupied(rows, px + 1, py + 1) ? 1 : 0) + (Occupied(rows, px - 1, py - 1) ? 1 : 0) + (Occupied(rows, px + 1, py - 1) ? 1 : 0);
                    if (corners >= 3 || (!Legal(rows, cells, x - 1, y0) && !Legal(rows, cells, x + 1, y0) && !Legal(rows, cells, x, y0 + 1))) return true;
                }
            }
        }
        return false;
    }

    /// <summary>Cells still missing for the nearest clearing T with three corners (rows of 6 or more only); 99 = none in sight.</summary>
    public static int Need(ushort[] rows)
    {
        var best = 99;
        for (var y = 0; y < Ceiling; y++)
        {
            var row = rows[y];
            var have = BitOperations.PopCount(row);
            if (have < 6) { if (row == 0) break; continue; }
            var missing = ~row & 0x3FF;
            for (var r = 0; r < 4; r++)
            {
                var cells = Cells[T][r];
                for (var dy = 0; dy < 3; dy++)
                {
                    int mask = 0, n = 0;
                    foreach (var c in cells) if (c.Y == dy) { mask |= 1 << c.X; n++; }
                    if (mask == 0) continue;
                    for (var x = -1; x <= 8; x++)
                    {
                        var m = x >= 0 ? mask << x : mask >> -x;
                        if ((m & missing) != m || BitOperations.PopCount((uint)m) != n) continue;
                        var y0 = y - dy;
                        if (y0 < -1 || !Legal(rows, cells, x, y0)) continue;
                        var px = x + 1; var py = y0 + 1;
                        var corners = (Occupied(rows, px - 1, py + 1) ? 1 : 0) + (Occupied(rows, px + 1, py + 1) ? 1 : 0) + (Occupied(rows, px - 1, py - 1) ? 1 : 0) + (Occupied(rows, px + 1, py - 1) ? 1 : 0);
                        var need = 10 - have - n + Math.Max(0, 3 - corners) + (Legal(rows, cells, x, y0 - 1) ? 1 : 0);
                        if (need < best) best = need;
                    }
                }
            }
        }
        return best;
    }
}

/// <summary>Who holds what: current piece, hold (7 none), index of the next queue piece, HOLD still allowed for this piece. 8 = unknown.</summary>
public readonly record struct Flow(byte Cur, byte Hold, byte Qi, bool CanHold)
{
    public ushort Code => (ushort)(Cur | Hold << 4 | Qi << 8 | (CanHold ? 1 << 12 : 0));
    public int Options(int[] next, Span<(byte Piece, Flow After, bool Held)> o)
    {
        var n = 0;
        byte At(int i) => i < next.Length ? (byte)next[i] : (byte)8;
        if (Cur < 7) o[n++] = (Cur, new Flow(At(Qi), Hold, (byte)Math.Min(Qi + 1, 15), true), false);
        if (CanHold)
        {
            if (Hold < 7) { if (Hold != Cur) o[n++] = (Hold, new Flow(At(Qi), Cur, (byte)Math.Min(Qi + 1, 15), true), true); }
            else if (Hold == 7 && At(Qi) < 7 && At(Qi) != Cur) o[n++] = (At(Qi), new Flow(At(Qi + 1), Cur, (byte)Math.Min(Qi + 2, 15), true), true);
        }
        return n;
    }

    /// <summary>Fewest placements from here until a T can be the placed piece (99 = no T in sight).</summary>
    public int UntilT(int[] next)
    {
        if (Cur == Engine.T) return 1;
        if (Hold == Engine.T) return CanHold ? 1 : 2;
        for (var i = Qi; i < next.Length; i++)
            if (next[i] == Engine.T)
            {
                var ahead = i - Qi; // 0 = the piece after the current one
                // The current piece must go first, or into an empty hold, or be swapped; with an empty hold and HOLD allowed one placement is saved.
                return Hold == 7 && CanHold && Cur < 7 ? Math.Max(1, ahead + 1) : ahead + 2;
            }
        return 99;
    }
}

public readonly record struct Step(byte Piece, byte R, sbyte X, sbyte Y, bool Held, byte Lines, bool Simple);

public sealed class Truth(Engine engine, State state, int exact, int width, int deep)
{
    private sealed class Layer
    {
        public readonly Dictionary<(K, ushort), int> Index = [];
        public readonly List<(K Board, Flow Flow, byte Mask, int Parent, Step Move, byte Cost)> Nodes = [];
    }

    private static readonly byte[,] Shift = MakeShift();
    private static byte[,] MakeShift()
    {
        var t = new byte[256, 8];
        for (var m = 0; m < 256; m++) for (var f = 0; f < 8; f++) { var o = 0; for (var c = 0; c < 8; c++) if ((m >> c & 1) != 0) o |= 1 << (c | f); t[m, f] = (byte)o; }
        return t;
    }
    private static int Kind(Placement p) => (p.Spin == 2 ? 3 : 0) + p.Lines - 1;
    private static int Flags(Placement p) => (p.Lines > 0 ? 1 : 0) | (p.Piece == Engine.T ? 2 : 0) | (p.Simple ? 0 : 4);
    private static byte Cost(int mask) { var best = 9; for (var c = 0; c < 8; c++) if ((mask >> c & 1) != 0) best = Math.Min(best, BitOperations.PopCount((uint)c)); return (byte)best; }

    private readonly byte[,] _res = new byte[8, 6];
    private readonly (byte Cost, Step[] Route, ushort[] Before)?[,] _ex = new (byte, Step[], ushort[])?[8, 6];
    private readonly List<Layer> _layers = [];
    private readonly List<Placement> _moves = [], _finals = [];
    private readonly ushort[] _rows = new ushort[Engine.H], _child = new ushort[Engine.H];

    private Step[] Route(int layer, int node)
    {
        var steps = new List<Step>();
        for (; layer > 0; layer--) { var n = _layers[layer].Nodes[node]; steps.Add(n.Move); node = n.Parent; }
        steps.Reverse();
        return [.. steps];
    }

    /// <summary>T-spins that clear from this board with the T as the next placement; k = number of placements with it.</summary>
    private void Finals(ushort[] rows, int k, int mask, bool held, Func<Step[]> route)
    {
        if (!Engine.Slot(rows)) return;
        _finals.Clear();
        engine.Enumerate(rows, Engine.T, _finals);
        foreach (var p in _finals)
        {
            if (p.Spin == 0 || p.Lines == 0) continue;
            var kind = Kind(p);
            _res[k, kind] |= (byte)mask;
            var cost = Cost(mask);
            if (_ex[k, kind] is { } old && old.Cost <= cost) continue;
            _ex[k, kind] = (cost, [.. route(), new Step(p.Piece, p.R, p.X, p.Y, held, p.Lines, p.Simple)], rows[..Engine.Ceiling].ToArray());
        }
    }

    private static bool Playable(Flow f, int[] next, out bool held)
    {
        Span<(byte, Flow, bool)> o = stackalloc (byte, Flow, bool)[2];
        var n = f.Options(next, o);
        held = false;
        for (var i = 0; i < n; i++) if (o[i].Item1 == Engine.T) { held = o[i].Item3; return true; }
        return false;
    }

    public string Run()
    {
        var clock = Stopwatch.StartNew();
        var root = new Layer();
        var flow0 = new Flow((byte)state.Current, (byte)state.Hold, 0, !state.HoldUsed);
        root.Nodes.Add((K.Make(state.Rows), flow0, 1, -1, default, 0));
        _layers.Add(root);
        var sizes = new List<long> { 1 };
        var options = new (byte Piece, Flow After, bool Held)[2];
        // layers 0 .. exact - 2 are kept, layer exact - 1 is streamed
        for (var d = 0; d + 2 < exact; d++)
        {
            var from = _layers[d]; var to = new Layer();
            for (var i = 0; i < from.Nodes.Count; i++)
            {
                var node = from.Nodes[i];
                node.Board.Rows(_rows);
                var n = node.Flow.Options(state.Next, options);
                for (var o = 0; o < n; o++)
                {
                    var (piece, after, held) = options[o];
                    _moves.Clear();
                    engine.Enumerate(_rows, piece, _moves);
                    foreach (var p in _moves)
                    {
                        if (p.Piece == Engine.T && p.Spin != 0 && p.Lines != 0) continue; // a final, found below
                        var mask = Shift[node.Mask, Flags(p)];
                        var key = (p.After, after.Code);
                        var step = new Step(p.Piece, p.R, p.X, p.Y, held, p.Lines, p.Simple);
                        if (to.Index.TryGetValue(key, out var at))
                        {
                            var old = to.Nodes[at];
                            var merged = (byte)(old.Mask | mask);
                            to.Nodes[at] = Cost(mask) < old.Cost ? (old.Board, old.Flow, merged, i, step, Cost(mask)) : (old.Board, old.Flow, merged, old.Parent, old.Move, old.Cost);
                        }
                        else { to.Index[key] = to.Nodes.Count; to.Nodes.Add((p.After, after, mask, i, step, Cost(mask))); }
                    }
                }
            }
            _layers.Add(to);
            sizes.Add(to.Nodes.Count);
        }
        // finals of the kept layers (their masks are complete now)
        for (var d = 0; d < _layers.Count; d++)
        {
            var layer = _layers[d];
            for (var i = 0; i < layer.Nodes.Count; i++)
            {
                var node = layer.Nodes[i];
                if (!Playable(node.Flow, state.Next, out var held)) continue;
                node.Board.Rows(_rows);
                var (dd, ii) = (d, i);
                Finals(_rows, d + 1, node.Mask, held, () => Route(dd, ii));
            }
        }
        // the last exact layer, streamed; the beam starts from it
        var seen = new Dictionary<(K, ushort), byte>();
        var beam = new PriorityQueue<(K Board, Flow Flow, byte Mask, int Parent, Step Move), int>();
        var last = _layers[^1];
        var lastDepth = _layers.Count - 1;
        long streamed = 0;
        if (exact >= 2)
            for (var i = 0; i < last.Nodes.Count; i++)
            {
                var node = last.Nodes[i];
                node.Board.Rows(_rows);
                var n = node.Flow.Options(state.Next, options);
                for (var o = 0; o < n; o++)
                {
                    var (piece, after, held) = options[o];
                    var playable = Playable(after, state.Next, out var heldT);
                    var later = deep > exact && after.UntilT(state.Next) <= deep - exact + 1;
                    if (!playable && !later) continue;
                    _moves.Clear();
                    engine.Enumerate(_rows, piece, _moves);
                    foreach (var p in _moves)
                    {
                        if (p.Piece == Engine.T && p.Spin != 0 && p.Lines != 0) continue;
                        var mask = Shift[node.Mask, Flags(p)];
                        var key = (p.After, after.Code);
                        seen.TryGetValue(key, out var old);
                        var fresh = (byte)(mask & ~old);
                        if (fresh == 0) continue;
                        seen[key] = (byte)(old | mask);
                        streamed++;
                        var step = new Step(p.Piece, p.R, p.X, p.Y, held, p.Lines, p.Simple);
                        p.After.Rows(_child);
                        var ii = i;
                        if (playable) Finals(_child, lastDepth + 2, fresh, heldT, () => [.. Route(lastDepth, ii), step]);
                        if (later && old == 0)
                        {
                            var score = -Engine.Need(_child);
                            if (beam.Count < width) beam.Enqueue((p.After, after, mask, i, step), score);
                            else if (beam.TryPeek(out _, out var worst) && score > worst) beam.EnqueueDequeue((p.After, after, mask, i, step), score);
                        }
                    }
                }
            }
        sizes.Add(streamed);
        seen.Clear();
        // beam (a lower bound): k = exact + 1 .. deep
        var front = new List<(K Board, Flow Flow, byte Mask, Step[] Route)>();
        while (beam.TryDequeue(out var b, out _)) front.Add((b.Board, b.Flow, b.Mask, [.. Route(lastDepth, b.Parent), b.Move]));
        var beamSizes = new List<int>();
        for (var k = exact + 1; k <= deep && front.Count > 0; k++)
        {
            beamSizes.Add(front.Count);
            var nextBeam = new PriorityQueue<(K Board, Flow Flow, byte Mask, Step[] Route), int>();
            var seenBeam = new HashSet<(K, ushort)>();
            foreach (var node in front)
            {
                node.Board.Rows(_rows);
                var n = node.Flow.Options(state.Next, options);
                for (var o = 0; o < n; o++)
                {
                    var (piece, after, held) = options[o];
                    var playable = Playable(after, state.Next, out var heldT);
                    var later = k < deep && after.UntilT(state.Next) <= deep - k + 1;
                    if (!playable && !later) continue;
                    _moves.Clear();
                    engine.Enumerate(_rows, piece, _moves);
                    foreach (var p in _moves)
                    {
                        if (p.Piece == Engine.T && p.Spin != 0 && p.Lines != 0) continue;
                        if (!seenBeam.Add((p.After, after.Code))) continue;
                        var mask = Shift[node.Mask, Flags(p)];
                        var step = new Step(p.Piece, p.R, p.X, p.Y, held, p.Lines, p.Simple);
                        p.After.Rows(_child);
                        if (playable) Finals(_child, k, mask, heldT, () => [.. node.Route, step]);
                        if (later)
                        {
                            var score = -Engine.Need(_child);
                            if (nextBeam.Count < width) nextBeam.Enqueue((p.After, after, mask, [.. node.Route, step]), score);
                            else if (nextBeam.TryPeek(out _, out var worst) && score > worst) nextBeam.EnqueueDequeue((p.After, after, mask, [.. node.Route, step]), score);
                        }
                    }
                }
            }
            front.Clear();
            while (nextBeam.TryDequeue(out var b, out _)) front.Add(b);
        }
        var text = new StringBuilder();
        text.Append($"{{\"i\":{state.Index},\"ms\":{clock.ElapsedMilliseconds},\"exact\":{exact},\"deep\":{deep},\"firstT\":{flow0.UntilT(state.Next)},\"layers\":[{string.Join(',', sizes)}],\"beam\":[{string.Join(',', beamSizes)}],\"searches\":{engine.Searches},\"res\":{{");
        var any = false;
        for (var k = 1; k < 8; k++)
        {
            var has = false;
            for (var kind = 0; kind < 6; kind++) has |= _res[k, kind] != 0;
            if (!has) continue;
            text.Append($"{(any ? "," : "")}\"{k}\":[{string.Join(',', Enumerable.Range(0, 6).Select(kind => _res[k, kind]))}]");
            any = true;
        }
        text.Append("},\"ex\":{");
        any = false;
        for (var k = 1; k < 8; k++)
            for (var kind = 0; kind < 6; kind++)
            {
                if (_ex[k, kind] is not { } e) continue;
                text.Append($"{(any ? "," : "")}\"{k}:{kind}\":{{\"cost\":{e.Cost},\"before\":[{string.Join(',', e.Before)}],\"steps\":[{string.Join(',', e.Route.Select(s => $"[{s.Piece},{s.R},{s.X},{s.Y},{(s.Held ? 1 : 0)},{s.Lines},{(s.Simple ? 1 : 0)}]"))}]}}");
                any = true;
            }
        text.Append("}}");
        engine.Searches = 0;
        return text.ToString();
    }
}

public static class Verify
{
    /// <summary>"ok" or the first thing that is wrong with the plan under the audit's rules.</summary>
    public static string Plan(Engine engine, State s, JsonElement plan)
    {
        var rows = (ushort[])s.Rows.Clone();
        var flow = new Flow((byte)s.Current, (byte)s.Hold, 0, !s.HoldUsed);
        var steps = plan.GetProperty("steps").EnumerateArray().ToArray();
        var moves = new List<Placement>();
        var options = new (byte Piece, Flow After, bool Held)[2];
        var notes = new List<string>();
        for (var j = 0; j < steps.Length; j++)
        {
            var piece = steps[j].GetProperty("p").GetInt32();
            var held = steps[j].GetProperty("hold").GetBoolean();
            var own = new ushort[Engine.H];
            foreach (var c in steps[j].GetProperty("cells").EnumerateArray())
            {
                var (x, y) = (c[0].GetInt32(), c[1].GetInt32());
                if ((uint)x >= Engine.W || (uint)y >= Engine.Ceiling) return $"step {j + 1}: cell outside";
                own[y] |= (ushort)(1 << x);
            }
            var n = flow.Options(s.Next, options);
            var found = -1;
            for (var o = 0; o < n; o++) if (options[o].Piece == piece && options[o].Held == held) found = o;
            if (found < 0) for (var o = 0; o < n; o++) if (options[o].Piece == piece) { found = o; notes.Add($"step {j + 1}: hold flag differs"); }
            if (found < 0) return $"step {j + 1}: piece {piece} is not available";
            moves.Clear();
            engine.Enumerate(rows, piece, moves);
            var key = K.Make(own);
            var last = j == steps.Length - 1;
            Placement? hit = null;
            foreach (var p in moves)
            {
                if (p.Cells != key) continue;
                if (hit is null || (last && p.Spin > hit.Value.Spin)) hit = p;
            }
            if (hit is not { } h) return $"step {j + 1}: placement not reachable";
            if (last)
            {
                if (piece != Engine.T || h.Spin == 0) return "last: no T-spin";
                if (h.Lines != plan.GetProperty("lines").GetInt32()) return $"last: {h.Lines} lines";
                if ((h.Spin == 1) != plan.GetProperty("mini").GetBoolean()) notes.Add(h.Spin == 1 ? "last: mini here" : "last: full here");
            }
            else if (h.Lines > 0) notes.Add($"step {j + 1}: clears {h.Lines}");
            h.After.Rows(rows);
            flow = options[found].After;
        }
        return notes.Count == 0 ? "ok" : "ok; " + string.Join("; ", notes);
    }
}
