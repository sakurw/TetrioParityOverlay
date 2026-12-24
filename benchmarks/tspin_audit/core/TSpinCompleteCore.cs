// First version of the complete T-spin enumerator behind ITSpinCore (benchmarks/tspin_audit/contract/TSpinCore.cs): correct and
// complete, one thread (the caller's), no reuse between runs.
//
// What "complete up to k" means here: every unit - (first placement with its HOLD, slot, kind, lines, facts) - that has a way of
// at most k placements ending at its first clearing T-spin was told, each with the fewest placements for exactly these facts.
// A way never contains a clearing T-spin before its last placement. Setup placements may clear lines and may be a T.
//
// How: layers of boards, k - 1 placements deep, one board per (cells, hold / queue state, facts, first placement), each with its
// way. Every placement of both usable pieces is made (bit-board reachability), nothing is cut except boards from which no T can be
// placed within `most`. The last layer is not stored: its boards are tested for T-spins as they are made. When the next layer
// would not fit into MaxBytes, it is not stored either, and the run ends complete one placement earlier than asked.
using System.Diagnostics;
using System.Numerics;
using System.Runtime.Intrinsics.X86;

namespace TetrioParity.ContinuationRuntime;

public sealed class TSpinCompleteCore : ITSpinCore
{
    private const int T = TSpinPlanes.T, O = TSpinPlanes.O;
    private const int NodeBytes = 96; // a stored board with its way and its share of the index

    public static bool IsSupported => Avx2.IsSupported && Bmi2.IsSupported;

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

        /// <summary>Fewest placements from here until a T can be the placed piece (99 = none in sight).</summary>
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

    /// <summary>Identity of a stored board: cells, hold / queue state (13 bits), facts (4), first placement (15).</summary>
    private readonly record struct NodeKey(Board Board, uint Meta)
    {
        public override int GetHashCode()
        {
            var h = (Board.A * 0x9E3779B97F4A7C15 ^ BitOperations.RotateLeft(Board.B, 23)) * 0xD6E8FEB86659FD93;
            h = (h ^ BitOperations.RotateLeft(Board.C, 41) ^ Board.D ^ (ulong)Meta << 20) * 0x9E3779B97F4A7C15;
            return (int)(h >> 32);
        }
    }

    private readonly record struct Node(Board Board, Flow Flow, TSpinFacts Facts, ushort First, TSpinWay Way);

    /// <summary>Boards of one layer in pieces of 1,024, and their index in 256 parts: nothing ever grows or is cleared in one long step,
    /// so a cancellation is never held up by a copy of the whole layer.</summary>
    private sealed class Layer
    {
        private const int Piece = 1024;
        private readonly List<Node[]> _pieces = [];
        private readonly HashSet<NodeKey>[] _index = new HashSet<NodeKey>[256];
        public int Count { get; private set; }
        public ref readonly Node this[int i] => ref _pieces[i >> 10][i & (Piece - 1)];
        public void Add(in Node node)
        {
            if ((Count & (Piece - 1)) == 0) _pieces.Add(new Node[Piece]);
            _pieces[Count >> 10][Count & (Piece - 1)] = node;
            Count++;
        }
        public bool IsNew(in NodeKey key) => (_index[(uint)key.GetHashCode() >> 24] ??= []).Add(key);
    }

    private readonly TSpinPlanes _setup = new(), _t = new();
    private Layer _layer = new(), _next = new();
    private readonly HashSet<ulong> _told = [];
    private readonly List<TSpinFind> _finds = [];

    public TSpinCompleteCore(int threads = 1)
    {
        if (!IsSupported) throw new PlatformNotSupportedException("AVX2 and BMI2 are needed");
        _ = threads; // this version works on the calling thread
    }

    public long MaxBytes { get; set; } = 256L << 20;

    /// <summary>Counters of the last run: placements searched, boards made, slot tests, T searches, boards stored at most, finds told.</summary>
    public (long Searches, long Children, long SlotTests, long TSearches, long StoredMost, long Told) LastRun { get; private set; }

    public void Trim(long bytes)
    {
        _layer = new(); _next = new();
        _told.Clear(); _told.TrimExcess();
        _finds.Clear(); _finds.TrimExcess();
    }

    public void Dispose() => Trim(0);

    public int Run(TSpinRoot root, int most, ITSpinSink sink, ITSpinBudget budget, CancellationToken token)
    {
        ArgumentNullException.ThrowIfNull(root);
        ArgumentNullException.ThrowIfNull(sink);
        ArgumentNullException.ThrowIfNull(budget);
        if (root.Rows.Length < 20 || root.Rows.Skip(20).Any(r => r != 0)) throw new ArgumentException("rows 20 and above must be empty", nameof(root));
        most = Math.Clamp(most, 1, TSpinWay.Most);
        var next = root.Next;
        var holdKnown = root.HoldKnown;
        _setup.Searches = _t.Searches = 0;
        long children = 0, slotTests = 0, tSearches = 0, storedMost = 0, told = 0;
        _layer = new(); _next = new(); _told.Clear(); _finds.Clear();
        Span<uint> cols = stackalloc uint[10], child = stackalloc uint[10], after = stackalloc uint[10];
        for (var y = 0; y < 20; y++) for (var c = 0; c < 10; c++) cols[c] |= (uint)(root.Rows[y] >> c & 1) << y;
        _layer.Add(new Node(Board.Pack(cols), new Flow(root.Current, holdKnown ? root.Hold : (byte)7, 0, holdKnown && !root.HoldUsed), TSpinFacts.None, 0, default));
        Span<(byte Piece, Flow After, bool Held)> options = stackalloc (byte, Flow, bool)[2];
        var lastFlush = Stopwatch.GetTimestamp();
        var lastAsk = lastFlush;
        var complete = 0;
        var firstIds = 0;

        void Flush()
        {
            if (_finds.Count == 0) return;
            sink.Found(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_finds));
            _finds.Clear();
            lastFlush = Stopwatch.GetTimestamp();
        }

        // False = cancelled. Asked between pieces of work that are far below 1 ms.
        bool MayGoOn()
        {
            var now = Stopwatch.GetTimestamp();
            if (_finds.Count > 0 && (_finds.Count >= 256 || now - lastFlush > Stopwatch.Frequency / 500)) Flush();
            if (now - lastAsk < Stopwatch.Frequency / 4000 && !token.IsCancellationRequested) return true;
            lastAsk = now;
            while (!token.IsCancellationRequested && budget.Workers < 1)
            {
                Flush();
                budget.WaitForChange(token);
            }
            return !token.IsCancellationRequested;
        }

        // The clearing T-spins of the board `b` (k - 1 placements deep) with the T as placement k.
        void Finals(ReadOnlySpan<uint> b, in Node node, bool held, int k, Span<uint> scratch)
        {
            slotTests++;
            if (!_t.TSlots(b)) return;
            tSearches++;
            if (!_t.Flood(b, T)) return;
            for (var r = 0; r < 4; r++)
                for (var xi = 0; xi < 13; xi++)
                {
                    var g = TSpinPlanes.At(_t._cand, r, xi) & TSpinPlanes.At(_t._reach, r, xi) & TSpinPlanes.At(_t._spin, r, xi);
                    while (g != 0)
                    {
                        var bit = BitOperations.TrailingZeroCount(g);
                        g &= g - 1;
                        var kind = _t.SpinKind(b, r, xi, bit);
                        if (kind == 0) continue;
                        var lines = TSpinPlanes.Apply(b, T, r, xi - 2, bit - 3, scratch);
                        if (lines == 0) continue;
                        var facts = node.Facts | (held ? TSpinFacts.Hold : TSpinFacts.None);
                        // first placement: of the way, or the T itself when it is the only placement
                        var first = k == 1 ? (uint)(0x4000 | (held ? 0x2000 : 0) | r << 9 | xi << 5 | bit) : node.First;
                        var unit = (ulong)first | (ulong)(uint)(r << 9 | xi << 5 | bit) << 16 | (ulong)(uint)kind << 28 | (ulong)(uint)lines << 30 | (ulong)(byte)facts << 32;
                        if (!_told.Add(unit)) continue;
                        told++;
                        _finds.Add(new TSpinFind(node.Way.With(k - 1, T, r, xi - 2, bit - 3, held, true), (byte)k, (byte)kind, (byte)lines, facts));
                    }
                }
        }

        bool TPlayable(in Flow f, out bool held, Span<(byte Piece, Flow After, bool Held)> o)
        {
            var n = f.Options(next, holdKnown, o);
            for (var i = 0; i < n; i++) if (o[i].Piece == T) { held = o[i].Held; return true; }
            held = false;
            return false;
        }

        Span<(byte Piece, Flow After, bool Held)> probe = stackalloc (byte, Flow, bool)[2];
        var finalsDone = false; // the boards of _layer were already tested when they were made
        for (var k = 1; k <= most; k++)
        {
            // ---- T-spins with exactly k placements
            if (!finalsDone)
                for (var at = 0; at < _layer.Count; at++)
                {
                    ref readonly var node = ref _layer[at];
                    if (!MayGoOn()) { Flush(); return Finish(complete); }
                    if (!TPlayable(node.Flow, out var held, probe)) continue;
                    node.Board.Unpack(cols);
                    Finals(cols, node, held, k, after);
                }
            Flush();
            complete = k;
            sink.Complete(k);
            if (k == most) break;
            if (_layer.Count == 0)
            {
                // nothing can follow: every larger number of placements is complete as well
                for (var j = k + 1; j <= most; j++) sink.Complete(j);
                complete = most;
                break;
            }
            // ---- placement k of every board; the new boards are stored, or tested at once when they are the last ones
            var streamed = k + 1 == most || (long)_layer.Count * 30 * NodeBytes > MaxBytes;
            var overflow = false;
            _next = new();
            for (var at = 0; at < _layer.Count; at++)
            {
                var node = _layer[at];
                if (!MayGoOn()) { Flush(); return Finish(complete); }
                node.Board.Unpack(cols);
                var n = node.Flow.Options(next, holdKnown, options);
                for (var i = 0; i < n; i++)
                {
                    var (p, flowAfter, heldNow) = options[i];
                    if (flowAfter.UntilT(next, holdKnown) > most - k) continue;
                    _setup.Prepare(cols, p);
                    if (!_setup.Flood(cols, p)) continue;
                    _setup.Ground(p);
                    var tNext = TPlayable(flowAfter, out var heldT, probe);
                    var nr = p == O ? 1 : 4;
                    for (var r = 0; r < nr; r++)
                        for (var xi = 0; xi < 13; xi++)
                        {
                            var g = TSpinPlanes.At(_setup._ground, r, xi);
                            while (g != 0)
                            {
                                var bit = BitOperations.TrailingZeroCount(g);
                                g &= g - 1;
                                var lines = TSpinPlanes.Apply(cols, p, r, xi - 2, bit - 3, child);
                                // a clearing T-spin ends its way: it is a find of this k, never a setup
                                if (lines > 0 && p == T && _setup.SpinKind(cols, r, xi, bit) != 0) continue;
                                children++;
                                var facts = node.Facts | (heldNow ? TSpinFacts.Hold : 0) | (lines > 0 ? TSpinFacts.SetupClear : 0) | (p == T ? TSpinFacts.SetupT : 0)
                                    | (_setup.Straight(r, xi, bit) ? 0 : TSpinFacts.Tuck);
                                var first = node.First;
                                if (k == 1)
                                {
                                    if (firstIds >= 0x3FFF) throw new InvalidOperationException("too many first placements");
                                    first = (ushort)firstIds++;
                                }
                                var (nameR, nameX, nameY) = _setup.Name(p, r, xi, bit);
                                var made = new Node(Board.Pack(child), flowAfter, facts, first, node.Way.With(k - 1, p, nameR, nameX, nameY, heldNow, lines > 0));
                                if (streamed || overflow)
                                {
                                    if (tNext) Finals(child, made, heldT, k + 1, after);
                                    continue;
                                }
                                if (!_next.IsNew(new NodeKey(made.Board, flowAfter.Code | (uint)facts << 13 | (uint)first << 17))) continue;
                                _next.Add(made);
                                if ((long)_next.Count * NodeBytes > MaxBytes) overflow = true; // the rest of this layer is tested at once
                            }
                        }
                }
            }
            storedMost = Math.Max(storedMost, _next.Count);
            if (streamed && !overflow)
            {
                Flush();
                complete = k + 1;
                sink.Complete(k + 1);
                break;
            }
            (_layer, _next) = (_next, _layer);
            finalsDone = false;
            if (overflow)
            {
                // the stored part of the layer still has to be tested; then k + 1 is complete and the run ends
                for (var at = 0; at < _layer.Count; at++)
                {
                    var node = _layer[at];
                    if (!MayGoOn()) { Flush(); return Finish(complete); }
                    if (!TPlayable(node.Flow, out var held, probe)) continue;
                    node.Board.Unpack(cols);
                    Finals(cols, node, held, k + 1, after);
                }
                Flush();
                complete = k + 1;
                sink.Complete(k + 1);
                break;
            }
        }
        Flush();
        return Finish(complete);

        int Finish(int done)
        {
            LastRun = (_setup.Searches + _t.Searches, children, slotTests, tSearches, storedMost, told);
            _layer = new(); _next = new();
            return done;
        }
    }
}
