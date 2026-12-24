// A1 = TSpinCompleteCoreNext + "the last setup piece only where it can matter" (TSpinCompleteCoreA1.Derive.cs); same interface, other class name.
// TSpinCompleteCore.cs stays as handed over.
// The complete T-spin enumerator behind ITSpinCore (benchmarks/tspin_audit/contract/TSpinCore.cs). Version 2: worker threads made
// once, no T search on a board whose possible T-spins are all told already, buffers kept between runs. No reuse between positions yet.
//
// What "complete up to k" means here: every unit - (first placement with its HOLD, slot, kind, lines, facts) - that has a way of
// at most k placements ending at its first clearing T-spin was told, each once, with the fewest placements for exactly these facts.
// A way never contains a clearing T-spin before its last placement. Setup placements may clear lines and may be a T.
// A placement is its four cells, named by the lowest rotation in which the piece really rests there.
//
// How: layers of boards, k - 1 placements deep, one board per (cells, hold / queue state, facts, first placement), each with its
// way. Every placement of both usable pieces is made (bit-board reachability); nothing is cut except boards from which no T can
// be placed within `most`. Per k two passes over the layer, both shared by the workers: the T-spins of its boards (then k is
// complete), then the next placement. The new boards go into 64 parts by their hash and each part is made free of doubles by one
// worker. The last layer is not stored: its boards are tested as they are made. A layer that would not fit into MaxBytes is not
// stored either, and the run ends complete one placement earlier than asked.
//
// The skip: before the T search of a board, every place where a T could rest as a clearing T-spin is known from the cells alone
// (TSlots), with its lines and with what it can be at best and at worst (TStatic). When each of these possible units is told
// already for this board's first placement and facts, the board can tell nothing new and is not searched.
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;

namespace TetrioParity.ContinuationRuntime;

public sealed partial class TSpinCompleteCoreA1 : ITSpinCore
{
    private const int T = TSpinPlanesNext.T, O = TSpinPlanesNext.O;
    private const int PieceSize = 64, Parts = 64;
    private const int NodeBytes = 72; // one stored board with its way

    public static bool IsSupported => Avx2.IsSupported && Bmi2.IsSupported;

    /// <summary>TSPIN_CORE_PROFILE=1: time per stage (LastProfile). Off, the timers cost nothing.</summary>
    private static readonly bool Profile = Environment.GetEnvironmentVariable("TSPIN_CORE_PROFILE") == "1";

    /// <summary>Milliseconds of the last run when the profile is on: the three passes by the clock, then summed over the workers:
    /// setup-piece searches, slot tests, the check for told units, T searches, telling the finds, and all work.</summary>
    public (double Finals, double Expand, double Merge, double SetupSearch, double SlotTest, double ToldCheck, double TSearch, double Tell, double Work) LastProfile { get; private set; }
    private readonly long[] _passTicks = new long[4];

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
        public ulong Hash()
        {
            var h = (Board.A * 0x9E3779B97F4A7C15 ^ BitOperations.RotateLeft(Board.B, 23)) * 0xD6E8FEB86659FD93;
            return (h ^ BitOperations.RotateLeft(Board.C, 41) ^ Board.D ^ (ulong)Meta << 20) * 0x9E3779B97F4A7C15;
        }
        public override int GetHashCode() => (int)(Hash() >> 20);
    }

    private readonly record struct Node(Board Board, Flow Flow, TSpinFacts Facts, ushort First, TSpinWay Way)
    {
        public NodeKey Key => new(Board, Flow.Code | (uint)Facts << 13 | (uint)First << 17);
    }

    /// <summary>64 boards. Layers and the parts on their way to a layer are lists of these; they come from a pool and go back to it.</summary>
    private sealed class Piece
    {
        public readonly Node[] Items = new Node[PieceSize];
        public int Count;
    }

    private enum Pass { Finals, Expand, Merge, Later }

    /// <summary>
    /// A board of the last layer whose T search was put off: every slot its T could make is told already (by some unit), so the
    /// search can only add units of known slots. These come after all boards were looked at, which brings the last new slot forward.
    /// </summary>
    private readonly record struct Deferred(Board Board, Piece Parents, short From, short Count, byte P, byte R, sbyte X, sbyte Y, bool Held, bool Clears, TSpinFacts Facts, ushort First, bool HeldT);

    /// <summary>Slots told so far, one bit per (rotation, lane, bit, lines, kind): 15 bits, no two slots share one.</summary>
    private readonly long[] _slots = new long[512];
    private static int SlotBit(int r, int xi, int bit, int lines, int kind) => r << 9 | xi << 5 | bit | lines << 11 | kind << 13;
    private bool SlotTold(int r, int xi, int bit, int lines, int kind)
    {
        var i = SlotBit(r, xi, bit, lines, kind);
        return (Volatile.Read(ref _slots[i >> 6]) >> (i & 63) & 1) != 0;
    }

    /// <summary>TSPIN_CORE_ORDER=0: no putting off (as hand-over 3), to measure what it brings.</summary>
    private static readonly bool PutOff = Environment.GetEnvironmentVariable("TSPIN_CORE_ORDER") != "0";
    private const int MostDeferred = 400_000; // per worker; beyond it boards are searched at once
    private Deferred[][] _later = [];
    private long[] _laterStart = [];

    private sealed class Worker
    {
        public int Index;
        public Thread Thread = null!;
        public readonly TSpinPlanesNext Setup = new(), Spin = new();
        public readonly List<TSpinFind> Finds = [];
        public readonly List<Piece>[] Parts = Enumerable.Range(0, TSpinCompleteCoreA1.Parts).Select(_ => new List<Piece>()).ToArray();
        public readonly HashSet<ulong> Told = [];
        public readonly HashSet<NodeKey> Seen = [];
        public readonly List<Piece> Made = [];
        public readonly List<(ulong Hash, Node Node)> Order = [];
        public Deferred[] Later = new Deferred[1024];
        public readonly A1State A = new();
        public int LastFinals; // of the last FinalsOrPutOff: 0 nothing to search, 1 all told, 2 put off, 3 searched
        public long TicksDerive, Placements, MadeBoards, ParentFloods, WitnessMade;
        public int LaterCount;
        public long Children, SlotTests, TSearches, Skipped, Passes, Early, LastFlush, LastAsk;
        public long TicksSetup, TicksSlot, TicksTold, TicksT, TicksTell, TicksWork, TNone, TNoSource, TNoNew;
        public int FirstIds;
    }

    private readonly Worker[] _workers;
    private readonly Stack<Piece> _pool = new(); // under its own lock; a whole list goes back in one step
    private long _pieces; // pieces alive (in use or in the pool)
    private long _used;   // pieces in use
    private readonly ManualResetEventSlim _go = new(false), _over = new(false); // a pass is open / its work is done
    private readonly ConcurrentQueue<(Piece Piece, int From)> _left = new(); // the rest of a piece whose worker had to stop
    private int _busy;  // workers inside a piece of work
    private int _passNumber; // changed under _passGate when a pass opens: a late "over" of the pass before is dropped
    private readonly object _passGate = new();
    private volatile bool _exit;
    private readonly HashSet<ulong>[] _told = Enumerable.Range(0, 64).Select(_ => new HashSet<ulong>()).ToArray(); // every unit told, by 64 locks
    private HashSet<ulong> _known = []; // the units told in earlier passes: read without a lock
    private List<Piece> _layer = [], _next = [];
    private readonly object _nextGate = new();

    // the job of the current pass
    private Pass _pass;
    private int _cursor, _k, _most;
    private bool _streamed, _overflow, _holdKnown;
    private byte[] _nextPieces = [];
    private ITSpinSink _sink = null!;
    private ITSpinBudget _budget = null!;
    private CancellationToken _token;
    private Exception? _failure;

    public TSpinCompleteCoreA1(int threads = 1)
    {
        if (!IsSupported) throw new PlatformNotSupportedException("AVX2 and BMI2 are needed");
        if (long.TryParse(Environment.GetEnvironmentVariable("TSPIN_CORE_MAXMB"), out var mb)) MaxBytes = mb << 20; // for measurements
        _workers = new Worker[Math.Clamp(threads, 1, 64)];
        for (var i = 0; i < _workers.Length; i++)
        {
            var w = _workers[i] = new Worker { Index = i };
            w.Thread = new Thread(() => Loop(w), 1 << 20) { IsBackground = true, Priority = ThreadPriority.BelowNormal, Name = $"T-spin core {i}" };
            w.Thread.Start();
        }
    }

    public long MaxBytes { get; set; } = 256L << 20;

    /// <summary>Last run, per placement that was expanded: boards of the layer before it, whether it was streamed for lack of memory, bytes stored then.</summary>
    public List<(int K, long Boards, bool StreamedEarly, long Bytes)> LastLayers { get; } = [];
    public bool LastOverflow { get; private set; }

    /// <summary>Counters of the last run: placements searched, boards made, slot tests, T searches, boards not searched (all known), finds told, pieces of 64 boards alive.</summary>
    public (long Searches, long Children, long SlotTests, long TSearches, long Skipped, long Told, long Pieces) LastRun { get; private set; }

    /// <summary>T searches of the last run: passes in all, and searches that stopped early because every candidate was settled.</summary>
    public (long Passes, long Early) LastSearches { get; private set; }

    /// <summary>With the profile on: T searches that found no T-spin, of them without any free place to turn in from, and T searches that told nothing new.</summary>
    public (long None, long NoSource, long NoNew) LastOutcome { get; private set; }

    public void Trim(long bytes)
    {
        var keep = Math.Max(0, bytes) / (PieceSize * NodeBytes);
        lock (_pool)
            while (_pieces > keep && _pool.TryPop(out _)) _pieces--;
        foreach (var w in _workers) { w.Told.Clear(); w.Told.TrimExcess(); w.Seen.Clear(); w.Seen.TrimExcess(); w.Finds.TrimExcess(); }
        foreach (var s in _told) { s.Clear(); s.TrimExcess(); }
        _known = [];
    }

    public void Dispose()
    {
        _exit = true;
        _go.Set();
        foreach (var w in _workers) w.Thread.Join(200); // a worker that waits in the budget of an old run is a background thread
    }

    private long _peak; // most pieces in use at once in the last run (not exact between threads; for measurements)
    public long LastPeakBytes => _peak * PieceSize * NodeBytes;

    private Piece Take()
    {
        var used = Interlocked.Increment(ref _used);
        if (used > _peak) _peak = used;
        lock (_pool)
        {
            if (_pool.TryPop(out var piece)) { piece.Count = 0; return piece; }
            _pieces++;
        }
        return new Piece();
    }

    private void GiveBack(List<Piece> pieces)
    {
        lock (_pool)
            foreach (var p in pieces) _pool.Push(p);
        Interlocked.Add(ref _used, -pieces.Count);
        pieces.Clear();
    }

    private long StoredBytes => Interlocked.Read(ref _used) * PieceSize * NodeBytes;

    // ---------------------------------------------------------------- the run (on the caller's thread)

    public int Run(TSpinRoot root, int most, ITSpinSink sink, ITSpinBudget budget, CancellationToken token)
    {
        ArgumentNullException.ThrowIfNull(root);
        ArgumentNullException.ThrowIfNull(sink);
        ArgumentNullException.ThrowIfNull(budget);
        if (root.Rows.Length < 20 || root.Rows.Skip(20).Any(r => r != 0)) throw new ArgumentException("rows 20 and above must be empty", nameof(root));
        most = Math.Clamp(most, 1, TSpinWay.Most);
        (_sink, _budget, _token, _most, _holdKnown, _nextPieces, _failure) = (sink, budget, token, most, root.HoldKnown, root.Next, null);
        Array.Clear(_passTicks);
        foreach (var w in _workers) (w.TicksDerive, w.Placements, w.MadeBoards, w.ParentFloods, w.WitnessMade) = (0, 0, 0, 0, 0);
        foreach (var w in _workers)
        {
            w.Setup.Searches = w.Spin.Searches = 0;
            (w.Children, w.SlotTests, w.TSearches, w.Skipped, w.FirstIds, w.Passes, w.Early) = (0, 0, 0, 0, 0, 0, 0);
            (w.TicksSetup, w.TicksSlot, w.TicksTold, w.TicksT, w.TicksTell, w.TicksWork, w.TNone, w.TNoSource, w.TNoNew) = (0, 0, 0, 0, 0, 0, 0, 0, 0);
            w.Told.Clear(); w.Finds.Clear();
        }
        foreach (var s in _told) s.Clear();
        LastLayers.Clear();
        _peak = 0;
        LastOverflow = false;
        _known.Clear();
        Array.Clear(_slots);
        foreach (var w in _workers) w.LaterCount = 0;
        GiveBack(_layer); GiveBack(_next);
        Span<uint> cols = stackalloc uint[10];
        for (var y = 0; y < 20; y++) for (var c = 0; c < 10; c++) cols[c] |= (uint)(root.Rows[y] >> c & 1) << y;
        var first = Take();
        first.Items[first.Count++] = new Node(Board.Pack(cols), new Flow(root.Current, _holdKnown ? root.Hold : (byte)7, 0, _holdKnown && !root.HoldUsed), TSpinFacts.None, 0, default);
        _layer.Add(first);
        var complete = 0;
        for (var k = 1; k <= most; k++)
        {
            _k = k;
            // ---- T-spins with exactly k placements
            if (!Do(Pass.Finals)) break;
            complete = k;
            sink.Complete(k);
            if (k == most) break;
            if (_layer.Count == 0)
            {
                for (var j = k + 1; j <= most; j++) sink.Complete(j); // nothing can follow
                complete = most;
                break;
            }
            // ---- placement k of every board
            long boards = 0;
            foreach (var p in _layer) boards += p.Count;
            _streamed = k + 1 == most || boards * 30 * NodeBytes > MaxBytes;
            LastLayers.Add((k, boards, _streamed && k + 1 != most, StoredBytes));
            _overflow = false;
            if (!Do(Pass.Expand)) break;
            // the boards whose T search was put off (they hold their parents' pieces, so the layer is given back after them)
            if (_workers.Any(w => w.LaterCount > 0))
            {
                _later = _workers.Select(w => w.Later).ToArray();
                _laterStart = new long[_workers.Length + 1];
                for (var i = 0; i < _workers.Length; i++) _laterStart[i + 1] = _laterStart[i] + _workers[i].LaterCount;
                var ok = Do(Pass.Later);
                foreach (var w in _workers) w.LaterCount = 0;
                if (!ok) break;
            }
            GiveBack(_layer);
            if (_streamed && !_overflow)
            {
                complete = k + 1;
                sink.Complete(k + 1);
                break;
            }
            if (!Do(Pass.Merge)) break;
            (_layer, _next) = (_next, _layer);
            if (_overflow)
            {
                LastOverflow = true;
                // the stored part of the layer still has to be tested; then k + 1 is complete and the run ends
                _k = k + 1;
                if (Do(Pass.Finals)) { complete = k + 1; sink.Complete(k + 1); }
                break;
            }
        }
        GiveBack(_layer); GiveBack(_next);
        foreach (var w in _workers) foreach (var part in w.Parts) GiveBack(part);
        LastRun = (_workers.Sum(w => w.Setup.Searches + w.Spin.Searches), _workers.Sum(w => w.Children), _workers.Sum(w => w.SlotTests), _workers.Sum(w => w.TSearches),
            _workers.Sum(w => w.Skipped), _told.Sum(s => (long)s.Count), Volatile.Read(ref _pieces));
        LastSearches = (_workers.Sum(w => w.Passes), _workers.Sum(w => w.Early));
        LastA1 = (_workers.Sum(w => w.Placements), _workers.Sum(w => w.MadeBoards), _workers.Sum(w => w.WitnessMade), _workers.Sum(w => w.ParentFloods), _workers.Sum(w => w.TicksDerive) * 1000.0 / Stopwatch.Frequency);
        LastOutcome = (_workers.Sum(w => w.TNone), _workers.Sum(w => w.Spin.NoRow), _workers.Sum(w => w.TNoNew));
        foreach (var w in _workers) w.Spin.NoRow = 0;
        double Ms(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;
        LastProfile = (Ms(_passTicks[0]), Ms(_passTicks[1] + _passTicks[3]), Ms(_passTicks[2]), Ms(_workers.Sum(w => w.TicksSetup)), Ms(_workers.Sum(w => w.TicksSlot)), Ms(_workers.Sum(w => w.TicksTold)),
            Ms(_workers.Sum(w => w.TicksT)), Ms(_workers.Sum(w => w.TicksTell)), Ms(_workers.Sum(w => w.TicksWork)));
        if (_failure is not null) throw new InvalidOperationException("a worker of the T-spin core failed", _failure);
        return complete;
    }

    /// <summary>One pass by the workers that are allowed to run. False = cancelled (or a worker failed).</summary>
    private bool Do(Pass pass)
    {
        var began = Stopwatch.GetTimestamp();
        _pass = pass;
        _cursor = -1;
        _left.Clear();
        lock (_passGate)
        {
            _passNumber++;
            _over.Reset();
        }
        _go.Set();
        _over.Wait();
        // no worker may touch the layers after this: one that comes late sees the closed pass and leaves
        _go.Reset();
        var spin = new SpinWait();
        while (Volatile.Read(ref _busy) != 0) spin.SpinOnce();
        _passTicks[(int)pass] += Stopwatch.GetTimestamp() - began;
        if (_token.IsCancellationRequested || _failure is not null) return false;
        // what was told in this pass can be read without a lock from now on
        foreach (var w in _workers) { foreach (var u in w.Told) _known.Add(u); w.Told.Clear(); }
        return true;
    }

    // ---------------------------------------------------------------- the workers

    /// <summary>
    /// A worker takes pieces of work while a pass is open and it is among the allowed ones. A worker above the allowed number holds
    /// no work (it hands the rest of its piece to the others) and waits in the budget, also across passes and runs.
    /// </summary>
    private void Loop(Worker w)
    {
        var idle = new SpinWait();
        while (true)
        {
            _go.Wait();
            if (_exit) return;
            if (w.Index >= _budget.Workers && !_token.IsCancellationRequested)
            {
                _budget.WaitForChange(_token);
                continue;
            }
            Interlocked.Increment(ref _busy);
            var worked = false;
            var number = Volatile.Read(ref _passNumber);
            var t0 = Profile ? Stopwatch.GetTimestamp() : 0;
            try
            {
                if (_go.IsSet && !_exit && _failure is null) worked = Work(w);
            }
            catch (Exception e) { _failure ??= e; }
            finally
            {
                try { Flush(w); } catch (Exception e) { _failure ??= e; }
                if (Profile && worked) w.TicksWork += Stopwatch.GetTimestamp() - t0;
                Interlocked.Decrement(ref _busy);
            }
            if (worked) { idle.Reset(); continue; }
            // nothing to take: the pass is over when nobody is at work (who could still hand back a rest) and still nothing is there
            if (Volatile.Read(ref _busy) == 0 && (_token.IsCancellationRequested || _failure is not null || !Any()))
                lock (_passGate)
                    if (number == _passNumber) _over.Set();
            idle.SpinOnce(sleep1Threshold: -1); // never a 1 ms sleep: the end of a pass must not wait for the timer
        }
    }

    private const int LaterChunk = 64;
    private bool Any() => !_left.IsEmpty || Volatile.Read(ref _cursor) + 1 < (_pass == Pass.Merge ? Parts : _pass == Pass.Later ? (int)((_laterStart[^1] + LaterChunk - 1) / LaterChunk) : _layer.Count);

    /// <summary>One piece of work of the open pass. False = there was none (or the run is cancelled).</summary>
    private bool Work(Worker w)
    {
        if (_token.IsCancellationRequested) return false;
        if (_pass == Pass.Merge)
        {
            var part = Interlocked.Increment(ref _cursor);
            if (part >= Parts) return false;
            Merge(w, part);
            return true;
        }
        if (_pass == Pass.Later)
        {
            var chunk = Interlocked.Increment(ref _cursor);
            if ((long)chunk * LaterChunk >= _laterStart[^1]) return false;
            DoLater(w, (long)chunk * LaterChunk);
            return true;
        }
        if (!_left.TryDequeue(out var job))
        {
            var at = Interlocked.Increment(ref _cursor);
            if (at >= _layer.Count) return false;
            job = (_layer[at], 0);
        }
        if (_pass == Pass.Finals) FinalsOf(w, job.Piece, job.From); else Expand(w, job.Piece, job.From);
        return true;
    }

    private void Flush(Worker w)
    {
        if (w.Finds.Count == 0) return;
        _sink.Found(CollectionsMarshal.AsSpan(w.Finds));
        w.Finds.Clear();
        w.LastFlush = Stopwatch.GetTimestamp();
    }

    /// <summary>
    /// Asked between pieces of work that are far below 1 ms. 0 = go on, 1 = this worker is above the allowed number now (the caller
    /// hands the rest of its piece back), 2 = cancelled.
    /// </summary>
    private int Ask(Worker w)
    {
        if (_token.IsCancellationRequested || _failure is not null) return 2;
        var now = Stopwatch.GetTimestamp();
        if (w.Finds.Count > 0 && (w.Finds.Count >= 256 || now - w.LastFlush > Stopwatch.Frequency / 500)) Flush(w);
        if (now - w.LastAsk < Stopwatch.Frequency / 4000) return 0;
        w.LastAsk = now;
        return w.Index >= _budget.Workers ? 1 : 0;
    }

    private bool TPlayable(in Flow f, out bool held)
    {
        Span<(byte Piece, Flow After, bool Held)> o = stackalloc (byte, Flow, bool)[2];
        var n = f.Options(_nextPieces, _holdKnown, o);
        for (var i = 0; i < n; i++) if (o[i].Piece == T) { held = o[i].Held; return true; }
        held = false;
        return false;
    }

    private static ulong Unit(uint first, int r, int xi, int bit, int kind, int lines, TSpinFacts facts) =>
        first | (ulong)(uint)(r << 9 | xi << 5 | bit) << 16 | (ulong)(uint)kind << 28 | (ulong)(uint)lines << 30 | (ulong)(byte)facts << 32;

    private bool Known(Worker w, ulong unit) => _known.Contains(unit) || w.Told.Contains(unit);

    /// <summary>
    /// The clearing T-spins of the board `b` (k - 1 placements deep) with the T as placement k, for all boards of a group at once:
    /// `group` are stored boards with these cells, this hold / queue state and these facts, one per first placement; `step` is the
    /// placement that leads from them to `b` (none when b is their own board). One slot test and at most one T search serve them all.
    /// </summary>
    private void Finals(Worker w, ReadOnlySpan<uint> b, ReadOnlySpan<Node> group, in (int Piece, int R, int X, int Y, bool Held, bool Clears)? step, TSpinFacts facts, ushort onlyFirst,
        bool held, int k, Span<uint> scratch, bool mayPutOff = false)
        => FinalsOrPutOff(w, b, group, step, facts, onlyFirst, held, k, scratch, mayPutOff);

    /// <returns>True = nothing was searched: the caller keeps the board for later (only with mayPutOff).</returns>
    private bool FinalsOrPutOff(Worker w, ReadOnlySpan<uint> b, ReadOnlySpan<Node> group, in (int Piece, int R, int X, int Y, bool Held, bool Clears)? step, TSpinFacts facts, ushort onlyFirst,
        bool held, int k, Span<uint> scratch, bool mayPutOff)
    {
        w.SlotTests++;
        var planes = w.Spin;
        var t0 = Profile ? Stopwatch.GetTimestamp() : 0;
        // a place where the T could rest as a clearing T-spin, and where some turn could end: only these can be T-spins
        var any = planes.TSlots(b) && planes.KeepArrivable();
        if (Profile) w.TicksSlot += Stopwatch.GetTimestamp() - t0;
        w.LastFinals = 0;
        if (!any) return false;
        facts |= held ? TSpinFacts.Hold : TSpinFacts.None;
        if (k > 1)
        {
            t0 = Profile ? Stopwatch.GetTimestamp() : 0;
            // nothing new can come from this board when every unit its T could make is told already, for every first placement
            var all = true;
            for (var r = 0; r < 4 && all; r++)
                for (var xi = 0; xi < 13 && all; xi++)
                {
                    var g = TSpinPlanesNext.At(planes._cand, r, xi);
                    while (g != 0 && all)
                    {
                        var bit = BitOperations.TrailingZeroCount(g);
                        g &= g - 1;
                        var lines = planes.TLines(r, xi, bit);
                        var can = planes.TStatic(b, r, xi, bit);
                        foreach (ref readonly var node in group)
                        {
                            var first = k == 2 && step is not null ? onlyFirst : node.First;
                            if ((can == 0 || Known(w, Unit(first, r, xi, bit, 2, lines, facts))) && (can == 2 || Known(w, Unit(first, r, xi, bit, 1, lines, facts)))) continue;
                            all = false;
                            break;
                        }
                    }
                }
            if (Profile) w.TicksTold += Stopwatch.GetTimestamp() - t0;
            if (all) { w.Skipped++; w.LastFinals = 1; return false; }
            if (mayPutOff)
            {
                // is there a slot among the candidates that nobody has told yet? If not, this board can wait
                var fresh = false;
                for (var r = 0; r < 4 && !fresh; r++)
                    for (var xi = 0; xi < 13 && !fresh; xi++)
                    {
                        var g = TSpinPlanesNext.At(planes._cand, r, xi);
                        while (g != 0 && !fresh)
                        {
                            var bit = BitOperations.TrailingZeroCount(g);
                            g &= g - 1;
                            var lines = planes.TLines(r, xi, bit);
                            var can = planes.TStatic(b, r, xi, bit);
                            fresh = (can != 0 && !SlotTold(r, xi, bit, lines, 2)) || (can != 2 && !SlotTold(r, xi, bit, lines, 1));
                        }
                    }
                if (!fresh) { w.LastFinals = 2; return true; }
            }
        }
        w.LastFinals = 3;
        w.TSearches++;
        t0 = Profile ? Stopwatch.GetTimestamp() : 0;
        var reached = planes.Flood(b, T);
        if (Profile) w.TicksT += Stopwatch.GetTimestamp() - t0;
        w.Passes += planes.Passes;
        if (!reached) return false;
        t0 = Profile ? Stopwatch.GetTimestamp() : 0;
        var findsBefore = w.Finds.Count;
        if (Profile)
        {
            // what the search was for: no T-spin at all?
            var spins = false;
            for (var r = 0; r < 4; r++)
                for (var xi = 0; xi < 13; xi++)
                    if ((TSpinPlanesNext.At(planes._cand, r, xi) & TSpinPlanesNext.At(planes._reach, r, xi) & TSpinPlanesNext.At(planes._spin, r, xi)) != 0) spins = true;
            if (!spins) w.TNone++;
        }
        for (var r = 0; r < 4; r++)
            for (var xi = 0; xi < 13; xi++)
            {
                var g = TSpinPlanesNext.At(planes._cand, r, xi) & TSpinPlanesNext.At(planes._reach, r, xi) & TSpinPlanesNext.At(planes._spin, r, xi);
                while (g != 0)
                {
                    var bit = BitOperations.TrailingZeroCount(g);
                    g &= g - 1;
                    var kind = planes.SpinKind(b, r, xi, bit);
                    if (kind == 0) continue;
                    var lines = TSpinPlanesNext.Apply(b, T, r, xi - 2, bit - 3, scratch);
                    if (lines == 0) continue;
                    foreach (ref readonly var node in group)
                    {
                        // first placement: of the way; the step itself when it is the first one; the T when it is the only placement
                        var first = k == 1 ? (uint)(0x4000 | (held ? 0x2000 : 0) | r << 9 | xi << 5 | bit) : k == 2 && step is not null ? onlyFirst : node.First;
                        var unit = Unit(first, r, xi, bit, kind, lines, facts);
                        if (!w.Told.Add(unit) || _known.Contains(unit)) continue;
                        var set = _told[(int)(unit * 0x9E3779B97F4A7C15 >> 58)];
                        bool isNew;
                        lock (set) isNew = set.Add(unit);
                        if (!isNew) continue;
                        var slotBit = SlotBit(r, xi, bit, lines, kind);
                        Interlocked.Or(ref _slots[slotBit >> 6], 1L << (slotBit & 63));
                        var way = node.Way;
                        if (step is { } s) way = way.With(k - 2, s.Piece, s.R, s.X, s.Y, s.Held, s.Clears);
                        w.Finds.Add(new TSpinFind(way.With(k - 1, T, r, xi - 2, bit - 3, held, true), (byte)k, (byte)kind, (byte)lines, facts));
                    }
                }
            }
        if (Profile) { w.TicksTell += Stopwatch.GetTimestamp() - t0; if (w.Finds.Count == findsBefore) w.TNoNew++; }
        return false;
    }

    /// <summary>64 of the boards that were put off, from the given place in the workers' lists taken as one row.</summary>
    private void DoLater(Worker w, long start)
    {
        Span<uint> cols = stackalloc uint[10], scratch = stackalloc uint[10];
        for (var at = start; at < Math.Min(start + LaterChunk, _laterStart[^1]); at++)
        {
            if (_token.IsCancellationRequested) return;
            var list = 0;
            while (at >= _laterStart[list + 1]) list++;
            ref readonly var d = ref _later[list][at - _laterStart[list]];
            d.Board.Unpack(cols);
            Finals(w, cols, d.Parents.Items.AsSpan(d.From, d.Count), (d.P, d.R, d.X, d.Y, d.Held, d.Clears), d.Facts, d.First, d.HeldT, _k + 1, scratch);
        }
    }

    /// <summary>The boards of a piece from `from` on that share cells, hold / queue state and facts with the one at `from`.</summary>
    private static int GroupEnd(Piece piece, int from)
    {
        ref readonly var a = ref piece.Items[from];
        var end = from + 1;
        while (end < piece.Count && piece.Items[end].Board == a.Board && piece.Items[end].Flow == a.Flow && piece.Items[end].Facts == a.Facts) end++;
        return end;
    }

    private void FinalsOf(Worker w, Piece piece, int from)
    {
        Span<uint> cols = stackalloc uint[10], scratch = stackalloc uint[10];
        for (var i = from; i < piece.Count;)
        {
            var ask = Ask(w);
            if (ask == 2) return;
            if (ask == 1) { _left.Enqueue((piece, i)); return; }
            var end = GroupEnd(piece, i);
            ref readonly var node = ref piece.Items[i];
            if (TPlayable(node.Flow, out var held))
            {
                node.Board.Unpack(cols);
                Finals(w, cols, piece.Items.AsSpan(i, end - i), null, node.Facts, 0, held, _k, scratch);
            }
            i = end;
        }
    }

    private void Expand(Worker w, Piece piece, int from)
    {
        Span<uint> cols = stackalloc uint[10], child = stackalloc uint[10], scratch = stackalloc uint[10];
        Span<(byte Piece, Flow After, bool Held)> options = stackalloc (byte, Flow, bool)[2];
        var (k, most, next, holdKnown) = (_k, _most, _nextPieces, _holdKnown);
        for (var j = from; j < piece.Count;)
        {
            var ask = Ask(w);
            if (ask == 2) return;
            if (ask == 1) { _left.Enqueue((piece, j)); return; }
            var end = GroupEnd(piece, j);
            var group = piece.Items.AsSpan(j, end - j);
            var node = piece.Items[j];
            var groupStart = j;
            j = end;
            node.Board.Unpack(cols);
            var n = node.Flow.Options(next, holdKnown, options);
            var parentReady = false;
            for (var i = 0; i < n; i++)
            {
                var (p, flowAfter, heldNow) = options[i];
                if (flowAfter.UntilT(next, holdKnown) > most - k) continue;
                var t0 = Profile ? Stopwatch.GetTimestamp() : 0;
                w.Setup.Prepare(cols, p);
                var ok = w.Setup.Flood(cols, p);
                if (ok) w.Setup.Ground(p);
                if (Profile) w.TicksSetup += Stopwatch.GetTimestamp() - t0;
                if (!ok) continue;
                var tNext = TPlayable(flowAfter, out var heldT);
                var nr = p == O ? 1 : 4;
                // the last setup piece: only the placements that can matter for the T are made into boards (TSpinCompleteCoreA1.Derive.cs).
                // Not when this placement is the first of the way: then every placement has units of its own.
                var a1 = UseA1 && _streamed && tNext && (k >= 2 || (TestOff & 4) != 0);
                var baseFacts = node.Facts | (heldNow || heldT ? TSpinFacts.Hold : 0) | (p == T ? TSpinFacts.SetupT : 0);
                if (a1)
                {
                    var d0 = Profile ? Stopwatch.GetTimestamp() : 0;
                    if (!parentReady) { ParentPrepare(w, cols); parentReady = true; }
                    DeriveMask(w, cols, p, group, baseFacts);
                    if (Profile) w.TicksDerive += Stopwatch.GetTimestamp() - d0;
                }
                for (var phase = 0; phase < (a1 ? 2 : 1); phase++)
                {
                if (phase == 1 && w.A.Need[0].Count + w.A.Need[1].Count == 0) break;
                for (var r = 0; r < nr; r++)
                    for (var xi = 0; xi < 13; xi++)
                    {
                        var g = TSpinPlanesNext.At(w.Setup._ground, r, xi);
                        if (Profile && phase == 0) w.Placements += BitOperations.PopCount(g);
                        if (a1) g = phase == 0 ? g & TSpinPlanesNext.At(w.A.Mask, r, xi) : g & ~TSpinPlanesNext.At(w.A.Mask, r, xi);
                        while (g != 0)
                        {
                            var bit = BitOperations.TrailingZeroCount(g);
                            g &= g - 1;
                            var tuckNow = 0;
                            if (a1)
                            {
                                tuckNow = w.Setup.Straight(r, xi, bit) ? 0 : 1;
                                // second round: a placement is only made while a T-spin of the parent still waits for its witness of this kind
                                if (phase == 1 && w.A.Need[tuckNow].Count == 0) continue;
                                if (phase == 1) w.WitnessMade++;
                                w.MadeBoards++;
                            }
                            var lines = TSpinPlanesNext.Apply(cols, p, r, xi - 2, bit - 3, child);
                            // a clearing T-spin ends its way: it is a find of this k, never a setup
                            if (lines > 0 && p == T && w.Setup.SpinKind(cols, r, xi, bit) != 0) continue;
                            w.Children++;
                            var facts = node.Facts | (heldNow ? TSpinFacts.Hold : 0) | (lines > 0 ? TSpinFacts.SetupClear : 0) | (p == T ? TSpinFacts.SetupT : 0)
                                | (w.Setup.Straight(r, xi, bit) ? 0 : TSpinFacts.Tuck);
                            ushort newFirst = 0;
                            if (k == 1)
                            {
                                if (w.FirstIds >= 0x3FFF) throw new InvalidOperationException("too many first placements");
                                newFirst = (ushort)w.FirstIds++;
                            }
                            var (nameR, nameX, nameY) = w.Setup.Name(p, r, xi, bit);
                            if (_streamed || Volatile.Read(ref _overflow))
                            {
                                if (!tNext) continue;
                                var putOff = PutOff && _streamed && w.LaterCount < MostDeferred && phase == 0;
                                if (FinalsOrPutOff(w, child, group, (p, nameR, nameX, nameY, heldNow, lines > 0), facts, newFirst, heldT, k + 1, scratch, putOff))
                                {
                                    if (w.LaterCount == w.Later.Length) Array.Resize(ref w.Later, w.Later.Length * 2);
                                    w.Later[w.LaterCount++] = new Deferred(Board.Pack(child), piece, (short)groupStart, (short)group.Length, (byte)p, (byte)nameR, (sbyte)nameX, (sbyte)nameY, heldNow, lines > 0, facts, newFirst, heldT);
                                }
                                if (a1 && w.A.Need[tuckNow].Count > 0 && lines == 0) Witnessed(w, group, baseFacts, tuckNow);
                                if (a1 && phase == 1 && (TestOff & 16) != 0) w.A.Need[tuckNow].Clear();
                                continue;
                            }
                            var board = Board.Pack(child);
                            // by the hash without the first placement: boards that differ only in it meet in one part and can lie side by side
                            var part = w.Parts[(int)(new Node(board, flowAfter, facts, 0, default).Key.Hash() >> 58)];
                            foreach (ref readonly var member in group)
                            {
                                if (part.Count == 0 || part[^1].Count == PieceSize)
                                {
                                    part.Add(Take());
                                    if (StoredBytes > MaxBytes) Volatile.Write(ref _overflow, true); // the rest of this layer is tested at once
                                }
                                var last = part[^1];
                                last.Items[last.Count++] = new Node(board, flowAfter, facts, k == 1 ? newFirst : member.First, member.Way.With(k - 1, p, nameR, nameX, nameY, heldNow, lines > 0));
                            }
                        }
                    }
                }
            }
        }
    }

    /// <summary>
    /// One of the 64 parts: the boards of all workers for it, without doubles, become pieces of the next layer; boards that differ
    /// only in their first placement lie side by side (a group), so that the passes handle their cells once.
    /// </summary>
    private void Merge(Worker w, int part)
    {
        w.Seen.Clear();
        w.Made.Clear();
        w.Order.Clear();
        foreach (var from in _workers)
            foreach (var piece in from.Parts[part])
            {
                if (_token.IsCancellationRequested) return;
                for (var i = 0; i < piece.Count; i++)
                {
                    ref readonly var node = ref piece.Items[i];
                    if (!w.Seen.Add(node.Key)) continue;
                    w.Order.Add((new Node(node.Board, node.Flow, node.Facts, 0, default).Key.Hash(), node));
                }
            }
        w.Order.Sort(static (a, b) => a.Hash != b.Hash ? a.Hash.CompareTo(b.Hash) : a.Node.First.CompareTo(b.Node.First));
        Piece? open = null;
        foreach (var (_, node) in CollectionsMarshal.AsSpan(w.Order))
        {
            if (open is null || open.Count == PieceSize) w.Made.Add(open = Take());
            open.Items[open.Count++] = node;
        }
        foreach (var from in _workers) GiveBack(from.Parts[part]);
        lock (_nextGate) _next.AddRange(w.Made);
        w.Made.Clear();
        w.Order.Clear();
    }
}
