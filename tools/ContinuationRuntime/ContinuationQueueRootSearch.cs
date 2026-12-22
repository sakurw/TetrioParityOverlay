// P_1..P_5 of a real state (board, hold, hold used, current, NEXT 1..5, bag) from a queue-aware net W = A(board, hold, g0, q1..q5).
//   depth 0: P = max over the placements of current of W(child, NEXT)                                    ("method 0")
//   depth 1: the best children (see FixedBeam) get one exact backup instead of W                  ("method 1")
//            V(child) = mean over the unseen piece p of max over the placements of q1 of W(child', q2..q5 p)
//   depth d: the same backup d times; from the second one on only the InnerBeam best placements per p are followed
// Every value is the whole vector P_1..P_5: a T-spin child reads layer n - 1 (layer 0 = 1), no placement = 0. A piece is
// averaged while it is unseen and the placement is chosen after it is seen, as in the real game.
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace TetrioParity.ContinuationRuntime;

/// <summary>Loads either model type and returns the matching search; the kick table follows the model's rulesId.</summary>
public static class ContinuationEvaluatorFactory
{
    public static IContinuationRootEvaluator Load(string directory)
    {
        if (ContinuationQueueModel.IsQueueModel(directory)) return new ContinuationQueueRootSearch(ContinuationQueueModel.Load(directory));
        var model = ContinuationValueModel.Load(directory);
        return new ContinuationRootSearch(model, new ContinuationMoveGenerator(ContinuationQueueModel.TableFor(model.RulesId)));
    }
}

/// <summary>One instance = one caller at a time.</summary>
public sealed class ContinuationQueueRootSearch : IContinuationRootEvaluator
{
    public const int MaxDepth = 3;
    /// <summary>For the display. The defaults of ContinuationSearchOptions (beam 8) value about twice as many children.</summary>
    public static ContinuationSearchOptions DisplayOptions { get; } = new(Beam: 4, Depth: 1, Threads: 4);

    /// <summary>
    /// Threads for the display while several bag remainders are possible (about seven times the net evaluations of a known bag,
    /// for the first turns after joining a game).
    /// </summary>
    public const int DisplayThreadsManyBags = 6;

    /// <summary>With fewer than 5 NEXT pieces the missing ones are averaged; more than this many missing is refused.</summary>
    public const int MaxMissingNext = 2;

    private const int Empty = ContinuationValueConstants.HoldEmpty, MaxN = ContinuationValueConstants.MaxN;
    private readonly ContinuationQueueModel _model;
    private readonly ContinuationMoveGenerator _moves;
    private readonly int _outputs;
    // buffers reused between calls
    private float[] _features = [], _boardAct = [], _contextAct = [];

    public ContinuationQueueRootSearch(ContinuationQueueModel model, ContinuationMoveGenerator? moves = null)
    {
        _model = model ?? throw new ArgumentNullException(nameof(model));
        _moves = moves ?? new ContinuationMoveGenerator(ContinuationQueueModel.TableFor(model.RulesId));
        if (!string.Equals(model.RulesId, _moves.RulesId, StringComparison.Ordinal))
            throw new InvalidOperationException($"model rules id '{model.RulesId}' does not match the move generator '{_moves.RulesId}'");
        _outputs = model.Outputs;
    }

    public string ModelId => _model.ModelId;
    public string RulesId => _moves.RulesId;
    public ContinuationQueueManifest Manifest => _model.Manifest;

    /// <summary>
    /// Correction of the raw net outputs (every state the net is asked about). Average had the smallest mean error of the four
    /// rules on the 2,289 of 12,673 states where the m5e run4 net breaks the order (against one exact backup: none 0.0755,
    /// Raise 0.0756, Lower 0.0758, Average 0.0754; "monotone" in ContinuationRuntime.Bench). The differences are small, and nets
    /// with output rule "min" or "prod" never need it.
    /// </summary>
    public ContinuationMonotone NetMonotone { get; init; } = ContinuationMonotone.Average;

    /// <summary>
    /// False (default): the children are valued in the order of their net values, options.Beam per P_n at a time, until no child
    /// is left whose net value is above (best value found - Slack) for some P_n. Every P_n is a max over the same children.
    /// True: P_n is the max over the options.Beam best children for n only, as in m5e_next_aware.py (golden tests).
    /// </summary>
    public bool FixedBeam { get; init; }

    /// <summary>
    /// The game allows one hold per piece: after storing a piece in an empty hold the next piece must be placed. False: it may be
    /// swapped back, as m5e_next_aware.py assumes (golden tests).
    /// </summary>
    public bool HoldLock { get; init; } = true;

    /// <summary>
    /// Net values averaged over the board and its mirror image (m6: --sym 1): same true value, partly independent net error,
    /// twice the net evaluations.
    /// </summary>
    public bool MirrorAverage { get; init; }

    /// <summary>See FixedBeam. Larger = more children valued.</summary>
    public float Slack { get; init; }

    private readonly record struct State(int Board, int Hold, int Context);
    private readonly record struct Child(int Board, int Hold, byte Kind);
    private readonly record struct Context(int G0, int Q1, int Q2, int Q3, int Q4, int Q5)
    {
        public Context Next(int piece) => new(ContinuationQueueModel.BagAfter(G0, Q1), Q2, Q3, Q4, Q5, piece);

        /// <summary>Bag set after q5 = law of the unseen piece.</summary>
        public int Tail
        {
            get
            {
                var g = G0;
                foreach (var p in (ReadOnlySpan<int>)[Q1, Q2, Q3, Q4, Q5]) g = ContinuationQueueModel.BagAfter(g, p);
                return g;
            }
        }
    }

    /// <summary>Everything found during one Evaluate call. Boards keep their activation, so a child only adds what changed.</summary>
    private sealed class Session
    {
        public required bool Int8;
        public required int Threads, InnerBeam;
        public required CancellationToken Token;
        public readonly List<ContinuationStateKey> Boards = [];
        public readonly List<int> Parents = [];
        public readonly Dictionary<ContinuationStateKey, int> BoardIds = [];
        public int Activated, ContextsActivated;
        public readonly List<Context> Contexts = [];
        public readonly Dictionary<Context, int> ContextIds = [];
        public readonly Dictionary<(int Board, int Piece), (int Board, byte Kind)[]> Moves = [];
        public readonly Dictionary<int, int> Mirrors = [];
        public long NetEvaluations, MoveCalls, Children;

        public int Board(ContinuationStateKey key, int parent)
        {
            ref var id = ref CollectionsMarshal.GetValueRefOrAddDefault(BoardIds, key, out var exists);
            if (!exists) { id = Boards.Count; Boards.Add(key); Parents.Add(parent); }
            return id;
        }

        public int ContextId(Context c)
        {
            ref var id = ref CollectionsMarshal.GetValueRefOrAddDefault(ContextIds, c, out var exists);
            if (!exists) { id = Contexts.Count; Contexts.Add(c); }
            return id;
        }
    }

    /// <summary>
    /// request.Next needs at least 3 pieces. options: Beam, Depth (0..3), InnerBeam, Threads, Precision, MaxBagHypotheses,
    /// RootMonotone; ValueDefinition has no meaning here. Auto precision = fp32 for a plain mlp with one bag hypothesis, else
    /// int8: the nets with layer normalization (res, row) lose almost nothing in int8 (m6 run4: at most 0.004), the m5e mlp up to 0.09.
    /// </summary>
    public ContinuationRootResult Evaluate(ContinuationRootRequest request, ContinuationSearchOptions options, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(options);
        var sw = Stopwatch.StartNew();
        cancellationToken.ThrowIfCancellationRequested();
        var bags = request.RemainingBagHypotheses;
        var known = request.Next.Take(MaxN).ToArray();
        if (bags.Count == 0 || bags.Count > options.MaxBagHypotheses) throw new ArgumentException($"bag hypotheses: {bags.Count}");
        if (request.Rows.Length != ContinuationValueConstants.RowCount) throw new ArgumentException("rows must have 40 entries");
        if ((uint)request.Current > 6 || (uint)request.Hold > Empty || known.Any(p => (uint)p > 6)) throw new ArgumentException("piece");
        if (options.Beam < 1 || options.InnerBeam < 1) throw new ArgumentException("beam");
        if (known.Length < MaxN - MaxMissingNext) throw new ArgumentException($"{known.Length} NEXT pieces, at least {MaxN - MaxMissingNext} are needed");
        foreach (var b in bags)
            if (b is < 1 or > 127 || !ContinuationRootRequest.IsConsistent(b, known)) throw new ArgumentException("bag hypothesis inconsistent with Next");
        var depth = Math.Clamp(options.Depth, 0, MaxDepth);
        var s = new Session
        {
            Int8 = _model.HasInt8 && (options.Precision == ContinuationNetPrecision.Int8 || options.Precision == ContinuationNetPrecision.Auto && (bags.Count > 1 || _model.Manifest.Arch != "mlp")),
            Threads = Math.Clamp(options.Threads, 1, 8), InnerBeam = options.InnerBeam, Token = cancellationToken,
        };
        var total = new float[bags.Count][]; // [bag hypothesis][output]
        for (var h = 0; h < bags.Count; h++) total[h] = new float[_outputs];

        var children = new List<Child>();
        if (request.Rows.AsSpan(ContinuationValueConstants.Ceiling).IndexOfAnyExcept((ushort)0) < 0)
        {
            var root = s.Board(ContinuationStateKey.Make(request.Rows, 0, 0), -1);
            GenerateMoves(s, request.HoldUsed || request.Hold == Empty || request.Hold == request.Current
                ? [(root, request.Current)] : [(root, request.Current), (root, request.Hold)]);
            AddChildren(s, root, request.Hold, request.Current, !request.HoldUsed, children);
        }
        if (children.Count > 0)
        {
            // contexts of the children: one per bag hypothesis and per completion of a short NEXT list
            var contexts = new List<(int Id, int Bag, double Weight)>();
            for (var h = 0; h < bags.Count; h++) Complete(h, known, 1.0);
            var v0 = ChildValues(null, 0);
            if (depth == 0)
            {
                for (var h = 0; h < bags.Count; h++)
                    for (var i = 0; i < v0[h].Length; i++) total[h][i % _outputs] = Math.Max(total[h][i % _outputs], v0[h][i]);
            }
            else
            {
                // [bag hypothesis][child]: children to value in this round
                var done = Array.ConvertAll(v0, _ => new bool[children.Count]);
                var round = Array.ConvertAll(v0, v => Beam(v, options.Beam));
                while (round.Any(b => b.Any(x => x != 0)))
                {
                    var deep = ChildValues(round, depth);
                    for (var h = 0; h < bags.Count; h++)
                    {
                        for (var i = 0; i < children.Count; i++)
                        {
                            if (round[h][i] == 0) continue;
                            done[h][i] = true;
                            for (var o = 0; o < _outputs; o++)
                                if (!FixedBeam || (round[h][i] >> o & 1) != 0) total[h][o] = Math.Max(total[h][o], deep[h][i * _outputs + o]);
                        }
                        round[h] = FixedBeam ? new int[children.Count] : Promising(v0[h], done[h], total[h], options.Beam);
                    }
                }
            }

            void Complete(int h, int[] queue, double weight)
            {
                if (queue.Length == MaxN)
                {
                    contexts.Add((s.ContextId(new Context(bags[h], queue[0], queue[1], queue[2], queue[3], queue[4])), h, weight));
                    return;
                }
                var g = queue.Aggregate(bags[h], ContinuationQueueModel.BagAfter);
                for (var p = 0; p < 7; p++) if ((g >> p & 1) != 0) Complete(h, [.. queue, p], weight / int.PopCount(g));
            }

            // [bag hypothesis][child, output]: mean over the completions, as the root sees it. Children outside the beam: unset.
            float[][] ChildValues(int[][]? beams, int backups)
            {
                var states = new List<State>();
                foreach (var c in contexts)
                    for (var i = 0; i < children.Count; i++)
                        if (beams is null || beams[c.Bag][i] != 0) states.Add(new State(children[i].Board, children[i].Hold, c.Id));
                var v = Values(s, states, backups);
                var sum = new double[bags.Count][];
                for (var h = 0; h < bags.Count; h++) sum[h] = new double[children.Count * _outputs];
                var row = 0;
                foreach (var c in contexts)
                    for (var i = 0; i < children.Count; i++)
                    {
                        if (beams is not null && beams[c.Bag][i] == 0) continue;
                        for (var o = 0; o < _outputs; o++) sum[c.Bag][i * _outputs + o] += c.Weight * v[row * _outputs + o];
                        row++;
                    }
                return Array.ConvertAll(sum, x =>
                {
                    var mean = Array.ConvertAll(x, y => (float)y);
                    ShiftRows(mean, 0, children.Count, i => children[i].Kind);
                    return mean;
                });
            }
        }

        var (avg, min, max) = (new float[_outputs], new float[_outputs], new float[_outputs]);
        foreach (var v in total) Monotone(v, options.RootMonotone);
        for (var o = 0; o < _outputs; o++)
        {
            avg[o] = (float)(total.Sum(v => (double)v[o]) / bags.Count);
            min[o] = total.Min(v => v[o]);
            max[o] = total.Max(v => v[o]);
        }
        var extra = new Dictionary<string, float[]>();
        var at = MaxN;
        foreach (var head in _model.Manifest.Heads.Skip(1)) { extra[head.Name] = avg[at..(at + head.Layers)]; at += head.Layers; }
        return new ContinuationRootResult(
            ContinuationProbabilities.FromSpan(avg), ContinuationProbabilities.FromSpan(min), ContinuationProbabilities.FromSpan(max),
            bags.Count, depth, options.Beam, s.Int8 ? ContinuationNetPrecision.Int8 : ContinuationNetPrecision.Fp32, children.Count == 0,
            s.NetEvaluations, s.MoveCalls, s.Children, sw.Elapsed, ModelId, RulesId)
        { ExtraHeads = extra };
    }

    /// <summary>For tests and measurements: afterstates (board, hold, g0, q1..q5) valued by the net (0) or by `backups` backups.</summary>
    internal float[] AfterstateValues(IReadOnlyList<(ushort[] Rows, int Hold, int G0, int[] Queue)> states, int backups, ContinuationSearchOptions options)
    {
        var s = new Session
        {
            Int8 = options.Precision == ContinuationNetPrecision.Int8, Threads = options.Threads, InnerBeam = options.InnerBeam, Token = CancellationToken.None,
        };
        return Values(s, states.Select(x => new State(s.Board(ContinuationStateKey.Make(x.Rows, 0, 0), -1), x.Hold,
            s.ContextId(new Context(x.G0, x.Queue[0], x.Queue[1], x.Queue[2], x.Queue[3], x.Queue[4])))).ToList(), backups);
    }

    // ------------------------------------------------------------------ backups

    /// <summary>Values [states, outputs] after `backups` backups; equal states are computed once.</summary>
    private float[] Values(Session s, List<State> states, int backups)
    {
        s.Token.ThrowIfCancellationRequested();
        var ids = new Dictionary<State, int>(states.Count);
        var unique = new List<State>(states.Count);
        var where = new int[states.Count];
        for (var i = 0; i < where.Length; i++)
        {
            ref var id = ref CollectionsMarshal.GetValueRefOrAddDefault(ids, states[i], out var exists);
            if (!exists) { id = unique.Count; unique.Add(states[i]); }
            where[i] = id;
        }
        var v = backups == 0 ? Net(s, unique) : Backup(s, unique, backups);
        if (unique.Count == states.Count) return v;
        var r = new float[states.Count * _outputs];
        for (var i = 0; i < where.Length; i++) v.AsSpan(where[i] * _outputs, _outputs).CopyTo(r.AsSpan(i * _outputs));
        return r;
    }

    private float[] Backup(Session s, List<State> states, int backups)
    {
        var need = new HashSet<(int, int)>();
        foreach (var x in states)
        {
            var q1 = s.Contexts[x.Context].Q1;
            need.Add((x.Board, q1));
            if (x.Hold < Empty && x.Hold != q1) need.Add((x.Board, x.Hold));
        }
        GenerateMoves(s, need.Where(k => !s.Moves.ContainsKey(k)).ToArray());

        // group = (state, unseen piece); its leaves are the children of the state with that piece at the end of the queue
        var children = new List<Child>();
        var leaves = new List<State>();
        var groups = new List<(int State, int FirstChild, int FirstLeaf, int Count, double Weight)>();
        for (var i = 0; i < states.Count; i++)
        {
            var x = states[i];
            var c = s.Contexts[x.Context];
            var first = children.Count;
            AddChildren(s, x.Board, x.Hold, c.Q1, true, children);
            var count = children.Count - first;
            if (count == 0) continue;
            var bag = c.Tail;
            for (var p = 0; p < 7; p++)
            {
                if ((bag >> p & 1) == 0) continue;
                var ctx = s.ContextId(c.Next(p));
                groups.Add((i, first, leaves.Count, count, 1.0 / int.PopCount(bag)));
                for (var k = first; k < children.Count; k++) leaves.Add(new State(children[k].Board, children[k].Hold, ctx));
            }
        }
        var v = Values(s, leaves, 0);
        foreach (var g in groups) ShiftRows(v, g.FirstLeaf, g.Count, k => children[g.FirstChild + k].Kind);
        int[]? row = null; // leaf -> row in the deeper values, -1 = dropped
        if (backups > 1)
        {
            row = new int[leaves.Count];
            Array.Fill(row, -1);
            var next = new List<State>();
            var kinds = new List<byte>();
            foreach (var g in groups)
            {
                var beam = Beam(v.AsSpan(g.FirstLeaf * _outputs, g.Count * _outputs), s.InnerBeam);
                for (var k = 0; k < g.Count; k++)
                {
                    if (beam[k] == 0) continue;
                    row[g.FirstLeaf + k] = next.Count;
                    next.Add(leaves[g.FirstLeaf + k]);
                    kinds.Add(children[g.FirstChild + k].Kind);
                }
            }
            v = Values(s, next, backups - 1);
            ShiftRows(v, 0, next.Count, k => kinds[k]);
        }
        var sum = new double[states.Count * _outputs];
        Span<float> best = stackalloc float[_outputs];
        foreach (var g in groups)
        {
            best.Clear();
            for (var k = g.FirstLeaf; k < g.FirstLeaf + g.Count; k++)
            {
                var at = row is null ? k : row[k];
                if (at < 0) continue;
                for (var o = 0; o < _outputs; o++) best[o] = Math.Max(best[o], v[at * _outputs + o]);
            }
            for (var o = 0; o < _outputs; o++) sum[g.State * _outputs + o] += g.Weight * best[o];
        }
        return Array.ConvertAll(sum, x => (float)x);
    }

    /// <summary>The next `width` children for every output for which a child is left that may still be better.</summary>
    private int[] Promising(ReadOnlySpan<float> net, bool[] done, float[] best, int width)
    {
        var left = net.ToArray();
        for (var i = 0; i < left.Length; i++)
            if (done[i / _outputs] || left[i] <= best[i % _outputs] - Slack) left[i] = float.NegativeInfinity;
        var mask = Beam(left, width);
        for (var i = 0; i < mask.Length; i++)
            for (var o = 0; o < _outputs; o++)
                if (float.IsNegativeInfinity(left[i * _outputs + o])) mask[i] &= ~(1 << o);
        return mask;
    }

    /// <summary>Bit o of result[i]: child i is among the `width` best for output o (ties: lower index).</summary>
    private int[] Beam(ReadOnlySpan<float> values, int width)
    {
        var n = values.Length / _outputs;
        var mask = new int[n];
        if (n <= width) { Array.Fill(mask, (1 << _outputs) - 1); return mask; }
        var key = new float[n];
        var idx = new int[n];
        for (var o = 0; o < _outputs; o++)
        {
            for (var i = 0; i < n; i++) { key[i] = values[i * _outputs + o]; idx[i] = i; }
            Array.Sort(idx, (a, b) => key[a] != key[b] ? key[b].CompareTo(key[a]) : a.CompareTo(b));
            for (var i = 0; i < width; i++) mask[idx[i]] |= 1 << o;
        }
        return mask;
    }

    private void ShiftRows(float[] v, int first, int count, Func<int, byte> kind)
    {
        Span<float> t = stackalloc float[_outputs];
        for (var k = 0; k < count; k++)
        {
            if (kind(k) == 0) continue;
            var r = v.AsSpan((first + k) * _outputs, _outputs);
            Shift(r, kind(k), t);
            t.CopyTo(r);
        }
    }

    /// <summary>Child values as the parent sees them: a counting T-spin reads layer n - 1, layer 0 = 1.</summary>
    private void Shift(ReadOnlySpan<float> v, byte kind, Span<float> r)
    {
        var at = 0;
        foreach (var h in _model.Manifest.Heads)
        {
            if (h.Counts(kind)) { r[at] = 1f; v.Slice(at, h.Layers - 1).CopyTo(r[(at + 1)..]); }
            else v.Slice(at, h.Layers).CopyTo(r[at..]);
            at += h.Layers;
        }
    }

    private void Monotone(Span<float> v, ContinuationMonotone rule)
    {
        var at = 0;
        foreach (var h in _model.Manifest.Heads) { ContinuationMonotoneCorrection.Apply(v.Slice(at, h.Layers), rule); at += h.Layers; }
    }

    // ------------------------------------------------------------------ moves and net

    private void GenerateMoves(Session s, (int Board, int Piece)[] jobs)
    {
        if (jobs.Length == 0) return;
        var result = new ContinuationMove[jobs.Length][];
        Parallel.For(0, jobs.Length, new ParallelOptions { MaxDegreeOfParallelism = s.Threads, CancellationToken = s.Token },
            () => (Rows: new ushort[ContinuationValueConstants.RowCount], List: new List<ContinuationMove>()), (i, _, t) =>
            {
                s.Boards[jobs[i].Board].Rows(t.Rows);
                t.List.Clear();
                _moves.Generate(t.Rows, jobs[i].Piece, t.List);
                result[i] = t.List.ToArray();
                return t;
            }, _ => { });
        for (var i = 0; i < jobs.Length; i++)
            s.Moves[jobs[i]] = result[i].Select(m => (s.Board(m.After, jobs[i].Board), m.Kind)).Distinct().ToArray();
        s.MoveCalls += jobs.Length;
    }

    private void AddChildren(Session s, int board, int hold, int piece, bool holdAllowed, List<Child> children)
    {
        var before = children.Count;
        var unlocked = hold > Empty ? hold - ContinuationQueueModel.HoldLocked : hold;
        foreach (var m in s.Moves[(board, piece)]) children.Add(new Child(m.Board, unlocked, m.Kind));
        if (holdAllowed)
        {
            if (hold == Empty) children.Add(new Child(board, HoldLock ? ContinuationQueueModel.HoldLocked + piece : piece, 0));
            else if (hold < Empty && hold != piece)
                foreach (var m in s.Moves[(board, hold)]) children.Add(new Child(m.Board, piece, m.Kind));
        }
        s.Children += children.Count - before;
    }

    private float[] Net(Session s, List<State> states)
    {
        if (states.Count == 0) return [];
        var plain = states.Count;
        if (MirrorAverage)
        {
            states = [.. states];
            for (var i = 0; i < plain; i++) states.Add(Mirror(s, states[i]));
        }
        Activate(s);
        var (boards, holds, contexts) = (new int[states.Count], new byte[states.Count], new int[states.Count]);
        // The bag hypotheses ask for the same boards with other bags and queues. The int8 layers skip what is zero in a whole
        // group of rows, and rows of one board have more zeros in common, so int8 rows are sorted by board. A row's value does not depend on it.
        var place = new int[boards.Length];
        for (var i = 0; i < place.Length; i++) place[i] = i;
        if (s.Int8)
            Array.Sort(Array.ConvertAll(place, i => (long)states[i].Board << 32 | (long)states[i].Hold << 28 | (long)states[i].Context), place);
        for (var i = 0; i < place.Length; i++)
        {
            var x = states[place[i]];
            (boards[i], holds[i], contexts[i]) = (x.Board, (byte)x.Hold, x.Context);
        }
        var sorted = new float[boards.Length * _outputs];
        _model.Evaluate(_boardAct, _contextAct, boards, holds, contexts, boards.Length, sorted, s.Int8, s.Threads, s.Token);
        var v = new float[sorted.Length];
        for (var i = 0; i < place.Length; i++) sorted.AsSpan(i * _outputs, _outputs).CopyTo(v.AsSpan(place[i] * _outputs));
        s.NetEvaluations += boards.Length;
        if (MirrorAverage)
        {
            for (var i = 0; i < plain * _outputs; i++) v[i] = (v[i] + v[plain * _outputs + i]) / 2;
            v = v[..(plain * _outputs)];
        }
        if (NetMonotone != ContinuationMonotone.None)
            for (var i = 0; i < plain; i++) Monotone(v.AsSpan(i * _outputs, _outputs), NetMonotone);
        return v;
    }

    private static readonly int[] MirrorPiece = [0, 2, 1, 3, 6, 5, 4, Empty]; // J <-> L, S <-> Z

    private static State Mirror(Session s, State x)
    {
        var c = s.Contexts[x.Context];
        var g = 0;
        for (var p = 0; p < 7; p++) g |= (c.G0 >> p & 1) << MirrorPiece[p];
        var context = s.ContextId(new Context(g, MirrorPiece[c.Q1], MirrorPiece[c.Q2], MirrorPiece[c.Q3], MirrorPiece[c.Q4], MirrorPiece[c.Q5]));
        var hold = x.Hold > Empty ? ContinuationQueueModel.HoldLocked + MirrorPiece[x.Hold - ContinuationQueueModel.HoldLocked] : MirrorPiece[x.Hold];
        if (!s.Mirrors.TryGetValue(x.Board, out var board))
        {
            Span<ushort> rows = stackalloc ushort[ContinuationValueConstants.RowCount];
            s.Boards[x.Board].Rows(rows);
            foreach (ref var r in rows)
            {
                var m = 0;
                for (var i = 0; i < 10; i++) m |= (r >> i & 1) << 9 - i;
                r = (ushort)m;
            }
            // the parent's mirror image, when it is known, makes the first layer cheap here too
            var parent = s.Parents[x.Board];
            s.Mirrors[x.Board] = board = s.Board(ContinuationStateKey.Make(rows, 0, 0), parent >= 0 ? s.Mirrors.GetValueOrDefault(parent, -1) : -1);
        }
        return new State(board, hold, context);
    }

    /// <summary>First-layer sums of the boards and contexts found since the last call.</summary>
    private void Activate(Session s)
    {
        var (w, nf) = (_model.Width, _model.BoardFeatures);
        var (from, count) = (s.Activated, s.Boards.Count);
        Grow(ref _features, count * nf, from * nf);
        Grow(ref _boardAct, count * w, from * w);
        var (features, act) = (_features, _boardAct);
        Parallel.For(0, (count - from + 15) / 16, new ParallelOptions { MaxDegreeOfParallelism = s.Threads },
            () => new ushort[ContinuationValueConstants.RowCount], (c, _, rows) =>
            {
                for (var i = from + c * 16; i < Math.Min(count, from + (c + 1) * 16); i++)
                {
                    s.Boards[i].Rows(rows);
                    var f = features.AsSpan(i * nf, nf);
                    _model.EncodeBoard(rows, f);
                    var p = s.Parents[i];
                    if (p >= 0 && p < from) _model.BoardActivation(f, features.AsSpan(p * nf, nf), act.AsSpan(p * w, w), act.AsSpan(i * w, w));
                    else _model.BoardActivation(f, default, default, act.AsSpan(i * w, w)); // parent not ready yet
                }
                return rows;
            }, _ => { });
        s.Activated = count;
        Grow(ref _contextAct, s.Contexts.Count * w, s.ContextsActivated * w);
        for (; s.ContextsActivated < s.Contexts.Count; s.ContextsActivated++)
        {
            var c = s.Contexts[s.ContextsActivated];
            _model.ContextActivation(c.G0, [c.Q1, c.Q2, c.Q3, c.Q4, c.Q5], _contextAct.AsSpan(s.ContextsActivated * w, w));
        }
    }

    private static void Grow(ref float[] a, int length, int keep)
    {
        if (a.Length >= length) return;
        var b = new float[Math.Max(length, a.Length * 2)];
        Array.Copy(a, b, keep);
        a = b;
    }
}
