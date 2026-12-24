// The Beam method: a beam over the visible pieces for every P_n, and the same in growing steps until the time is up.
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace TetrioParity.ContinuationRuntime;

public sealed partial class ContinuationQueueRootSearch
{
    // ------------------------------------------------------------------ searches in time

    /// <summary>Buffers and threads of one search. A search that was cut keeps its engine until its last thread has left it.</summary>
    private sealed class Engine(ContinuationQueueModel model, ContinuationQueueModel? small, ContinuationQueueModel? metrics)
    {
        public readonly Runner Net = new(model);
        public readonly Runner? Small = small is null ? null : new Runner(small), Metrics = metrics is null ? null : new Runner(metrics);
        /// <summary>Null between two searches, except while a late thread may still write into the buffers.</summary>
        public SearchTeam? Team;
    }

    private const int MaxEngines = 3;
    private readonly SemaphoreSlim _free = new(MaxEngines);
    private readonly List<Engine> _engines = []; // not in use
    private readonly Alarm _alarm = new();
    private int _made;

    private Engine Take(CancellationToken token)
    {
        // The search before this one may just be leaving; the buffers of a further engine are only worth it when it hangs.
        if (Volatile.Read(ref _made) is > 0 and var made && _free.CurrentCount <= MaxEngines - made)
            for (var until = Stopwatch.GetTimestamp() + Stopwatch.Frequency / 300; _free.CurrentCount <= MaxEngines - made && Stopwatch.GetTimestamp() < until;) Thread.Sleep(0);
        _free.Wait(token);
        while (true)
        {
            lock (_engines)
            {
                var i = _engines.FindIndex(e => e.Team is null || e.Team.IsIdle);
                if (i >= 0 || _made < MaxEngines)
                {
                    var engine = i < 0 ? new Engine(_model, _smallModel, _metricsModel) : _engines[i];
                    if (i < 0) _made++; else _engines.RemoveAt(i);
                    engine.Team ??= SearchTeam.Take();
                    return engine;
                }
            }
            // late threads are still inside all of them
            if (token.WaitHandle.WaitOne(1)) { _free.Release(); token.ThrowIfCancellationRequested(); }
        }
    }

    private void Return(Engine engine)
    {
        engine.Team!.Stop = null;
        if (engine.Team.IsIdle)
        {
            engine.Team.Return();
            engine.Team = null;
        }
        lock (_engines) _engines.Add(engine);
        _free.Release();
    }

    private Session Start(Engine engine, SearchStop stop, ContinuationSearchOptions options, bool int8)
    {
        engine.Net.Reset();
        engine.Small?.Reset();
        engine.Metrics?.Reset();
        engine.Team!.Stop = stop;
        return new Session
        {
            Int8 = int8, Threads = Math.Clamp(options.Threads, 1, 8), InnerBeam = options.InnerBeam, Team = engine.Team, Net = engine.Net, Small = engine.Small, Metrics = engine.Metrics,
        };
    }

    /// <summary>On the calling thread, without a time limit.</summary>
    private TResult Alone<TResult>(CancellationToken token, Func<Engine, SearchStop, TResult> search)
    {
        var engine = Take(token);
        try { return search(engine, new SearchStop(long.MaxValue, token)); }
        finally { Return(engine); }
    }

    /// <summary>
    /// What a search with a time limit computes, one after the other: the children of the root by the large net (about 2 ms), a small
    /// beam, then the full ones. Every step reuses the boards and net values of the steps before it, so the first ones cost little.
    /// </summary>
    internal static IReadOnlyList<(int Depth, int Width)> Steps(int depth, ContinuationSearchOptions options)
    {
        var steps = new List<(int, int)> { (0, options.Beam) };
        if (depth == 0) return steps;
        if (options.Beam > FirstBeam || depth > FirstDepth) steps.Add((Math.Min(depth, FirstDepth), Math.Min(options.Beam, FirstBeam)));
        steps.Add((depth, options.Beam));
        if (options.WidestBeam > options.Beam) steps.Add((depth, options.WidestBeam));
        return steps;
    }

    private const int FirstBeam = 8, FirstDepth = 3; // 5 NEXT pieces with 8 positions are no better than 3

    /// <summary>
    /// The search runs on the threads of an engine; the caller only waits for the clock and takes the last finished step. So neither
    /// a slow position nor a helper without processor time makes it late. Only the first step (depth 0) is always waited for. No thread gets
    /// a higher priority for that: on a PC without a free core the value may be rougher or later, but nothing else is slowed down.
    /// </summary>
    private ContinuationRootResult EvaluateInTime(ContinuationRootRequest request, int[] known, int depth, ContinuationSearchOptions options, Stopwatch sw, CancellationToken token)
    {
        var start = Stopwatch.GetTimestamp() - (long)(sw.Elapsed.TotalSeconds * Stopwatch.Frequency);
        long At(double share) => start + (long)(share * options.BudgetMilliseconds / 1000 * Stopwatch.Frequency);
        var stop = new SearchStop(long.MaxValue, token); // the first step runs to its end
        ContinuationRootResult? best = null;
        Exception? error = null;
        var changed = new AutoResetEvent(false); // a step or the whole search has ended
        var ended = false;
        try
        {
            var engine = Take(token);
            engine.Team!.Post(() =>
            {
                try
                {
                    var last = Search(engine, stop, request, known, true, depth, options, sw, r =>
                    {
                        stop.At(At(1));
                        Volatile.Write(ref best, r);
                        changed.Set();
                    });
                    Volatile.Write(ref best, last);
                }
                catch (SearchStoppedException) { }
                catch (Exception e) { Volatile.Write(ref error, e); }
                Return(engine);
                Volatile.Write(ref ended, true);
                changed.Set();
            });
            while (!Volatile.Read(ref ended) && !token.IsCancellationRequested)
            {
                var late = Stopwatch.GetTimestamp() >= At(1);
                if (late && Volatile.Read(ref best) is not null) break;
                _alarm.Wait(late ? long.MaxValue : At(1), changed, token.WaitHandle);
            }
        }
        finally
        {
            stop.Now();
        }
        token.ThrowIfCancellationRequested();
        if (Volatile.Read(ref error) is { } e) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(e);
        return Volatile.Read(ref best)! with { Elapsed = sw.Elapsed };
    }

    /// <summary>
    /// ContinuationShownValue for P_1..P_5 of every bag hypothesis: at most 5 evaluations of the large net each, usually none, because a search in
    /// steps has valued most children of the root already. The chosen moves stay.
    /// </summary>
    private void MixIn(Session s, ContinuationShownValue mix, ContinuationRootRequest request, int[] known, List<Child> children, float[][] total, int[][] choice, bool wide)
    {
        int Piece(int i) => i < known.Length ? known[i] : ContinuationQueueModel.Hidden;
        var states = new List<State>();
        var of = new List<(int Bag, int N)>();
        for (var h = 0; h < total.Length; h++)
        {
            var context = s.ContextId(new Context(request.RemainingBagHypotheses[h], Piece(0), Piece(1), Piece(2), Piece(3), Piece(4)));
            for (var n = 1; n <= MaxN; n++)
            {
                if (choice[h][n - 1] < 0) continue;
                var child = children[choice[h][n - 1]];
                states.Add(new State(child.Board, child.Hold, context));
                of.Add((h, n));
            }
        }
        var v = Net(s, states);
        for (var i = 0; i < states.Count; i++)
        {
            var (h, n) = of[i];
            var left = n - (children[choice[h][n - 1]].Kind != 0 ? 1 : 0); // T-spins still needed after the move
            total[h][n - 1] = (float)mix.Mix(n, total[h][n - 1], left == 0 ? 1 : v[i * _outputs + left - 1], wide);
        }
    }

    // ------------------------------------------------------------------ beam over the visible pieces

    /// <summary>A kept position; Rem = T-spins still needed; Move = the child of the root it comes from.</summary>
    private readonly record struct Kept(int Board, int Hold, int Rem, int Move);

    /// <summary>
    /// total[bag hypothesis][output]. Every output has its own beam; net values, moves and look-ahead inputs are shared. Returns the
    /// number of outputs whose beam died before the last piece (their value: options.ValueDefinition). choice[bag hypothesis][n - 1] = the
    /// first move of the best line for P_n; when that beam died, of its last live piece (as m6_common.pick_beam).
    /// </summary>
    private long SearchBeam(Session s, ContinuationRootRequest request, int[] known, List<Child> rootChildren, int depth,
        ContinuationSearchOptions options, float[][] total, int[][] choice, RouteBook? book)
    {
        var bags = request.RemainingBagHypotheses;
        var heads = new List<(ContinuationHead Head, int At)>(); // of every output
        foreach (var h in _model.Manifest.Heads) { var at = heads.Count; for (var n = 0; n < h.Layers; n++) heads.Add((h, at)); }
        var beams = total.Select(_ => new Kept[]?[_outputs]).ToArray(); // null = finished
        var context = new Context[bags.Count];
        for (var h = 0; h < bags.Count; h++)
        {
            int Next(int i) => i < known.Length ? known[i] : ContinuationQueueModel.Hidden;
            context[h] = new Context(bags[h], Next(0), Next(1), Next(2), Next(3), Next(4));
            for (var o = 0; o < _outputs; o++) beams[h][o] = [new Kept(-1, 0, o - heads[o].At + 1, -1)];
        }
        long dead = 0;
        var candidates = new Candidates();
        // the level after which the beam of an output ends
        var last = Enumerable.Range(0, _outputs).Select(o => o == 1 && options.PairDepth > 0 ? Math.Min(options.PairDepth, depth) : depth).ToArray();
        var children = rootChildren;
        // (board, hold) -> its children in `children`
        var from = new Dictionary<(int, int), (int First, int Count)> { [(-1, 0)] = (0, children.Count) };
        for (var k = 0; ; k++)
        {
            s.Team.Stop?.Check();
            // the positions some beam needs a value of
            var states = new List<State>();
            var rows = new int[bags.Count][]; // [child] -> row in the values, -1 = not needed
            var places = new Dictionary<(int, int), int>();
            for (var h = 0; h < bags.Count; h++)
            {
                var row = rows[h] = new int[children.Count];
                Array.Fill(row, -1);
                places.Clear();
                var id = s.ContextId(context[h]);
                for (var o = 0; o < _outputs; o++)
                {
                    if (beams[h][o] is not { } beam) continue;
                    foreach (var x in beam)
                    {
                        var (first, count) = from[(x.Board, x.Hold)];
                        for (var i = first; i < first + count; i++)
                        {
                            if (row[i] >= 0 || x.Rem == 1 && heads[o].Head.Counts(children[i].Kind)) continue;
                            ref var place = ref CollectionsMarshal.GetValueRefOrAddDefault(places, (children[i].Board, children[i].Hold), out var exists);
                            if (!exists) { place = states.Count; states.Add(new State(children[i].Board, children[i].Hold, id)); }
                            row[i] = place;
                        }
                    }
                }
            }
            var v = Net(s, states, s.Small);
            var final = s.Small is not null && last.Contains(k) ? Leaves(states, rows, v, k) : null; // null: v is the value

            book?.Spins(k, from, children, i => rows[0][i] is >= 0 and var r ? v[r * _outputs + Math.Min(3, _outputs - 1)] : 0);
            var open = false;
            for (var h = 0; h < bags.Count; h++)
                for (var o = 0; o < _outputs; o++)
                {
                    if (beams[h][o] is not { } beam) continue;
                    var (head, at) = heads[o];
                    var (found, best) = (false, 0f);
                    candidates.Clear(states.Count * (head.Layers + 1));
                    foreach (var x in beam)
                    {
                        var (first, count) = from[(x.Board, x.Hold)];
                        for (var i = first; i < first + count; i++)
                        {
                            var rem = x.Rem - (head.Counts(children[i].Kind) ? 1 : 0);
                            var move = k == 0 ? i : x.Move;
                            if (rem == 0)
                            {
                                (found, best) = (true, 1f);
                                if (o < MaxN) choice[h][o] = move;
                                goto Done;
                            }
                            var score = final?[h][o] is { } large ? large.GetValueOrDefault((rows[h][i], rem), -1f) : v[rows[h][i] * _outputs + at + rem - 1];
                            if (!found || score > best)
                            {
                                (found, best) = (true, score);
                                if (o < MaxN) choice[h][o] = move;
                            }
                            if (k < last[o]) candidates.Add(rows[h][i] * (head.Layers + 1) + rem, score, new Kept(children[i].Board, children[i].Hold, rem, move));
                        }
                    }
                Done:
                    if (found) total[h][o] = best;
                    else
                    {
                        dead++;
                        if (options.ValueDefinition == ContinuationRootValueDefinition.DeadEndIsZero) total[h][o] = 0;
                    }
                    beams[h][o] = !found || best >= 1f || k == last[o] ? null : candidates.Best(options.Beam);
                    open |= beams[h][o] is not null;
                }
            if (!open) return dead;

            // play the next piece on every kept position
            var piece = known[k];
            var kept = new HashSet<(int Board, int Hold)>();
            foreach (var beam in beams.SelectMany(b => b)) if (beam is not null) foreach (var x in beam) kept.Add((x.Board, x.Hold));
            book?.Next(k, from, children, kept);
            var need = new HashSet<(int, int)>();
            foreach (var x in kept)
            {
                need.Add((x.Board, piece));
                if (x.Hold < Empty && x.Hold != piece) need.Add((x.Board, x.Hold));
            }
            GenerateMoves(s, need.Where(j => !s.Moves.ContainsKey(j)).ToArray());
            children = [];
            from.Clear();
            foreach (var x in kept)
            {
                var first = children.Count;
                AddChildren(s, x.Board, x.Hold, piece, true, children);
                from[x] = (first, children.Count - first);
            }
            for (var h = 0; h < bags.Count; h++) context[h] = context[h].Next(ContinuationQueueModel.Hidden);
        }

        // [bag hypothesis][output that ends here]: (row, spins still needed) -> value by the large net, for the best leaves by the small one
        Dictionary<(int Row, int Rem), float>?[][] Leaves(List<State> states, int[][] rows, float[] small, int k)
        {
            var result = beams.Select(_ => new Dictionary<(int Row, int Rem), float>?[_outputs]).ToArray();
            var index = new Dictionary<int, int>();
            var chosen = new List<State>();
            for (var h = 0; h < bags.Count; h++)
                for (var o = 0; o < _outputs; o++)
                {
                    if (beams[h][o] is not { } beam || k != last[o]) continue;
                    var values = result[h][o] = [];
                    var (head, at) = heads[o];
                    candidates.Clear(states.Count * (head.Layers + 1));
                    var hit = false;
                    foreach (var x in beam)
                    {
                        var (first, count) = from[(x.Board, x.Hold)];
                        for (var i = first; i < first + count; i++)
                        {
                            var rem = x.Rem - (head.Counts(children[i].Kind) ? 1 : 0);
                            if (rem == 0) hit = true;
                            else candidates.Add(rows[h][i] * (head.Layers + 1) + rem, small[rows[h][i] * _outputs + at + rem - 1], new Kept(rows[h][i], 0, rem, 0));
                        }
                    }
                    if (hit) continue; // the value is 1
                    foreach (var x in candidates.Best(options.Leaves))
                    {
                        if (index.TryAdd(x.Board, chosen.Count)) chosen.Add(states[x.Board]);
                        values[(x.Board, x.Rem)] = 0;
                    }
                }
            var v = Net(s, chosen);
            for (var h = 0; h < bags.Count; h++)
                for (var o = 0; o < _outputs; o++)
                    if (result[h][o] is { } values) foreach (var x in values.Keys.ToArray()) values[x] = v[index[x.Row] * _outputs + heads[o].At + x.Rem - 1];
            return result;
        }
    }

    /// <summary>The positions one beam can go on with, each once.</summary>
    private sealed class Candidates
    {
        private int[] _seen = []; // [position]: the last round that had it
        private long[] _keys = new long[1024];
        private Kept[] _items = new Kept[1024];
        private int _count, _round;

        public void Clear(int positions)
        {
            if (_seen.Length < positions) (_seen, _round) = (new int[Math.Max(positions, 2 * _seen.Length)], 0);
            _count = 0;
            _round++;
        }

        /// <summary>score: 0 or more.</summary>
        public void Add(int position, float score, Kept item)
        {
            if (_seen[position] == _round) return;
            _seen[position] = _round;
            if (_count == _keys.Length)
            {
                Array.Resize(ref _keys, 2 * _count);
                Array.Resize(ref _items, 2 * _count);
            }
            // ascending = best score first, then the order in which the positions were found
            _keys[_count] = (long)(int.MaxValue - BitConverter.SingleToInt32Bits(score)) << 32 | (long)_count;
            _items[_count++] = item;
        }

        /// <summary>The best `width` (best first when there are more).</summary>
        public Kept[] Best(int width)
        {
            if (_count <= width) return _items[.._count];
            // heap of the best so far, the worst of them on top
            var heap = new long[width];
            for (var i = 0; i < width; i++) heap[i] = _keys[i];
            Array.Sort(heap, (a, b) => b.CompareTo(a));
            for (var i = width; i < _count; i++)
            {
                var key = _keys[i];
                if (key >= heap[0]) continue;
                var at = 0;
                for (int child; (child = 2 * at + 1) < width; at = child)
                {
                    if (child + 1 < width && heap[child + 1] > heap[child]) child++;
                    if (heap[child] <= key) break;
                    heap[at] = heap[child];
                }
                heap[at] = key;
            }
            Array.Sort(heap);
            return Array.ConvertAll(heap, key => _items[(int)key]);
        }
    }
}
