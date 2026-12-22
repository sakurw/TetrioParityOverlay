// First-layer sums and forward passes of one net during one ContinuationQueueRootSearch.Evaluate call. A search can use two nets (a
// small one that ranks, the large one that gives the value): boards, moves, T-spin counts and look-ahead results are shared. A state is
// computed once, however often the beams of a search ask for it.
using System.Runtime.InteropServices;

namespace TetrioParity.ContinuationRuntime;

public sealed partial class ContinuationQueueRootSearch
{
    /// <summary>Pieces: the queue before the second T, 3 bits each, and d above them. Later pieces and the bag do not matter.</summary>
    private readonly record struct LookKey(int Board, int Hold, int Pieces);

    private sealed class Runner
    {
        private const int PlainLooks = 12; // look-ahead rows without a search: (d - 1) * 2 + slot
        private readonly ContinuationQueueModel _model;
        private readonly float[] _plainLooks;
        private readonly System.Collections.Concurrent.ConcurrentBag<Scratch> _scratch = [];
        private float[] _features = [], _boardAct = [], _contextAct = [], _values = [];
        private int[] _slots = [];         // board -> row in _features and _boardAct, -1 = none
        private int _boards, _contexts;
        private readonly Dictionary<State, int> _rows = []; // state -> row in _values

        /// <summary>The rows of one part.</summary>
        private sealed class Scratch(int width, int outputs)
        {
            public readonly float[] Look = new float[ContinuationQueueModel.Block * width], Values = new float[ContinuationQueueModel.Block * outputs];
            public readonly int[] Boards = new int[ContinuationQueueModel.Block], Contexts = new int[ContinuationQueueModel.Block], Looks = new int[ContinuationQueueModel.Block];
            public readonly byte[] Holds = new byte[ContinuationQueueModel.Block];
        }

        public Runner(ContinuationQueueModel model)
        {
            _model = model;
            var w = model.Width;
            _plainLooks = new float[model.HasLook ? PlainLooks * w : 0];
            for (var at = 0; at < _plainLooks.Length / w; at++) model.LookActivation(at / 2 + 1, at % 2 == 1, default, _plainLooks.AsSpan(at * w, w)); // d = 2..4 without a slot: not used
        }

        public ContinuationQueueModel Model => _model;

        public void Reset()
        {
            _slots.AsSpan().Fill(-1);
            (_boards, _contexts) = (0, 0);
            _rows.Clear();
        }

        /// <summary>[states, outputs], raw net values. A row does not depend on the other rows.</summary>
        public float[] Evaluate(Session s, List<State> states, out int computed)
        {
            var outputs = _model.Outputs;
            var rows = new int[states.Count];
            var fresh = new List<State>();
            var first = _rows.Count;
            for (var i = 0; i < rows.Length; i++)
            {
                ref var row = ref CollectionsMarshal.GetValueRefOrAddDefault(_rows, states[i], out var exists);
                if (!exists) { row = first + fresh.Count; fresh.Add(states[i]); }
                rows[i] = row;
            }
            computed = fresh.Count;
            Grow(ref _values, (first + fresh.Count) * outputs, first * outputs);
            if (fresh.Count > 0) Compute(s, fresh.ToArray(), first);
            var v = new float[rows.Length * outputs];
            for (var i = 0; i < rows.Length; i++) _values.AsSpan(rows[i] * outputs, outputs).CopyTo(v.AsSpan(i * outputs));
            return v;
        }

        /// <summary>
        /// _values of new states, from row `first` on. One part = Block rows with the first-layer sums of their boards: a board whose
        /// parent is known only adds what changed.
        /// </summary>
        private void Compute(Session s, State[] states, int first)
        {
            var (w, nf, outputs) = (_model.Width, _model.BoardFeatures, _model.Outputs);
            var looks = Looks(s, states);
            // The bag hypotheses ask for the same boards with other bags and queues. The int8 layers skip what is zero in a whole
            // group of rows, and rows of one board have more zeros in common, so the rows are sorted by board.
            var order = new int[states.Length];
            for (var i = 0; i < order.Length; i++) order[i] = i;
            Array.Sort(Array.ConvertAll(states, x => (long)x.Board << 32 | (long)x.Hold << 28 | (long)x.Context), order);

            if (_slots.Length < s.Boards.Count)
            {
                var old = _slots.Length;
                Array.Resize(ref _slots, Math.Max(s.Boards.Count, 2 * old));
                _slots.AsSpan(old).Fill(-1);
            }
            var root = _boards == 0; // parent of the first children
            var known = root ? 1 : _boards;
            if (root) _slots[0] = _boards++;
            foreach (var i in order) if (_slots[states[i].Board] < 0) _slots[states[i].Board] = _boards++;
            var keep = root ? 0 : known;
            Grow(ref _features, _boards * nf, keep * nf);
            Grow(ref _boardAct, _boards * w, keep * w);
            Grow(ref _contextAct, s.Contexts.Count * w, _contexts * w);
            for (; _contexts < s.Contexts.Count; _contexts++)
            {
                var c = s.Contexts[_contexts];
                _model.ContextActivation(c.G0, [c.Q1, c.Q2, c.Q3, c.Q4, c.Q5], _contextAct.AsSpan(_contexts * w, w));
            }
            // what the parts use: later calls may replace the fields by larger arrays while a late part still runs
            var (features, act, contextAct, values, slots, spins, boards, parents) = (_features, _boardAct, _contextAct, _values, _slots, s.Spins, s.Boards, s.Parents);
            if (root) Activate(0, s.OwnRows);
            var int8 = s.Int8 && _model.HasInt8;
            const int block = ContinuationQueueModel.Block;
            s.Team.For((order.Length + block - 1) / block, s.Threads, (part, worker) =>
            {
                if (!_scratch.TryTake(out var x)) x = new Scratch(w, outputs);
                var n = Math.Min(block, order.Length - part * block);
                for (var k = 0; k < n; k++)
                {
                    var i = order[part * block + k];
                    var (board, hold, context) = states[i];
                    if (slots[board] >= known && (k == 0 || x.Boards[k - 1] != slots[board])) Activate(board, worker.Rows);
                    (x.Boards[k], x.Holds[k], x.Contexts[k]) = (slots[board], (byte)hold, context);
                    if (looks.Length == 0) continue;
                    x.Looks[k] = k;
                    var to = x.Look.AsSpan(k * w, w);
                    if (looks[i].At < PlainLooks) _plainLooks.AsSpan(looks[i].At * w, w).CopyTo(to);
                    else _model.LookActivation(looks[i].At - PlainLooks, false, looks[i].Result, to);
                }
                _model.EvaluateBlock(act, contextAct, x.Look, x.Boards, x.Holds, x.Contexts, x.Looks, n, x.Values, int8);
                for (var k = 0; k < n; k++) x.Values.AsSpan(k * outputs, outputs).CopyTo(values.AsSpan((first + order[part * block + k]) * outputs));
                _scratch.Add(x);
            });

            void Activate(int board, ushort[] rows)
            {
                var at = slots[board];
                boards[board].Rows(rows);
                Span<int> count = stackalloc int[8];
                Session.Unpack(spins[board], count);
                var f = features.AsSpan(at * nf, nf);
                _model.EncodeBoard(rows, count, f);
                var p = parents[board] < 0 ? -1 : slots[parents[board]];
                if (p >= 0 && p < known && p != at) _model.BoardActivation(f, features.AsSpan(p * nf, nf), act.AsSpan(p * w, w), act.AsSpan(at * w, w));
                else _model.BoardActivation(f, default, default, act.AsSpan(at * w, w)); // parent not ready yet
            }
        }

        /// <summary>
        /// Look-ahead input of every state (empty without that input): a row of _plainLooks, or PlainLooks + d with a result. The search
        /// depends on the board, the hold and the pieces before the second T only, so bag hypotheses and later pieces share it.
        /// </summary>
        private (int At, ContinuationLookAhead.Result Result)[] Looks(Session s, State[] states)
        {
            s.CountSpins(states, _model);
            if (!_model.HasLook) return [];
            var looks = new (int At, ContinuationLookAhead.Result Result)[states.Length];
            var keys = new LookKey[states.Length];
            var open = new List<LookKey>();
            for (var i = 0; i < looks.Length; i++)
            {
                var x = states[i];
                var c = s.Contexts[x.Context];
                var d = ContinuationLookAhead.SecondT(x.Hold, c.Q1, c.Q2, c.Q3, c.Q4, c.Q5);
                var slot = s.HasSlot(x.Board);
                if (slot || d is < 2 or > 4) { looks[i].At = (d - 1) * 2 + (slot ? 1 : 0); continue; }
                looks[i].At = PlainLooks + d;
                keys[i] = new LookKey(x.Board, x.Hold, d << 9 | c.Q1 | (d > 2 ? c.Q2 << 3 : 0) | (d > 3 ? c.Q3 << 6 : 0));
                if (s.LookResults.TryAdd(keys[i], default)) open.Add(keys[i]);
            }
            s.Search(open);
            for (var i = 0; i < looks.Length; i++) if (looks[i].At >= PlainLooks) looks[i].Result = s.LookResults[keys[i]];
            return looks;
        }

        private static void Grow(ref float[] a, int length, int keep)
        {
            if (a.Length >= length) return;
            var b = GC.AllocateUninitializedArray<float>(Math.Max(length, a.Length * 2));
            Array.Copy(a, b, keep);
            a = b;
        }
    }
}
