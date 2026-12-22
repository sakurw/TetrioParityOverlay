// First-layer sums and forward passes of one net during one ContinuationQueueRootSearch.Evaluate call. A search can use two nets (a
// small one that ranks, the large one that gives the value): boards, moves, T-spin counts and look-ahead results are shared.
using System.Runtime.InteropServices;

namespace TetrioParity.ContinuationRuntime;

public sealed partial class ContinuationQueueRootSearch
{
    /// <summary>Pieces: the queue before the second T, 3 bits each, and d above them. Later pieces and the bag do not matter.</summary>
    private readonly record struct LookKey(int Board, int Hold, int Pieces);

    private sealed class Runner(ContinuationQueueModel model)
    {
        private const int PlainLooks = 12; // look-ahead rows without a search: (d - 1) * 2 + slot
        private float[] _features = [], _boardAct = [], _contextAct = [], _lookAct = [];
        private int[] _slots = [];         // board -> row in _features and _boardAct, -1 = none
        private int _boards, _contexts;
        private readonly List<int> _new = [];
        private readonly Dictionary<LookKey, int> _looks = [];

        public ContinuationQueueModel Model => model;

        public void Reset()
        {
            _slots.AsSpan().Fill(-1);
            (_boards, _contexts) = (0, 0);
            _looks.Clear();
        }

        /// <summary>[states, outputs], raw net values. A row does not depend on the other rows.</summary>
        public float[] Evaluate(Session s, List<State> states)
        {
            Activate(s, states);
            var looks = Looks(s, states);
            var (boards, holds, contexts, look) = (new int[states.Count], new byte[states.Count], new int[states.Count], new int[states.Count]);
            // The bag hypotheses ask for the same boards with other bags and queues. The int8 layers skip what is zero in a whole
            // group of rows, and rows of one board have more zeros in common, so int8 rows are sorted by board.
            var place = new int[boards.Length];
            for (var i = 0; i < place.Length; i++) place[i] = i;
            var int8 = s.Int8 && model.HasInt8;
            if (int8)
                Array.Sort(Array.ConvertAll(place, i => (long)states[i].Board << 32 | (long)states[i].Hold << 28 | (long)states[i].Context), place);
            for (var i = 0; i < place.Length; i++)
            {
                var x = states[place[i]];
                (boards[i], holds[i], contexts[i]) = (_slots[x.Board], (byte)x.Hold, x.Context);
                if (looks.Length > 0) look[i] = looks[place[i]];
            }
            var outputs = model.Outputs;
            var sorted = new float[boards.Length * outputs];
            model.Evaluate(_boardAct, _contextAct, _lookAct, boards, holds, contexts, look, boards.Length, sorted, int8, s.Threads, s.Token);
            var v = new float[sorted.Length];
            for (var i = 0; i < place.Length; i++) sorted.AsSpan(i * outputs, outputs).CopyTo(v.AsSpan(place[i] * outputs));
            return v;
        }

        /// <summary>First-layer sums of the boards and contexts that are new. A board whose parent is known only adds what changed.</summary>
        private void Activate(Session s, List<State> states)
        {
            var (w, nf) = (model.Width, model.BoardFeatures);
            if (_slots.Length < s.Boards.Count)
            {
                var old = _slots.Length;
                Array.Resize(ref _slots, Math.Max(s.Boards.Count, 2 * old));
                _slots.AsSpan(old).Fill(-1);
            }
            var from = _boards;
            _new.Clear();
            void Need(int board)
            {
                if (_slots[board] >= 0) return;
                _slots[board] = _boards++;
                _new.Add(board);
            }
            if (from == 0) Need(0); // the root: parent of the first children
            foreach (var x in states) Need(x.Board);
            Grow(ref _features, _boards * nf, from * nf);
            Grow(ref _boardAct, _boards * w, from * w);
            s.GrowSpins();
            var (features, act, slots, open) = (_features, _boardAct, _slots, _new);
            Parallel.For(0, (open.Count + 15) / 16, ContinuationThreads.Options(s.Threads, CancellationToken.None),
                () => new ushort[ContinuationValueConstants.RowCount], (c, _, rows) =>
                {
                    for (var i = c * 16; i < Math.Min(open.Count, (c + 1) * 16); i++)
                    {
                        var (board, at) = (open[i], from + i);
                        s.Boards[board].Rows(rows);
                        var spins = s.Spins.AsSpan(board * 8, 8);
                        if (model.HasSpinCounts && !s.SpinsKnown[board])
                        {
                            model.CountSpins(rows, spins);
                            s.SpinsKnown[board] = true;
                        }
                        var f = features.AsSpan(at * nf, nf);
                        model.EncodeBoard(rows, spins, f);
                        var p = s.Parents[board] < 0 ? -1 : slots[s.Parents[board]];
                        if (p >= 0 && p < from) model.BoardActivation(f, features.AsSpan(p * nf, nf), act.AsSpan(p * w, w), act.AsSpan(at * w, w));
                        else model.BoardActivation(f, default, default, act.AsSpan(at * w, w)); // parent not ready yet
                    }
                    return rows;
                }, _ => { });
            Grow(ref _contextAct, s.Contexts.Count * w, _contexts * w);
            for (; _contexts < s.Contexts.Count; _contexts++)
            {
                var c = s.Contexts[_contexts];
                model.ContextActivation(c.G0, [c.Q1, c.Q2, c.Q3, c.Q4, c.Q5], _contextAct.AsSpan(_contexts * w, w));
            }
        }

        /// <summary>
        /// Row of _lookAct for every state (empty without that input). The search depends on the board, the hold and the pieces before
        /// the second T only, so bag hypotheses and later pieces share it.
        /// </summary>
        private int[] Looks(Session s, List<State> states)
        {
            if (!model.HasLook) return [];
            var w = model.Width;
            if (_lookAct.Length < PlainLooks * w)
            {
                _lookAct = new float[64 * w];
                for (var d = 1; d <= 6; d++) for (var slot = 0; slot < 2; slot++) // d = 2..4 without a slot: not used
                    model.LookActivation(d, slot == 1, default, _lookAct.AsSpan(((d - 1) * 2 + slot) * w, w));
            }
            var ids = new int[states.Count];
            var open = new List<LookKey>();
            var first = PlainLooks + _looks.Count;
            for (var i = 0; i < ids.Length; i++)
            {
                var x = states[i];
                var c = s.Contexts[x.Context];
                var d = ContinuationLookAhead.SecondT(x.Hold, c.Q1, c.Q2, c.Q3, c.Q4, c.Q5);
                var slot = s.HasSlot(x.Board);
                if (slot || d is < 2 or > 4) { ids[i] = (d - 1) * 2 + (slot ? 1 : 0); continue; }
                var key = new LookKey(x.Board, x.Hold, d << 9 | c.Q1 | (d > 2 ? c.Q2 << 3 : 0) | (d > 3 ? c.Q3 << 6 : 0));
                ref var id = ref CollectionsMarshal.GetValueRefOrAddDefault(_looks, key, out var exists);
                if (!exists) { id = PlainLooks + _looks.Count - 1; open.Add(key); }
                ids[i] = id;
            }
            if (open.Count == 0) return ids;
            s.Search(open);
            Grow(ref _lookAct, (first + open.Count) * w, first * w);
            for (var i = 0; i < open.Count; i++) model.LookActivation(open[i].Pieces >> 9, false, s.LookResults[open[i]], _lookAct.AsSpan((first + i) * w, w));
            return ids;
        }

        private static void Grow(ref float[] a, int length, int keep)
        {
            if (a.Length >= length) return;
            var b = new float[Math.Max(length, a.Length * 2)];
            Array.Copy(a, b, keep);
            a = b;
        }
    }
}
