// Proofs of "value = 1" that look at a part of the queue only (benchmarks/exact_fullboard2, lazy-reveal proofs).
// A lazy position is (board, hold, n, first `length` pieces of the queue, bag set after them). Claim: P_n = 1 for every real position
// that extends it. A player who ignores a part of what is visible still plays by the rules, so the claim holds when
//   - the known pieces alone suffice (Visible), or
//   - some placement of the first piece leads to a lazy position (one piece shorter) for which it holds, or
//   - it holds after adding each piece that can come next.
// The third step is taken only when fewer than `ahead` pieces are known. The first pieces are then placed before anything unknown is
// looked at, and different orders of the same pieces end in the same lazy position. A failure proves nothing.
using System.Runtime.CompilerServices;

namespace TetrioParity.ContinuationRuntime;

internal sealed partial class ProverWorker
{
    private const int Empty = 6 * 4;

    /// <summary>
    /// Record: slot 0 = proven, slot k = budget + 1 of the failed attempts with ahead = k. Length 0: a fact about the board, the hold and
    /// the bag set for any queue. The tag differs from those of the other searches (bit 54).
    /// </summary>
    private static ProverKey LazyKey(ref ProverBoard b, int hold, int n, uint window, int length, int bag) =>
        ProverKey.Make(ref b, (uint)hold | (ulong)n << 4 | (ulong)(window + (length == 0 ? 0 : 0x111111u >> Empty - 4 * length)) << 7 | (ulong)bag << 31 | 1UL << 54);

    /// <summary>Bag set before `piece` was drawn, from the set after it.</summary>
    private static int BagBefore(int bag, int piece) => bag == ContinuationValueConstants.FullBag ? 1 << piece : bag | 1 << piece;

    /// <summary>Is the claim known for the position, or for its board with no queue at all?</summary>
    private bool LazyKnown(ref ProverBoard b, int hold, int n, uint window, int length, int bag)
    {
        if (_table.Find(LazyKey(ref b, hold, n, window, length, bag), out var known) && known.Lo(0) >= 1) return true;
        if (length == 0) return false;
        for (var i = length - 1; i >= 0; i--) bag = BagBefore(bag, (int)(window >> 4 * i & 7));
        return _table.Find(LazyKey(ref b, hold, n, 0, 0, bag), out known) && known.Lo(0) >= 1;
    }

    /// <summary>Tries to prove "P_n = 1 for any queue" for a board, a hold and the bag set of the next piece.</summary>
    public bool Lemma(ref ProverBoard b, int hold, int n, int bag, ReadOnlySpan<(int Ahead, int Budget)> stages, ProverStop stop)
    {
        Begin(stop);
        foreach (var (ahead, budget) in stages)
        {
            if (Lazy(ref b, hold, n, 0, 0, bag, ahead, budget, 0)) return true;
            if (_aborted) return false;
        }
        return false;
    }

    /// <summary>Adds a fact "P_n = 1 for any queue".</summary>
    public static void AddLemma(ProverTable table, ref ProverBoard b, int hold, int n, int bag) =>
        table.Put(LazyKey(ref b, hold, n, 0, 0, bag), 0, 1, 1, 0, 1 << 30);

    /// <summary>budget as in Prove. window: `length` known pieces, 4 bits each; bag: set after them.</summary>
    private bool Lazy(ref ProverBoard b, int hold, int n, uint window, int length, int bag, int ahead, int budget, int ply)
    {
        if (n == 0) return true;
        var key = LazyKey(ref b, hold, n, window, length, bag);
        if (_table.Find(key, out var known))
        {
            if (known.Lo(0) >= 1) return true;
            if (known.Tried(ahead) > budget) return false;
        }
        Tick();
        if (_aborted) return false;
        var before = Nodes;
        var r = LazyStep(ref b, hold, n, window, length, bag, ahead, budget, ply);
        if (_aborted && !r) return false;
        if (r) _table.Put(key, 0, 1, 1, 0, Nodes - before + 1);
        else _table.Put(key, ahead, 0, 1, budget + 1, Nodes - before + 1);
        return r;
    }

    private bool LazyStep(ref ProverBoard b, int hold, int n, uint window, int length, int bag, int ahead, int budget, int ply)
    {
        if (length > 0)
        {
            if (Visible(ref b, hold, n, window, length, bag, budget + VisibleBonus)) return true;
            // every chance is visible and was not enough (with this budget), or something is impossible
            if (_aborted || Due(window, length, hold, n) >= 0) return false;
            if (!Possible(ref b, hold, n, window, FirstChances(window, length, hold), 0)) return false;
        }
        else if (n == 1 && (hold & 7) != T && _moves.Wait(ref b, hold, 0, 0, bag, 1)) return true;

        if (length < ahead)
        {
            if (ProverBounds.Supply(ProverBounds.Room(ref b, false), hold, window, length, bag, n) < 1) return false;
            ref var killer = ref _killer[Math.Min(ply, 63)];
            var last = (int)killer;
            for (var i = 0; i < 8; i++)
            {
                var p = Reveal(i, last);
                if ((bag >> p & 1) == 0 || i > 0 && p == last) continue;
                if (Lazy(ref b, hold, n, window | (uint)p << 4 * length, length + 1, BagAfter(bag, p), ahead, budget, ply + 1)) continue;
                if (!_aborted) killer = (byte)p;
                return false;
            }
            return true;
        }

        var (from, count) = Moves(ref b, hold, n, window, length, bag, Full);
        var r = false;
        for (var i = 0; i < count && !r; i++)
        {
            ref var m = ref _stack[from + i];
            r = m.N == 0 || LazyKnown(ref m.Board, m.Hold, m.N, window >> 4, length - 1, bag);
        }
        for (var i = 0; i < Math.Min(count, budget + 1) && !r && !_aborted; i++)
        {
            var m = _stack[from + i];
            r = Lazy(ref m.Board, m.Hold, m.N, window >> 4, length - 1, bag, ahead, budget - i, ply + 1);
        }
        _top = from;
        return r;
    }
}
