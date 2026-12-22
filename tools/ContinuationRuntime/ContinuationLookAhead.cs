// The "D27" inputs of a queue-aware net (m6_common.look_feat): can a T slot exist before the second T has to be placed?
// A T may only be placed as a T-spin, so a second T without a slot ends the game. d = place of the second T in (hold, q1..q5);
// 1..5, 6 = none visible. For d = 2..4 on a board without a slot, all plays of the pieces before it are followed (at most
// MaxBoards boards per piece, evenly spaced in the order of the training code) until some board has a slot.
using System.Runtime.CompilerServices;

namespace TetrioParity.ContinuationRuntime;

/// <summary>One instance per thread.</summary>
internal sealed class ContinuationLookAhead
{
    public const int Features = 27;
    private const int MaxBoards = 48, T = ContinuationValueConstants.TIndex, Empty = ContinuationValueConstants.HoldEmpty;

    /// <summary>[hits]: log2(hits + 1) / 6 rounded to 16 bits as in training; more hits than the table count as its last entry.</summary>
    private static readonly float[] Log = Enumerable.Range(0, 8193).Select(n => ToBfloat16(MathF.Log2(n + 1) / 6)).ToArray();

    /// <summary>Place of the second T, from the hold (0..7, or 8 + piece) and the queue (7 = not visible).</summary>
    public static int SecondT(int hold, int q1, int q2, int q3, int q4, int q5)
    {
        var seen = (hold & 7) == T ? 1 : 0;
        if ((seen += q1 == T ? 1 : 0) == 2) return 1;
        if ((seen += q2 == T ? 1 : 0) == 2) return 2;
        if ((seen += q3 == T ? 1 : 0) == 2) return 3;
        if ((seen += q4 == T ? 1 : 0) == 2) return 4;
        return seen + (q5 == T ? 1 : 0) == 2 ? 5 : 6;
    }

    /// <summary>First: plays needed until a board has a slot - 1 (0..2), 3 = never. L0..L2: logarithm of the number of such boards.</summary>
    public readonly record struct Result(int First, float L0, float L1, float L2);

    private readonly ProverMoves _moves = new();
    private readonly ProverBoards _children = new();
    private readonly SpinFilter[] _filters = Enumerable.Range(0, MaxBoards).Select(_ => new SpinFilter()).ToArray();
    private readonly int[] _ends = new int[2 * MaxBoards]; // end of the children of every (kind of play, board)
    private ProverBoard[] _boards = new ProverBoard[MaxBoards], _next = new ProverBoard[MaxBoards];
    private int[] _holds = new int[MaxBoards], _nextHolds = new int[MaxBoards];

    /// <summary>board: without a T slot. pieces: q1..; d = 2..4.</summary>
    public Result Search(in ProverBoard board, int hold, ReadOnlySpan<int> pieces, int d)
    {
        Span<float> log = stackalloc float[3];
        log.Clear();
        var count = 1;
        _boards[0] = board;
        _holds[0] = hold;
        for (var k = 0; k <= d - 2 && count > 0; k++)
        {
            var current = pieces[k];
            _children.Count = 0;
            var last = k == d - 2; // only the number of boards with a slot matters: pieces that can not make one are not played
            // plays: the current piece on every board, then the held piece on every board; then the current piece into an empty hold
            for (var b = 0; b < count; b++)
            {
                var h = _holds[b];
                if (current != T || h < Empty && h != T) _moves.Filter(ref _boards[b], _filters[b]);
                if (current != T && (!last || _filters[b].Possible(current))) _moves.Expand(ref _boards[b], current, _children); // T: there is no slot
                _ends[b] = _children.Count;
            }
            var stores = 0;
            for (var b = 0; b < count; b++)
            {
                var h = _holds[b];
                if (h < Empty && h != current && h != T && (!last || _filters[b].Possible(h))) _moves.Expand(ref _boards[b], h, _children);
                _ends[count + b] = _children.Count;
                if (h == Empty) stores++;
            }
            var hits = 0;
            for (int i = 0, from = 0; i < _children.Count; i++)
            {
                while (_ends[from] <= i) from++;
                ref var child = ref _children.Items[i];
                if (_moves.HasSpin(ref child, _filters[from < count ? from : from - count])) hits++;
            }
            log[k] = Log[Math.Min(hits, Log.Length - 1)];
            if (hits > 0) return new Result(k, log[0], log[1], log[2]);
            if (last) break;

            var total = _children.Count + stores;
            var kept = 0;
            for (int i = 0, from = 0; i < _children.Count; i++)
            {
                while (_ends[from] <= i) from++;
                if (!Keep(i, total)) continue;
                _next[kept] = _children.Items[i];
                _nextHolds[kept++] = from >= count ? current : _holds[from] > Empty ? _holds[from] - ContinuationQueueModel.HoldLocked : _holds[from];
            }
            for (int b = 0, i = _children.Count; b < count; b++)
            {
                if (_holds[b] != Empty || !Keep(i++, total)) continue;
                _next[kept] = _boards[b];
                _nextHolds[kept++] = ContinuationQueueModel.HoldLocked + current;
            }
            (_boards, _next, _holds, _nextHolds, count) = (_next, _boards, _nextHolds, _holds, kept);
        }
        return new Result(3, log[0], log[1], log[2]);
    }

    /// <summary>MaxBoards of total, evenly spaced.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool Keep(int i, int total) => total <= MaxBoards || i == 0 || i * MaxBoards / total != (i - 1) * MaxBoards / total;

    /// <summary>Nearest bfloat16, ties to even.</summary>
    internal static float ToBfloat16(float v)
    {
        var u = BitConverter.SingleToUInt32Bits(v);
        return BitConverter.UInt32BitsToSingle((u + 0x7FFF + (u >> 16 & 1)) & 0xFFFF0000);
    }
}
