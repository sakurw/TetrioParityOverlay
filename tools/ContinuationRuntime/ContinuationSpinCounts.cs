// Moves with their T-spin kind, and the T-spins of a board counted by kind and height (the "T24" inputs), on the column planes of
// ProverMoves. Same moves as ContinuationMoveGenerator with the TETR.IO I kicks, in another order, about ten times as fast.
using System.Numerics;
using System.Runtime.Intrinsics.X86;

namespace TetrioParity.ContinuationRuntime;

internal sealed partial class ProverMoves
{
    private readonly List<(ProverBoard After, int Code)> _found = [];
    private readonly ProverBoards _placed = new();

    /// <summary>
    /// The T moves of ContinuationMoveGenerator, counted: count[kind - 1] (mini, full single / double / triple) and
    /// count[4 + highest row of the piece / 5]. A move is counted once per (board after it, kind, highest row).
    /// </summary>
    public void CountSpins(ref ProverBoard b, Span<int> count)
    {
        count.Clear();
        FindSpins(ref b);
        foreach (var (_, code) in _found)
        {
            count[(code >> 8) - 1]++;
            count[4 + (code & 255) / 5]++;
        }
    }

    /// <summary>Appends the moves of piece p on a board without full rows.</summary>
    public void Moves(ref ProverBoard b, int p, List<ContinuationMove> to)
    {
        if (p == T)
        {
            FindSpins(ref b);
            foreach (var (after, code) in _found) to.Add(new ContinuationMove(Key(after), true, (byte)(code >> 8), (sbyte)(code & 255)));
            return;
        }
        _placed.Count = 0;
        Expand(ref b, p, _placed);
        for (var i = 0; i < _placed.Count; i++) to.Add(new ContinuationMove(Key(_placed.Items[i]), false, 0, -1)); // the highest row is not needed

        static ContinuationStateKey Key(in ProverBoard board)
        {
            Span<ushort> rows = stackalloc ushort[20];
            ProverBoard.ToRows(board, rows);
            return ContinuationStateKey.Make(rows, 0, 0);
        }
    }

    /// <summary>_found = distinct (board after the move, kind &lt;&lt; 8 | highest row of the piece).</summary>
    private void FindSpins(ref ProverBoard b)
    {
        _found.Clear();
        if (!HasSpin(ref b)) return;
        Span<uint> pre = stackalloc uint[11], suf = stackalloc uint[11];
        pre[0] = suf[10] = Full20;
        for (var c = 0; c < 10; c++) pre[c + 1] = pre[c] & b[c];
        for (var c = 9; c >= 0; c--) suf[c] = suf[c + 1] & b[c];
        for (var r = 0; r < 4; r++)
        {
            var s = T * 4 + r;
            var (lo, ylo, yhi) = (MinX[s], MinY[s], MaxY[s]);
            for (var c = 0; c + MaxX[s] - lo < 10; c++)
            {
                var x = c - lo + 4;
                for (var m = _turned[r * Nx + x] & _pose[r * Nx + x]; m != 0; m &= m - 1)
                {
                    var bit = BitOperations.TrailingZeroCount(m);
                    var y = B0 - bit;
                    var full = pre[10];
                    for (var dy = ylo; dy <= yhi; dy++)
                        full |= pre[c + RowMin[s * 4 + dy] - lo] & suf[c + RowMax[s * 4 + dy] - lo + 1] & 1u << (y + dy);
                    // corners as in SpinPoses; the walls and the floor count as filled
                    var (bl, br) = (~_free[x] >> bit & 1, ~_free[x + 2] >> bit & 1);
                    var (tl, tr) = ((~_free[x] << 2 | 3) >> bit & 1, (~_free[x + 2] << 2 | 3) >> bit & 1);
                    var front = r switch { 0 => tl & tr, 1 => tr & br, 2 => bl & br, _ => tl & bl };
                    var whole = bl + br + tl + tr >= 3 && (front != 0 || LastKick(r, x, bit));
                    var kind = whole ? 1 + Math.Min(BitOperations.PopCount(full), 3) : 1;
                    var o = b;
                    for (var i = s * 4; i < s * 4 + 4; i++) o[c - lo + CellX[i]] |= 1u << (y + CellY[i]);
                    for (var i = 0; i < 10; i++) o[i] = Bmi2.ParallelBitExtract(o[i], ~full);
                    var code = kind << 8 | y + yhi;
                    var known = false;
                    foreach (var (after, other) in _found) known |= other == code && ProverBoard.Same(after, o);
                    if (known) continue;
                    _found.Add((o, code));
                }
            }
        }
    }

    /// <summary>
    /// Does a reachable pose turn into (to, x, bit) with the kick that makes any T-spin a full one? That is the last-but-one test of a
    /// 180 turn and the last test of the others (the fifth, the direct one included), for the turns of UpgradeOffset.
    /// </summary>
    private bool LastKick(int to, int x, int bit)
    {
        for (var d = 1; d < 4; d++)
        {
            var from = (to - d) & 3;
            var kicks = Kicks[(T * 4 + from) * 3 + d - 1];
            if (kicks.Length < 5 || ContinuationMoveGenerator.UpgradeOffset(from, to) is not { } u) continue;
            var k = kicks[4];
            if (u.X != k.X || u.Y != k.Down - k.Up) continue;
            // the pose the turn starts from: x - k.X, y - k.Y; y grows towards lower bits
            var (sx, sb) = (x - k.X, bit + u.Y);
            if (sx < Xa || sx > Xb || sb is < 0 or > 63 || (_seen[from * Nx + sx] >> sb & 1) == 0) continue;
            var earlier = false;
            for (var a = 0; a < 4 && !earlier; a++)
            {
                var at = sb - (kicks[a].Down - kicks[a].Up);
                earlier = at is >= 0 and < 64 && (_legal[to * Nx + sx + kicks[a].X] >> at & 1) != 0;
            }
            if (!earlier) return true;
        }
        return false;
    }
}
