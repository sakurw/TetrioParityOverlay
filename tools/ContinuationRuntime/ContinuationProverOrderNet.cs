// Small row-pattern net that orders the moves of the prover (benchmarks/exact_fullboard/train_order.py, port of src/net.rs). It never
// changes a value: a bad net only makes the search slower. File: float32, little endian, 3.2 MB.
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace TetrioParity.ContinuationRuntime;

public sealed class ContinuationProverOrderNet
{
    public const string DefaultFileName = "prover-order.f32";
    internal const int Width = 32;
    private const int Hidden = 16, Patterns = 8 * 512, Rows = 20 * 1024, Contexts = 176;
    private readonly float[] _pattern, _row, _context, _bias, _w1, _b1, _w2, _b2; // _w1 [input, hidden]

    private ContinuationProverOrderNet(float[] f)
    {
        var at = 0;
        _pattern = Take(Patterns * Width);
        _row = Take(Rows * Width);
        _context = Take(Contexts * Width);
        _bias = Take(Width);
        var w = Take(Hidden * Width);
        _w1 = new float[w.Length];
        for (var i = 0; i < Hidden; i++) for (var j = 0; j < Width; j++) _w1[j * Hidden + i] = w[i * Width + j];
        _b1 = Take(Hidden);
        _w2 = Take(5 * Hidden);
        _b2 = Take(5);

        float[] Take(int n) => f[at..(at += n)];
    }

    private const int Length = (Patterns + Rows + Contexts + 1 + Hidden) * Width + Hidden + 5 * Hidden + 5;

    public static ContinuationProverOrderNet Load(string path)
    {
        var raw = File.ReadAllBytes(path);
        if (raw.Length != Length * 4) throw new InvalidDataException($"{Path.GetFileName(path)}: {raw.Length} bytes, expected {Length * 4}");
        var f = MemoryMarshal.Cast<byte, float>(raw).ToArray();
        if (f.Any(v => !float.IsFinite(v))) throw new InvalidDataException($"{Path.GetFileName(path)}: not finite");
        return new ContinuationProverOrderNet(f);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Add(ref float to, float[] from, int index)
    {
        ref var f = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(from), index * Width);
        for (var i = 0; i < Width; i += 8)
            (Vector256.LoadUnsafe(ref Unsafe.Add(ref to, i)) + Vector256.LoadUnsafe(ref Unsafe.Add(ref f, i))).StoreUnsafe(ref Unsafe.Add(ref to, i));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Swap(ref float to, float[] from, int old, int now)
    {
        if (old == now) return;
        ref var o = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(from), old * Width);
        ref var n = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(from), now * Width);
        for (var i = 0; i < Width; i += 8)
            (Vector256.LoadUnsafe(ref Unsafe.Add(ref to, i)) + (Vector256.LoadUnsafe(ref Unsafe.Add(ref n, i)) - Vector256.LoadUnsafe(ref Unsafe.Add(ref o, i))))
                .StoreUnsafe(ref Unsafe.Add(ref to, i));
    }

    /// <summary>Column with the floor as bit 0.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Column(ref ProverBoard b, int x) => ProverBoard.At(ref b, x) << 1 | 1;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Pattern(ref ProverBoard b, int x, int y) =>
        x * 512 + (int)((Column(ref b, x) >> y & 7) | (Column(ref b, x + 1) >> y & 7) << 3 | (Column(ref b, x + 2) >> y & 7) << 6);

    private static int Row(ref ProverBoard b, int y)
    {
        uint r = 0;
        for (var x = 0; x < 10; x++) r |= (ProverBoard.At(ref b, x) >> y & 1) << x;
        return y * 1024 + (int)r;
    }

    /// <summary>Board part of the first layer. Empty patterns and rows add nothing.</summary>
    internal void Board(ref ProverBoard b, Span<float> to)
    {
        _bias.CopyTo(to);
        ref var a = ref MemoryMarshal.GetReference(to);
        var top = ProverBoard.Top(b);
        for (var y = 0; y < Math.Min(top + 1, 21); y++)
            for (var x = 0; x < 8; x++)
            {
                var p = Pattern(ref b, x, y);
                if (p != x * 512) Add(ref a, _pattern, p);
            }
        for (var y = 0; y < top; y++)
        {
            var r = Row(ref b, y);
            if (r != y * 1024) Add(ref a, _row, r);
        }
    }

    /// <summary>Same as Board(now), from the sum of a board that differs in a few cells.</summary>
    internal void BoardFrom(ref ProverBoard old, ReadOnlySpan<float> sum, ref ProverBoard now, Span<float> to)
    {
        sum[..Width].CopyTo(to);
        ref var a = ref MemoryMarshal.GetReference(to);
        uint rows = 0;
        for (var x = 0; x < 8; x++)
        {
            uint z = 0;
            for (var i = x; i < x + 3; i++) z |= ProverBoard.At(ref old, i) ^ ProverBoard.At(ref now, i);
            rows |= z;
            z <<= 1;
            for (var m = z | z >> 1 | z >> 2; m != 0; m &= m - 1)
            {
                var y = BitOperations.TrailingZeroCount(m);
                Swap(ref a, _pattern, Pattern(ref old, x, y), Pattern(ref now, x, y));
            }
        }
        for (; rows != 0; rows &= rows - 1)
        {
            var y = BitOperations.TrailingZeroCount(rows);
            Swap(ref a, _row, Row(ref old, y), Row(ref now, y));
        }
    }

    /// <summary>Hold, visible pieces after the move (4 bits each), bag set after them (only used when 5 pieces are visible).</summary>
    internal void Context(int hold, uint w, int length, int bag, Span<float> to)
    {
        to.Clear();
        ref var a = ref MemoryMarshal.GetReference(to);
        Add(ref a, _context, hold & 7);
        Add(ref a, _context, 8 + (length >= 5 ? bag : 0));
        for (var i = 0; i < 5; i++) Add(ref a, _context, 136 + i * 8 + (i < length ? (int)(w >> 4 * i & 7) : 7));
    }

    /// <summary>Logits of layer n (n = 1..5) for one context: boards = sums of Board, one after the other.</summary>
    internal void Scores(ReadOnlySpan<float> boards, ReadOnlySpan<float> context, int n, Span<float> to)
    {
        if (boards.Length < to.Length * Width || context.Length < Width) throw new ArgumentException("size");
        ref var board = ref MemoryMarshal.GetReference(boards);
        ref var c = ref MemoryMarshal.GetReference(context);
        ref var w1 = ref MemoryMarshal.GetArrayDataReference(_w1);
        ref var b1 = ref MemoryMarshal.GetArrayDataReference(_b1);
        ref var w2 = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(_w2), (n - 1) * Hidden);
        var (v0, v1) = (Vector256.LoadUnsafe(ref w2), Vector256.LoadUnsafe(ref Unsafe.Add(ref w2, 8)));
        Span<float> input = stackalloc float[Width];
        ref var x = ref MemoryMarshal.GetReference(input);
        for (var i = 0; i < to.Length; i++, board = ref Unsafe.Add(ref board, Width))
        {
            for (var j = 0; j < Width; j += 8)
                Vector256.Max(Vector256.LoadUnsafe(ref Unsafe.Add(ref board, j)) + Vector256.LoadUnsafe(ref Unsafe.Add(ref c, j)), Vector256<float>.Zero)
                    .StoreUnsafe(ref Unsafe.Add(ref x, j));
            var (h0, h1) = (Vector256.LoadUnsafe(ref b1), Vector256.LoadUnsafe(ref Unsafe.Add(ref b1, 8)));
            ref var w = ref w1;
            for (var j = 0; j < Width; j++, w = ref Unsafe.Add(ref w, Hidden)) // no branch on zero inputs: it is not predictable
            {
                var v = Vector256.Create(Unsafe.Add(ref x, j));
                h0 = Vector256.MultiplyAddEstimate(v, Vector256.LoadUnsafe(ref w), h0);
                h1 = Vector256.MultiplyAddEstimate(v, Vector256.LoadUnsafe(ref Unsafe.Add(ref w, 8)), h1);
            }
            var sum = Vector256.MultiplyAddEstimate(Vector256.Max(h0, Vector256<float>.Zero), v0, Vector256.Max(h1, Vector256<float>.Zero) * v1);
            to[i] = _b2[n - 1] + Vector256.Sum(sum);
        }
    }
}
