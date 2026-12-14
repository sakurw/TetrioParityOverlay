// D1 runtime (docs/D1_INTEGRATION_SPEC_20261215.md): M5c value net, encoding "A", fp32 and int8.
// Port of tools/EdgeVerify/M5cRuntime.cs (Features, Mlp) and tools/EdgeVerify/M5cFast.cs (INet, MlpQ).
// The kernels, packing and summation order are unchanged so that the outputs are bit-identical with EdgeVerify.
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text.Json.Nodes;

namespace TetrioParity.ContinuationRuntime;

/// <summary>Shared constants of the M5c value net and its search (M5cRuntime: MAXN, HOLD_EMPTY, NF).</summary>
public static class ContinuationValueConstants
{
    /// <summary>Outputs P_1..P_5.</summary>
    public const int MaxN = 5;
    /// <summary>Piece indices 0..6 = I J L O S T Z.</summary>
    public const int PieceCount = 7;
    public const int TIndex = 5;
    /// <summary>Hold slot value for "empty".</summary>
    public const int HoldEmpty = 7;
    /// <summary>All seven pieces still in the bag (a new bag starts with the next draw).</summary>
    public const int FullBag = 127;
    /// <summary>Encoding "A" width: 10 + 9 + 10 + 90 + 20 + 8 + 7 + 1.</summary>
    public const int FeatureCount = 155;
    /// <summary>Rows 0..19 are playable; any cell at row index >= 20 is a dead end.</summary>
    public const int Ceiling = 20;
    /// <summary>Row array length used by the move generator (rows 20..39 are spawn space).</summary>
    public const int RowCount = 40;
    /// <summary>Rules id of the research nets trained before D0 (Core SrsPlusI with L->0 / L->2 swapped).</summary>
    public const string RulesIdAsTrainedM5c2 = "srsplus-allminiplus-ikick-core20261215";
    public const string RulesIdTetrioCorrected = "srsplus-allminiplus-ikick-tetrio";
}

public enum ContinuationNetPrecision
{
    /// <summary>fp32 when the bag remainder is unique, int8 when several bag hypotheses are averaged.</summary>
    Auto,
    Fp32,
    /// <summary>Falls back to fp32 when AVX-VNNI is not available.</summary>
    Int8,
}

/// <summary>Batched value net. One instance is NOT thread-safe (it owns scratch buffers): one caller at a time.</summary>
public interface IContinuationValueNet
{
    ContinuationNetPrecision Precision { get; }

    /// <summary>x: rows x FeatureCount (row-major); y: rows x MaxN sigmoid outputs. threads = max degree of parallelism.</summary>
    void Evaluate(float[] x, int rows, float[] y, int threads);
}

/// <summary>Encoding "A" (m5c_fullboard_fvi.feat_a + hold_bag). Port of M5cRuntime.Features, unchanged.</summary>
public static class ContinuationFeatureEncoder
{
    /// <summary>rows: row y bit x (y = 0 bottom), only rows 0..19 are read. hold 0..7, bag 1..127.</summary>
    public static void Encode(ReadOnlySpan<ushort> rows, int hold, int bag, Span<float> f)
    {
        const int nf = ContinuationValueConstants.FeatureCount;
        if (f.Length < nf) throw new ArgumentException("destination too short", nameof(f));
        Span<int> h = stackalloc int[10];
        Span<int> cnt = stackalloc int[10];
        for (var y = 0; y < 20; y++)
        {
            var r = rows[y];
            for (var x = 0; x < 10; x++)
                if ((r >> x & 1) != 0) { h[x] = y + 1; cnt[x]++; }
        }
        var mn = 20;
        for (var x = 0; x < 10; x++) mn = Math.Min(mn, h[x]);
        var o = 0;
        for (var x = 0; x < 10; x++) f[o++] = h[x] / 20f;
        for (var x = 0; x < 9; x++) f[o++] = (float)(h[x + 1] - h[x]) / 10f;
        for (var x = 0; x < 10; x++) f[o++] = (h[x] - cnt[x]) / 20f;
        for (var j = 0; j < 9; j++)
        {
            var y = mn - 1 + j;
            for (var x = 0; x < 10; x++)
                f[o++] = y < 0 ? 1f : y > 19 ? 0f : (rows[y] >> x & 1);
        }
        for (var i = 0; i < 20; i++) f[o++] = i == Math.Min(mn, 19) ? 1f : 0f;
        for (var i = 0; i < 8; i++) f[o++] = i == hold ? 1f : 0f;
        var pc = 0;
        for (var p = 0; p < 7; p++) { var b = bag >> p & 1; f[o++] = b; pc += b; }
        f[o++] = pc / 7f;
        if (o != nf) throw new InvalidOperationException("feature width");
    }
}

/// <summary>model.json next to the weights (spec section 6).</summary>
public sealed record ContinuationModelManifest(
    string ModelId,
    string RulesId,
    string Encoding,
    string Source,
    IReadOnlyList<ContinuationModelLayer> Layers);

public sealed record ContinuationModelLayer(int In, int Out, string Weight, string Bias, string? WeightSha256, string? BiasSha256);

/// <summary>
/// RulesIdForResearchManifest: the rules id assumed when only the research mlp.json is present (it carries none).
/// The m5c2 research nets were trained with the Core table of 2026-12-15.
/// </summary>
public sealed record ContinuationModelLoadOptions(
    bool VerifyHashes = true,
    bool BuildInt8 = true,
    string RulesIdForResearchManifest = ContinuationValueConstants.RulesIdAsTrainedM5c2);

/// <summary>Loaded weights: the fp32 net and, when AVX-VNNI is available, the int8 net built from it.</summary>
public sealed class ContinuationValueModel
{
    private ContinuationValueModel(ContinuationModelManifest manifest, Fp32ValueNet fp32, Int8ValueNet? int8)
    {
        Manifest = manifest;
        Fp32 = fp32;
        Int8 = int8;
    }

    public ContinuationModelManifest Manifest { get; }
    public string ModelId => Manifest.ModelId;
    public string RulesId => Manifest.RulesId;
    public IContinuationValueNet Fp32 { get; }
    public IContinuationValueNet? Int8 { get; }

    /// <summary>True when the directory has model.json (or mlp.json) and every layer file with the expected size.</summary>
    public static bool Exists(string directory)
    {
        try
        {
            var manifest = ReadManifest(directory, new ContinuationModelLoadOptions());
            foreach (var layer in manifest.Layers)
            {
                var w = new FileInfo(Path.Combine(directory, layer.Weight));
                var b = new FileInfo(Path.Combine(directory, layer.Bias));
                if (!w.Exists || !b.Exists || w.Length != (long)layer.In * layer.Out * 4 || b.Length != (long)layer.Out * 4) return false;
            }
            return true;
        }
        catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException or System.Text.Json.JsonException)
        {
            return false;
        }
    }

    /// <summary>
    /// Reads model.json (falls back to the research mlp.json, ModelId = directory name), checks sizes
    /// (in * out * 4 / out * 4 bytes), the layer chain (155 -> ... -> 5) and, optionally, SHA-256.
    /// Throws InvalidDataException with the file name on any mismatch.
    /// </summary>
    public static ContinuationValueModel Load(string directory, ContinuationModelLoadOptions? options = null)
    {
        options ??= new ContinuationModelLoadOptions();
        var manifest = ReadManifest(directory, options);
        var layers = new List<(int In, int Out, float[] Weight, float[] Bias)>();
        foreach (var layer in manifest.Layers)
        {
            var wPath = Path.Combine(directory, layer.Weight);
            var bPath = Path.Combine(directory, layer.Bias);
            if (!File.Exists(wPath)) throw new InvalidDataException($"missing weight file {layer.Weight}");
            if (!File.Exists(bPath)) throw new InvalidDataException($"missing bias file {layer.Bias}");
            var w = File.ReadAllBytes(wPath);
            var b = File.ReadAllBytes(bPath);
            if (w.Length != (long)layer.In * layer.Out * 4) throw new InvalidDataException($"{layer.Weight}: {w.Length} bytes, expected {(long)layer.In * layer.Out * 4}");
            if (b.Length != (long)layer.Out * 4) throw new InvalidDataException($"{layer.Bias}: {b.Length} bytes, expected {layer.Out * 4}");
            if (options.VerifyHashes)
            {
                CheckHash(layer.Weight, w, layer.WeightSha256);
                CheckHash(layer.Bias, b, layer.BiasSha256);
            }
            layers.Add((layer.In, layer.Out, MemoryMarshal.Cast<byte, float>(w).ToArray(), MemoryMarshal.Cast<byte, float>(b).ToArray()));
        }
        var fp32 = Fp32ValueNet.FromLayers(layers);
        var int8 = options.BuildInt8 && Int8ValueNet.IsSupported ? new Int8ValueNet(fp32) : null;
        return new ContinuationValueModel(manifest, fp32, int8);
    }

    /// <summary>Auto: fp32 for one bag hypothesis, int8 (if built) for several.</summary>
    public IContinuationValueNet Select(ContinuationNetPrecision requested, int bagHypotheses) => requested switch
    {
        ContinuationNetPrecision.Fp32 => Fp32,
        ContinuationNetPrecision.Int8 => Int8 ?? Fp32,
        _ => bagHypotheses > 1 && Int8 is not null ? Int8 : Fp32,
    };

    private static void CheckHash(string name, byte[] data, string? expected)
    {
        if (string.IsNullOrEmpty(expected)) return;
        var actual = Convert.ToHexString(SHA256.HashData(data));
        if (!string.Equals(actual, expected, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"{name}: SHA-256 {actual} does not match the manifest {expected}");
    }

    private static ContinuationModelManifest ReadManifest(string directory, ContinuationModelLoadOptions options)
    {
        var modelPath = Path.Combine(directory, "model.json");
        var mlpPath = Path.Combine(directory, "mlp.json");
        JsonNode meta;
        string modelId, rulesId, encoding, source;
        if (File.Exists(modelPath))
        {
            meta = JsonNode.Parse(File.ReadAllText(modelPath)) ?? throw new InvalidDataException("model.json: empty");
            modelId = (string?)meta["modelId"] ?? throw new InvalidDataException("model.json: modelId missing");
            rulesId = (string?)meta["rulesId"] ?? throw new InvalidDataException("model.json: rulesId missing");
            encoding = (string?)meta["encoding"] ?? "A155";
            source = (string?)meta["source"] ?? "";
        }
        else if (File.Exists(mlpPath))
        {
            meta = JsonNode.Parse(File.ReadAllText(mlpPath)) ?? throw new InvalidDataException("mlp.json: empty");
            modelId = new DirectoryInfo(directory).Name;
            rulesId = options.RulesIdForResearchManifest;
            encoding = "A155";
            source = (string?)meta["source"] ?? "";
        }
        else
        {
            throw new InvalidDataException($"neither model.json nor mlp.json in {directory}");
        }
        if (encoding != "A155") throw new InvalidDataException($"unsupported encoding {encoding}");
        var arr = meta["layers"]?.AsArray() ?? throw new InvalidDataException("layers missing");
        var layers = new List<ContinuationModelLayer>();
        foreach (var l in arr)
        {
            if (l is null) throw new InvalidDataException("null layer");
            layers.Add(new ContinuationModelLayer(
                (int)l["in"]!, (int)l["out"]!, (string)l["weight"]!, (string)l["bias"]!,
                (string?)l["weightSha256"], (string?)l["biasSha256"]));
        }
        if (layers.Count < 2) throw new InvalidDataException("fewer than 2 layers");
        if (layers[0].In != ContinuationValueConstants.FeatureCount) throw new InvalidDataException($"layer 0 input {layers[0].In}, expected {ContinuationValueConstants.FeatureCount}");
        if (layers[^1].Out != ContinuationValueConstants.MaxN) throw new InvalidDataException($"last layer output {layers[^1].Out}, expected {ContinuationValueConstants.MaxN}");
        for (var i = 1; i < layers.Count; i++)
            if (layers[i].In != layers[i - 1].Out) throw new InvalidDataException($"layer {i} input {layers[i].In} != layer {i - 1} output {layers[i - 1].Out}");
        return new ContinuationModelManifest(modelId, rulesId, encoding, source, layers);
    }
}

/// <summary>fp32 MLP, AVX2/FMA micro-kernel 6 rows x 16 outputs. Port of M5cRuntime.Mlp (M5C_KB switch dropped).</summary>
internal sealed class Fp32ValueNet : IContinuationValueNet
{
    internal const int RT = 6, OB = 16, ROW_CHUNK = 240, OB_GROUP = 8;
    private const int NF = ContinuationValueConstants.FeatureCount, MAXN = ContinuationValueConstants.MaxN;
    // Packed[l][(ob * fin + i) * 16 + j] = W[ob * 16 + j, i]; bias padded to a multiple of 16.
    internal int[] In = [], Out = [], OutPad = [];
    internal float[][] Packed = [], Bias = [];
    private float[] _bufA = [], _bufB = [];

    public ContinuationNetPrecision Precision => ContinuationNetPrecision.Fp32;

    internal static Fp32ValueNet FromLayers(IReadOnlyList<(int In, int Out, float[] Weight, float[] Bias)> layers)
    {
        var m = new Fp32ValueNet
        {
            In = new int[layers.Count], Out = new int[layers.Count], OutPad = new int[layers.Count],
            Packed = new float[layers.Count][], Bias = new float[layers.Count][],
        };
        for (var l = 0; l < layers.Count; l++)
        {
            var (fin, fout, wf, bf) = layers[l];
            if (wf.Length != fin * fout || bf.Length != fout) throw new InvalidDataException($"layer {l} size");
            var pad = (fout + OB - 1) / OB * OB;
            var pk = new float[pad * fin];
            for (var ob = 0; ob < pad / OB; ob++)
            for (var i = 0; i < fin; i++)
            for (var j = 0; j < OB; j++)
            {
                var o = ob * OB + j;
                pk[(ob * fin + i) * OB + j] = o < fout ? wf[o * fin + i] : 0f;
            }
            var bp = new float[pad];
            bf.CopyTo(bp, 0);
            m.In[l] = fin; m.Out[l] = fout; m.OutPad[l] = pad; m.Packed[l] = pk; m.Bias[l] = bp;
            if (l == 0 ? fin != NF : fin != m.OutPad[l - 1]) throw new InvalidDataException($"layer {l} input width");
        }
        if (m.Out[^1] != MAXN) throw new InvalidDataException("output width");
        return m;
    }

    public void Evaluate(float[] x, int rows, float[] y, int threads)
    {
        var rp = (rows + RT - 1) / RT * RT;
        var width = Math.Max(NF, OutPad.Max());
        if (_bufA.Length < rp * width) { _bufA = new float[rp * width]; _bufB = new float[rp * width]; }
        Array.Clear(_bufA, 0, rp * NF);
        Array.Copy(x, _bufA, rows * NF);
        var inStride = NF;
        var cur = _bufA;
        var nxt = _bufB;
        for (var l = 0; l < In.Length; l++)
        {
            var relu = l < In.Length - 1;
            var nob = OutPad[l] / OB;
            var nrc = (rp + ROW_CHUNK - 1) / ROW_CHUNK;
            var nog = (nob + OB_GROUP - 1) / OB_GROUP;
            var items = nrc * nog;
            var (src, dst, li, stride) = (cur, nxt, l, inStride);
            void Item(int it)
            {
                var rc = it / nog;
                var og = it % nog;
                Kernel(li, src, stride, dst, OutPad[li], rc * ROW_CHUNK, Math.Min(rp, (rc + 1) * ROW_CHUNK),
                    og * OB_GROUP, Math.Min(nob, (og + 1) * OB_GROUP), relu);
            }
            if (threads > 1 && items > 1)
                Parallel.For(0, items, new ParallelOptions { MaxDegreeOfParallelism = threads }, Item);
            else
                for (var it = 0; it < items; it++) Item(it);
            inStride = OutPad[l];
            (cur, nxt) = (nxt, cur);
        }
        for (var r = 0; r < rows; r++)
        for (var n = 0; n < MAXN; n++)
            y[r * MAXN + n] = 1f / (1f + MathF.Exp(-cur[r * inStride + n]));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Mad(Vector256<float> a, Vector256<float> b, Vector256<float> c) =>
        Fma.IsSupported ? Fma.MultiplyAdd(a, b, c) : a * b + c;

    /// <summary>One layer on rows [r0, r1), output blocks [ob0, ob1). Used by Int8ValueNet for the first and last layer.</summary>
    internal void Kernel(int l, float[] src, int srcStride, float[] dst, int dstStride, int r0, int r1, int ob0, int ob1, bool relu)
    {
        var fin = In[l];
        ref var w = ref MemoryMarshal.GetArrayDataReference(Packed[l]);
        ref var xs = ref MemoryMarshal.GetArrayDataReference(src);
        ref var ys = ref MemoryMarshal.GetArrayDataReference(dst);
        for (var ob = ob0; ob < ob1; ob++)
        {
            var b0 = Vector256.Create(Bias[l], ob * OB);
            var b1 = Vector256.Create(Bias[l], ob * OB + 8);
            ref var wb = ref Unsafe.Add(ref w, ob * fin * OB);
            for (var r = r0; r < r1; r += RT)
            {
                Vector256<float> a00 = b0, a01 = b1, a10 = b0, a11 = b1, a20 = b0, a21 = b1,
                    a30 = b0, a31 = b1, a40 = b0, a41 = b1, a50 = b0, a51 = b1;
                var o = (nuint)(r * dstStride + ob * OB);
                var ds = (nuint)dstStride;
                ref var x0 = ref Unsafe.Add(ref xs, r * srcStride);
                for (var i = 0; i < fin; i++)
                {
                    var w0 = Vector256.LoadUnsafe(ref wb, (nuint)(i * OB));
                    var w1 = Vector256.LoadUnsafe(ref wb, (nuint)(i * OB + 8));
                    var v = Vector256.Create(Unsafe.Add(ref x0, i));
                    a00 = Mad(w0, v, a00); a01 = Mad(w1, v, a01);
                    v = Vector256.Create(Unsafe.Add(ref x0, srcStride + i));
                    a10 = Mad(w0, v, a10); a11 = Mad(w1, v, a11);
                    v = Vector256.Create(Unsafe.Add(ref x0, 2 * srcStride + i));
                    a20 = Mad(w0, v, a20); a21 = Mad(w1, v, a21);
                    v = Vector256.Create(Unsafe.Add(ref x0, 3 * srcStride + i));
                    a30 = Mad(w0, v, a30); a31 = Mad(w1, v, a31);
                    v = Vector256.Create(Unsafe.Add(ref x0, 4 * srcStride + i));
                    a40 = Mad(w0, v, a40); a41 = Mad(w1, v, a41);
                    v = Vector256.Create(Unsafe.Add(ref x0, 5 * srcStride + i));
                    a50 = Mad(w0, v, a50); a51 = Mad(w1, v, a51);
                }
                if (relu)
                {
                    var z = Vector256<float>.Zero;
                    a00 = Vector256.Max(a00, z); a01 = Vector256.Max(a01, z); a10 = Vector256.Max(a10, z); a11 = Vector256.Max(a11, z);
                    a20 = Vector256.Max(a20, z); a21 = Vector256.Max(a21, z); a30 = Vector256.Max(a30, z); a31 = Vector256.Max(a31, z);
                    a40 = Vector256.Max(a40, z); a41 = Vector256.Max(a41, z); a50 = Vector256.Max(a50, z); a51 = Vector256.Max(a51, z);
                }
                a00.StoreUnsafe(ref ys, o); a01.StoreUnsafe(ref ys, o + 8);
                a10.StoreUnsafe(ref ys, o + ds); a11.StoreUnsafe(ref ys, o + ds + 8);
                a20.StoreUnsafe(ref ys, o + 2 * ds); a21.StoreUnsafe(ref ys, o + 2 * ds + 8);
                a30.StoreUnsafe(ref ys, o + 3 * ds); a31.StoreUnsafe(ref ys, o + 3 * ds + 8);
                a40.StoreUnsafe(ref ys, o + 4 * ds); a41.StoreUnsafe(ref ys, o + 4 * ds + 8);
                a50.StoreUnsafe(ref ys, o + 5 * ds); a51.StoreUnsafe(ref ys, o + 5 * ds + 8);
            }
        }
    }
}

/// <summary>
/// int8 net: hidden layers with AVX-VNNI (u8 activations scaled per row, s8 weights scaled per output),
/// first and last layer in fp32. Port of M5cFast.MlpQ (M5C_QLAYERS switch dropped: all hidden layers are int8).
/// </summary>
internal sealed class Int8ValueNet : IContinuationValueNet
{
    private const int RT = 6, OB = 16, ROW_CHUNK = 240, OB_GROUP = 8;
    private const int NF = ContinuationValueConstants.FeatureCount, MAXN = ContinuationValueConstants.MaxN;
    private readonly Fp32ValueNet _f;
    private readonly sbyte[][] _qw;
    private readonly float[][] _sw;
    private float[] _bufX = [], _bufF = [], _bufG = [], _sa = [];
    private byte[] _bufQ = [];

    internal Int8ValueNet(Fp32ValueNet source)
    {
        if (!IsSupported) throw new PlatformNotSupportedException("AVX-VNNI");
        _f = source;
        var L = _f.In.Length;
        _qw = new sbyte[L][];
        _sw = new float[L][];
        for (var l = 1; l < L - 1; l++)
        {
            int fin = _f.In[l], pad = _f.OutPad[l];
            if (fin % 4 != 0) throw new InvalidDataException("fin % 4");
            var pk = _f.Packed[l];
            var q = new sbyte[pad * fin];
            var s = new float[pad];
            for (var o = 0; o < pad; o++)
            {
                int ob = o / OB, j = o % OB;
                var mx = 0f;
                for (var i = 0; i < fin; i++) mx = Math.Max(mx, Math.Abs(pk[(ob * fin + i) * OB + j]));
                var sc = mx > 0 ? mx / 127f : 1f;
                s[o] = sc;
                for (var i = 0; i < fin; i++)
                {
                    var v = (int)MathF.Round(pk[(ob * fin + i) * OB + j] / sc);
                    q[((ob * (fin / 4) + i / 4) * OB + j) * 4 + i % 4] = (sbyte)Math.Clamp(v, -127, 127);
                }
            }
            _qw[l] = q;
            _sw[l] = s;
        }
    }

    public static bool IsSupported => AvxVnni.IsSupported;

    public ContinuationNetPrecision Precision => ContinuationNetPrecision.Int8;

    private static void Items(int rp, int nob, int threads, Action<int, int, int, int> body)
    {
        var nrc = (rp + ROW_CHUNK - 1) / ROW_CHUNK;
        var nog = (nob + OB_GROUP - 1) / OB_GROUP;
        var items = nrc * nog;
        void Item(int it)
        {
            int rc = it / nog, og = it % nog;
            body(rc * ROW_CHUNK, Math.Min(rp, (rc + 1) * ROW_CHUNK), og * OB_GROUP, Math.Min(nob, (og + 1) * OB_GROUP));
        }
        if (threads > 1 && items > 1) Parallel.For(0, items, new ParallelOptions { MaxDegreeOfParallelism = threads }, Item);
        else for (var it = 0; it < items; it++) Item(it);
    }

    public void Evaluate(float[] x, int rows, float[] y, int threads)
    {
        var f = _f;
        var L = f.In.Length;
        var rp = (rows + RT - 1) / RT * RT;
        var width = f.OutPad.Max();
        if (_bufF.Length < rp * width)
        {
            _bufF = new float[rp * width]; _bufG = new float[rp * width]; _bufQ = new byte[rp * width]; _sa = new float[rp];
            _bufX = new float[rp * NF];
        }
        var bufX = _bufX;
        var bufF = _bufF;
        var bufG = _bufG;
        var bufQ = _bufQ;
        var sa = _sa;
        Array.Clear(bufX, 0, rp * NF);
        Array.Copy(x, bufX, rows * NF);
        {
            var dst0 = bufF;
            Items(rp, f.OutPad[0] / OB, threads, (r0, r1, o0, o1) => f.Kernel(0, bufX, NF, dst0, f.OutPad[0], r0, r1, o0, o1, true));
        }
        var stride = f.OutPad[0];
        for (var l = 1; l < L - 1; l++)
        {
            var (st, li, srcF, dstG) = (stride, l, bufF, bufG);
            var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
            Parallel.For(0, (rp + 63) / 64, po, c =>
            {
                for (var r = c * 64; r < Math.Min(rp, (c + 1) * 64); r++) QuantRow(srcF.AsSpan(r * st, st), bufQ.AsSpan(r * st, st), out sa[r]);
            });
            Items(rp, f.OutPad[l] / OB, threads, (r0, r1, o0, o1) => KernelQ(li, bufQ, st, dstG, f.OutPad[li], r0, r1, o0, o1, sa));
            (bufF, bufG) = (bufG, bufF);
            stride = f.OutPad[l];
        }
        var lastStride = stride;
        {
            var (srcF, dstG) = (bufF, bufG);
            Items(rp, f.OutPad[L - 1] / OB, threads, (r0, r1, o0, o1) => f.Kernel(L - 1, srcF, lastStride, dstG, f.OutPad[L - 1], r0, r1, o0, o1, false));
        }
        var os = f.OutPad[L - 1];
        for (var r = 0; r < rows; r++)
            for (var n = 0; n < MAXN; n++)
                y[r * MAXN + n] = 1f / (1f + MathF.Exp(-bufG[r * os + n]));
        _bufF = bufF;
        _bufG = bufG;
    }

    private static void QuantRow(Span<float> a, Span<byte> q, out float scale)
    {
        var mx = Vector256<float>.Zero;
        var vs = MemoryMarshal.Cast<float, Vector256<float>>(a);
        foreach (var v in vs) mx = Vector256.Max(mx, v);
        var m = 0f;
        for (var i = 0; i < 8; i++) m = Math.Max(m, mx.GetElement(i));
        for (var i = vs.Length * 8; i < a.Length; i++) m = Math.Max(m, a[i]);
        if (m <= 0) { scale = 0f; q.Clear(); return; }
        scale = m / 255f;
        var inv = Vector256.Create(255f / m);
        var half = Vector256.Create(0.5f);
        var i0 = 0;
        for (; i0 + 32 <= a.Length; i0 += 32)
        {
            var c0 = Vector256.ConvertToInt32(Vector256.LoadUnsafe(ref a[i0]) * inv + half);
            var c1 = Vector256.ConvertToInt32(Vector256.LoadUnsafe(ref a[i0 + 8]) * inv + half);
            var c2 = Vector256.ConvertToInt32(Vector256.LoadUnsafe(ref a[i0 + 16]) * inv + half);
            var c3 = Vector256.ConvertToInt32(Vector256.LoadUnsafe(ref a[i0 + 24]) * inv + half);
            var s01 = Vector256.Narrow(c0.AsUInt32(), c1.AsUInt32());
            var s23 = Vector256.Narrow(c2.AsUInt32(), c3.AsUInt32());
            Vector256.Narrow(s01, s23).StoreUnsafe(ref q[i0]);
        }
        for (; i0 < a.Length; i0++) q[i0] = (byte)Math.Min(255, (int)(a[i0] * (255f / m) + 0.5f));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void St(ref float ys, Vector256<int> p, Vector256<int> q, float scale, nuint off, Vector256<float> s0, Vector256<float> s1,
        Vector256<float> b0, Vector256<float> b1)
    {
        var sc = Vector256.Create(scale);
        Vector256.Max(Vector256.ConvertToSingle(p) * (s0 * sc) + b0, Vector256<float>.Zero).StoreUnsafe(ref ys, off);
        Vector256.Max(Vector256.ConvertToSingle(q) * (s1 * sc) + b1, Vector256<float>.Zero).StoreUnsafe(ref ys, off + 8);
    }

    private void KernelQ(int l, byte[] src, int srcStride, float[] dst, int dstStride, int r0, int r1, int ob0, int ob1, float[] sa)
    {
        var fin = _f.In[l];
        var k4n = fin / 4;
        ref var w = ref MemoryMarshal.GetArrayDataReference(_qw[l]);
        ref var xs = ref MemoryMarshal.GetArrayDataReference(src);
        ref var ys = ref MemoryMarshal.GetArrayDataReference(dst);
        for (var ob = ob0; ob < ob1; ob++)
        {
            var b0 = Vector256.Create(_f.Bias[l], ob * OB);
            var b1 = Vector256.Create(_f.Bias[l], ob * OB + 8);
            var s0 = Vector256.Create(_sw[l], ob * OB);
            var s1 = Vector256.Create(_sw[l], ob * OB + 8);
            ref var wb = ref Unsafe.Add(ref w, ob * k4n * OB * 4);
            for (var r = r0; r < r1; r += RT)
            {
                Vector256<int> a00 = default, a01 = default, a10 = default, a11 = default, a20 = default, a21 = default,
                    a30 = default, a31 = default, a40 = default, a41 = default, a50 = default, a51 = default;
                ref var x0 = ref Unsafe.Add(ref xs, r * srcStride);
                for (var i = 0; i < k4n; i++)
                {
                    var w0 = Vector256.LoadUnsafe(ref wb, (nuint)(i * 64));
                    var w1 = Vector256.LoadUnsafe(ref wb, (nuint)(i * 64 + 32));
                    var v = Vector256.Create(Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref x0, i * 4))).AsByte();
                    a00 = AvxVnni.MultiplyWideningAndAdd(a00, v, w0); a01 = AvxVnni.MultiplyWideningAndAdd(a01, v, w1);
                    v = Vector256.Create(Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref x0, srcStride + i * 4))).AsByte();
                    a10 = AvxVnni.MultiplyWideningAndAdd(a10, v, w0); a11 = AvxVnni.MultiplyWideningAndAdd(a11, v, w1);
                    v = Vector256.Create(Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref x0, 2 * srcStride + i * 4))).AsByte();
                    a20 = AvxVnni.MultiplyWideningAndAdd(a20, v, w0); a21 = AvxVnni.MultiplyWideningAndAdd(a21, v, w1);
                    v = Vector256.Create(Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref x0, 3 * srcStride + i * 4))).AsByte();
                    a30 = AvxVnni.MultiplyWideningAndAdd(a30, v, w0); a31 = AvxVnni.MultiplyWideningAndAdd(a31, v, w1);
                    v = Vector256.Create(Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref x0, 4 * srcStride + i * 4))).AsByte();
                    a40 = AvxVnni.MultiplyWideningAndAdd(a40, v, w0); a41 = AvxVnni.MultiplyWideningAndAdd(a41, v, w1);
                    v = Vector256.Create(Unsafe.ReadUnaligned<int>(ref Unsafe.Add(ref x0, 5 * srcStride + i * 4))).AsByte();
                    a50 = AvxVnni.MultiplyWideningAndAdd(a50, v, w0); a51 = AvxVnni.MultiplyWideningAndAdd(a51, v, w1);
                }
                var o = (nuint)(r * dstStride + ob * OB);
                var ds = (nuint)dstStride;
                St(ref ys, a00, a01, sa[r], o, s0, s1, b0, b1); St(ref ys, a10, a11, sa[r + 1], o + ds, s0, s1, b0, b1);
                St(ref ys, a20, a21, sa[r + 2], o + 2 * ds, s0, s1, b0, b1); St(ref ys, a30, a31, sa[r + 3], o + 3 * ds, s0, s1, b0, b1);
                St(ref ys, a40, a41, sa[r + 4], o + 4 * ds, s0, s1, b0, b1); St(ref ys, a50, a51, sa[r + 5], o + 5 * ds, s0, s1, b0, b1);
            }
        }
    }
}
