// Queue-aware value net A(board, hold, g0, q1..q5) (docs/M5E_NEXT_AWARE_20261214.md, benchmarks/m5e_next_aware.py and
// benchmarks/m6_common.py). g0 = 7-bag set q1 was drawn from. Weights: benchmarks/export_queue_net.py.
//
// The first layer is a sum of columns, so it is split into a board part (a child = its parent + the changed columns), one
// column per hold slot, and a bag + queue part shared by every state with the same queue. A row embedding is multiplied into
// the first layer once at load (one column per row and row pattern), so a child only pays for its changed rows. Only the 1024 x 1024 layers are
// matrix products; they run in small row blocks, one block per task. A row's result does not depend on its block or thread.
using System.Collections.Concurrent;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text.Json.Nodes;

namespace TetrioParity.ContinuationRuntime;

/// <summary>One group of outputs with its own T-spin condition: "any" = every T-spin, "tsd" = full double or triple.</summary>
public sealed record ContinuationHead(string Name, int Layers)
{
    /// <summary>kind: 0 no spin, 1 mini, 2 / 3 / 4 full single / double / triple.</summary>
    public bool Counts(int kind) => Name == "any" ? kind != 0 : kind >= 3;
}

/// <summary>
/// model.json of a queue-aware net. Encoding = feature layout id: "A155" (board, hold, bag) + optional "O200" (all 200
/// cells) + optional "L1" (hold lock, see HoldLocked) + "Q43" (five pieces, bag set after them) + optional "R{emb}" (row-pattern embeddings) + optional "T24" (counts of
/// the T-spins possible on the board now) + optional "D27" (can a T slot exist before the second T, see ContinuationLookAhead). OutputRule: "none" = sigmoid per output, "min" = running minimum, "prod" =
/// product of conditional probabilities; the last two give P_1 >= P_2 >= ... by construction. "evals41" = raw outputs of ContinuationMetrics.
/// </summary>
public sealed record ContinuationQueueManifest(
    string ModelId, string RulesId, string Encoding, string Arch, int Width, int Depth, IReadOnlyList<ContinuationHead> Heads,
    string OutputRule, string Source)
{
    /// <summary>Null (no "shownValue" in model.json): the search maximum is the value.</summary>
    public ContinuationShownValue? ShownValue { get; init; }
}

public sealed class ContinuationQueueModel
{
    internal const int A = ContinuationValueConstants.FeatureCount, BoardA = 139, QueueLength = 5, Q43 = 43, T24 = 24;
    internal const int Block = 24;
    /// <summary>
    /// hold = HoldLocked + piece: this piece was just stored from an empty hold, so the next piece must be placed. A net without
    /// the "L1" input sees it as a normal hold.
    /// </summary>
    internal const int HoldLocked = 8;
    /// <summary>Queue entry of a piece that is not visible: only for nets trained with hidden pieces.</summary>
    internal const int Hidden = 7;

    private readonly float[] _columns;          // input column i = _columns[i * Width .. (i + 1) * Width)
    private readonly float[] _inputBias, _holds; // _holds[hold * Width ..]: sum of the columns a hold value sets
    private readonly int _occAt, _queueAt, _extraAt; // _occAt -1 = absent; _extraAt = T-spin counts
    private readonly bool _tCounts;
    private readonly ContinuationMoveGenerator _moves; // only for the T-spin counts
    private readonly float[] _rowColumns = []; // [30 * 1024 columns]: rows 0..19, then the 10 rows from the lowest column - 1 on
    private const int RowPatterns = 30;
    private readonly int _lookAt = -1;         // first input column of the look-ahead, -1 = absent
    private readonly int _rowsAt, _tAt;        // place of the row patterns and the T-spin counts in the board part, -1 = absent
    private readonly QueueNetLayer[] _mid;
    private readonly QueueNetLayer _out;
    private readonly (float[] Scale, float[] Bias)[] _norm = [];
    private readonly bool _residual;
    private readonly ConcurrentBag<Scratch> _scratch = [];

    private sealed class Scratch(int width, int outputs)
    {
        public readonly float[] X = new float[Block * Math.Max(width, outputs)], Y = new float[Block * Math.Max(width, outputs)];
        public readonly byte[] Q = new byte[Block * width];
        public readonly int[] Groups = new int[Block / QueueNetLayer.Rows * (width / 4)];
        public readonly float[] Scale = new float[Block];
        public readonly int[] Index = new int[Block * width];
    }

    public ContinuationQueueManifest Manifest { get; }
    public string ModelId => Manifest.ModelId;
    public string RulesId => Manifest.RulesId;
    public int Width => Manifest.Width;
    public int Outputs { get; }
    public bool HasInt8 { get; }

    /// <summary>Width of the board part (cells, heights, row patterns, T-spin counts; no hold, bag or queue).</summary>
    internal int BoardFeatures { get; }

    private ContinuationQueueModel(ContinuationQueueManifest manifest, Dictionary<string, (int[] Shape, float[] Data)> t, bool int8)
    {
        Manifest = manifest;
        var w = manifest.Width;
        if (w < 16 || w % 16 != 0) throw new InvalidDataException($"width {w} is not a multiple of 16");
        if (manifest.Depth < 1) throw new InvalidDataException("depth");
        var raw = manifest.OutputRule == ContinuationMetrics.OutputRule;
        if (raw ? manifest.Heads is not [{ Name: ContinuationMetrics.OutputRule, Layers: ContinuationMetrics.Count }] : manifest.Heads.Count == 0 || manifest.Heads[0] is not { Name: "any", Layers: ContinuationValueConstants.MaxN })
            throw new InvalidDataException("the first head must be 'any' with 5 layers");
        foreach (var h in manifest.Heads)
            if (!raw && h.Name is not ("any" or "tsd") || h.Layers < 1) throw new InvalidDataException($"unknown head {h.Name}");
        Outputs = manifest.Heads.Sum(h => h.Layers);
        if (manifest.OutputRule is not ("none" or "min" or "prod" or ContinuationMetrics.OutputRule)) throw new InvalidDataException($"unknown output rule {manifest.OutputRule}");
        _moves = new ContinuationMoveGenerator(TableFor(manifest.RulesId));
        var (occ, holdLock, emb, tCounts, look) = ParseEncoding(manifest.Encoding);
        _occAt = occ ? A : -1;
        _queueAt = A + (occ ? 200 : 0) + (holdLock ? 1 : 0);
        _extraAt = _queueAt + Q43;
        _tCounts = tCounts;
        var inputs = _extraAt + 2 * emb + (tCounts ? T24 : 0) + (look ? ContinuationLookAhead.Features : 0);
        if (look) _lookAt = _extraAt + 2 * emb + T24;
        if (look && !ProverMoves.IsSupported) throw new PlatformNotSupportedException("the look-ahead inputs need AVX2 and BMI2");
        _fastSpins = ProverMoves.IsSupported;
        _rowsAt = emb > 0 ? BoardA + (occ ? 200 : 0) : -1;
        _tAt = BoardA + (occ ? 200 : 0) + (emb > 0 ? RowPatterns : 0);
        BoardFeatures = _tAt + (tCounts ? T24 : 0);
        _extraAt += 2 * emb; // from here on only the T-spin counts

        float[] Take(string name, params int[] shape)
        {
            if (!t.Remove(name, out var v)) throw new InvalidDataException($"tensor {name} missing");
            if (!v.Shape.SequenceEqual(shape)) throw new InvalidDataException($"tensor {name}: shape [{string.Join(",", v.Shape)}], expected [{string.Join(",", shape)}]");
            return v.Data;
        }

        var iw = Take("input.weight", w, inputs);
        _columns = new float[inputs * w];
        for (var o = 0; o < w; o++) for (var i = 0; i < inputs; i++) _columns[i * w + o] = iw[o * inputs + i];
        _inputBias = Take("input.bias", w);
        _holds = new float[(HoldLocked + 7) * w];
        for (var h = 0; h < HoldLocked + 7; h++)
            for (var o = 0; o < w; o++)
                _holds[h * w + o] = _columns[(BoardA + h % HoldLocked) * w + o] + (h >= HoldLocked && holdLock ? _columns[(_queueAt - 1) * w + o] : 0f);
        if (emb > 0)
        {
            var (abs, rel) = (Take("emb.abs", 20 * 1024, emb), Take("emb.rel", 10 * 1024, emb));
            _rowColumns = new float[RowPatterns * 1024 * w];
            Parallel.For(0, RowPatterns * 1024, new ParallelOptions { MaxDegreeOfParallelism = 4 }, k =>
            {
                var isAbs = k < 20 * 1024;
                var (e, from, column) = isAbs ? (abs, k * emb, _queueAt + Q43) : (rel, (k - 20 * 1024) * emb, _queueAt + Q43 + emb);
                for (var i = 0; i < emb; i++) Axpy(e[from + i], _columns.AsSpan((column + i) * w, w), _rowColumns.AsSpan(k * w, w));
            });
        }
        HasInt8 = int8 && AvxVnni.IsSupported;
        var mid = Enumerable.Range(0, manifest.Depth - 1).Select(k => (Weight: Take($"mid.{k}.weight", w, w), Bias: Take($"mid.{k}.bias", w))).ToArray();
        _mid = mid.Select(l => new QueueNetLayer(w, w, l.Weight, l.Bias, HasInt8)).ToArray();
        _out = new QueueNetLayer(w, Outputs, Take("out.weight", Outputs, w), Take("out.bias", Outputs), false);
        _residual = manifest.Arch switch
        {
            "mlp" => false,
            "res" or "row" => true,
            _ => throw new InvalidDataException($"unsupported arch {manifest.Arch}"),
        };
        if (manifest.Arch == "row" != emb > 0) throw new InvalidDataException("arch and encoding disagree about the row embeddings");
        if (_residual) _norm = Enumerable.Range(0, manifest.Depth).Select(k => (Take($"norm.{k}.weight", w), Take($"norm.{k}.bias", w))).ToArray();
        if (t.Count > 0) throw new InvalidDataException($"unused tensors: {string.Join(", ", t.Keys)}");
        if (!HasInt8) return;
        SortInputs();
        if (!_residual) SortUnits(mid);
    }

    /// <summary>
    /// Sorts the inputs of the int8 layers by how often they are used while the net plays 60 pieces for itself (fixed
    /// pieces, best net value). Only the speed depends on it, see QueueNetLayer.
    /// </summary>
    private void SortInputs()
    {
        const int pieces = 60;
        foreach (var l in _mid) l.StartCounting();
        var random = new Random(1);
        var stream = new List<int>();
        while (stream.Count < pieces + 14)
        {
            int[] bag = [0, 1, 2, 3, 4, 5, 6];
            random.Shuffle(bag);
            stream.AddRange(bag);
        }
        var context = new float[Width];
        var moves = new List<ContinuationMove>();
        var spins = new int[8];
        var rows = new ushort[ContinuationValueConstants.RowCount];
        var hold = stream[0];
        for (var at = 1; at <= pieces; at++)
        {
            var current = stream[at];
            moves.Clear();
            _moves.Generate(rows, current, moves);
            var kept = moves.Count; // the first ones keep the hold piece
            if (hold != current) _moves.Generate(rows, hold, moves);
            if (moves.Count == 0) { Array.Clear(rows); continue; }
            var n = moves.Count;
            var (boards, features) = (new float[n * Width], new float[BoardFeatures]);
            for (var i = 0; i < n; i++)
            {
                moves[i].After.Rows(rows);
                if (_tCounts) CountSpins(rows, spins);
                EncodeBoard(rows, spins, features);
                BoardActivation(features, default, default, boards.AsSpan(i * Width, Width));
            }
            var left = stream.Skip(at + 1).Take(7 - (at + 1) % 7).Aggregate(0, (g, p) => g | 1 << p); // rest of the bag of the next piece
            ContextActivation(left, CollectionsMarshal.AsSpan(stream).Slice(at + 1, QueueLength), context);
            var values = new float[n * Outputs];
            var (part, look) = (new float[Block * Outputs], new float[HasLook ? Width : 0]);
            for (var from = 0; from < n; from += Block)
            {
                var count = Math.Min(Block, n - from);
                EvaluateBlock(boards, context, look, Enumerable.Range(from, count).ToArray(), Enumerable.Range(from, count).Select(i => (byte)(i < kept ? hold : current)).ToArray(),
                    new int[count], new int[count], count, part, true);
                part.AsSpan(0, count * Outputs).CopyTo(values.AsSpan(from * Outputs));
            }
            var best = Enumerable.Range(0, n).MaxBy(i => values.AsSpan(i * Outputs, ContinuationValueConstants.MaxN).ToArray().Sum());
            moves[best].After.Rows(rows);
            if (best >= kept) hold = current;
        }
        foreach (var l in _mid) l.Reorder();
    }

    /// <summary>
    /// Puts the units themselves into the order SortInputs found, so that no row has to be rearranged before a layer. Only without the
    /// residual sums, which need the same order in every layer. The int8 sums stay the same.
    /// </summary>
    private void SortUnits((float[] Weight, float[] Bias)[] mid)
    {
        var w = Width;
        if (mid.Length == 0) return;
        var orders = _mid.Select(l => l.Order.ToArray()).Append(Enumerable.Range(0, w).ToArray()).ToArray(); // [layer][new place] = old unit
        foreach (var units in new[] { _columns, _holds, _inputBias, _rowColumns })
            Parallel.For(0, units.Length / w, new ParallelOptions { MaxDegreeOfParallelism = 4 }, () => new float[w], (r, _, old) =>
            {
                units.AsSpan(r * w, w).CopyTo(old);
                for (var o = 0; o < w; o++) units[r * w + o] = old[orders[0][o]];
                return old;
            }, _ => { });
        for (var k = 0; k < mid.Length; k++)
        {
            var (from, to, weight) = (orders[k], orders[k + 1], new float[w * w]);
            for (var o = 0; o < w; o++) for (var i = 0; i < w; i++) weight[o * w + i] = mid[k].Weight[to[o] * w + from[i]];
            _mid[k] = new QueueNetLayer(w, w, weight, Array.ConvertAll(to, o => mid[k].Bias[o]), true);
        }
    }

    private readonly bool _fastSpins;

    /// <summary>The net has inputs for (hold, visible queue) deadlines, see ContinuationLookAhead.</summary>
    internal bool HasLook => _lookAt >= 0;

    private static (bool Occ, bool HoldLock, int Emb, bool TCounts, bool Look) ParseEncoding(string encoding)
    {
        var m = System.Text.RegularExpressions.Regex.Match(encoding, "^A155(?:(O200)(L1)?)?Q43(?:R([0-9]{1,4}))?(?:(T24)(D27)?)?$");
        if (!m.Success) throw new InvalidDataException($"unsupported encoding {encoding}");
        return (m.Groups[1].Success, m.Groups[2].Success, m.Groups[3].Success ? int.Parse(m.Groups[3].Value) : 0, m.Groups[4].Success, m.Groups[5].Success);
    }

    /// <summary>True when model.json in the directory describes a queue-aware net (used to choose the loader).</summary>
    public static bool IsQueueModel(string directory)
    {
        var path = Path.Combine(directory, "model.json");
        try
        {
            return File.Exists(path) && ((string?)JsonNode.Parse(File.ReadAllText(path))?["encoding"])?.Contains("Q43", StringComparison.Ordinal) == true;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or System.Text.Json.JsonException or InvalidOperationException)
        {
            return false;
        }
    }

    /// <summary>
    /// Reads model.json (formatVersion 1) and its tensors. Every tensor must have a matching SHA-256 (it is required here),
    /// size and shape. Throws InvalidDataException naming the file or tensor.
    /// </summary>
    public static ContinuationQueueModel Load(string directory, bool buildInt8 = true)
    {
        var path = Path.Combine(directory, "model.json");
        if (!File.Exists(path)) throw new InvalidDataException($"model.json missing in {directory}");
        try
        {
            var j = JsonNode.Parse(File.ReadAllText(path)) ?? throw new InvalidDataException("model.json: empty");
            string S(string k) => (string?)j[k] ?? throw new InvalidDataException($"model.json: {k} missing");
            int I(string k) => (int?)j[k] ?? throw new InvalidDataException($"model.json: {k} missing");
            JsonArray Arr(string k) => j[k]?.AsArray() ?? throw new InvalidDataException($"model.json: {k} missing");
            if (I("formatVersion") != 1) throw new InvalidDataException($"model.json: formatVersion {I("formatVersion")}");
            var manifest = new ContinuationQueueManifest(S("modelId"), S("rulesId"), S("encoding"), S("arch"), I("width"), I("depth"),
                Arr("heads").Select(h => new ContinuationHead((string)h!["name"]!, (int)h["layers"]!)).ToArray(),
                S("outputRule"), (string?)j["source"] ?? "") { ShownValue = ContinuationShownValue.Parse(j["shownValue"]) };
            TableFor(manifest.RulesId);
            var tensors = new Dictionary<string, (int[], float[])>();
            foreach (var n in Arr("tensors"))
            {
                var file = (string)n!["file"]!;
                if (Path.GetFileName(file) != file) throw new InvalidDataException($"tensor file {file} is not a plain file name");
                var full = Path.Combine(directory, file);
                if (!File.Exists(full)) throw new InvalidDataException($"missing weight file {file}");
                var bytes = File.ReadAllBytes(full);
                var shape = n["shape"]!.AsArray().Select(v => (int)v!).ToArray();
                if (bytes.Length != shape.Aggregate(4L, (a, b) => a * b)) throw new InvalidDataException($"{file}: {bytes.Length} bytes do not match shape [{string.Join(",", shape)}]");
                var hash = Convert.ToHexString(SHA256.HashData(bytes));
                if (!string.Equals(hash, (string?)n["sha256"], StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException($"{file}: SHA-256 {hash} does not match the manifest");
                tensors[(string)n["name"]!] = (shape, MemoryMarshal.Cast<byte, float>(bytes).ToArray());
            }
            return new ContinuationQueueModel(manifest, tensors, buildInt8);
        }
        catch (Exception e) when (e is System.Text.Json.JsonException or InvalidOperationException or FormatException or NullReferenceException)
        {
            throw new InvalidDataException($"model.json: {e.Message}", e);
        }
    }

    /// <summary>The move table a rules id stands for; InvalidDataException when unknown.</summary>
    public static ContinuationRulesTable TableFor(string rulesId) => rulesId switch
    {
        ContinuationValueConstants.RulesIdAsTrainedM5c2 => ContinuationRulesTable.AsTrainedM5c2,
        ContinuationValueConstants.RulesIdTetrioCorrected => ContinuationRulesTable.TetrioCorrected,
        _ => throw new InvalidDataException($"unknown rulesId {rulesId}"),
    };

    // ------------------------------------------------------------------ first layer

    [ThreadStatic] private static List<ContinuationMove>? _tMoves;
    [ThreadStatic] private static ProverMoves? _tSpins;

    internal bool HasSpinCounts => _tCounts;

    /// <summary>T-spins possible on a board: count[kind - 1] and count[4 + highest row / 5].</summary>
    internal void CountSpins(ReadOnlySpan<ushort> rows, Span<int> count)
    {
        if (_fastSpins)
        {
            var board = ProverBoard.FromRows(rows);
            (_tSpins ??= new ProverMoves()).CountSpins(ref board, count);
            return;
        }
        count.Clear();
        var moves = _tMoves ??= [];
        moves.Clear();
        _moves.Generate(rows.ToArray(), ContinuationValueConstants.TIndex, moves);
        foreach (var m in moves) { count[m.Kind - 1]++; count[4 + m.MaxY / 5]++; }
    }

    /// <summary>Board part of the input. rows = 40 rows; spins: CountSpins (ignored without that input); f = BoardFeatures values.</summary>
    internal void EncodeBoard(ReadOnlySpan<ushort> rows, ReadOnlySpan<int> spins, Span<float> f)
    {
        // the first BoardA values of ContinuationFeatureEncoder.Encode
        Span<int> height = stackalloc int[10];
        height.Clear();
        var filled = 0;
        for (var y = 19; y >= 0; y--)
            for (var top = rows[y] & ~filled; top != 0; top &= top - 1, filled = filled | rows[y]) height[BitOperations.TrailingZeroCount(top)] = y + 1;
        Span<float> cells = stackalloc float[16];
        cells.Clear();
        ref var sum = ref MemoryMarshal.GetReference(cells);
        ref var table = ref MemoryMarshal.GetArrayDataReference(RowCells);
        for (var y = 0; y < 20; y++)
        {
            ref var row = ref Unsafe.Add(ref table, rows[y] * 10);
            (Vector256.LoadUnsafe(ref sum) + Vector256.LoadUnsafe(ref row)).StoreUnsafe(ref sum);
            (Vector128.LoadUnsafe(ref sum, 8) + Vector128.LoadUnsafe(ref row, 8)).StoreUnsafe(ref sum, 8);
        }
        var lowest = 20;
        for (var x = 0; x < 10; x++)
        {
            lowest = Math.Min(lowest, height[x]);
            f[x] = height[x] / 20f;
            if (x < 9) f[10 + x] = (float)(height[x + 1] - height[x]) / 10f;
            f[19 + x] = (height[x] - (int)cells[x]) / 20f;
        }
        for (var j = 0; j < 9; j++)
        {
            var y = lowest - 1 + j;
            RowCells.AsSpan((y < 0 ? 0x3FF : y > 19 ? 0 : rows[y]) * 10, 10).CopyTo(f.Slice(29 + 10 * j, 10));
        }
        for (var i = 0; i < 20; i++) f[119 + i] = i == Math.Min(lowest, 19) ? 1f : 0f;
        if (_occAt >= 0)
            for (var y = 0; y < 20; y++) RowCells.AsSpan(rows[y] * 10, 10).CopyTo(f.Slice(BoardA + 10 * y, 10));
        if (_tCounts)
        {
            var t = f[^T24..];
            for (var k = 0; k < 8; k++)
            {
                t[k] = spins[k] >= 1 ? 1f : 0f;
                t[8 + k] = spins[k] >= 2 ? 1f : 0f;
                t[16 + k] = Math.Min(spins[k], 8) / 4f;
            }
        }
        if (_rowsAt < 0) return;
        var low = 0;
        while (low < 19 && f[119 + low] == 0f) low++;   // lowest column (one-hot at 119, 20 is stored as 19)
        if (low == 19 && rows[19] == 0x3FF) low = 20;
        for (var y = 0; y < 20; y++) f[_rowsAt + y] = rows[y];
        for (var k = 0; k < 10; k++)
        {
            var y = low - 1 + k;
            f[_rowsAt + 20 + k] = y < 0 ? 1023 : y > 19 ? 0 : rows[y];
        }
    }

    /// <summary>[row pattern * 10 + x]: 1 = filled; a few values more, so that whole vectors can be read.</summary>
    private static readonly float[] RowCells = [.. Enumerable.Range(0, 1024 * 10).Select(i => (float)(i / 10 >> i % 10 & 1)), .. new float[8]];

    private int BoardColumn(int feature) =>
        feature < BoardA ? feature
        : _occAt >= 0 && feature < BoardA + 200 ? _occAt + feature - BoardA
        : _extraAt + feature - _tAt;

    /// <summary>act = parentAct + columns of the features that differ (from zero when there is no parent).</summary>
    internal void BoardActivation(ReadOnlySpan<float> f, ReadOnlySpan<float> parentF, ReadOnlySpan<float> parentAct, Span<float> act)
    {
        Span<int> column = stackalloc int[f.Length + RowPatterns]; // row patterns: ~place in _rowColumns
        Span<float> scale = stackalloc float[f.Length + RowPatterns];
        var n = 0;
        for (var from = 0; from < f.Length; from += 8)
        {
            // the places that differ, eight at a time
            uint differ;
            if (from + 8 <= f.Length)
            {
                var now = Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(f), (nuint)from);
                var before = parentF.IsEmpty ? Vector256<float>.Zero : Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(parentF), (nuint)from);
                differ = ~Vector256.Equals(now, before).ExtractMostSignificantBits() & 255;
            }
            else
            {
                differ = 0;
                for (var i = from; i < f.Length; i++) if (f[i] != (parentF.IsEmpty ? 0f : parentF[i])) differ |= 1u << (i - from);
            }
            if (parentF.IsEmpty && _rowsAt >= 0) // a row pattern has a column even when it is 0
                for (var i = Math.Max(from, _rowsAt); i < Math.Min(from + 8, _rowsAt + RowPatterns); i++) differ |= 1u << (i - from);
            for (; differ != 0; differ &= differ - 1)
            {
                var i = from + BitOperations.TrailingZeroCount(differ);
                var old = parentF.IsEmpty ? 0f : parentF[i];
                if (_rowsAt >= 0 && i >= _rowsAt && i < _rowsAt + RowPatterns)
                {
                    (column[n], scale[n++]) = (~((i - _rowsAt) * 1024 + (int)f[i]), 1f);
                    if (!parentF.IsEmpty) (column[n], scale[n++]) = (~((i - _rowsAt) * 1024 + (int)old), -1f);
                }
                else (column[n], scale[n++]) = (BoardColumn(i), f[i] - old);
            }
        }
        // 64 values at a time through all columns: act is read and written once
        Span<Vector256<float>> sum = stackalloc Vector256<float>[8];
        for (var at = 0; at < Width; at += 64)
        {
            var width = Math.Min(64, Width - at);
            sum.Clear();
            if (!parentF.IsEmpty) parentAct.Slice(at, width).CopyTo(MemoryMarshal.Cast<Vector256<float>, float>(sum));
            if (width == 64)
            {
                var (a0, a1, a2, a3, a4, a5, a6, a7) = (sum[0], sum[1], sum[2], sum[3], sum[4], sum[5], sum[6], sum[7]);
                for (var k = 0; k < n; k++)
                {
                    ref var c = ref column[k] >= 0 ? ref _columns[column[k] * Width + at] : ref _rowColumns[~column[k] * Width + at];
                    var v = Vector256.Create(scale[k]);
                    a0 = QueueNetLayer.Mad(Vector256.LoadUnsafe(ref c, 0), v, a0); a1 = QueueNetLayer.Mad(Vector256.LoadUnsafe(ref c, 8), v, a1);
                    a2 = QueueNetLayer.Mad(Vector256.LoadUnsafe(ref c, 16), v, a2); a3 = QueueNetLayer.Mad(Vector256.LoadUnsafe(ref c, 24), v, a3);
                    a4 = QueueNetLayer.Mad(Vector256.LoadUnsafe(ref c, 32), v, a4); a5 = QueueNetLayer.Mad(Vector256.LoadUnsafe(ref c, 40), v, a5);
                    a6 = QueueNetLayer.Mad(Vector256.LoadUnsafe(ref c, 48), v, a6); a7 = QueueNetLayer.Mad(Vector256.LoadUnsafe(ref c, 56), v, a7);
                }
                (sum[0], sum[1], sum[2], sum[3], sum[4], sum[5], sum[6], sum[7]) = (a0, a1, a2, a3, a4, a5, a6, a7);
            }
            else
            {
                for (var k = 0; k < n; k++)
                    Axpy(scale[k], (column[k] >= 0 ? _columns.AsSpan(column[k] * Width + at, width) : _rowColumns.AsSpan(~column[k] * Width + at, width)),
                        MemoryMarshal.Cast<Vector256<float>, float>(sum)[..width]);
            }
            MemoryMarshal.Cast<Vector256<float>, float>(sum)[..width].CopyTo(act.Slice(at, width));
        }
    }

    /// <summary>Look-ahead part of the first layer. d = 1..6; slot: a T-spin is possible now; r: only for d = 2..4 without a slot.</summary>
    internal void LookActivation(int d, bool slot, in ContinuationLookAhead.Result r, Span<float> act)
    {
        act.Clear();
        Add(1f, d - 1, act);
        if (slot) return;
        Add(1f, 5 + d, act);
        if (d is < 2 or > 4) return;
        Add(1f, 12 + (d - 2) * 4 + r.First, act);
        if (r.L0 != 0) Add(r.L0, 24, act);
        if (r.L1 != 0) Add(r.L1, 25, act);
        if (r.L2 != 0) Add(r.L2, 26, act);
        void Add(float v, int column, Span<float> to) => Axpy(v, _columns.AsSpan((_lookAt + column) * Width, Width), to);
    }

    /// <summary>Bias + bag set g0 + queue + bag set after the queue. queue: 7 = not visible.</summary>
    internal void ContextActivation(int g0, ReadOnlySpan<int> queue, Span<float> act)
    {
        _inputBias.CopyTo(act);
        void Bag(int g, int at, Span<float> dst)
        {
            for (var p = 0; p < 7; p++) if ((g >> p & 1) != 0) Axpy(1f, _columns.AsSpan((at + p) * Width, Width), dst);
            Axpy(int.PopCount(g) / 7f, _columns.AsSpan((at + 7) * Width, Width), dst);
        }
        Bag(g0, 147, act);
        var g = g0;
        for (var i = 0; i < QueueLength; i++)
        {
            if (queue[i] >= Hidden) continue;
            Axpy(1f, _columns.AsSpan((_queueAt + i * 7 + queue[i]) * Width, Width), act);
            g = BagAfter(g, queue[i]);
        }
        Bag(g, _queueAt + 35, act);
    }

    internal static int BagAfter(int g, int p)
    {
        var rest = g & ~(1 << p);
        return rest == 0 ? ContinuationValueConstants.FullBag : rest;
    }

    private static void Axpy(float a, ReadOnlySpan<float> x, Span<float> y)
    {
        ref var xs = ref MemoryMarshal.GetReference(x);
        ref var ys = ref MemoryMarshal.GetReference(y);
        var i = 0;
        var v = Vector256.Create(a);
        for (; i + 8 <= y.Length; i += 8)
            QueueNetLayer.Mad(Vector256.LoadUnsafe(ref xs, (nuint)i), v, Vector256.LoadUnsafe(ref ys, (nuint)i)).StoreUnsafe(ref ys, (nuint)i);
        for (; i < y.Length; i++) y[i] = Fma.IsSupported ? MathF.FusedMultiplyAdd(a, x[i], y[i]) : a * x[i] + y[i];
    }

    // ------------------------------------------------------------------ forward

    /// <summary>
    /// values[r * Outputs + n] = outputs of row r = (board activation boards[r], hold holds[r], context contexts[r], look-ahead
    /// activation looks[r]; lookAct is unused without that input). At most Block rows, on the calling thread.
    /// </summary>
    internal void EvaluateBlock(float[] boardAct, float[] contextAct, float[] lookAct, int[] boards, byte[] holds, int[] contexts, int[] looks, int count, float[] values, bool int8)
    {
        if (int8 && !HasInt8) throw new InvalidOperationException("int8 weights were not built");
        if (!_scratch.TryTake(out var s)) s = new Scratch(Width, _out.OutPad);
        Forward(s, boardAct, contextAct, lookAct, boards, holds, contexts, looks, count, values, int8);
        _scratch.Add(s);
    }

    private void Forward(Scratch s, float[] boardAct, float[] contextAct, float[] lookAct, int[] boards, byte[] holds, int[] contexts, int[] looks, int n,
        float[] values, bool int8)
    {
        var w = Width;
        var (x, y) = (s.X, s.Y);
        var rows = (n + QueueNetLayer.Rows - 1) / QueueNetLayer.Rows * QueueNetLayer.Rows;
        for (var r = 0; r < n; r++)
        {
            ref var a = ref boardAct[boards[r] * w];
            ref var h = ref _holds[holds[r] * w];
            ref var c = ref contextAct[contexts[r] * w];
            ref var d = ref x[r * w];
            ref var k = ref HasLook ? ref lookAct[looks[r] * w] : ref Unsafe.NullRef<float>();
            for (nuint i = 0; i < (nuint)w; i += 8)
            {
                var v = Vector256.LoadUnsafe(ref a, i) + Vector256.LoadUnsafe(ref h, i) + Vector256.LoadUnsafe(ref c, i);
                if (HasLook) v += Vector256.LoadUnsafe(ref k, i);
                (_residual ? v : Vector256.Max(v, Vector256<float>.Zero)).StoreUnsafe(ref d, i);
            }
        }
        Array.Clear(x, n * w, (rows - n) * w);
        if (!_residual)
        {
            foreach (var l in _mid)
            {
                Multiply(l, x, y, true);
                (x, y) = (y, x);
            }
        }
        else
        {
            var t = ArrayPool.Rent(Block * w);
            for (var k = 0; k <= _mid.Length; k++)
            {
                for (var r = 0; r < rows; r++) NormRelu(x.AsSpan(r * w, w), _norm[k], t.AsSpan(r * w, w));
                if (k == _mid.Length) break;
                Multiply(_mid[k], t, y, false);
                for (var i = 0; i < rows * w; i += 8)
                    (Vector256.LoadUnsafe(ref x[i]) + Vector256.LoadUnsafe(ref y[i])).StoreUnsafe(ref x[i]);
            }
            Array.Copy(t, x, rows * w);
            ArrayPool.Return(t);
        }
        _out.Multiply(x, s.Index, y, n, false);
        for (var r = 0; r < n; r++)
        {
            var z = y.AsSpan(r * _out.OutPad, Outputs);
            var v = values.AsSpan(r * Outputs, Outputs);
            var at = 0;
            if (Manifest.OutputRule == ContinuationMetrics.OutputRule) { z.CopyTo(v); continue; } // see ContinuationMetrics.Decode
            foreach (var head in Manifest.Heads)
            {
                var log = 0.0;
                for (var o = at; o < at + head.Layers; o++)
                {
                    if (Manifest.OutputRule == "prod")
                    {
                        log -= z[o] > 0 ? Math.Log(1 + Math.Exp(-z[o])) : Math.Log(1 + Math.Exp(z[o])) - z[o];
                        v[o] = (float)Math.Exp(Math.Min(log, -1e-7));
                        continue;
                    }
                    if (Manifest.OutputRule == "min" && o > at) z[o] = Math.Min(z[o], z[o - 1]);
                    v[o] = 1f / (1f + MathF.Exp(-z[o]));
                }
                at += head.Layers;
            }
        }

        void Multiply(QueueNetLayer l, float[] src, float[] dst, bool relu)
        {
            if (int8) l.MultiplyInt8(src, s.Q, s.Scale, s.Groups, dst, rows, relu);
            else l.Multiply(src, s.Index, dst, n, relu);
        }
    }

    private static System.Buffers.ArrayPool<float> ArrayPool => System.Buffers.ArrayPool<float>.Shared;

    /// <summary>relu(LayerNorm(x)), eps 1e-5 (torch.nn.LayerNorm).</summary>
    private static void NormRelu(ReadOnlySpan<float> x, (float[] Scale, float[] Bias) p, Span<float> y)
    {
        var xs = MemoryMarshal.Cast<float, Vector256<float>>(x);
        var ys = MemoryMarshal.Cast<float, Vector256<float>>(y);
        var scale = MemoryMarshal.Cast<float, Vector256<float>>(p.Scale);
        var bias = MemoryMarshal.Cast<float, Vector256<float>>(p.Bias);
        var sum = Vector256<float>.Zero;
        foreach (var v in xs) sum += v;
        var mean = Vector256.Create(Vector256.Sum(sum) / x.Length);
        sum = Vector256<float>.Zero;
        foreach (var v in xs) { var d = v - mean; sum = QueueNetLayer.Mad(d, d, sum); }
        var inv = Vector256.Create(1f / MathF.Sqrt(Vector256.Sum(sum) / x.Length + 1e-5f));
        for (var i = 0; i < ys.Length; i++) ys[i] = Vector256.Max((xs[i] - mean) * inv * scale[i] + bias[i], Vector256<float>.Zero);
    }
}

/// <summary>
/// Linear layer whose input is a relu output. fp32 skips the zero inputs (in the trained nets 70 - 95% of them), which gives
/// exactly the dense result. int8 works on 6 rows x 16 outputs as in Int8ValueNet and takes the inputs four at a time; a group
/// of four that is zero in all 6 rows is skipped. The inputs are sorted by how often they are not zero (Reorder), so
/// the zeros fall into the same groups. The sums are integers: neither the order nor the skipping changes a bit of the result.
/// </summary>
internal sealed class QueueNetLayer
{
    internal const int Rows = 6, OB = 16;
    private const int Panel = 64; // outputs per fp32 panel: 8 registers. A layer with at most 16 outputs has one panel of 16, see MultiplySmall
    private readonly int _in, _outputs, _panels;
    private readonly float[] _packed, _bias, _outScale = [];
    private sbyte[] _q = [];
    private int[] _order = []; // place in the packed int8 weights -> input
    private long[]? _active;

    private bool _sorted = true; // _order is the natural one

    public int OutPad { get; }

    public ReadOnlySpan<int> Order => _order;

    public QueueNetLayer(int fin, int fout, float[] weight, float[] bias, bool int8)
    {
        (_in, _outputs) = (fin, fout);
        OutPad = (fout + OB - 1) / OB * OB;
        _panels = (fout + Panel - 1) / Panel;
        var panel = OutPad <= OB ? OB : Panel;
        _packed = new float[_panels * panel * fin];
        for (var o = 0; o < fout; o++)
            for (var i = 0; i < fin; i++) _packed[(o / panel * fin + i) * panel + o % panel] = weight[o * fin + i];
        _bias = new float[_panels * Panel];
        bias.CopyTo(_bias, 0);
        if (!int8) return;
        _q = new sbyte[OutPad * fin];
        _order = Enumerable.Range(0, fin).ToArray();
        _outScale = new float[OutPad];
        for (var o = 0; o < OutPad; o++)
        {
            var mx = 0f;
            if (o < fout) for (var i = 0; i < fin; i++) mx = Math.Max(mx, Math.Abs(weight[o * fin + i]));
            var sc = _outScale[o] = mx > 0 ? mx / 127f : 1f;
            if (o < fout)
                for (var i = 0; i < fin; i++)
                    _q[At(o, i)] = (sbyte)Math.Clamp((int)MathF.Round(weight[o * fin + i] / sc), -127, 127);
        }
    }

    private int At(int o, int place) => ((o / OB * (_in / 4) + place / 4) * OB + o % OB) * 4 + place % 4;

    /// <summary>From here to Reorder the int8 calls count how often every input is not zero.</summary>
    public void StartCounting() => _active = new long[_in];

    /// <summary>Most often used inputs first. Not while another thread uses the layer.</summary>
    public void Reorder()
    {
        if (_active is not { } active) return;
        var by = Enumerable.Range(0, _in).OrderByDescending(k => active[_order[k]]).ToArray(); // new place -> old place
        var q = new sbyte[_q.Length];
        for (var o = 0; o < OutPad; o++) for (var k = 0; k < by.Length; k++) q[At(o, k)] = _q[At(o, by[k])];
        _order = Array.ConvertAll(by, k => _order[k]);
        (_q, _active, _sorted) = (q, null, _order.AsSpan().SequenceEqual(Enumerable.Range(0, _in).ToArray()));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> Mad(Vector256<float> a, Vector256<float> b, Vector256<float> c) =>
        Fma.IsSupported ? Fma.MultiplyAdd(a, b, c) : a * b + c;

    /// <summary>dst[r, o] = src[r] . W[o] + b[o]; src stride = in, dst stride = OutPad. index: scratch of rows * in.</summary>
    public void Multiply(float[] src, int[] index, float[] dst, int rows, bool relu)
    {
        if (OutPad <= OB) { MultiplySmall(src, dst, rows, relu); return; }
        Span<int> count = stackalloc int[rows];
        for (var r = 0; r < rows; r++)
        {
            var (n, at) = (0, r * _in);
            for (var i = 0; i < _in; i += 8)
            {
                var mask = Vector256.GreaterThan(Vector256.LoadUnsafe(ref src[at + i]), Vector256<float>.Zero).ExtractMostSignificantBits();
                for (; mask != 0; mask &= mask - 1) index[at + n++] = i + BitOperations.TrailingZeroCount(mask);
            }
            count[r] = n;
        }
        var floor = Vector256.Create(relu ? 0f : float.NegativeInfinity);
        Span<float> tail = stackalloc float[Panel];
        for (var p = 0; p < _panels; p++)
        {
            ref var wp = ref _packed[p * _in * Panel];
            ref var bias = ref _bias[p * Panel];
            for (var r = 0; r < rows; r++)
            {
                var a0 = Vector256.LoadUnsafe(ref bias, 0); var a1 = Vector256.LoadUnsafe(ref bias, 8);
                var a2 = Vector256.LoadUnsafe(ref bias, 16); var a3 = Vector256.LoadUnsafe(ref bias, 24);
                var a4 = Vector256.LoadUnsafe(ref bias, 32); var a5 = Vector256.LoadUnsafe(ref bias, 40);
                var a6 = Vector256.LoadUnsafe(ref bias, 48); var a7 = Vector256.LoadUnsafe(ref bias, 56);
                ref var x = ref src[r * _in];
                foreach (var i in index.AsSpan(r * _in, count[r]))
                {
                    var v = Vector256.Create(Unsafe.Add(ref x, i));
                    ref var w = ref Unsafe.Add(ref wp, i * Panel);
                    a0 = Mad(Vector256.LoadUnsafe(ref w, 0), v, a0); a1 = Mad(Vector256.LoadUnsafe(ref w, 8), v, a1);
                    a2 = Mad(Vector256.LoadUnsafe(ref w, 16), v, a2); a3 = Mad(Vector256.LoadUnsafe(ref w, 24), v, a3);
                    a4 = Mad(Vector256.LoadUnsafe(ref w, 32), v, a4); a5 = Mad(Vector256.LoadUnsafe(ref w, 40), v, a5);
                    a6 = Mad(Vector256.LoadUnsafe(ref w, 48), v, a6); a7 = Mad(Vector256.LoadUnsafe(ref w, 56), v, a7);
                }
                var to = r * OutPad + p * Panel;
                var whole = p * Panel + Panel <= OutPad;
                ref var y = ref whole ? ref dst[to] : ref tail[0];
                Vector256.Max(a0, floor).StoreUnsafe(ref y, 0); Vector256.Max(a1, floor).StoreUnsafe(ref y, 8);
                Vector256.Max(a2, floor).StoreUnsafe(ref y, 16); Vector256.Max(a3, floor).StoreUnsafe(ref y, 24);
                Vector256.Max(a4, floor).StoreUnsafe(ref y, 32); Vector256.Max(a5, floor).StoreUnsafe(ref y, 40);
                Vector256.Max(a6, floor).StoreUnsafe(ref y, 48); Vector256.Max(a7, floor).StoreUnsafe(ref y, 56);
                if (!whole) tail[..(OutPad - p * Panel)].CopyTo(dst.AsSpan(to));
            }
        }
    }

    /// <summary>At most 16 outputs: dense, four rows at a time. Same result as adding only the inputs that are not zero.</summary>
    private void MultiplySmall(float[] src, float[] dst, int rows, bool relu)
    {
        var floor = Vector256.Create(relu ? 0f : float.NegativeInfinity);
        for (var half = 0; half < OB; half += 8)
        {
            var b = Vector256.LoadUnsafe(ref _bias[half]);
            for (var r = 0; r < rows; r += 4)
            {
                // the last rows are repeated when fewer than four are left
                var (r1, r2, r3) = (Math.Min(r + 1, rows - 1), Math.Min(r + 2, rows - 1), Math.Min(r + 3, rows - 1));
                ref var x0 = ref src[r * _in];
                ref var x1 = ref src[r1 * _in];
                ref var x2 = ref src[r2 * _in];
                ref var x3 = ref src[r3 * _in];
                ref var w = ref _packed[half];
                var (a0, a1, a2, a3) = (b, b, b, b);
                for (nint i = 0; i < _in; i++)
                {
                    var v = Vector256.LoadUnsafe(ref Unsafe.Add(ref w, i * OB));
                    a0 = Mad(v, Vector256.Create(Unsafe.Add(ref x0, i)), a0);
                    a1 = Mad(v, Vector256.Create(Unsafe.Add(ref x1, i)), a1);
                    a2 = Mad(v, Vector256.Create(Unsafe.Add(ref x2, i)), a2);
                    a3 = Mad(v, Vector256.Create(Unsafe.Add(ref x3, i)), a3);
                }
                Vector256.Max(a0, floor).StoreUnsafe(ref dst[r * OutPad + half]);
                Vector256.Max(a1, floor).StoreUnsafe(ref dst[r1 * OutPad + half]);
                Vector256.Max(a2, floor).StoreUnsafe(ref dst[r2 * OutPad + half]);
                Vector256.Max(a3, floor).StoreUnsafe(ref dst[r3 * OutPad + half]);
            }
            if (_outputs <= 8) break; // the second half is padding
        }
    }

    /// <summary>src >= 0 (after relu) is scaled to u8 per row; weights are s8 per output. q, scale, groups: scratch.</summary>
    public void MultiplyInt8(float[] src, byte[] q, float[] scale, int[] groups, float[] dst, int rows, bool relu)
    {
        var fin = _in;
        var k4 = fin / 4;
        Span<byte> natural = stackalloc byte[fin];
        for (var r = 0; r < rows; r++)
        {
            if (_sorted && _active is null) { scale[r] = QuantizeRow(src.AsSpan(r * fin, fin), q.AsSpan(r * fin, fin)); continue; }
            scale[r] = QuantizeRow(src.AsSpan(r * fin, fin), natural);
            ref var to = ref q[r * fin];
            ref var from = ref MemoryMarshal.GetReference(natural);
            ref var order = ref MemoryMarshal.GetArrayDataReference(_order);
            for (nint i = 0; i < fin; i++) Unsafe.Add(ref to, i) = Unsafe.Add(ref from, (nint)(uint)Unsafe.Add(ref order, i));
            if (_active is { } active)
                for (var i = 0; i < natural.Length; i++) if (natural[i] != 0) Interlocked.Increment(ref active[i]);
        }
        ref var xs = ref MemoryMarshal.GetArrayDataReference(q);
        ref var ys = ref MemoryMarshal.GetArrayDataReference(dst);
        var floor = Vector256.Create(relu ? 0f : float.NegativeInfinity);
        Span<int> count = stackalloc int[rows / Rows]; // groups[r / Rows * k4 ..]: input places of the groups to use, one list per 6 rows
        for (var r = 0; r < rows; r += Rows)
        {
            ref var x = ref Unsafe.Add(ref xs, r * fin);
            var (n, at) = (0, r / Rows * k4);
            for (var i = 0; i < k4; i += 4)
            {
                var any = Vector128<byte>.Zero;
                for (var j = 0; j < Rows; j++) any |= Vector128.LoadUnsafe(ref x, (nuint)(j * fin + i * 4));
                for (var mask = ~Vector128.Equals(any.AsInt32(), Vector128<int>.Zero).ExtractMostSignificantBits() & 15; mask != 0; mask &= mask - 1)
                    groups[at + n++] = (i + BitOperations.TrailingZeroCount(mask)) * 4;
            }
            count[r / Rows] = n;
        }
        for (var ob = 0; ob < OutPad / OB; ob++)
        {
            var b0 = Vector256.Create(_bias, ob * OB);
            var b1 = Vector256.Create(_bias, ob * OB + 8);
            var s0 = Vector256.Create(_outScale, ob * OB);
            var s1 = Vector256.Create(_outScale, ob * OB + 8);
            ref var wb = ref _q[ob * k4 * OB * 4];
            for (var r = 0; r < rows; r += Rows)
            {
                Vector256<int> a00 = default, a01 = default, a10 = default, a11 = default, a20 = default, a21 = default,
                    a30 = default, a31 = default, a40 = default, a41 = default, a50 = default, a51 = default;
                ref var x0 = ref Unsafe.Add(ref xs, r * fin);
                foreach (var g in groups.AsSpan(r / Rows * k4, count[r / Rows]))
                {
                    var i = (nint)g;
                    ref var x = ref Unsafe.Add(ref x0, i);
                    ref var w = ref Unsafe.Add(ref wb, i * 16);
                    var w0 = Vector256.LoadUnsafe(ref w);
                    var w1 = Vector256.LoadUnsafe(ref w, 32);
                    var v = Load4(ref x);
                    a00 = AvxVnni.MultiplyWideningAndAdd(a00, v, w0); a01 = AvxVnni.MultiplyWideningAndAdd(a01, v, w1);
                    v = Load4(ref Unsafe.Add(ref x, fin));
                    a10 = AvxVnni.MultiplyWideningAndAdd(a10, v, w0); a11 = AvxVnni.MultiplyWideningAndAdd(a11, v, w1);
                    v = Load4(ref Unsafe.Add(ref x, 2 * fin));
                    a20 = AvxVnni.MultiplyWideningAndAdd(a20, v, w0); a21 = AvxVnni.MultiplyWideningAndAdd(a21, v, w1);
                    v = Load4(ref Unsafe.Add(ref x, 3 * fin));
                    a30 = AvxVnni.MultiplyWideningAndAdd(a30, v, w0); a31 = AvxVnni.MultiplyWideningAndAdd(a31, v, w1);
                    v = Load4(ref Unsafe.Add(ref x, 4 * fin));
                    a40 = AvxVnni.MultiplyWideningAndAdd(a40, v, w0); a41 = AvxVnni.MultiplyWideningAndAdd(a41, v, w1);
                    v = Load4(ref Unsafe.Add(ref x, 5 * fin));
                    a50 = AvxVnni.MultiplyWideningAndAdd(a50, v, w0); a51 = AvxVnni.MultiplyWideningAndAdd(a51, v, w1);
                }
                var o = r * OutPad + ob * OB;
                Store(ref ys, a00, a01, scale[r], o, s0, s1, b0, b1, floor);
                Store(ref ys, a10, a11, scale[r + 1], o + OutPad, s0, s1, b0, b1, floor);
                Store(ref ys, a20, a21, scale[r + 2], o + 2 * OutPad, s0, s1, b0, b1, floor);
                Store(ref ys, a30, a31, scale[r + 3], o + 3 * OutPad, s0, s1, b0, b1, floor);
                Store(ref ys, a40, a41, scale[r + 4], o + 4 * OutPad, s0, s1, b0, b1, floor);
                Store(ref ys, a50, a51, scale[r + 5], o + 5 * OutPad, s0, s1, b0, b1, floor);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(ref float y, Vector256<int> p0, Vector256<int> p1, float rowScale, int o,
        Vector256<float> s0, Vector256<float> s1, Vector256<float> b0, Vector256<float> b1, Vector256<float> floor)
    {
        var sc = Vector256.Create(rowScale);
        Vector256.Max(Vector256.ConvertToSingle(p0) * (s0 * sc) + b0, floor).StoreUnsafe(ref y, (nuint)o);
        Vector256.Max(Vector256.ConvertToSingle(p1) * (s1 * sc) + b1, floor).StoreUnsafe(ref y, (nuint)o + 8);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<byte> Load4(ref byte x) => Vector256.Create(Unsafe.ReadUnaligned<int>(ref x)).AsByte();

    private static float QuantizeRow(ReadOnlySpan<float> a, Span<byte> q)
    {
        var mx = Vector256<float>.Zero;
        foreach (var v in MemoryMarshal.Cast<float, Vector256<float>>(a)) mx = Vector256.Max(mx, v);
        var m = 0f;
        for (var i = 0; i < 8; i++) m = Math.Max(m, mx.GetElement(i));
        if (m <= 0) { q.Clear(); return 0f; }
        var inv = Vector256.Create(255f / m);
        ref var s = ref MemoryMarshal.GetReference(a);
        ref var d = ref MemoryMarshal.GetReference(q);
        var at = 0;
        for (; at + 32 <= a.Length; at += 32)
        {
            var low = Vector256.Narrow(Units(ref s, at, inv), Units(ref s, at + 8, inv));
            var high = Vector256.Narrow(Units(ref s, at + 16, inv), Units(ref s, at + 24, inv));
            Vector256.Narrow(low, high).StoreUnsafe(ref d, (nuint)at);
        }
        for (; at < a.Length; at++) q[at] = (byte)Math.Min(255, (int)(a[at] * (255f / m) + 0.5f));
        return m / 255f;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<uint> Units(ref float x, int at, Vector256<float> inv) =>
            Avx.ConvertToVector256Int32WithTruncation(Vector256.LoadUnsafe(ref x, (nuint)at) * inv + Vector256.Create(0.5f)).AsUInt32();
    }
}
