// Small-range pilot of exhaustive enumeration + DP (research doc §9).
// State space: full width, exact adjacent surface differences with sum|d| <= 7
// (v1 clipped differences to [-2,2], which made TSD/TSS slots unrepresentable),
// at most one roof bit (cell directly under a column's surface cell is empty).
// DP state: (shape, H = absolute height of the lowest column 0..19, holdT 0/1).
// Validation "exact rules": the same restrictions as the model (exact representative, inside the
// range), so DP should be an upper bound of that policy's success rate and close to it.
// v3: moves whose result is not exactly the representative of its state (new holes or overhangs
// other than one depth-1 roof) are forbidden, so the model never "heals" boards; DP is then exact
// for the restricted rules and a lower bound for unrestricted play.
// Pilot simplifications: pieces i.i.d. uniform (no 7-bag), HOLD reduced to "holding a T or not",
// a cell at row index >= 20 (row 21) is a dead end, transitions leaving the range are dead ends.
// P_n(state) = probability (optimal play) of performing >= n T-spins before a dead end.
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;

internal static partial class Pilot
{
    private const int Clip = 20;   // effectively exact differences (heights < 40)
    private const int Base = 2 * Clip + 1;
    private const int MaxBump = 7;
    private const int MaxRoofs = 1;
    private const int Ceiling = 20; // cells must stay at row index < 20
    private const int Heights = 20;
    private static readonly CellKind[] Pieces =
        [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.T, CellKind.Z];
    private const int TIndex = 5;

    // ---------- shape space ----------
    public static long Encode(int[] heights, int roof)
    {
        long index = 0;
        for (var x = 8; x >= 0; x--) index = index * Base + Math.Clamp(heights[x + 1] - heights[x], -Clip, Clip) + Clip;
        return index << 10 | (uint)roof;
    }

    public static int[] ColumnHeights(ushort[] rows)
    {
        var heights = new int[10];
        for (var x = 0; x < 10; x++)
            for (var y = rows.Length - 1; y >= 0; y--)
                if ((rows[y] >> x & 1) != 0) { heights[x] = y + 1; break; }
        return heights;
    }

    public static long Abstract(ushort[] rows, out int min)
    {
        var heights = ColumnHeights(rows);
        min = heights.Min();
        var roof = 0;
        for (var x = 0; x < 10; x++)
            if (heights[x] >= 2 && (rows[heights[x] - 2] >> x & 1) == 0) roof |= 1 << x;
        return Encode(heights, roof);
    }

    public static ushort[] Representative(long key, out int relMax)
    {
        var roof = (int)(key & 0x3FF);
        var index = key >> 10;
        var heights = new int[10];
        for (var x = 0; x < 9; x++)
        {
            heights[x + 1] = heights[x] + (int)(index % Base) - Clip;
            index /= Base;
        }
        var min = heights.Min();
        var rows = new ushort[40];
        for (var x = 0; x < 10; x++)
        {
            heights[x] -= min;
            for (var y = 0; y < heights[x]; y++)
                if (!((roof >> x & 1) != 0 && y == heights[x] - 2)) rows[y] |= (ushort)(1 << x);
        }
        relMax = heights.Max();
        return rows;
    }

    private static List<long> EnumerateShapes()
    {
        var shapes = new List<long>();
        var diffs = new int[9];
        void Recurse(int i, int bump)
        {
            if (i == 9)
            {
                var heights = new int[10];
                for (var x = 0; x < 9; x++) heights[x + 1] = heights[x] + diffs[x];
                var min = heights.Min();
                shapes.Add(Encode(heights, 0));
                if (MaxRoofs >= 1)
                    for (var x = 0; x < 10; x++)
                        if (heights[x] - min >= 2) shapes.Add(Encode(heights, 1 << x));
                return;
            }
            for (var d = -MaxBump; d <= MaxBump; d++)
                if (bump + Math.Abs(d) <= MaxBump) { diffs[i] = d; Recurse(i + 1, bump + Math.Abs(d)); }
        }
        Recurse(0, 0);
        return shapes;
    }

    public static BoardSnapshot Snapshot(ushort[] rows)
    {
        var board = SearchBoard.Empty;
        for (var y = 0; y < rows.Length; y++)
            for (var x = 0; x < 10; x++)
                if ((rows[y] >> x & 1) != 0) board = board.WithCell(x, y);
        return board.ToBoardSnapshot();
    }

    // kind: 0 = no spin (non-T), 1 TSM, 2 TSS, 3 TSD, 4 TST
    public readonly record struct Move(ushort[] After, int MaxY, byte Kind);

    public static bool UseFast;

    public static IEnumerable<Move> Moves(ushort[] rows, BoardSnapshot? board, int pieceIndex,
        ReachableLockEnumerator enumerator, TSpinRuleEvaluator evaluator) =>
        UseFast ? FastReach.Moves(rows, pieceIndex) : CoreMoves(rows, board ?? Snapshot(rows), pieceIndex, enumerator, evaluator);

    public static IEnumerable<Move> CoreMoves(ushort[] rows, BoardSnapshot board, int pieceIndex,
        ReachableLockEnumerator enumerator, TSpinRuleEvaluator evaluator)
    {
        var piece = Pieces[pieceIndex];
        foreach (var lockPose in enumerator.Enumerate(board, piece, MovementRuleProfile.TetrioSrsPlus).Locks)
        {
            var after = (ushort[])rows.Clone();
            var maxY = 0;
            foreach (var cell in lockPose.Pose.Cells)
            {
                after[cell.Y] |= (ushort)(1 << cell.X);
                maxY = Math.Max(maxY, cell.Y);
            }
            var full = after.Count(row => row == 0x3FF);
            byte kind = 0;
            if (piece != CellKind.T)
            {
                if (full > 0) continue;
            }
            else
            {
                if (full == 0 || !lockPose.CanEndWithRotation) continue;
                var spins = lockPose.RotationEndEdges.Select(edge => evaluator.Evaluate(
                        new TSpinEvaluationRequest(board, lockPose.Pose, true, SpinRuleProfile.TetrioAllMiniPlus, edge.KickEvidence)))
                    .Where(result => result.IsRuleSupported && result.IsSpin).ToArray();
                if (spins.Length == 0) continue;
                var mini = spins.All(result => result.Classification == TSpinClassification.Mini);
                kind = mini ? (byte)1 : (byte)(1 + Math.Min(full, 3));
                after = after.Where(row => row != 0x3FF).Concat(Enumerable.Repeat((ushort)0, full)).ToArray();
            }
            yield return new Move(after, maxY, kind);
        }
    }

    // ---------- phase 1: transitions ----------
    public static void Transitions(string outPath, int threads, int limit)
    {
        var clock = Stopwatch.StartNew();
        var shapes = EnumerateShapes();
        if (limit > 0) shapes = shapes.Take(limit).ToList();
        var index = new Dictionary<long, int>(shapes.Count);
        for (var i = 0; i < shapes.Count; i++) index[shapes[i]] = i;
        Console.WriteLine($"shapes={shapes.Count} enumerated in {clock.Elapsed.TotalSeconds:F1}s");
        var perShape = new (int Next, sbyte DH, sbyte MaxY, byte Kind)[shapes.Count * 7][];
        long outOfRange = 0, stalls = 0, total = 0, done = 0, inexact = 0;
        Parallel.For(0, shapes.Count, new ParallelOptions { MaxDegreeOfParallelism = threads },
            () => (new ReachableLockEnumerator(reuseLocalGeometry: true, captureNonTRotationEndEdges: false, preallocateCollections: true), new TSpinRuleEvaluator()),
            (s, state, local) =>
            {
                var rows = Representative(shapes[s], out _);
                var board = UseFast ? null : Snapshot(rows);
                for (var p = 0; p < 7; p++)
                {
                    var set = new HashSet<(int, sbyte, sbyte, byte)>();
                    foreach (var move in Moves(rows, board, p, local.Item1, local.Item2))
                    {
                        var key = Abstract(move.After, out var min);
                        if (!IsExact(move.After, key, min)) { Interlocked.Increment(ref inexact); continue; }
                        var next = index.TryGetValue(key, out var n) ? n : -1;
                        if (next < 0) Interlocked.Increment(ref outOfRange);
                        if (next == s && min == 0 && move.Kind == 0) { Interlocked.Increment(ref stalls); continue; }
                        set.Add((next, (sbyte)min, (sbyte)move.MaxY, move.Kind));
                    }
                    perShape[s * 7 + p] = set.ToArray();
                    Interlocked.Add(ref total, set.Count);
                }
                var d = Interlocked.Increment(ref done);
                if (d % 200000 == 0) Console.WriteLine($"shapes done={d} elapsed={clock.Elapsed.TotalSeconds:F1}s");
                return local;
            }, _ => { });
        using (var writer = new BinaryWriter(File.Create(outPath)))
        {
            writer.Write(shapes.Count);
            foreach (var shape in shapes) writer.Write(shape);
            foreach (var list in perShape)
            {
                writer.Write(list.Length);
                foreach (var t in list) { writer.Write(t.Next); writer.Write(t.DH); writer.Write(t.MaxY); writer.Write(t.Kind); }
            }
        }
        Console.WriteLine($"peakWorkingSetMB={Environment.WorkingSet / 1048576} gcHeapMB={GC.GetTotalMemory(false) / 1048576} fileMB={new FileInfo(outPath).Length / 1048576}");
        Console.WriteLine($"done shapes={shapes.Count} transitions={total} outOfRangeMoves={outOfRange} inexactMoves={inexact} stalls={stalls} elapsed={clock.Elapsed.TotalSeconds:F1}s");
    }

    // ---------- phase 2: DP ----------
    private sealed class Graph
    {
        public long[] Shapes = [];
        public Dictionary<long, int> Index = [];
        public int[] Offsets = [];
        public int[] Next = [];
        public sbyte[] DH = [];
        public sbyte[] MaxY = [];
        public byte[] Kind = [];
    }

    private static Graph Load(string path)
    {
        using var reader = new BinaryReader(File.OpenRead(path));
        var g = new Graph();
        var count = reader.ReadInt32();
        g.Shapes = new long[count];
        for (var i = 0; i < count; i++) { g.Shapes[i] = reader.ReadInt64(); g.Index[g.Shapes[i]] = i; }
        var next = new List<int>(); var dh = new List<sbyte>(); var maxY = new List<sbyte>(); var kind = new List<byte>();
        g.Offsets = new int[count * 7 + 1];
        for (var i = 0; i < count * 7; i++)
        {
            g.Offsets[i] = next.Count;
            var n = reader.ReadInt32();
            for (var j = 0; j < n; j++)
            {
                next.Add(reader.ReadInt32()); dh.Add(reader.ReadSByte()); maxY.Add(reader.ReadSByte()); kind.Add(reader.ReadByte());
            }
        }
        g.Offsets[count * 7] = next.Count;
        g.Next = next.ToArray(); g.DH = dh.ToArray(); g.MaxY = maxY.ToArray(); g.Kind = kind.ToArray();
        return g;
    }

    private static int Idx(int s, int h, int holdT) => (s * Heights + h) * 2 + holdT;

    /// <summary>P layers [0..maxN]; minKind filters which T-spins count (1 = all, 3 = TSD+).</summary>
    private static float[][] Solve(Graph g, int maxN, int minKind, int threads)
    {
        var count = g.Shapes.Length;
        var layers = new float[maxN + 1][];
        layers[0] = new float[count * Heights * 2];
        Array.Fill(layers[0], 1f);
        for (var n = 1; n <= maxN; n++)
        {
            var layerClock = Stopwatch.StartNew();
            var cur = new float[layers[0].Length];
            var prev = layers[n - 1];
            for (var sweep = 0; sweep < 100; sweep++)
            {
                var deltas = new ConcurrentBag<float>();
                Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = threads }, () => 0f, (s, _, maxDelta) =>
                {
                    for (var h = Heights - 1; h >= 0; h--)
                        for (var holdT = 1; holdT >= 0; holdT--)
                        {
                            var value = Value(g, s, h, holdT, cur, prev, minKind);
                            var i = Idx(s, h, holdT);
                            maxDelta = Math.Max(maxDelta, Math.Abs(value - cur[i]));
                            cur[i] = value;
                        }
                    return maxDelta;
                }, d => deltas.Add(d));
                var delta = deltas.Max();
                if (delta < 1e-5f) { Console.WriteLine($"n={n} converged sweeps={sweep + 1} seconds={layerClock.Elapsed.TotalSeconds:F1}"); break; }
                if (sweep == 99) Console.WriteLine($"n={n} not converged delta={delta}");
            }
            layers[n] = cur;
        }
        return layers;
    }

    private static float Value(Graph g, int s, int h, int holdT, float[] cur, float[] prev, int minKind)
    {
        var total = 0f;
        for (var p = 0; p < 7; p++)
        {
            var best = 0f;
            if (p != TIndex)
            {
                best = Best(g, s, p, h, holdT, cur, prev, minKind, spinsOnly: false);
                if (holdT == 1) best = Math.Max(best, Best(g, s, TIndex, h, 0, cur, prev, minKind, spinsOnly: true));
            }
            else
            {
                best = Best(g, s, TIndex, h, holdT, cur, prev, minKind, spinsOnly: true);
                if (holdT == 0) best = Math.Max(best, cur[Idx(s, h, 1)]);
            }
            total += best;
        }
        return total / 7f;
    }

    // For a T-spin move, the value comes from layer n-1 (prev) when it counts, else layer n.
    private static float Best(Graph g, int s, int p, int h, int holdAfter, float[] cur, float[] prev, int minKind, bool spinsOnly)
    {
        var best = 0f;
        for (var t = g.Offsets[s * 7 + p]; t < g.Offsets[s * 7 + p + 1]; t++)
        {
            var kind = g.Kind[t];
            if (spinsOnly && kind == 0) continue;
            if (h + g.MaxY[t] >= Ceiling) continue;
            var next = g.Next[t];
            if (next < 0) continue;
            var nh = h + g.DH[t];
            if (nh >= Heights) continue;
            var layer = kind >= minKind && kind != 0 ? prev : cur;
            best = Math.Max(best, layer[Idx(next, nh, holdAfter)]);
        }
        return best;
    }

    // ---------- phase 3: DP + Monte Carlo validation on concrete replay boards ----------
    public static void SolveAndValidate(string transPath, string boardsPath, string outPath, int maxN,
        int boardsLimit, int games, int threads)
    {
        var clock = Stopwatch.StartNew();
        var g = Load(transPath);
        Console.WriteLine($"loaded shapes={g.Shapes.Length} transitions={g.Next.Length} in {clock.Elapsed.TotalSeconds:F0}s");
        var outOfRange = g.Next.Count(n => n < 0);
        var layers = Solve(g, maxN, 1, threads);
        var tsdLayers = Solve(g, 2, 3, threads);
        Console.WriteLine($"dp done {clock.Elapsed.TotalSeconds:F0}s workingSetMB={Environment.WorkingSet / 1048576} gcHeapMB={GC.GetTotalMemory(false) / 1048576}");

        // distribution of P over all valid states (holdT=0)
        var summary = new JsonObject
        {
            ["shapes"] = g.Shapes.Length, ["transitions"] = g.Next.Length,
            ["transitions_out_of_range"] = outOfRange,
            ["dp_seconds"] = clock.Elapsed.TotalSeconds,
        };

        // pick replay boards (test split first) that fall inside the range
        var starts = new List<(int Bid, ushort[] Rows, int Shape, int H)>();
        var inRange = 0; var seen = 0;
        foreach (var line in File.ReadLines(boardsPath))
        {
            var item = JsonNode.Parse(line)!;
            if (item["split"]!.GetValue<string>() != "test") continue;
            seen++;
            var rows = item["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            var key = Abstract(rows, out var min);
            if (!g.Index.TryGetValue(key, out var shape) || min >= Heights) continue;
            inRange++;
            if (starts.Count < boardsLimit) starts.Add((item["bid"]!.GetValue<int>(), rows, shape, min));
        }
        summary["test_boards"] = seen;
        summary["test_boards_in_range_pct"] = Math.Round(100.0 * inRange / Math.Max(1, seen), 1);

        var results = new ConcurrentBag<JsonObject>();
        Parallel.ForEach(starts, new ParallelOptions { MaxDegreeOfParallelism = threads },
            () => (new ReachableLockEnumerator(reuseLocalGeometry: true, captureNonTRotationEndEdges: false, preallocateCollections: true), new TSpinRuleEvaluator()),
            (start, _, local) =>
            {
                var row = new JsonObject { ["bid"] = start.Bid, ["H"] = start.H };
                for (var n = 1; n <= Math.Min(3, maxN); n++)
                {
                    var predicted = layers[n][Idx(start.Shape, start.H, 0)];
                    var rng = new Random(start.Bid * 31 + n);
                    var success = 0;
                    for (var game = 0; game < games; game++)
                        if (Play(g, layers, start.Rows, n, rng, local.Item1, local.Item2)) success++;
                    row[$"P{n}_dp"] = Math.Round(predicted, 4);
                    row[$"P{n}_mc"] = Math.Round((double)success / games, 4);
                    // same start state, but played from the representative board (H filler rows with a
                    // covered hole each): separates start-board information loss from model error
                    var rep = RepresentativeAt(g.Shapes[start.Shape], start.H);
                    var repSuccess = 0;
                    for (var game = 0; game < games; game++)
                        if (Play(g, layers, rep, n, rng, local.Item1, local.Item2)) repSuccess++;
                    row[$"P{n}_mc_rep"] = Math.Round((double)repSuccess / games, 4);
                    var exactSuccess = 0;
                    for (var game = 0; game < games; game++)
                        if (Play(g, layers, rep, n, rng, local.Item1, local.Item2, exactOnly: true)) exactSuccess++;
                    row[$"P{n}_mc_rep_exact"] = Math.Round((double)exactSuccess / games, 4);
                }
                row["P1_tsd_plus_dp"] = Math.Round(tsdLayers[1][Idx(start.Shape, start.H, 0)], 4);
                row["V_dp"] = Math.Round(Enumerable.Range(1, maxN).Sum(n => layers[n][Idx(start.Shape, start.H, 0)]), 3);
                results.Add(row);
                return local;
            }, _ => { });
        var list = results.OrderBy(r => r["bid"]!.GetValue<int>()).ToList();
        for (var n = 1; n <= Math.Min(3, maxN); n++)
        {
            var dp = list.Average(r => r[$"P{n}_dp"]!.GetValue<double>());
            var mc = list.Average(r => r[$"P{n}_mc"]!.GetValue<double>());
            var mae = list.Average(r => Math.Abs(r[$"P{n}_dp"]!.GetValue<double>() - r[$"P{n}_mc"]!.GetValue<double>()));
            summary[$"P{n}"] = new JsonObject { ["mean_dp"] = Math.Round(dp, 4), ["mean_mc"] = Math.Round(mc, 4), ["mean_abs_diff"] = Math.Round(mae, 4) };
            var rep = list.Average(r => r[$"P{n}_mc_rep"]!.GetValue<double>());
            summary[$"P{n}"]!["mean_mc_representative"] = Math.Round(rep, 4);
            var exact = list.Average(r => r[$"P{n}_mc_rep_exact"]!.GetValue<double>());
            var exactMae = list.Average(r => Math.Abs(r[$"P{n}_dp"]!.GetValue<double>() - r[$"P{n}_mc_rep_exact"]!.GetValue<double>()));
            summary[$"P{n}"]!["mean_mc_representative_exact_rules"] = Math.Round(exact, 4);
            summary[$"P{n}"]!["mean_abs_diff_exact_rules"] = Math.Round(exactMae, 4);
            Console.WriteLine($"P{n}: mean dp={dp:F4} mc={mc:F4} mc_rep={rep:F4} mc_rep_exact={exact:F4} |diff|={mae:F4} |diff_exact|={exactMae:F4}");
        }
        summary["validated_boards"] = list.Count;
        summary["games_per_board_per_n"] = games;
        summary["boards"] = new JsonArray(list.Select(r => (JsonNode)r).ToArray());
        summary["total_seconds"] = clock.Elapsed.TotalSeconds;
        File.WriteAllText(outPath, summary.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"done {clock.Elapsed.TotalSeconds:F0}s");
    }

    /// <summary>True when the board above its lowest column equals the representative of its state.</summary>
    public static bool IsExact(ushort[] rows, long key, int min)
    {
        var rep = Representative(key, out _);
        for (var y = 0; y + min < rows.Length; y++)
            if (rows[y + min] != rep[y]) return false;
        return true;
    }

    /// <summary>Bellman check: DP value vs one-step expectation recomputed on the lifted board.</summary>
    public static void Bellman(string transPath, int samples)
    {
        var g = Load(transPath);
        var layers = Solve(g, 3, 1, 28);
        var rng = new Random(11);
        var enumerator = new ReachableLockEnumerator(reuseLocalGeometry: true, captureNonTRotationEndEdges: false, preallocateCollections: true);
        var evaluator = new TSpinRuleEvaluator();
        double sumAbs = 0, maxAbs = 0; var count = 0;
        for (var i = 0; i < samples; i++)
        {
            var s = rng.Next(g.Shapes.Length);
            var h = rng.Next(12, 20);
            var hold = rng.Next(2);
            var need = rng.Next(1, 4);
            var rows = RepresentativeAt(g.Shapes[s], h);
            var board = UseFast ? null : Snapshot(rows);
            var total = 0.0;
            for (var p = 0; p < 7; p++)
            {
                var best = 0.0;
                void Consider(int piece, int holdAfter)
                {
                    foreach (var move in Moves(rows, board, piece, enumerator, evaluator))
                    {
                        if (move.MaxY >= Ceiling) continue;
                        var spin = move.Kind != 0;
                        var key = Abstract(move.After, out var min);
                        if (!IsExact(move.After, key, min) || !g.Index.TryGetValue(key, out var next) || min >= Heights) continue;
                        var layer = layers[need - (spin ? 1 : 0)];
                        best = Math.Max(best, layer[Idx(next, min, holdAfter)]);
                    }
                }
                if (p != TIndex) { Consider(p, hold); if (hold == 1) Consider(TIndex, 0); }
                else { Consider(TIndex, hold); if (hold == 0) best = Math.Max(best, layers[need][Idx(s, h, 1)]); }
                total += best;
            }
            var dp = layers[need][Idx(s, h, hold)];
            var diff = Math.Abs(total / 7 - dp);
            sumAbs += diff; maxAbs = Math.Max(maxAbs, diff); count++;
            if (diff > 0.01 && count < 12) Console.WriteLine($"s={s} h={h} hold={hold} need={need} dp={dp:F4} onestep={total / 7:F4}");
        }
        Console.WriteLine($"bellman samples={count} meanAbs={sumAbs / count:F5} maxAbs={maxAbs:F5}");
        Trace = true;
        for (var i = 0; i < 6; i++)
        {
            int s;
            do s = rng.Next(g.Shapes.Length); while (layers[1][Idx(s, 0, 0)] < 0.2f);
            var rows = RepresentativeAt(g.Shapes[s], 0);
            var wins = 0;
            for (var game = 0; game < 400; game++) if (Play(g, layers, rows, 1, rng, enumerator, evaluator, exactOnly: true)) wins++;
            Console.WriteLine($"s={s} dpP1={layers[1][Idx(s, 0, 0)]:F3} mcExactP1={wins / 400.0:F3} steps={TraceSteps} meanCur={TraceCur / TraceSteps:F4} meanChosen={TraceChosen / TraceSteps:F4} unknown={TraceUnknown} inexactCurrent={TraceInexactCurrent}");
            TraceSteps = TraceUnknown = TraceInexactCurrent = 0; TraceCur = TraceChosen = 0;
        }
    }

    /// <summary>Compares stored transitions with moves recomputed on the lifted representative board.</summary>
    public static void Check(string transPath, int samples, int h)
    {
        var g = Load(transPath);
        var rng = new Random(7);
        var enumerator = new ReachableLockEnumerator(reuseLocalGeometry: true, captureNonTRotationEndEdges: false, preallocateCollections: true);
        var evaluator = new TSpinRuleEvaluator();
        int same = 0, differ = 0;
        var examples = new List<string>();
        for (var i = 0; i < samples; i++)
        {
            var s = rng.Next(g.Shapes.Length);
            var rows = RepresentativeAt(g.Shapes[s], h);
            var board = UseFast ? null : Snapshot(rows);
            for (var p = 0; p < 7; p++)
            {
                var stored = new HashSet<(int, int, int, int)>();
                for (var t = g.Offsets[s * 7 + p]; t < g.Offsets[s * 7 + p + 1]; t++)
                    if (g.Next[t] >= 0) stored.Add((g.Next[t], g.DH[t], g.MaxY[t], g.Kind[t]));
                var live = new HashSet<(int, int, int, int)>();
                foreach (var move in Moves(rows, board, p, enumerator, evaluator))
                {
                    var key = Abstract(move.After, out var min);
                    if (!IsExact(move.After, key, min) || !g.Index.TryGetValue(key, out var next)) continue;
                    live.Add((next, min - h, move.MaxY - h, move.Kind));
                }
                if (stored.SetEquals(live)) same++;
                else
                {
                    differ++;
                    if (examples.Count < 5)
                        examples.Add($"s={s} p={p} storedOnly={string.Join(";", stored.Except(live))} liveOnly={string.Join(";", live.Except(stored))}");
                }
            }
        }
        Console.WriteLine($"h={h} same={same} differ={differ}");
        foreach (var e in examples) Console.WriteLine(e);
    }

    private static ushort[] RepresentativeAt(long key, int h)
    {
        var rel = Representative(key, out _);
        var tallest = Array.IndexOf(ColumnHeights(rel), ColumnHeights(rel).Max());
        var rows = new ushort[40];
        // filler rows keep one covered hole under the tallest column, so they never clear and
        // never open a deeper well under the lowest column
        for (var y = 0; y < h; y++) rows[y] = (ushort)(0x3FF & ~(1 << tallest));
        for (var y = 0; y + h < 40; y++) rows[y + h] = rel[y];
        return rows;
    }

    /// <summary>Plays the concrete board with the DP policy; true when >= target T-spins happen.</summary>
    private static double OneStep(Graph g, float[][] layers, ushort[] rows, int hold, int need,
        ReachableLockEnumerator enumerator, TSpinRuleEvaluator evaluator, int? onlyPiece = null, List<string>? log = null)
    {
        var board = UseFast ? null : Snapshot(rows);
        var key0 = Abstract(rows, out var h);
        var s0 = g.Index[key0];
        var total = 0.0;
        for (var p = 0; p < 7; p++)
        {
            if (onlyPiece is { } op && op != p) continue;
            var best = 0.0;
            void Consider(int piece, int holdAfter)
            {
                foreach (var move in Moves(rows, board, piece, enumerator, evaluator))
                {
                    if (move.MaxY >= Ceiling) continue;
                    var spin = move.Kind != 0;
                    var key = Abstract(move.After, out var min);
                    if (!IsExact(move.After, key, min) || !g.Index.TryGetValue(key, out var next) || min >= Heights) continue;
                    var v = (double)layers[need - (spin ? 1 : 0)][Idx(next, min, holdAfter)];
                    log?.Add($"piece={piece} next={next} dh={min - h} maxY={move.MaxY - h} kind={move.Kind} v={v:F4}");
                    best = Math.Max(best, v);
                }
            }
            if (p != TIndex) { Consider(p, hold); if (hold == 1) Consider(TIndex, 0); }
            else { Consider(TIndex, hold); if (hold == 0) best = Math.Max(best, layers[need][Idx(s0, h, 1)]); }
            total += best;
        }
        return onlyPiece is null ? total / 7 : total;
    }

    public static int TraceDumps;

    public static bool Trace;
    public static long TraceSteps, TraceUnknown, TraceInexactCurrent;
    public static double TraceCur, TraceChosen;

    private static bool Play(Graph g, float[][] layers, ushort[] start, int target, Random rng,
        ReachableLockEnumerator enumerator, TSpinRuleEvaluator evaluator, bool exactOnly = false)
    {
        var rows = (ushort[])start.Clone();
        var holdT = 0;
        var achieved = 0;
        for (var step = 0; step < 300; step++)
        {
            var p = rng.Next(7);
            var board = UseFast ? null : Snapshot(rows);
            var need = target - achieved;
            var bestValue = -1f;
            ushort[]? bestRows = null;
            var bestHold = holdT;
            var bestSpin = false;
            void Consider(int piece, int holdAfter)
            {
                foreach (var move in Moves(rows, board, piece, enumerator, evaluator))
                {
                    if (move.MaxY >= Ceiling) continue;
                    var spin = move.Kind != 0;
                    if (piece == TIndex && !spin) continue;
                    var remaining = need - (spin ? 1 : 0);
                    float value;
                    if (remaining <= 0)
                    {
                        if (exactOnly)
                        {
                            var k0 = Abstract(move.After, out var m0);
                            if (!IsExact(move.After, k0, m0) || !g.Index.ContainsKey(k0)) continue;
                        }
                        value = 2f; // goal reached
                    }
                    else
                    {
                        var key = Abstract(move.After, out var min);
                        if (exactOnly && (!IsExact(move.After, key, min) || !g.Index.ContainsKey(key))) continue;
                        value = g.Index.TryGetValue(key, out var s) && min < Heights ? layers[remaining][Idx(s, min, holdAfter)] : 0f;
                    }
                    if (value > bestValue) { bestValue = value; bestRows = move.After; bestHold = holdAfter; bestSpin = spin; }
                }
            }
            if (p != TIndex)
            {
                Consider(p, holdT);
                if (holdT == 1) Consider(TIndex, 0);
            }
            else
            {
                Consider(TIndex, holdT);
                if (holdT == 0)
                {
                    var key = Abstract(rows, out var min);
                    var value = g.Index.TryGetValue(key, out var s) && min < Heights ? layers[need][Idx(s, min, 1)] : 0f;
                    if (value > bestValue) { bestValue = value; bestRows = rows; bestHold = 1; bestSpin = false; }
                }
            }
            if (exactOnly && Trace)
            {
                var ck = Abstract(rows, out var cmin);
                var cur = g.Index.TryGetValue(ck, out var cs) && cmin < Heights ? layers[need][Idx(cs, cmin, holdT)] : -1f;
                TraceSteps++;
                TraceCur += cur;
                TraceChosen += bestRows is null ? 0 : Math.Min(1f, bestValue);
                if (cur < 0) TraceUnknown++;
                if (!IsExact(rows, ck, cmin)) TraceInexactCurrent++;
                if (cur >= 0 && TraceDumps < 2)
                {
                    var one = OneStep(g, layers, rows, holdT, need, enumerator, evaluator);
                    if (Math.Abs(one - cur) > 1e-4)
                    {
                        TraceDumps++;
                        var rep = RepresentativeAt(g.Shapes[cs], cmin);
                        Console.WriteLine($"MISMATCH need={need} hold={holdT} H={cmin} dp={cur:F4} onestepConcrete={one:F4} onestepRep={OneStep(g, layers, rep, holdT, need, enumerator, evaluator):F4}");
                        for (var y = Math.Min(25, rows.Length - 1); y >= 0; y--)
                            Console.WriteLine($"{y,2} {Convert.ToString(rows[y], 2).PadLeft(10, '0')}  {Convert.ToString(rep[y], 2).PadLeft(10, '0')}");
                        for (var pp = 0; pp < 7; pp++)
                        {
                            var a = new List<string>(); var b = new List<string>();
                            var va = OneStep(g, layers, rows, holdT, need, enumerator, evaluator, pp, a);
                            var vb = OneStep(g, layers, rep, holdT, need, enumerator, evaluator, pp, b);
                            if (Math.Abs(va - vb) > 1e-6)
                                Console.WriteLine($"piece {pp}: concrete={va:F4} rep={vb:F4} concreteOnly=[{string.Join(" | ", a.Except(b))}] repOnly=[{string.Join(" | ", b.Except(a))}]");
                        }
                    }
                }
            }
            if (bestRows is null) return false;
            rows = bestRows;
            holdT = bestHold;
            if (bestSpin) achieved++;
            if (achieved >= target) return true;
        }
        return false;
    }
}
