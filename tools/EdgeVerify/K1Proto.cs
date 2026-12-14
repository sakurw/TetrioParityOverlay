// k1-proto: K=1 prototype of "keep rows below the lowest column" (research doc §10.10, below-min-study follow-up)
// for the 7-bag B4 world (pilot5 = AbstractFull, layers-bag5).
//
// State = (shape, row, h, hold, bag): shape = B4 key (relative heights + roof bits, AbstractFull), row = the 10-bit
// row directly below the lowest column (row min-1), or Floor (0x400) = "solid below the surface" (the real floor at
// h = 0; at h > 0 it is the K=1 truncation: rows below the known row are assumed solid).
// Valid rows: every column at the lowest height has its row-(min-1) cell filled, and the row is not full. All such
// rows over all B4 shapes are 7.55M pairs (276x), too many, so the pair set is the BFS closure under the model's own
// transitions from these seeds: (shape, Floor) for every B4 shape, (shape, filler row) (RepresentativeAt filler:
// hole under the tallest column) for every non-flat B4 shape, and the (shape, row) of every bag-mc start.
// Transitions: board = known row at y=0 (none for Floor) + shape representative on top, physical floor below;
// FastReach moves (non-T clears forbidden, T must spin and clear), child abstraction AbstractFull + IsExact (as
// pilot5); child row = after[min'-1] (Floor when min' = 0); dh / maxY relative to the surface; children outside B4
// are dead ends (dropped); stall rule as pilot (same pair, dh 0, no spin).
// Check: on Floor pairs the edges projected to (shape, dh, maxY, kind) must equal the exported pilot5 B4 graph.
// DP: as BagLayerOrdered (bag set order, full hold, spins read layer n-1, target 2), values stored as uint16
// (v * 65535), pass loop until the full-set block changes by <= 1 unit.
// MC: bag-mc "any / tallest" (same 527 starts, same RNG streams, same policy) with the K=1 lookup: a real board
// reads its own row min-1 (pairs outside the closure read 0 and are counted). Also plays on the K=1 graph.
//
// Command
//   k1-proto <layersDir> <boards.jsonl> <out.json> <maxN> <randomStates> <games> <threads> <maxGB> --fast
//     maxN = 0: BFS + graph check only. maxGB: refuse the DP when maxN layers of uint16 exceed it.
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Nodes;

internal static partial class Pilot
{
    private const ushort K1Floor = 0x400;
    private const int K1Per = Heights * 8 * 127; // values per pair
    private const int K1ChunkShift = 12;          // 4096 pairs per chunk

    private sealed class K1Layer
    {
        public readonly ushort[][] Chunks;
        public K1Layer(int pairs)
        {
            var n = (pairs + (1 << K1ChunkShift) - 1) >> K1ChunkShift;
            Chunks = new ushort[n][];
            for (var c = 0; c < n; c++) Chunks[c] = new ushort[Math.Min(1 << K1ChunkShift, pairs - (c << K1ChunkShift)) * K1Per];
        }
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public ushort Raw(int pr, int off) => Chunks[pr >> K1ChunkShift][(pr & ((1 << K1ChunkShift) - 1)) * K1Per + off];
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public float Get(int pr, int off) => Raw(pr, off) * (1f / 65535f);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void SetRaw(int pr, int off, ushort v) => Chunks[pr >> K1ChunkShift][(pr & ((1 << K1ChunkShift) - 1)) * K1Per + off] = v;
    }

    private sealed class K1Graph
    {
        public long[] Pairs = [];
        public Dictionary<long, int> Index = new();
        public int[] Offsets = [];
        public int[] Next = [];
        public sbyte[] DH = [];
        public sbyte[] MaxY = [];
        public byte[] Kind = [];
    }

    private static long K1Pack(int s, int row) => (long)s << 11 | (uint)row;
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int K1Off(int h, int hold, int b) => (h * 8 + hold) * 127 + b;

    private static ushort[] K1Board(long key, int row, out int off)
    {
        var rel = Representative(key, out _);
        var rows = new ushort[40];
        off = row == K1Floor ? 0 : 1;
        if (off == 1) rows[0] = (ushort)row;
        for (var y = 0; y + off < 40; y++) rows[y + off] = rel[y];
        return rows;
    }

    // rows with more than K1MaxHoles empty cells are projected to Floor (K=0 behaviour for them)
    private static int K1MaxHoles = 10;
    private static long K1Projected;
    private static int K1Row(ushort[] rows, int min)
    {
        if (min < 1) return K1Floor;
        var row = rows[min - 1];
        if (System.Numerics.BitOperations.PopCount((uint)(~row & 0x3FF)) <= K1MaxHoles) return row;
        Interlocked.Increment(ref K1Projected);
        return K1Floor;
    }

    // edges of one pair per piece: (child pair key, dh, maxY, kind); dead ends dropped
    private static (long Child, sbyte DH, sbyte MaxY, byte Kind)[][] K1Expand(long[] shapes, Dictionary<long, int> index, long pair,
        ref long inexact, ref long dead)
    {
        var s = (int)(pair >> 11); var row = (int)(pair & 0x7FF);
        var rows = K1Board(shapes[s], row, out var off);
        var result = new (long, sbyte, sbyte, byte)[7][];
        for (var p = 0; p < 7; p++)
        {
            var set = new HashSet<(long, sbyte, sbyte, byte)>();
            foreach (var move in FastReach.Moves(rows, p))
            {
                var key = AbstractFull(move.After, out var min);
                if (!IsExact(move.After, key, min)) { inexact++; continue; }
                if (!index.TryGetValue(key, out var ns)) { dead++; continue; }
                var child = K1Pack(ns, K1Row(move.After, min));
                var dh = min - off;
                if (child == pair && dh == 0 && move.Kind == 0) continue;
                set.Add((child, (sbyte)dh, (sbyte)(move.MaxY - off), move.Kind));
            }
            result[p] = set.ToArray();
        }
        return result;
    }

    public static void K1Proto(string layersDir, string boardsPath, string outPath, int maxN, int randomStates, int games, int threads, double maxGB, int maxHoles = 10)
    {
        if (!UseFast) throw new ArgumentException("k1-proto requires --fast");
        K1MaxHoles = maxHoles;
        var clock = Stopwatch.StartNew();
        var opts = new ParallelOptions { MaxDegreeOfParallelism = threads };
        var meta = JsonNode.Parse(File.ReadAllText(Path.Combine(layersDir, "meta.json")))!;
        if (meta["mode"]!.GetValue<string>() != "bag") throw new ArgumentException("layers are not bag mode");
        var shapeCount = meta["shapes"]!.GetValue<int>();
        var size0 = meta["size"]!.GetValue<long>();
        var max0 = meta["max_n"]!.GetValue<int>();
        var bag = MakeBag("full");
        long Idx0(int s, int h, int hold, int b) => (((long)s * Heights + h) * 8 + hold) * 127 + b;
        var index = new Dictionary<long, int>();
        var shapes = new long[shapeCount];
        using (var r = new BinaryReader(File.OpenRead(Path.Combine(layersDir, "shapes.bin"))))
            for (var s = 0; s < shapeCount; s++)
            {
                var hs = new int[10];
                for (var x = 0; x < 10; x++) hs[x] = r.ReadSByte();
                var roof = r.ReadInt16(); r.ReadSByte();
                shapes[s] = Encode(hs, roof);
                index[shapes[s]] = s;
            }

        // ---- starts (exactly as bag-mc any/tallest), K=0 predictions read from layers-bag5 ----
        var starts = new List<(string Kind, int Id, ushort[] Rows, int S, int H, int Hold, int B)>();
        {
            var layer1 = new float[size0];
            using (var fs = File.OpenRead(Path.Combine(layersDir, "layers.f32")))
                for (long i = 0; i < size0; i += 1 << 22)
                    fs.ReadExactly(System.Runtime.InteropServices.MemoryMarshal.AsBytes(layer1.AsSpan((int)i, (int)Math.Min(1 << 22, size0 - i))));
            var seenRows = new HashSet<string>(); var seenState = new HashSet<(int, int)>();
            foreach (var line in File.ReadLines(boardsPath))
            {
                var item = JsonNode.Parse(line)!;
                var rows = item["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
                if (!seenRows.Add(string.Join(",", rows))) continue;
                var key = AbstractFull(rows, out var min);
                if (min >= Heights || !IsExact(rows, key, min)) continue;
                if (!index.TryGetValue(key, out var s) || !seenState.Add((s, min))) continue;
                starts.Add(("replay", item["bid"]!.GetValue<int>(), rows, s, min, HoldEmpty, 126));
            }
            var replayCount = starts.Count;
            var rng0 = new Random(20261213);
            while (starts.Count < replayCount + randomStates)
            {
                var s = rng0.Next(shapeCount); var h = rng0.Next(Heights); var hold = rng0.Next(8); var b = rng0.Next(127);
                if (layer1[Idx0(s, h, hold, b)] < 0.02f) continue;
                var rows = RepresentativeAt(shapes[s], h);
                var key = AbstractFull(rows, out var min);
                if (key != shapes[s] || min != h || !IsExact(rows, key, min)) continue;
                starts.Add(("random", 1_000_000 + starts.Count, rows, s, h, hold, b));
            }
            Console.WriteLine($"starts replay={replayCount} random={randomStates}");
        }
        GC.Collect();
        var pred0 = new double[starts.Count, max0 + 1];
        using (var fs = File.OpenRead(Path.Combine(layersDir, "layers.f32")))
        {
            var buf = new byte[4];
            for (var i = 0; i < starts.Count; i++)
                for (var n = 1; n <= max0; n++)
                {
                    fs.Position = ((n - 1) * size0 + Idx0(starts[i].S, starts[i].H, starts[i].Hold, starts[i].B)) * 4;
                    fs.ReadExactly(buf);
                    pred0[i, n] = BitConverter.ToSingle(buf);
                }
        }

        // ---- BFS closure of (shape, row) pairs ----
        var g = new K1Graph();
        var pairs = new List<long>();
        var perPair = new List<(long, sbyte, sbyte, byte)[][]>();
        void AddPair(long p) { if (g.Index.TryAdd(p, pairs.Count)) pairs.Add(p); }
        for (var s = 0; s < shapeCount; s++)
        {
            AddPair(K1Pack(s, K1Floor));
            Representative(shapes[s], out var relMax);
            if (relMax >= 1) AddPair(K1Pack(s, RepresentativeAt(shapes[s], 1)[0]));
        }
        var seedShapeRows = pairs.Count;
        foreach (var st in starts) AddPair(K1Pack(st.S, K1Row(st.Rows, st.H)));
        Console.WriteLine($"seeds: shape seeds={seedShapeRows} +starts={pairs.Count - seedShapeRows}");
        long inexact = 0, dead = 0, edgeCount = 0;
        var processed = 0; var level = 0;
        while (processed < pairs.Count)
        {
            var end = pairs.Count;
            var res = new (long, sbyte, sbyte, byte)[end - processed][][];
            var from = processed;
            Parallel.For(from, end, opts, () => (0L, 0L), (i, _, acc) =>
            {
                long ie = 0, de = 0;
                res[i - from] = K1Expand(shapes, index, pairs[i], ref ie, ref de);
                return (acc.Item1 + ie, acc.Item2 + de);
            }, acc => { Interlocked.Add(ref inexact, acc.Item1); Interlocked.Add(ref dead, acc.Item2); });
            foreach (var r in res)
                foreach (var list in r)
                    foreach (var e in list) { AddPair(e.Item1); edgeCount++; }
            perPair.AddRange(res);
            processed = end;
            Console.WriteLine($"  bfs level={level++} pairs={pairs.Count} expanded={processed} edges={edgeCount} ({clock.Elapsed.TotalSeconds:F0}s)");
        }
        g.Pairs = pairs.ToArray();
        var P = g.Pairs.Length;
        g.Offsets = new int[P * 7 + 1];
        g.Next = new int[edgeCount]; g.DH = new sbyte[edgeCount]; g.MaxY = new sbyte[edgeCount]; g.Kind = new byte[edgeCount];
        {
            var k = 0;
            for (var i = 0; i < P; i++)
                for (var p = 0; p < 7; p++)
                {
                    g.Offsets[i * 7 + p] = k;
                    foreach (var e in perPair[i][p]) { g.Next[k] = g.Index[e.Item1]; g.DH[k] = e.Item2; g.MaxY[k] = e.Item3; g.Kind[k] = e.Item4; k++; }
                }
            g.Offsets[P * 7] = k;
        }
        perPair = null!;
        var rowsPerShape = new int[shapeCount];
        foreach (var p in g.Pairs) rowsPerShape[(int)(p >> 11)]++;
        var spinEdges = g.Kind.Count(k => k != 0);
        Console.WriteLine($"closure pairs={P} ({P / (double)shapeCount:F2}x shapes; rows/shape max={rowsPerShape.Max()} median={rowsPerShape.OrderBy(x => x).ElementAt(shapeCount / 2)}) edges={edgeCount} spinEdges={spinEdges} inexactMoves={inexact} deadMoves={dead} ({clock.Elapsed.TotalSeconds:F0}s)");
        var holeHist = new long[11];
        foreach (var p in g.Pairs) if ((p & 0x7FF) != K1Floor) holeHist[System.Numerics.BitOperations.PopCount((uint)(~p & 0x3FF))]++;
        Console.WriteLine($"maxHoles={K1MaxHoles} rowsProjectedToFloor(during BFS)={K1Projected} pairs by row holes 1..9=[{string.Join(",", holeHist.Skip(1).Take(9))}] floorPairs={g.Pairs.Count(p => (p & 0x7FF) == K1Floor)}");

        // ---- check: Floor pairs projected to shapes == exported pilot5 B4 graph (live edges, stall rule) ----
        {
            int[] ReadI32(string name) => System.Runtime.InteropServices.MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(layersDir, name))).ToArray();
            sbyte[] ReadI8(string name) => (sbyte[])(Array)File.ReadAllBytes(Path.Combine(layersDir, name));
            var gOff = ReadI32("offsets.i32"); var gNext = ReadI32("next.i32"); var gDh = ReadI8("dh.i8"); var gMaxY = ReadI8("maxy.i8");
            var gKind = File.ReadAllBytes(Path.Combine(layersDir, "kind.u8"));
            long same = 0, differ = 0; var ex = new List<string>();
            for (var s = 0; s < shapeCount; s++)
            {
                var pr = g.Index[K1Pack(s, K1Floor)];
                for (var p = 0; p < 7; p++)
                {
                    var a = new HashSet<(int, int, int, int)>();
                    for (var t = gOff[s * 7 + p]; t < gOff[s * 7 + p + 1]; t++) if (gNext[t] >= 0) a.Add((gNext[t], gDh[t], gMaxY[t], gKind[t]));
                    var b = new HashSet<(int, int, int, int)>();
                    for (var t = g.Offsets[pr * 7 + p]; t < g.Offsets[pr * 7 + p + 1]; t++) b.Add(((int)(g.Pairs[g.Next[t]] >> 11), g.DH[t], g.MaxY[t], g.Kind[t]));
                    if (a.SetEquals(b)) same++;
                    else { differ++; if (ex.Count < 5) ex.Add($"s={s} p={p} k0Only={string.Join(";", a.Except(b))} k1Only={string.Join(";", b.Except(a))}"); }
                }
            }
            Console.WriteLine($"check Floor-pair projection vs pilot5 B4 graph: shapePieces same={same} differ={differ}");
            foreach (var e in ex) Console.WriteLine("  " + e);
        }

        var bytesPerLayer = (double)P * K1Per * 2;
        Console.WriteLine($"layer size={(long)P * K1Per:N0} values = {bytesPerLayer / 1e9:F2} GB (uint16); maxN={maxN} needs {bytesPerLayer * maxN / 1e9:F2} GB");
        var summary = new JsonObject
        {
            ["layers0"] = layersDir, ["k"] = 1, ["pairs"] = P, ["shapes"] = shapeCount, ["pairs_per_shape"] = Math.Round(P / (double)shapeCount, 3),
            ["edges"] = edgeCount, ["spin_edges"] = spinEdges, ["value_type"] = "uint16 (v*65535)", ["layer_gb"] = Math.Round(bytesPerLayer / 1e9, 2),
            ["max_row_holes"] = K1MaxHoles, ["pairs_by_row_holes_1_9"] = new JsonArray(holeHist.Skip(1).Take(9).Select(x => (JsonNode)x).ToArray()),
        };
        if (maxN == 0) { File.WriteAllText(outPath, summary.ToJsonString(new JsonSerializerOptions { WriteIndented = true })); return; }
        if (bytesPerLayer * maxN / 1e9 > maxGB) throw new InvalidOperationException($"DP needs {bytesPerLayer * maxN / 1e9:F1} GB > {maxGB} GB");

        // ---- DP ----
        var minH = new int[P];
        for (var i = 0; i < P; i++) minH[i] = (g.Pairs[i] & 0x7FF) == K1Floor ? 0 : 1;
        var layers = new K1Layer[maxN + 1];
        var dpInfo = new JsonArray();
        for (var n = 1; n <= maxN; n++)
        {
            var cur = new K1Layer(P); var prev = n > 1 ? layers[n - 1] : null;
            var lc = Stopwatch.StartNew();
            var order = Enumerable.Range(1, 126).OrderBy(set => System.Numerics.BitOperations.PopCount((uint)set)).ToArray();
            var passes = 0; var lastDelta = 0;
            for (var pass = 0; pass < 200; pass++)
            {
                passes++;
                foreach (var set in order)
                {
                    var b = set - 1;
                    Parallel.For(0, P, opts, pr =>
                    {
                        for (var h = minH[pr]; h < Heights; h++)
                            for (var hold = 0; hold < 8; hold++)
                                cur.SetRaw(pr, K1Off(h, hold, b), K1Quant(K1Value(g, bag, pr, h, hold, b, cur, prev)));
                    });
                }
                var md = 0;
                var gate = new object();
                Parallel.For(0, P, opts, () => 0, (pr, _, m) =>
                {
                    for (var h = minH[pr]; h < Heights; h++)
                        for (var hold = 0; hold < 8; hold++)
                        {
                            var o = K1Off(h, hold, 126);
                            var v = K1Quant(K1Value(g, bag, pr, h, hold, 126, cur, prev));
                            m = Math.Max(m, Math.Abs(v - cur.Raw(pr, o)));
                            cur.SetRaw(pr, o, v);
                        }
                    return m;
                }, m => { lock (gate) md = Math.Max(md, m); });
                lastDelta = md;
                Console.WriteLine($"  P{n} pass={passes} fullSetMaxDelta={md} units ({lc.Elapsed.TotalSeconds:F0}s)");
                if (md <= 1) break;
            }
            layers[n] = cur;
            double sum = 0; long cnt = 0;
            for (var pr = 0; pr < P; pr++) for (var h = minH[pr]; h < Heights; h++) for (var hold = 0; hold < 8; hold++) for (var b = 0; b < 127; b++) { sum += cur.Get(pr, K1Off(h, hold, b)); cnt++; }
            Console.WriteLine($"P{n} solved passes={passes} lastDelta={lastDelta} mean={sum / cnt:F4} ({lc.Elapsed.TotalSeconds:F0}s)");
            dpInfo.Add(new JsonObject { ["n"] = n, ["passes"] = passes, ["last_delta_units"] = lastDelta, ["mean_all_valid"] = Math.Round(sum / cnt, 5), ["seconds"] = Math.Round(lc.Elapsed.TotalSeconds, 1) });
        }
        summary["dp"] = dpInfo;

        // ---- MC (bag-mc any/tallest with the K=1 lookup) ----
        long lookups = 0, lookupInB4 = 0, lookupMiss = 0;
        K1Projected = 0;
        float Lookup(ushort[] rows, int n, int hold, int b)
        {
            Interlocked.Increment(ref lookups);
            var key = AbstractFull(rows, out var min);
            if (min >= Heights || !index.TryGetValue(key, out var s)) return 0f;
            Interlocked.Increment(ref lookupInB4);
            if (!g.Index.TryGetValue(K1Pack(s, K1Row(rows, min)), out var pr)) { Interlocked.Increment(ref lookupMiss); return 0f; }
            return layers[n].Get(pr, K1Off(min, hold, b));
        }
        bool Play(ushort[] start, int hold0, int b0, int target, Random rng)
        {
            var rows = (ushort[])start.Clone();
            var hold = hold0; var set = b0 + 1; var achieved = 0;
            for (var step = 0; step < 300; step++)
            {
                var k = rng.Next(System.Numerics.BitOperations.PopCount((uint)set));
                var p = 0;
                for (var q = 0; q < 7; q++) if ((set >> q & 1) != 0 && k-- == 0) { p = q; break; }
                var bn = bag.Next[set - 1, p];
                var need = target - achieved;
                var bestValue = -1f; ushort[]? bestRows = null; var bestHold = hold; var bestSpin = false;
                void Consider(int piece, int holdAfter)
                {
                    foreach (var move in Moves(rows, null, piece, null!, null!))
                    {
                        if (move.MaxY >= Ceiling) continue;
                        var spin = move.Kind != 0;
                        if (piece == TIndex && !spin) continue;
                        var remaining = need - (spin ? 1 : 0);
                        var value = remaining <= 0 ? 2f : Lookup(move.After, remaining, holdAfter, bn);
                        if (value > bestValue) { bestValue = value; bestRows = move.After; bestHold = holdAfter; bestSpin = spin; }
                    }
                }
                Consider(p, hold);
                if (hold == HoldEmpty)
                {
                    var value = Lookup(rows, need, p, bn);
                    if (value > bestValue) { bestValue = value; bestRows = rows; bestHold = p; bestSpin = false; }
                }
                else if (hold != p) Consider(hold, p);
                if (bestRows is null) return false;
                rows = bestRows; hold = bestHold; set = bn + 1;
                if (bestSpin) achieved++;
                if (achieved >= target) return true;
            }
            return false;
        }
        bool PlayGraph(int pr0, int h0, int hold0, int b0, int target, Random rng)
        {
            int pr = pr0, h = h0, hold = hold0, set = b0 + 1, achieved = 0;
            for (var step = 0; step < 300; step++)
            {
                var k = rng.Next(System.Numerics.BitOperations.PopCount((uint)set));
                var p = 0;
                for (var q = 0; q < 7; q++) if ((set >> q & 1) != 0 && k-- == 0) { p = q; break; }
                var bn = bag.Next[set - 1, p];
                var need = target - achieved;
                var bestValue = -1f; int bp = -1, bh = 0, bHold = hold; var bSpin = false;
                void Consider(int piece, int holdAfter)
                {
                    for (var t = g.Offsets[pr * 7 + piece]; t < g.Offsets[pr * 7 + piece + 1]; t++)
                    {
                        if (h + g.MaxY[t] >= Ceiling) continue;
                        var spin = g.Kind[t] != 0;
                        if (piece == TIndex && !spin) continue;
                        var nh = h + g.DH[t];
                        if (nh >= Heights) continue;
                        var remaining = need - (spin ? 1 : 0);
                        var value = remaining <= 0 ? 2f : layers[remaining].Get(g.Next[t], K1Off(nh, holdAfter, bn));
                        if (value > bestValue) { bestValue = value; bp = g.Next[t]; bh = nh; bHold = holdAfter; bSpin = spin; }
                    }
                }
                Consider(p, hold);
                if (hold == HoldEmpty)
                {
                    var value = layers[need].Get(pr, K1Off(h, p, bn));
                    if (value > bestValue) { bestValue = value; bp = pr; bh = h; bHold = p; bSpin = false; }
                }
                else if (hold != p) Consider(hold, p);
                if (bp < 0) return false;
                pr = bp; h = bh; hold = bHold; set = bn + 1;
                if (bSpin) achieved++;
                if (achieved >= target) return true;
            }
            return false;
        }

        var pred1 = new double[starts.Count, maxN + 1];
        var wins = new int[starts.Count, maxN + 1];
        var gwins = new int[starts.Count, maxN + 1];
        var done = 0;
        Parallel.For(0, starts.Count, opts, i =>
        {
            var st = starts[i];
            var pr = g.Index[K1Pack(st.S, K1Row(st.Rows, st.H))];
            for (var n = 1; n <= maxN; n++)
            {
                pred1[i, n] = layers[n].Get(pr, K1Off(st.H, st.Hold, st.B));
                var rng = new Random(st.Id * 31 + n);
                for (var gm = 0; gm < games; gm++) if (Play(st.Rows, st.Hold, st.B, n, rng)) wins[i, n]++;
                var rngG = new Random(st.Id * 31 + n + 7);
                for (var gm = 0; gm < games; gm++) if (PlayGraph(pr, st.H, st.Hold, st.B, n, rngG)) gwins[i, n]++;
            }
            var d = Interlocked.Increment(ref done);
            if (d % 100 == 0) Console.WriteLine($"  mc {d}/{starts.Count} ({clock.Elapsed.TotalSeconds:F0}s)");
        });
        Console.WriteLine($"mc lookups={lookups} inB4={lookupInB4} pairMissing={lookupMiss} rowProjectedToFloor={K1Projected} ({(lookupInB4 == 0 ? 0 : lookupMiss / (double)lookupInB4):P2} of in-B4 lookups)");
        summary["mc"] = new JsonObject { ["games_per_start_per_n"] = games, ["moves"] = "any", ["filler"] = "tallest", ["lookups"] = lookups, ["lookups_in_b4"] = lookupInB4, ["pair_missing"] = lookupMiss, ["row_projected_to_floor"] = K1Projected };
        foreach (var group in new[] { "replay", "random", "all" })
        {
            var ids = Enumerable.Range(0, starts.Count).Where(i => group == "all" || starts[i].Kind == group).ToArray();
            var go = new JsonObject { ["starts"] = ids.Length };
            for (var n = 1; n <= maxN; n++)
            {
                var pr1 = ids.Average(i => pred1[i, n]);
                var pr0 = n <= max0 ? ids.Average(i => pred0[i, n]) : double.NaN;
                var play = ids.Select(i => wins[i, n] / (double)games).ToArray();
                var diff = ids.Select((i, j) => play[j] - pred1[i, n]).ToArray();
                var dm = diff.Average();
                var dh = 1.96 * Math.Sqrt(diff.Sum(x => (x - dm) * (x - dm)) / Math.Max(1, diff.Length - 1)) / Math.Sqrt(diff.Length);
                var (lo, hi) = Wilson(ids.Sum(i => wins[i, n]), (double)ids.Length * games);
                var gp = ids.Average(i => gwins[i, n] / (double)games);
                go[$"P{n}"] = new JsonObject
                {
                    ["pred_k1"] = Math.Round(pr1, 4), ["pred_k0"] = Math.Round(pr0, 4), ["played_k1_policy"] = Math.Round(play.Average(), 4),
                    ["played_wilson95"] = new JsonArray(Math.Round(lo, 4), Math.Round(hi, 4)), ["played_minus_pred_k1"] = Math.Round(dm, 4),
                    ["played_minus_pred_k1_ci95_half"] = Math.Round(dh, 4), ["mean_abs_diff_k1"] = Math.Round(diff.Average(Math.Abs), 4),
                    ["graph_played"] = Math.Round(gp, 4), ["graph_minus_pred_k1"] = Math.Round(gp - pr1, 4),
                };
                Console.WriteLine($"[{group} n={ids.Length}] P{n}: predK1={pr1:F4} predK0={pr0:F4} playedK1policy={play.Average():F4} wilson[{lo:F4},{hi:F4}] played-predK1={dm:+0.0000;-0.0000}±{dh:F4} mad={diff.Average(Math.Abs):F4} | graph={gp:F4} graph-pred={gp - pr1:+0.0000;-0.0000}");
            }
            summary[group] = go;
        }
        summary["starts"] = new JsonArray(Enumerable.Range(0, starts.Count).Select(i =>
        {
            var o = new JsonObject { ["kind"] = starts[i].Kind, ["id"] = starts[i].Id, ["s"] = starts[i].S, ["h"] = starts[i].H, ["row"] = K1Row(starts[i].Rows, starts[i].H), ["hold"] = starts[i].Hold, ["bag"] = starts[i].B + 1 };
            for (var n = 1; n <= maxN; n++) { o[$"P{n}_pred_k1"] = Math.Round(pred1[i, n], 5); o[$"P{n}_pred_k0"] = n <= max0 ? JsonValue.Create(Math.Round(pred0[i, n], 5)) : null; o[$"P{n}_wins"] = wins[i, n]; o[$"P{n}_graph_wins"] = gwins[i, n]; }
            return (JsonNode)o;
        }).ToArray());
        summary["total_seconds"] = Math.Round(clock.Elapsed.TotalSeconds, 1);
        File.WriteAllText(outPath, summary.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"done {clock.Elapsed.TotalSeconds:F0}s");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ushort K1Quant(float v) => (ushort)Math.Clamp((int)MathF.Round(v * 65535f), 0, 65535);

    private static float K1Best(K1Graph g, int pr, int p, int h, int holdAfter, int bn, K1Layer cur, K1Layer? prev, bool spinsOnly)
    {
        var best = 0f;
        for (var t = g.Offsets[pr * 7 + p]; t < g.Offsets[pr * 7 + p + 1]; t++)
        {
            var kind = g.Kind[t];
            if (spinsOnly && kind == 0) continue;
            if (h + g.MaxY[t] >= Ceiling) continue;
            var nh = h + g.DH[t];
            if (nh >= Heights) continue;
            float v;
            if (kind != 0) v = prev is null ? 1f : prev.Get(g.Next[t], K1Off(nh, holdAfter, bn));
            else v = cur.Get(g.Next[t], K1Off(nh, holdAfter, bn));
            if (v > best) { best = v; if (best >= 1f) break; }
        }
        return best;
    }

    private static float K1Value(K1Graph g, Bag bag, int pr, int h, int hold, int b, K1Layer cur, K1Layer? prev)
    {
        var total = 0f;
        for (var p = 0; p < 7; p++)
        {
            var prob = bag.Prob[b, p];
            if (prob == 0f) continue;
            var bn = bag.Next[b, p];
            var best = K1Best(g, pr, p, h, hold, bn, cur, prev, p == TIndex);
            if (hold == HoldEmpty) best = Math.Max(best, cur.Get(pr, K1Off(h, p, bn)));
            else if (hold != p) best = Math.Max(best, K1Best(g, pr, hold, h, p, bn, cur, prev, hold == TIndex));
            total += prob * best;
        }
        return total;
    }
}
