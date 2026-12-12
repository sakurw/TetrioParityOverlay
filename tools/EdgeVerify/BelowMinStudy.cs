// below-min-study: feasibility of keeping K rows below the lowest column in the abstraction (K = 1..3).
// Plays exactly as bag-mc-diverge (same starts, policy, RNG streams, model tracking) and measures:
//   A. visited boards (every pre-move real board of every game, plus all replay boards): do rows min-1..min-K
//      differ from the model filler (RepresentativeAt: full row with one hole under the tallest column)?
//      distinct K-row patterns (rows below row 0 = floor, coded 0x400).
//   B. missing-T-spin cases (model_best_unavailable, why = none_comparable, as bag-mc-diverge): board_K = model
//      board (filler below min) with the real rows min-1..min-K copied in. Is the model's best edge present on
//      board_K (K = 0 is the filler, as bag-mc-diverge's "restored" check)? Does board_K give the same move set
//      as the real board for that piece?
//   C. on distinct visited B4-exact boards: per K, the 7-piece move-set equivalence real vs board_K, and the
//      distinct (shape), (shape, pattern_K), (shape, h, pattern_K) counts (state-count growth).
// Command
//   below-min-study <layersDir> <boards.jsonl> <out.json> <maxN> <randomStates> <games> <threads> <equivSample> --fast
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;

internal static partial class Pilot
{
    private readonly record struct BoardKey(ulong A, ulong B, ulong C, ulong D);

    private static BoardKey PackBoard(ushort[] rows)
    {
        Span<ulong> w = stackalloc ulong[4];
        for (var y = 0; y < 24; y++) w[y / 6] |= (ulong)rows[y] << (10 * (y % 6));
        return new BoardKey(w[0], w[1], w[2], w[3]);
    }

    private static ushort[] UnpackBoard(BoardKey k)
    {
        var rows = new ushort[40]; ulong[] w = [k.A, k.B, k.C, k.D];
        for (var y = 0; y < 24; y++) rows[y] = (ushort)(w[y / 6] >> (10 * (y % 6)) & 0x3FF);
        return rows;
    }

    private static ushort FillerRow(ushort[] rows)
    {
        var hs = ColumnHeights(rows);
        return (ushort)(0x3FF & ~(1 << Array.IndexOf(hs, hs.Max())));
    }

    // pattern of rows min-1..min-K (bottom row first in the high bits), floor = 0x400
    private static long BelowPattern(ushort[] rows, int min, int k)
    {
        long p = 0;
        for (var d = 1; d <= k; d++) p = p << 11 | (min - d >= 0 ? rows[min - d] : 0x400u);
        return p;
    }

    // model board of shape key at h, with the real rows h-1..h-K copied in
    private static ushort[] BoardK(long key, int h, ushort[] real, int k)
    {
        var b = RepresentativeAt(key, h);
        for (var d = 1; d <= k && h - d >= 0; d++) b[h - d] = real[h - d];
        return b;
    }

    // move-set signature relative to cut row lo: rows >= lo of the child, and changed cells below lo
    private static HashSet<(int, int, ulong, ulong, ulong)> MoveSig(ushort[] rows, int piece, int lo)
    {
        var set = new HashSet<(int, int, ulong, ulong, ulong)>();
        foreach (var m in Moves(rows, null, piece, null!, null!))
        {
            ulong a = 0, b = 0, c = 0;
            for (var y = lo; y < 24; y++) { var v = (ulong)m.After[y]; var i = y - lo; if (i < 6) a |= v << (10 * i); else if (i < 12) b |= v << (10 * (i - 6)); else c ^= v * (0x9E3779B97F4A7C15UL >> (i % 40)) + (ulong)i; }
            ulong below = 1469598103934665603UL;
            for (var y = 0; y < lo; y++) below = (below ^ (ulong)(m.After[y] ^ rows[y])) * 1099511628211UL;
            set.Add((m.Kind, m.MaxY, a, b, c ^ below * 31));
        }
        return set;
    }

    // child abstraction set: what the model sees after each move (state key, min, exactness)
    private static HashSet<(int, int, long, int, bool)> ChildSig(ushort[] rows, int piece)
    {
        var set = new HashSet<(int, int, long, int, bool)>();
        foreach (var m in Moves(rows, null, piece, null!, null!))
        {
            var key = AbstractFull(m.After, out var min);
            set.Add((m.Kind, m.MaxY, key, min, IsExact(m.After, key, min)));
        }
        return set;
    }

    public static void BelowMinStudy(string layersDir, string boardsPath, string outPath, int maxN, int randomStates, int games, int threads, int equivSample)
    {
        if (!UseFast) throw new ArgumentException("below-min-study requires --fast");
        const int KMax = 3;
        var clock = Stopwatch.StartNew();
        var meta = JsonNode.Parse(File.ReadAllText(Path.Combine(layersDir, "meta.json")))!;
        var shapeCount = meta["shapes"]!.GetValue<int>();
        var size = meta["size"]!.GetValue<long>();
        var bag = MakeBag("full");
        long Idx(int s, int h, int hold, int b) => (((long)s * Heights + h) * 8 + hold) * 127 + b;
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
        var layers = new float[maxN + 1][];
        using (var fs = File.OpenRead(Path.Combine(layersDir, "layers.f32")))
            for (var n = 1; n <= maxN; n++)
            {
                layers[n] = new float[size];
                for (long i = 0; i < size; i += 1 << 22)
                    fs.ReadExactly(MemoryMarshal.AsBytes(layers[n].AsSpan((int)i, (int)Math.Min(1 << 22, size - i))));
            }
        int[] ReadI32(string name) => MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(layersDir, name))).ToArray();
        sbyte[] ReadI8(string name) => (sbyte[])(Array)File.ReadAllBytes(Path.Combine(layersDir, name));
        var gOff = ReadI32("offsets.i32"); var gNext = ReadI32("next.i32"); var gDh = ReadI8("dh.i8"); var gMaxY = ReadI8("maxy.i8");
        var gKind = File.ReadAllBytes(Path.Combine(layersDir, "kind.u8"));
        Console.WriteLine($"loaded {layersDir} shapes={shapeCount} layers={maxN} ({clock.Elapsed.TotalSeconds:F0}s)");

        var visited = new ConcurrentDictionary<BoardKey, int>();
        var replayBoards = new HashSet<BoardKey>();
        var starts = new List<(string Kind, int Id, ushort[] Rows, int S, int H, int Hold, int B)>();
        var seenRows = new HashSet<string>(); var seenState = new HashSet<(int, int)>();
        foreach (var line in File.ReadLines(boardsPath))
        {
            var item = JsonNode.Parse(line)!;
            var rows = item["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            if (rows.Skip(24).Any(v => v != 0)) continue;
            replayBoards.Add(PackBoard(rows));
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
            if (layers[1][Idx(s, h, hold, b)] < 0.02f) continue;
            var rows = RepresentativeAt(shapes[s], h);
            var key = AbstractFull(rows, out var min);
            if (key != shapes[s] || min != h || !IsExact(rows, key, min)) continue;
            starts.Add(("random", 1_000_000 + starts.Count, rows, s, h, hold, b));
        }
        Console.WriteLine($"starts replay={replayCount} random={randomStates} distinctReplayBoards={replayBoards.Count}");

        float Lookup(ushort[] rows, int n, int hold, int b)
        {
            var key = AbstractFull(rows, out var min);
            return min < Heights && index.TryGetValue(key, out var s) ? layers[n][Idx(s, min, hold, b)] : 0f;
        }
        bool EdgePresent(ushort[] board, int piece, int t, int mh) => Moves(board, null, piece, null!, null!).Any(m =>
        {
            var kk = AbstractFull(m.After, out var mm);
            return m.Kind == gKind[t] && m.MaxY - mh == gMaxY[t] && mm - mh == gDh[t] && index.TryGetValue(kk, out var nx2) && nx2 == gNext[t] && IsExact(m.After, kk, mm);
        });

        // B counters per n: cases, edge present on board_K (K=0..3), real-equivalent move set for the piece (K=0..3)
        var bCases = new long[maxN + 1]; var bPresent = new long[maxN + 1, KMax + 1]; var bEquiv = new long[maxN + 1, KMax + 1];
        var bChild = new long[maxN + 1, KMax + 1]; var bSamePl = new long[maxN + 1];
        var bFloorLimited = new long[maxN + 1]; // cases with mh < 3 (fewer than 3 real rows exist)
        var bDepthHist = new long[maxN + 1, 5]; // smallest K at which the edge disappears like on the real board (4 = >3 / never)
        var bExamples = new ConcurrentQueue<string>();
        var gate = new object(); var done = 0;

        Parallel.For(0, starts.Count, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
        {
            var st = starts[i];
            for (var n = 1; n <= maxN; n++)
            {
                var rng = new Random(st.Id * 31 + n);
                for (var g = 0; g < games; g++)
                {
                    var rows = (ushort[])st.Rows.Clone();
                    var hold = st.Hold; var set = st.B + 1; var achieved = 0;
                    var diverged = false; int ms = st.S, mh = st.H;
                    for (var step = 0; step < 300; step++)
                    {
                        visited.AddOrUpdate(PackBoard(rows), 1, (_, c) => c + 1);
                        var k = rng.Next(System.Numerics.BitOperations.PopCount((uint)set));
                        var p = 0;
                        for (var q = 0; q < 7; q++) if ((set >> q & 1) != 0 && k-- == 0) { p = q; break; }
                        var bn = bag.Next[set - 1, p];
                        var need = n - achieved;
                        var bestValue = -1f; ushort[]? bestRows = null; var bestHold = hold; var bestSpin = false;
                        var bestPiece = -1; var bestMaxY = 0; byte bestKind = 0;
                        void Consider(int piece, int holdAfter)
                        {
                            foreach (var move in Moves(rows, null, piece, null!, null!))
                            {
                                if (move.MaxY >= Ceiling) continue;
                                var spin = move.Kind != 0;
                                if (piece == TIndex && !spin) continue;
                                var remaining = need - (spin ? 1 : 0);
                                var value = remaining <= 0 ? 2f : Lookup(move.After, remaining, holdAfter, bn);
                                if (value > bestValue)
                                {
                                    bestValue = value; bestRows = move.After; bestHold = holdAfter; bestSpin = spin;
                                    bestPiece = piece; bestMaxY = move.MaxY; bestKind = move.Kind;
                                }
                            }
                        }
                        Consider(p, hold);
                        if (hold == HoldEmpty)
                        {
                            var value = Lookup(rows, need, p, bn);
                            if (value > bestValue) { bestValue = value; bestRows = rows; bestHold = p; bestSpin = false; bestPiece = -1; }
                        }
                        else if (hold != p) Consider(hold, p);
                        if (!diverged)
                        {
                            var qm = -1f; var qmT = -1; var qmPiece = -1;
                            void ConsiderG(int piece, int holdAfter)
                            {
                                for (var t = gOff[ms * 7 + piece]; t < gOff[ms * 7 + piece + 1]; t++)
                                {
                                    if (mh + gMaxY[t] >= Ceiling || gNext[t] < 0) continue;
                                    var spin = gKind[t] != 0;
                                    if (piece == TIndex && !spin) continue;
                                    var nh = mh + gDh[t];
                                    if (nh >= Heights) continue;
                                    var remaining = need - (spin ? 1 : 0);
                                    var v = remaining <= 0 ? 2f : layers[remaining][Idx(gNext[t], nh, holdAfter, bn)];
                                    if (v > qm) { qm = v; qmT = t; qmPiece = piece; }
                                }
                            }
                            ConsiderG(p, hold);
                            if (hold == HoldEmpty) { if (layers[need][Idx(ms, mh, p, bn)] > qm) { qm = layers[need][Idx(ms, mh, p, bn)]; qmT = -1; } }
                            else if (hold != p) ConsiderG(hold, p);
                            var qmCap = Math.Clamp(qm, 0f, 1f);
                            // classification identical to bag-mc-diverge (only "is it a match" matters here)
                            var cls = 0;
                            if (bestRows is null) cls = qm < 0 ? 0 : 1;
                            else if (bestPiece >= 0)
                            {
                                var key = AbstractFull(bestRows, out var min);
                                if (!index.TryGetValue(key, out var next) || min >= Heights || !IsExact(bestRows, key, min)) cls = 2;
                                else
                                {
                                    cls = 2;
                                    for (var t = gOff[ms * 7 + bestPiece]; t < gOff[ms * 7 + bestPiece + 1]; t++)
                                        if (gNext[t] == next && gDh[t] == min - mh && gMaxY[t] == bestMaxY - mh && gKind[t] == bestKind && mh + gMaxY[t] < Ceiling) { cls = 0; break; }
                                }
                            }
                            if (cls == 0 && bestRows is not null && Math.Min(bestValue, 1f) < qmCap) cls = 1;
                            if (cls == 1 && !(bestSpin && achieved + 1 >= n) && qmT >= 0 && gKind[qmT] != 0)
                            {
                                var dm = Moves(rows, null, qmPiece, null!, null!).ToList();
                                var why = 3;
                                foreach (var move in dm)
                                {
                                    if (move.MaxY >= Ceiling) continue;
                                    var key = AbstractFull(move.After, out var mn);
                                    var inIdx = index.TryGetValue(key, out var nx);
                                    if (inIdx && nx == gNext[qmT] && mn - mh == gDh[qmT] && move.MaxY - mh == gMaxY[qmT] && IsExact(move.After, key, mn)) { why = 1; break; }
                                    if (move.Kind == gKind[qmT] && move.MaxY - mh == gMaxY[qmT] && !IsExact(move.After, key, mn)) why = Math.Min(why, 2);
                                }
                                if (why == 3)
                                {
                                    var present = new bool[KMax + 1]; var equiv = new bool[KMax + 1]; var cequiv = new bool[KMax + 1];
                                    var realChildren = ChildSig(rows, qmPiece);
                                    var samePlacement = dm.Any(m => m.Kind == gKind[qmT] && m.MaxY - mh == gMaxY[qmT]);
                                    for (var kk = 0; kk <= KMax; kk++)
                                    {
                                        var bk = BoardK(shapes[ms], mh, rows, kk);
                                        present[kk] = EdgePresent(bk, qmPiece, qmT, mh);
                                        var lo = Math.Max(0, mh - kk);
                                        equiv[kk] = MoveSig(bk, qmPiece, lo).SetEquals(MoveSig(rows, qmPiece, lo));
                                        cequiv[kk] = ChildSig(bk, qmPiece).SetEquals(realChildren);
                                    }
                                    var depth = 4;
                                    for (var kk = 0; kk <= KMax; kk++) if (!present[kk]) { depth = kk; break; }
                                    lock (gate)
                                    {
                                        bCases[n]++; if (samePlacement) bSamePl[n]++;
                                        if (mh < KMax) bFloorLimited[n]++;
                                        bDepthHist[n, depth]++;
                                        for (var kk = 0; kk <= KMax; kk++) { if (present[kk]) bPresent[n, kk]++; if (equiv[kk]) bEquiv[n, kk]++; if (cequiv[kk]) bChild[n, kk]++; }
                                    }
                                    if (present[0] && present[KMax] && bExamples.Count < 6)
                                        bExamples.Enqueue($"n={n} start={st.Id} h={mh} piece={qmPiece} edge(kind={gKind[qmT]},dh={gDh[qmT]},maxY={gMaxY[qmT]}) rows(bottom-up from max(0,h-5))={string.Join(",", Enumerable.Range(Math.Max(0, mh - 5), mh + 5 - Math.Max(0, mh - 5)).Select(y => Convert.ToString(rows[y], 2).PadLeft(10, '0')))}");
                                }
                            }
                            var reachesTarget = bestSpin && achieved + 1 >= n;
                            if (cls != 0) diverged = true;
                            else if (bestRows is not null && !reachesTarget)
                            {
                                var key = AbstractFull(bestRows, out var nm);
                                ms = index[key]; mh = nm;
                            }
                        }
                        if (bestRows is null) break;
                        rows = bestRows; hold = bestHold; set = bn + 1;
                        if (bestSpin) achieved++;
                        if (achieved >= n) break;
                    }
                }
            }
            var d = Interlocked.Increment(ref done);
            if (d % 100 == 0) Console.WriteLine($"  {d}/{starts.Count} starts ({clock.Elapsed.TotalSeconds:F0}s) visited={visited.Count}");
        });
        Console.WriteLine($"play done ({clock.Elapsed.TotalSeconds:F0}s) distinctVisited={visited.Count}");
        // free the value layers before part C
        for (var n = 1; n <= maxN; n++) layers[n] = null!;
        GC.Collect();

        var summary = new JsonObject
        {
            ["layers"] = layersDir, ["replay_states"] = replayCount, ["random_states"] = randomStates, ["games_per_start_per_n"] = games,
            ["distinct_visited_boards"] = visited.Count, ["distinct_replay_boards"] = replayBoards.Count,
        };
        var bj = new JsonObject();
        for (var n = 1; n <= maxN; n++)
        {
            if (bCases[n] == 0) continue;
            var c = (double)bCases[n];
            Console.WriteLine($"B P{n}: missing-T-spin cases={bCases[n]} (h<3: {bFloorLimited[n]}) realHasSameKindMaxYPlacement={bSamePl[n] / c:F3} edgePresent K0..3=[{string.Join(", ", Enumerable.Range(0, KMax + 1).Select(kk => $"{bPresent[n, kk] / c:F3}"))}] moveSetEqualsReal K0..3=[{string.Join(", ", Enumerable.Range(0, KMax + 1).Select(kk => $"{bEquiv[n, kk] / c:F3}"))}] childSetEqualsReal K0..3=[{string.Join(", ", Enumerable.Range(0, KMax + 1).Select(kk => $"{bChild[n, kk] / c:F3}"))}] firstKAbsent(0,1,2,3,>3)=[{string.Join(",", Enumerable.Range(0, 5).Select(x => bDepthHist[n, x]))}]");
            bj[$"P{n}"] = new JsonObject
            {
                ["cases"] = bCases[n], ["real_has_same_kind_maxY_placement"] = Math.Round(bSamePl[n] / c, 4), ["cases_h_below_3"] = bFloorLimited[n],
                ["edge_present_on_boardK"] = new JsonArray(Enumerable.Range(0, KMax + 1).Select(kk => (JsonNode)Math.Round(bPresent[n, kk] / c, 4)).ToArray()),
                ["move_set_equals_real"] = new JsonArray(Enumerable.Range(0, KMax + 1).Select(kk => (JsonNode)Math.Round(bEquiv[n, kk] / c, 4)).ToArray()),
                ["child_set_equals_real"] = new JsonArray(Enumerable.Range(0, KMax + 1).Select(kk => (JsonNode)Math.Round(bChild[n, kk] / c, 4)).ToArray()),
                ["first_K_edge_absent_0_1_2_3_gt3"] = new JsonArray(Enumerable.Range(0, 5).Select(x => (JsonNode)bDepthHist[n, x]).ToArray()),
            };
        }
        foreach (var e in bExamples) Console.WriteLine("  notRestoredByK3 " + e);
        bj["examples_edge_present_even_with_K3"] = new JsonArray(bExamples.Select(x => (JsonNode)x).ToArray());
        summary["B_missing_tspin"] = bj;

        // A + C over board sets
        JsonObject Analyze(string name, IEnumerable<(BoardKey Key, int Visits)> boards, bool doEquiv)
        {
            var list = boards.ToList();
            long distinct = list.Count, visits = list.Sum(b => (long)b.Visits);
            var differ = new long[KMax + 1]; var differW = new long[KMax + 1]; var rowDiffer = new long[KMax + 1]; var rowExists = new long[KMax + 1];
            var patterns = new HashSet<long>[KMax + 1]; for (var kk = 0; kk <= KMax; kk++) patterns[kk] = [];
            long b4 = 0, b4W = 0; var b4Differ = new long[KMax + 1];
            var shapesSeen = new HashSet<int>(); var shH = new HashSet<(int, int)>();
            var shP = new HashSet<(int, long)>[KMax + 1]; var shHP = new HashSet<(int, int, long)>[KMax + 1];
            var b4Patterns = new HashSet<long>[KMax + 1];
            for (var kk = 0; kk <= KMax; kk++) { shP[kk] = []; shHP[kk] = []; b4Patterns[kk] = []; }
            var b4Boards = new List<(ushort[] Rows, int S, int H)>();
            foreach (var (key, w) in list)
            {
                var rows = UnpackBoard(key);
                var ak = AbstractFull(rows, out var min);
                var filler = FillerRow(rows);
                var s = -1;
                var isB4 = min < Heights && index.TryGetValue(ak, out s) && IsExact(rows, ak, min);
                if (!isB4) s = -1;
                var anyDiff = false;
                for (var kk = 1; kk <= KMax; kk++)
                {
                    var y = min - kk;
                    if (y >= 0) { rowExists[kk]++; if (rows[y] != filler) { rowDiffer[kk]++; anyDiff = true; } }
                    if (anyDiff) { differ[kk]++; differW[kk] += w; if (isB4) b4Differ[kk]++; }
                    var pat = BelowPattern(rows, min, kk);
                    patterns[kk].Add(pat);
                    if (isB4) { shP[kk].Add((s, pat)); shHP[kk].Add((s, min, pat)); b4Patterns[kk].Add(pat); }
                }
                if (isB4) { b4++; b4W += w; shapesSeen.Add(s); shH.Add((s, min)); b4Boards.Add((rows, s, min)); }
            }
            Console.WriteLine($"A[{name}] distinct={distinct} visits={visits} B4exact={b4} ({b4 / (double)distinct:F3}, visitW {b4W / (double)Math.Max(1, visits):F3})");
            Console.WriteLine($"   rowDiffersFromFiller depth1..3=[{string.Join(", ", Enumerable.Range(1, KMax).Select(kk => $"{rowDiffer[kk] / (double)Math.Max(1, rowExists[kk]):F3}"))}] (of boards with that row; rows exist {string.Join("/", Enumerable.Range(1, KMax).Select(kk => rowExists[kk]))})");
            Console.WriteLine($"   anyOfKRowsDiffers K1..3=[{string.Join(", ", Enumerable.Range(1, KMax).Select(kk => $"{differ[kk] / (double)distinct:F3}"))}] visitW=[{string.Join(", ", Enumerable.Range(1, KMax).Select(kk => $"{differW[kk] / (double)Math.Max(1, visits):F3}"))}] B4only=[{string.Join(", ", Enumerable.Range(1, KMax).Select(kk => $"{b4Differ[kk] / (double)Math.Max(1, b4):F3}"))}]");
            Console.WriteLine($"   distinctPatterns K1..3 all=[{string.Join(", ", Enumerable.Range(1, KMax).Select(kk => patterns[kk].Count))}] B4=[{string.Join(", ", Enumerable.Range(1, KMax).Select(kk => b4Patterns[kk].Count))}]");
            Console.WriteLine($"   B4 distinct shapes={shapesSeen.Count} (shape,h)={shH.Count}; (shape,pat) K1..3=[{string.Join(", ", Enumerable.Range(1, KMax).Select(kk => shP[kk].Count))}] ratio=[{string.Join(", ", Enumerable.Range(1, KMax).Select(kk => $"{shP[kk].Count / (double)Math.Max(1, shapesSeen.Count):F2}"))}]; (shape,h,pat)=[{string.Join(", ", Enumerable.Range(1, KMax).Select(kk => shHP[kk].Count))}] ratio=[{string.Join(", ", Enumerable.Range(1, KMax).Select(kk => $"{shHP[kk].Count / (double)Math.Max(1, shH.Count):F2}"))}]");
            var o = new JsonObject
            {
                ["distinct_boards"] = distinct, ["visits"] = visits, ["b4_exact_boards"] = b4,
                ["row_differs_from_filler_depth1_3"] = new JsonArray(Enumerable.Range(1, KMax).Select(kk => (JsonNode)Math.Round(rowDiffer[kk] / (double)Math.Max(1, rowExists[kk]), 4)).ToArray()),
                ["any_of_K_rows_differs_K1_3"] = new JsonArray(Enumerable.Range(1, KMax).Select(kk => (JsonNode)Math.Round(differ[kk] / (double)distinct, 4)).ToArray()),
                ["any_of_K_rows_differs_visit_weighted_K1_3"] = new JsonArray(Enumerable.Range(1, KMax).Select(kk => (JsonNode)Math.Round(differW[kk] / (double)Math.Max(1, visits), 4)).ToArray()),
                ["any_of_K_rows_differs_b4_K1_3"] = new JsonArray(Enumerable.Range(1, KMax).Select(kk => (JsonNode)Math.Round(b4Differ[kk] / (double)Math.Max(1, b4), 4)).ToArray()),
                ["distinct_patterns_K1_3"] = new JsonArray(Enumerable.Range(1, KMax).Select(kk => (JsonNode)patterns[kk].Count).ToArray()),
                ["distinct_patterns_b4_K1_3"] = new JsonArray(Enumerable.Range(1, KMax).Select(kk => (JsonNode)b4Patterns[kk].Count).ToArray()),
                ["b4_shapes"] = shapesSeen.Count, ["b4_shape_h"] = shH.Count,
                ["b4_shape_pattern_K1_3"] = new JsonArray(Enumerable.Range(1, KMax).Select(kk => (JsonNode)shP[kk].Count).ToArray()),
                ["b4_shape_h_pattern_K1_3"] = new JsonArray(Enumerable.Range(1, KMax).Select(kk => (JsonNode)shHP[kk].Count).ToArray()),
            };
            if (doEquiv && b4Boards.Count > 0)
            {
                var rng = new Random(7);
                var sample = b4Boards.OrderBy(_ => rng.Next()).Take(equivSample).ToList();
                var eqT = new long[KMax + 1]; var eqAll = new long[KMax + 1]; var ceT = new long[KMax + 1]; var ceAll = new long[KMax + 1];
                Parallel.ForEach(sample, new ParallelOptions { MaxDegreeOfParallelism = threads }, b =>
                {
                    var lT = new bool[KMax + 1]; var lA = new bool[KMax + 1]; var cT = new bool[KMax + 1]; var cA = new bool[KMax + 1];
                    var realC = new HashSet<(int, int, long, int, bool)>[7];
                    for (var p = 0; p < 7; p++) realC[p] = ChildSig(b.Rows, p);
                    for (var kk = 0; kk <= KMax; kk++)
                    {
                        var bk = BoardK(shapes[b.S], b.H, b.Rows, kk);
                        var lo = Math.Max(0, b.H - kk);
                        var all = true;
                        for (var p = 0; p < 7; p++)
                        {
                            var eq = MoveSig(bk, p, lo).SetEquals(MoveSig(b.Rows, p, lo));
                            if (p == TIndex) lT[kk] = eq;
                            if (!eq) { all = false; if (p != TIndex && kk > 0 && !lT[kk]) break; }
                        }
                        lA[kk] = all;
                        var callOk = true;
                        for (var p = 0; p < 7; p++)
                        {
                            var eq = ChildSig(bk, p).SetEquals(realC[p]);
                            if (p == TIndex) cT[kk] = eq;
                            if (!eq) callOk = false;
                        }
                        cA[kk] = callOk;
                    }
                    for (var kk = 0; kk <= KMax; kk++) { if (lT[kk]) Interlocked.Increment(ref eqT[kk]); if (lA[kk]) Interlocked.Increment(ref eqAll[kk]); if (cT[kk]) Interlocked.Increment(ref ceT[kk]); if (cA[kk]) Interlocked.Increment(ref ceAll[kk]); }
                });
                Console.WriteLine($"   C moveSetEqualsReal on {sample.Count} sampled B4 boards: T K0..3=[{string.Join(", ", Enumerable.Range(0, KMax + 1).Select(kk => $"{eqT[kk] / (double)sample.Count:F4}"))}] all7 K0..3=[{string.Join(", ", Enumerable.Range(0, KMax + 1).Select(kk => $"{eqAll[kk] / (double)sample.Count:F4}"))}] ({clock.Elapsed.TotalSeconds:F0}s)");
                Console.WriteLine($"   C childSetEqualsReal: T K0..3=[{string.Join(", ", Enumerable.Range(0, KMax + 1).Select(kk => $"{ceT[kk] / (double)sample.Count:F4}"))}] all7 K0..3=[{string.Join(", ", Enumerable.Range(0, KMax + 1).Select(kk => $"{ceAll[kk] / (double)sample.Count:F4}"))}]");
                o["child_set_equals_real_T_K0_3"] = new JsonArray(Enumerable.Range(0, KMax + 1).Select(kk => (JsonNode)Math.Round(ceT[kk] / (double)sample.Count, 5)).ToArray());
                o["child_set_equals_real_all7_K0_3"] = new JsonArray(Enumerable.Range(0, KMax + 1).Select(kk => (JsonNode)Math.Round(ceAll[kk] / (double)sample.Count, 5)).ToArray());
                o["equiv_sample"] = sample.Count;
                o["move_set_equals_real_T_K0_3"] = new JsonArray(Enumerable.Range(0, KMax + 1).Select(kk => (JsonNode)Math.Round(eqT[kk] / (double)sample.Count, 5)).ToArray());
                o["move_set_equals_real_all7_K0_3"] = new JsonArray(Enumerable.Range(0, KMax + 1).Select(kk => (JsonNode)Math.Round(eqAll[kk] / (double)sample.Count, 5)).ToArray());
            }
            return o;
        }
        summary["A_replay"] = Analyze("replay boards", replayBoards.Select(k => (k, 1)), true);
        summary["A_play"] = Analyze("bag-mc play visited", visited.Select(kv => (kv.Key, kv.Value)), true);
        summary["total_seconds"] = clock.Elapsed.TotalSeconds;
        File.WriteAllText(outPath, summary.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"done {clock.Elapsed.TotalSeconds:F0}s");
    }
}
