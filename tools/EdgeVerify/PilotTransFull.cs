// pilot-trans with AbstractFull children (see AbstractFull.cs). Abstract reads the cell below the new lowest
// column when a move raises min, so the child key of such moves misses the shape index and the old graph
// (pilot4-trans.bin) stored the move as a dead end. This file regenerates the graph with the same shapes, the
// same move generator (Moves: FastReach with --fast, Core otherwise) and the same rules (IsExact filter,
// stall rule, dead ends kept as next=-1), only the child abstraction differs.
//
// Commands
//   pilot-trans-full <out.bin> <threads> <full|abstract|fullstrict>
//     full: AbstractFull children (pilot5). abstract: Abstract children (must reproduce pilot-trans byte for byte).
//     fullstrict: as full, but an exact move whose child has an empty (covered) cell below the new min, i.e. a
//       move that buries a hole IsExact does not see, is stored as a dead end (next=-1) (pilot5s).
//     All modes count such buried-hole moves / edges.
//     Refuses to overwrite an existing file.
//   pilot-full-compare <old.bin> <new.bin> <boards.jsonl> <iid|b4> <maxN> <threads>
//     Graph comparison, then P_1..P_maxN on both graphs with the export-layers DP (iid: BagLayer, MakeBag("iid"),
//     hold T-or-not; b4: Subset(g,4), MakeBag("full"), full hold, BagLayerOrdered) and per-state differences.
using System.Diagnostics;
using System.Text.Json.Nodes;

internal static partial class Pilot
{
    public static void TransitionsFull(string outPath, int threads, string mode)
    {
        if (mode is not ("full" or "abstract" or "fullstrict")) throw new ArgumentException($"mode must be full|abstract|fullstrict: {mode}");
        var full = mode != "abstract";
        var strict = mode == "fullstrict";
        if (File.Exists(outPath)) throw new IOException($"refusing to overwrite {outPath}");
        var clock = Stopwatch.StartNew();
        var shapes = EnumerateShapes();
        var index = new Dictionary<long, int>(shapes.Count);
        for (var i = 0; i < shapes.Count; i++) index[shapes[i]] = i;
        Console.WriteLine($"shapes={shapes.Count} abstraction={(full ? "AbstractFull" : "Abstract")} strict={strict} generator={(UseFast ? "FastReach" : "Core")}");
        var perShape = new (int Next, sbyte DH, sbyte MaxY, byte Kind)[shapes.Count * 7][];
        long outOfRange = 0, stalls = 0, total = 0, done = 0, inexact = 0;
        long buriedMoves = 0, buriedEdges = 0, buriedOnlyEdges = 0, buriedOnlyLive = 0, buriedOnlyT = 0;
        Parallel.For(0, shapes.Count, new ParallelOptions { MaxDegreeOfParallelism = threads },
            () => (new TetrioParity.Core.Gameplay.ReachableLockEnumerator(reuseLocalGeometry: true, captureNonTRotationEndEdges: false, preallocateCollections: true), new TetrioParity.Core.Gameplay.TSpinRuleEvaluator()),
            (s, state, local) =>
            {
                var rows = Representative(shapes[s], out _);
                var board = UseFast ? null : Snapshot(rows);
                for (var p = 0; p < 7; p++)
                {
                    var set = new HashSet<(int, sbyte, sbyte, byte)>();
                    var buriedSet = new HashSet<(int, sbyte, sbyte, byte)>();
                    var cleanSet = new HashSet<(int, sbyte, sbyte, byte)>();
                    foreach (var move in Moves(rows, board, p, local.Item1, local.Item2))
                    {
                        var key = full ? AbstractFull(move.After, out var min) : Abstract(move.After, out min);
                        if (!IsExact(move.After, key, min)) { Interlocked.Increment(ref inexact); continue; }
                        var next = index.TryGetValue(key, out var n) ? n : -1;
                        if (next < 0) Interlocked.Increment(ref outOfRange);
                        if (next == s && min == 0 && move.Kind == 0) { Interlocked.Increment(ref stalls); continue; }
                        var tuple = (next, (sbyte)min, (sbyte)move.MaxY, move.Kind);
                        var buried = false;
                        for (var y = 0; y < min; y++) if (move.After[y] != 0x3FF) { buried = true; break; }
                        if (buried) { Interlocked.Increment(ref buriedMoves); buriedSet.Add(tuple); }
                        else cleanSet.Add(tuple);
                        set.Add(strict && buried ? (-1, tuple.Item2, tuple.Item3, tuple.Item4) : tuple);
                    }
                    if (buriedSet.Count > 0)
                    {
                        Interlocked.Add(ref buriedEdges, buriedSet.Count);
                        var only = buriedSet.Where(t => !cleanSet.Contains(t)).ToArray();
                        Interlocked.Add(ref buriedOnlyEdges, only.Length);
                        Interlocked.Add(ref buriedOnlyLive, only.Count(t => t.Item1 >= 0));
                        Interlocked.Add(ref buriedOnlyT, only.Count(t => t.Item1 >= 0 && t.Item4 != 0));
                    }
                    perShape[s * 7 + p] = set.ToArray();
                    Interlocked.Add(ref total, set.Count);
                }
                var d = Interlocked.Increment(ref done);
                if (d % 400000 == 0) Console.WriteLine($"shapes done={d} elapsed={clock.Elapsed.TotalSeconds:F1}s");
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
        Console.WriteLine($"done shapes={shapes.Count} transitions={total} outOfRangeMoves={outOfRange} inexactMoves={inexact} stalls={stalls} buriedMoves={buriedMoves} buriedEdges={buriedEdges} buriedOnlyEdges={buriedOnlyEdges} buriedOnlyLiveEdges={buriedOnlyLive} (spin={buriedOnlyT}) fileMB={new FileInfo(outPath).Length / 1048576} elapsed={clock.Elapsed.TotalSeconds:F1}s");
    }

    public static void PilotFullCompare(string oldPath, string newPath, string boardsPath, string mode, int maxN, int threads)
    {
        var clock = Stopwatch.StartNew();
        var go = Load(oldPath); var gn = Load(newPath);
        Console.WriteLine($"loaded old shapes={go.Shapes.Length} transitions={go.Next.Length}; new shapes={gn.Shapes.Length} transitions={gn.Next.Length} ({clock.Elapsed.TotalSeconds:F0}s)");
        if (!go.Shapes.SequenceEqual(gn.Shapes)) throw new InvalidDataException("shape lists differ");
        if (mode == "iid") GraphCompare(go, gn);

        // replay boards -> (s, h) under AbstractFull (index lookup + IsExact, as the full-board consumers)
        var replay = new HashSet<(long, int)>();
        long boardLines = 0, mapped = 0;
        var seen = new HashSet<string>();
        foreach (var line in File.ReadLines(boardsPath))
        {
            boardLines++;
            var rows = JsonNode.Parse(line)!["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            if (!seen.Add(string.Join(",", rows))) continue;
            var key = AbstractFull(rows, out var min);
            if (!IsExact(rows, key, min) || min >= Heights) continue;
            mapped++;
            replay.Add((key, min));
        }

        Graph so = go, sn = gn;
        if (mode == "b4") { so = Subset(go, 4); sn = Subset(gn, 4); }
        go = null!; gn = null!;
        GC.Collect();
        BagModel Model(Graph g) => mode == "b4"
            ? new BagModel { G = g, Bag = MakeBag("full"), FullHold = true }
            : new BagModel { G = g, Bag = MakeBag("iid"), FullHold = false };
        var mo = Model(so); var mn = Model(sn);
        var replayStates = replay.Where(r => so.Index.ContainsKey(r.Item1)).Select(r => (so.Index[r.Item1], r.Item2)).Distinct().ToArray();
        Console.WriteLine($"[{mode}] shapes={so.Shapes.Length} values/layer={mo.Size:N0} ({mo.Size * 4 / 1048576} MB); replay lines={boardLines} distinctBoards={seen.Count} exactMapped={mapped} states(s,h) in model={replayStates.Length}");

        // Solve layer by layer on both graphs; only one layer pair (plus prev) of each kept.
        var prevO = new float[mo.Size]; Array.Fill(prevO, 1f);
        var prevN = new float[mn.Size]; Array.Fill(prevN, 1f);
        for (var n = 1; n <= maxN; n++)
        {
            var curO = new float[mo.Size];
            var curN = new float[mn.Size];
            var t0 = clock.Elapsed.TotalSeconds;
            if (mode == "b4") { BagLayerOrdered(mo, curO, prevO, threads); BagLayerOrdered(mn, curN, prevN, threads); }
            else { BagLayer(mo, curO, prevO, threads, out _); BagLayer(mn, curN, prevN, threads, out _); }
            Console.WriteLine($"P{n} solved both in {clock.Elapsed.TotalSeconds - t0:F0}s");
            Report($"P{n} all", curO, curN, null, mo);
            Report($"P{n} replay", curO, curN, replayStates, mo);
            prevO = curO; prevN = curN;
            GC.Collect();
        }
        Console.WriteLine($"elapsed={clock.Elapsed.TotalSeconds:F0}s");
    }

    private static void Report(string label, float[] o, float[] nw, (int S, int H)[]? states, BagModel m)
    {
        var block = (long)m.NH * m.Bag.Count;
        IEnumerable<long> Indices()
        {
            if (states is null) { for (long i = 0; i < o.LongLength; i++) yield return i; yield break; }
            foreach (var (s, h) in states)
            {
                var start = m.Idx(s, h, 0, 0);
                for (long k = 0; k < block; k++) yield return start + k;
            }
        }
        long count = 0, changedDisp = 0, raised = 0, violations = 0;
        double sum = 0, max = double.NegativeInfinity, minDiff = double.PositiveInfinity, sumOld = 0, sumNew = 0;
        string worst = "";
        var hist = new long[2001]; // diff in 0.0005 bins from -0.0005*1000 .. for median
        var diffs = states is null ? null : new List<float>();
        foreach (var i in Indices())
        {
            var d = (double)nw[i] - o[i];
            count++; sum += d; sumOld += o[i]; sumNew += nw[i];
            if (d > max) max = d;
            if (d < minDiff) minDiff = d;
            if (d > 1e-6) raised++;
            if (d < -1e-5) { violations++; if (worst == "") worst = $" firstViolation idx={i} old={o[i]:F6} new={nw[i]:F6}"; }
            if (Disp100(o[i]) != Disp100(nw[i])) changedDisp++;
            if (diffs is not null) diffs.Add((float)d);
            else hist[Math.Clamp((int)Math.Floor(d / 0.0005) + 1000, 0, 2000)]++;
        }
        double median;
        if (diffs is not null) { diffs.Sort(); median = diffs.Count == 0 ? 0 : diffs[diffs.Count / 2]; }
        else
        {
            long acc = 0; var bin = 0;
            for (; bin < hist.Length; bin++) { acc += hist[bin]; if (acc * 2 > count) break; }
            median = (bin - 1000) * 0.0005; // lower edge of the median bin
        }
        Console.WriteLine($"  {label}: values={count:N0} meanOld={sumOld / count:F5} meanNew={sumNew / count:F5} diff mean={sum / count:F5} median={(diffs is null ? "~" : "")}{median:F5} max={max:F5} min={minDiff:F6} raised(>1e-6)={100.0 * raised / count:F2}% displayChanged={100.0 * changedDisp / count:F2}% violations(<-1e-5)={violations}{worst}");
    }

    private static void GraphCompare(Graph go, Graph gn)
    {
        long piecesDiffer = 0, piecesGain = 0, piecesLose = 0, gained = 0, lost = 0, deadOld = 0, deadNew = 0, deadToLive = 0;
        var n = go.Shapes.Length * 7;
        var lockObj = new object();
        Parallel.For(0, n, new ParallelOptions { MaxDegreeOfParallelism = 8 }, () => new long[8], (i, _, acc) =>
        {
            var a = new HashSet<(int, sbyte, sbyte, byte)>();
            var b = new HashSet<(int, sbyte, sbyte, byte)>();
            for (var t = go.Offsets[i]; t < go.Offsets[i + 1]; t++) { a.Add((go.Next[t], go.DH[t], go.MaxY[t], go.Kind[t])); if (go.Next[t] < 0) acc[5]++; }
            for (var t = gn.Offsets[i]; t < gn.Offsets[i + 1]; t++) { b.Add((gn.Next[t], gn.DH[t], gn.MaxY[t], gn.Kind[t])); if (gn.Next[t] < 0) acc[6]++; }
            var liveB = b.Where(x => x.Item1 >= 0).ToHashSet();
            var liveA = a.Where(x => x.Item1 >= 0).ToHashSet();
            var g = liveB.Except(liveA).Count();
            var l = liveA.Except(liveB).Count();
            if (!a.SetEquals(b)) acc[0]++;
            if (g > 0) acc[1]++;
            if (l > 0) acc[2]++;
            acc[3] += g; acc[4] += l;
            // old dead ends whose (dh, maxY, kind) now has a live child
            foreach (var x in a.Where(x => x.Item1 < 0))
                if (liveB.Any(y => y.Item2 == x.Item2 && y.Item3 == x.Item3 && y.Item4 == x.Item4)) acc[7]++;
            return acc;
        }, acc =>
        {
            lock (lockObj)
            {
                piecesDiffer += acc[0]; piecesGain += acc[1]; piecesLose += acc[2]; gained += acc[3]; lost += acc[4];
                deadOld += acc[5]; deadNew += acc[6]; deadToLive += acc[7];
            }
        });
        Console.WriteLine($"graph: shapePieces={n:N0} differ={piecesDiffer:N0} gainLiveEdges={piecesGain:N0} loseLiveEdges={piecesLose:N0} liveEdgesGained={gained:N0} liveEdgesLost={lost:N0}");
        Console.WriteLine($"graph: transitions old={go.Next.Length:N0} new={gn.Next.Length:N0}; dead-end entries old={deadOld:N0} ({100.0 * deadOld / go.Next.Length:F2}%) new={deadNew:N0} ({100.0 * deadNew / gn.Next.Length:F2}%); old dead ends with a matching live (dh,maxY,kind) in new={deadToLive:N0}");
    }
}
