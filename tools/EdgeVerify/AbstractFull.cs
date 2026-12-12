// AbstractFull: abstraction of a concrete (full) board that is consistent with Representative / IsExact /
// EnumerateShapes. Abstract (Pilot.cs, kept unchanged because the pilot graph was built with it) sets the roof
// bit of a column of relative height 1 when the cell under its surface cell (a cell of row min-1, below the
// lowest column) is empty. EnumerateShapes / Representative never produce such a key, so full-board consumers
// lost valid states. AbstractFull only sets a roof bit when the column is >= 2 above the lowest column, i.e. it
// never reads below min.
//
// Commands
//   fullboard-verify2 <trans.bin> <samples> <threads>
//     Same as fullboard-verify (same seed, same picks), but the lifted part abstracts with AbstractFull.
//     The h=0 part is unchanged (Abstract, as pilot-trans) and must still match the graph exactly.
//   abstract-compare <trans.bin> <boards.jsonl>
//     Replay boards: per distinct row set, compares the pilot state (index, min) under Abstract and AbstractFull.
using System.Diagnostics;
using System.Text.Json.Nodes;
using TetrioParity.Core.Gameplay;

internal static partial class Pilot
{
    public static long AbstractFull(ushort[] rows, out int min)
    {
        var heights = ColumnHeights(rows);
        min = heights.Min();
        var roof = 0;
        for (var x = 0; x < 10; x++)
            if (heights[x] - min >= 2 && (rows[heights[x] - 2] >> x & 1) == 0) roof |= 1 << x;
        return Encode(heights, roof);
    }

    public static void FullBoardVerify2(string transPath, int samples, int threads)
    {
        var clock = Stopwatch.StartNew();
        var g = Load(transPath);
        Console.WriteLine($"loaded shapes={g.Shapes.Length} transitions={g.Next.Length} in {clock.Elapsed.TotalSeconds:F1}s generator={(UseFast ? "FastReach" : "Core")} liftedAbstraction=AbstractFull");
        var rng = new Random(20261212);
        var picks = Enumerable.Range(0, samples).Select(_ => (S: rng.Next(g.Shapes.Length), H: rng.Next(20))).ToArray();
        long same = 0, differ = 0, entries = 0, liveSame = 0, liveDiffer = 0, liveEntries = 0, liftedChildren = 0, liftedArtifactStates = 0, liveDifferArtifact = 0;
        long differT = 0, differNonT = 0, differBelowMin = 0;
        long regenSame = 0, regenDiffer = 0, regenDifferT = 0, regenDifferBelowMin = 0, graphVsRegenFull = 0, graphOnlyAny = 0;
        var regenExamples = new System.Collections.Concurrent.ConcurrentQueue<string>();
        var examples = new System.Collections.Concurrent.ConcurrentQueue<string>();
        var liftedExamples = new System.Collections.Concurrent.ConcurrentQueue<string>();
        Parallel.For(0, picks.Length, new ParallelOptions { MaxDegreeOfParallelism = threads },
            () => (new ReachableLockEnumerator(reuseLocalGeometry: true, captureNonTRotationEndEdges: false, preallocateCollections: true), new TSpinRuleEvaluator()),
            (i, _, local) =>
            {
                var s = picks[i].S;
                // part 1: exactly the pilot-trans phase (Abstract, as the graph was built)
                var rows = Representative(g.Shapes[s], out var relMax);
                var board = UseFast ? null : Snapshot(rows);
                for (var p = 0; p < 7; p++)
                {
                    var stored = new List<(int, int, int, int)>();
                    for (var t = g.Offsets[s * 7 + p]; t < g.Offsets[s * 7 + p + 1]; t++)
                        stored.Add((g.Next[t], g.DH[t], g.MaxY[t], g.Kind[t]));
                    var set = new HashSet<(int, int, int, int)>();
                    foreach (var move in Moves(rows, board, p, local.Item1, local.Item2))
                    {
                        var key = Abstract(move.After, out var min);
                        if (!IsExact(move.After, key, min)) continue;
                        var next = g.Index.TryGetValue(key, out var n) ? n : -1;
                        if (next == s && min == 0 && move.Kind == 0) continue;
                        set.Add((next, (sbyte)min, (sbyte)move.MaxY, move.Kind));
                    }
                    Interlocked.Add(ref entries, stored.Count);
                    if (SameMultiset(stored, set.ToList())) Interlocked.Increment(ref same);
                    else
                    {
                        Interlocked.Increment(ref differ);
                        if (examples.Count < 5)
                            examples.Enqueue($"s={s} p={p} storedOnly={string.Join(";", stored.Except(set))} liveOnly={string.Join(";", set.Except(stored))}");
                    }
                }

                // part 2: lifted concrete board, full-board generator + absolute ceiling, AbstractFull
                var h = Math.Min(picks[i].H, Math.Max(0, 19 - relMax));
                var lifted = RepresentativeAt(g.Shapes[s], h);
                var liftedKey = AbstractFull(lifted, out var liftedMin);
                var liftedSame = liftedKey == g.Shapes[s] && liftedMin == h && IsExact(lifted, liftedKey, liftedMin);
                if (!liftedSame) Interlocked.Increment(ref liftedArtifactStates);
                for (var p = 0; p < 7; p++)
                {
                    var expected = new HashSet<(int, int, int, int)>();
                    for (var t = g.Offsets[s * 7 + p]; t < g.Offsets[s * 7 + p + 1]; t++)
                        if (g.Next[t] >= 0 && h + g.MaxY[t] < Ceiling && h + g.DH[t] < Heights)
                            expected.Add((g.Next[t], g.DH[t], g.MaxY[t], g.Kind[t]));
                    var live = new HashSet<(int, int, int, int)>();
                    var moves = FullBoardMoves(lifted, p);
                    Interlocked.Add(ref liftedChildren, moves.Count);
                    var belowMinPlacement = false;
                    foreach (var move in moves)
                    {
                        var key = AbstractFull(move.After, out var min);
                        if (!IsExact(move.After, key, min) || !g.Index.TryGetValue(key, out var next) || min >= Heights) continue;
                        if (next == s && min == h && move.Kind == 0) continue;
                        var tuple = (next, min - h, move.MaxY - h, (int)move.Kind);
                        live.Add(tuple);
                    }
                    if (p == TIndex)
                    {
                        // T placements with a cell below the lifted min that complete a row (only possible on the full board)
                        foreach (var (r, x, y, cls) in FastReach.Placements(lifted, TIndex))
                            if (cls != 0 && FastReach.PoseCells(TIndex, r, x, y).Any(c => c.Y < h)) { belowMinPlacement = true; break; }
                    }
                    // reference 2: h=0 regeneration (pilot-trans moves) abstracted with AbstractFull, same filters
                    var regen = new HashSet<(int, int, int, int)>();
                    foreach (var move in Moves(rows, board, p, local.Item1, local.Item2))
                    {
                        var key = AbstractFull(move.After, out var min);
                        if (!IsExact(move.After, key, min) || !g.Index.TryGetValue(key, out var next)) continue;
                        if (next == s && min == 0 && move.Kind == 0) continue;
                        if (h + move.MaxY < Ceiling && h + min < Heights) regen.Add((next, min, move.MaxY, move.Kind));
                    }
                    if (!regen.SetEquals(expected)) Interlocked.Increment(ref graphVsRegenFull);
                    if (regen.SetEquals(live)) Interlocked.Increment(ref regenSame);
                    else
                    {
                        Interlocked.Increment(ref regenDiffer);
                        if (p == TIndex) Interlocked.Increment(ref regenDifferT);
                        if (belowMinPlacement) Interlocked.Increment(ref regenDifferBelowMin);
                        if (regenExamples.Count < 6)
                            regenExamples.Enqueue($"s={s} h={h} relMax={relMax} p={p} spinBelowMinPose={belowMinPlacement} regenOnly={string.Join(";", regen.Except(live))} liftedOnly={string.Join(";", live.Except(regen))}");
                    }
                    if (expected.Except(live).Any()) Interlocked.Increment(ref graphOnlyAny);
                    Interlocked.Add(ref liveEntries, expected.Count);
                    if (expected.SetEquals(live)) Interlocked.Increment(ref liveSame);
                    else
                    {
                        Interlocked.Increment(ref liveDiffer);
                        if (!liftedSame) { Interlocked.Increment(ref liveDifferArtifact); continue; }
                        if (p == TIndex) Interlocked.Increment(ref differT); else Interlocked.Increment(ref differNonT);
                        if (belowMinPlacement) Interlocked.Increment(ref differBelowMin);
                        if (liftedExamples.Count < 8)
                            liftedExamples.Enqueue($"s={s} h={h} relMax={relMax} p={p} spinBelowMinPose={belowMinPlacement} graphOnly={string.Join(";", expected.Except(live))} fullOnly={string.Join(";", live.Except(expected))}");
                    }
                }
                return local;
            }, _ => { });
        Console.WriteLine($"pilot-trans regeneration (h=0, representative rows, Abstract): shapePieces={same + differ} exactMatch={same} mismatch={differ} graphEntries={entries}");
        foreach (var e in examples) Console.WriteLine("  " + e);
        Console.WriteLine($"lifted full-board (AbstractFull): shapePieces={liveSame + liveDiffer} exactMatch={liveSame} mismatch={liveDiffer} (startBoardArtifact={liveDifferArtifact}, other={liveDiffer - liveDifferArtifact}: T={differT} nonT={differNonT} withSpinPoseBelowMin={differBelowMin}) artifactStates={liftedArtifactStates} graphEntriesUsable={liveEntries} fullBoardChildren={liftedChildren}");
        foreach (var e in liftedExamples) Console.WriteLine("  " + e);
        Console.WriteLine($"  of which shapePieces with a graph edge missing on the lifted board (graphOnly non-empty)={graphOnlyAny}");
        Console.WriteLine($"graph (Abstract) vs h=0 regeneration with AbstractFull, usable at h: differing shapePieces={graphVsRegenFull}");
        Console.WriteLine($"lifted (AbstractFull) vs h=0 regeneration (AbstractFull): exactMatch={regenSame} mismatch={regenDiffer} (T={regenDifferT}, withSpinPoseBelowMin={regenDifferBelowMin})");
        foreach (var e in regenExamples) Console.WriteLine("  " + e);
        Console.WriteLine($"elapsed={clock.Elapsed.TotalSeconds:F1}s");
    }

    public static void AbstractCompare(string transPath, string boardsPath)
    {
        var g = Load(transPath);
        var boards = new Dictionary<string, ushort[]>();
        var lines = 0;
        foreach (var line in File.ReadLines(boardsPath))
        {
            lines++;
            var rows = JsonNode.Parse(line)!["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            boards.TryAdd(string.Join(",", rows), rows);
        }
        (int S, int H) Map(ushort[] rows, bool full, bool exact)
        {
            var key = full ? AbstractFull(rows, out var min) : Abstract(rows, out min);
            if (exact && !IsExact(rows, key, min)) return (-1, min);
            return g.Index.TryGetValue(key, out var s) && min < Heights ? (s, min) : (-1, min);
        }
        foreach (var exact in new[] { false, true })
        {
            int bothSame = 0, bothMissing = 0, differentState = 0, onlyOld = 0, onlyFull = 0;
            var oldStates = new HashSet<(int, int)>(); var fullStates = new HashSet<(int, int)>();
            foreach (var rows in boards.Values)
            {
                var a = Map(rows, false, exact); var b = Map(rows, true, exact);
                if (a.S >= 0) oldStates.Add(a); if (b.S >= 0) fullStates.Add(b);
                if (a.S < 0 && b.S < 0) bothMissing++;
                else if (a.S >= 0 && b.S < 0) onlyOld++;
                else if (a.S < 0) onlyFull++;
                else if (a == b) bothSame++;
                else differentState++;
            }
            Console.WriteLine($"[{(exact ? "with IsExact" : "index only (as QueueCost/ExportValues)")}] lines={lines} distinctBoards={boards.Count} " +
                $"distinctStates Abstract={oldStates.Count} AbstractFull={fullStates.Count}; per board: sameState={bothSame} differentState={differentState} " +
                $"missingUnderFullOnly={onlyOld} missingUnderAbstractOnly={onlyFull} missingBoth={bothMissing}");
            var oldOnlyStates = oldStates.Except(fullStates).Count(); var fullOnlyStates = fullStates.Except(oldStates).Count();
            Console.WriteLine($"  states: in Abstract set but not AbstractFull set={oldOnlyStates}, in AbstractFull set but not Abstract set={fullOnlyStates}");
        }
    }
}
