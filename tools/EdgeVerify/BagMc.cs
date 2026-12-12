// bag-mc: Monte Carlo check of the exported 7-bag B4 layers (export-layers ... bag; Subset(g,4), MakeBag("full"),
// full hold, BagLayerOrdered) against play on concrete boards. Pieces come from a real 7-bag sequence; the visible
// next queue is ignored, so the policy state is exactly the model state: board + hold (I..Z or empty) + bag remainder.
// Policy: argmax over all moves of the current piece, the held piece (swap) and the hold-empty "hold" action, valued
// by the B4 layer of the remaining T-spin count, as BagValue: T placements must be spins (Kind != 0), a spin reads
// layer n-1, a reached target is 2 (strictly best), off-model children (not in B4 / min >= Heights) are 0.
// Also plays the same policy on the exported graph (model play) as a code check of indexing / bag / hold.
// Predicted P_n = layers[n][Idx(s, h, hold, bag)] of the start state; played = share of games reaching n spins.
//
// Command
//   bag-mc <layersDir> <boards.jsonl> <out.json> <full|abstract> <maxN> <randomStates> <games> <threads> [any|exact] [tallest|vary] --fast
//     any (default): unrestricted real moves, children valued by the layer of their abstraction (0 off-model).
//     exact: only moves whose real child is IsExact for its key, in B4 and min < Heights (a model edge); a
//       target-reaching spin counts only under the same condition (pilot-mc's mc_rep_exact, plus min < Heights as
//       the DP). tallest (default): RepresentativeAt filler (every filler hole under the tallest column).
//       vary: filler hole of each row drawn from the columns of relative height >= 1 (seeded by start id).
//     replay starts : every distinct replay (s, h) in B4 (abstraction + IsExact), real board, hold empty, fresh bag
//     random starts : random B4 (s, h) with predicted P1 >= 0.02, RepresentativeAt board, random hold and bag set
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;

internal static partial class Pilot
{
    public static void BagMc(string layersDir, string boardsPath, string outPath, bool full, int maxN,
        int randomStates, int games, int threads, bool exactOnly = false, bool varyFiller = false)
    {
        if (!UseFast) throw new ArgumentException("bag-mc requires --fast (FastReach move generation)");
        var clock = Stopwatch.StartNew();
        Func<ushort[], (long Key, int Min)> abs = full
            ? rows => (AbstractFull(rows, out var m), m)
            : rows => (Abstract(rows, out var m), m);
        var meta = JsonNode.Parse(File.ReadAllText(Path.Combine(layersDir, "meta.json")))!;
        if (meta["mode"]!.GetValue<string>() != "bag") throw new ArgumentException("layers are not bag mode");
        var shapeCount = meta["shapes"]!.GetValue<int>();
        var size = meta["size"]!.GetValue<long>();
        if (meta["max_n"]!.GetValue<int>() < maxN) throw new ArgumentException("maxN exceeds exported layers");
        var bag = MakeBag("full");
        long Idx(int s, int h, int hold, int b) => (((long)s * Heights + h) * 8 + hold) * 127 + b;
        if (size != (long)shapeCount * Heights * 8 * 127) throw new ArgumentException("size mismatch");

        // shape keys from shapes.bin (relative heights + roof) -> index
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
                {
                    var bytes = MemoryMarshal.AsBytes(layers[n].AsSpan((int)i, (int)Math.Min(1 << 22, size - i)));
                    fs.ReadExactly(bytes);
                }
            }
        int[] ReadI32(string name) { var b = File.ReadAllBytes(Path.Combine(layersDir, name)); return MemoryMarshal.Cast<byte, int>(b).ToArray(); }
        sbyte[] ReadI8(string name) => (sbyte[])(Array)File.ReadAllBytes(Path.Combine(layersDir, name));
        var gOff = ReadI32("offsets.i32"); var gNext = ReadI32("next.i32"); var gDh = ReadI8("dh.i8"); var gMaxY = ReadI8("maxy.i8");
        var gKind = File.ReadAllBytes(Path.Combine(layersDir, "kind.u8"));
        if (gOff.Length != shapeCount * 7 + 1 || gNext.Length != gOff[^1]) throw new InvalidDataException("graph arrays");
        Console.WriteLine($"loaded {layersDir} shapes={shapeCount} size={size:N0} layers={maxN} abstraction={(full ? "AbstractFull" : "Abstract")} ({clock.Elapsed.TotalSeconds:F0}s)");

        // starts
        var starts = new List<(string Kind, int Id, ushort[] Rows, int S, int H, int Hold, int B)>();
        var seenRows = new HashSet<string>(); var seenState = new HashSet<(int, int)>();
        int lines = 0, exact = 0;
        foreach (var line in File.ReadLines(boardsPath))
        {
            lines++;
            var item = JsonNode.Parse(line)!;
            var rows = item["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            if (!seenRows.Add(string.Join(",", rows))) continue;
            var (key, min) = abs(rows);
            if (min >= Heights || !IsExact(rows, key, min)) continue;
            exact++;
            if (!index.TryGetValue(key, out var s) || !seenState.Add((s, min))) continue;
            starts.Add(("replay", item["bid"]!.GetValue<int>(), rows, s, min, HoldEmpty, 126));
        }
        var replayCount = starts.Count;
        var rng0 = new Random(20261213);
        var rejected = 0;
        while (starts.Count < replayCount + randomStates)
        {
            var s = rng0.Next(shapeCount); var h = rng0.Next(Heights); var hold = rng0.Next(8); var b = rng0.Next(127);
            if (layers[1][Idx(s, h, hold, b)] < 0.02f) { rejected++; continue; }
            var rows = varyFiller ? RepresentativeVary(shapes[s], h, new Random(1_000_000 + starts.Count)) : RepresentativeAt(shapes[s], h);
            if (rows is null) { rejected++; continue; }
            var (key, min) = abs(rows);
            if (key != shapes[s] || min != h || !IsExact(rows, key, min)) { rejected++; continue; }
            starts.Add(("random", 1_000_000 + starts.Count, rows, s, h, hold, b));
        }
        Console.WriteLine($"replay lines={lines} distinctBoards={seenRows.Count} exact={exact} replayStatesInB4={replayCount} randomStates={randomStates} (rejected draws={rejected}) games/start/n={games} moves={(exactOnly ? "exact" : "any")} filler={(varyFiller ? "vary" : "tallest")}");

        float Lookup(ushort[] rows, int n, int hold, int b)
        {
            var (key, min) = abs(rows);
            return min < Heights && index.TryGetValue(key, out var s) ? layers[n][Idx(s, min, hold, b)] : 0f;
        }

        // BAGMC_DIAG=1: per real step, the exact model-valid moves of the drawn piece vs the graph edges of the
        // board's own state (same filters): counts steps whose sets differ (graph-only = model move missing on the
        // real board, real-only = real move absent from the graph)
        var diag = Environment.GetEnvironmentVariable("BAGMC_DIAG") == "1";
        long dSteps = 0, dInexactBoard = 0, dDiffer = 0, dDifferT = 0, dGraphOnlySpin = 0, dRealOnlySpin = 0, dTSteps = 0, dGraphSpin = 0, dGraphOnly = 0, dRealOnly = 0, dGraphEdges = 0, dRealEdges = 0, dBuriedBoard = 0, dDifferBuried = 0;
        void Diagnose(ushort[] rows, int p)
        {
            Interlocked.Increment(ref dSteps);
            var (key, h) = abs(rows);
            if (h >= Heights || !IsExact(rows, key, h) || !index.TryGetValue(key, out var s)) { Interlocked.Increment(ref dInexactBoard); return; }
            var buried = false;
            for (var y = 0; y < h; y++) if (rows[y] != 0x3FF) { buried = true; break; }
            if (buried) Interlocked.Increment(ref dBuriedBoard);
            var gset = new HashSet<(int, int, int, int)>();
            for (var t = gOff[s * 7 + p]; t < gOff[s * 7 + p + 1]; t++)
            {
                if (h + gMaxY[t] >= Ceiling || gNext[t] < 0 || h + gDh[t] >= Heights) continue;
                if (p == TIndex && gKind[t] == 0) continue;
                gset.Add((gNext[t], gDh[t], gMaxY[t], gKind[t]));
            }
            var rset = new HashSet<(int, int, int, int)>();
            foreach (var move in Moves(rows, null, p, null!, null!))
            {
                if (move.MaxY >= Ceiling) continue;
                if (p == TIndex && move.Kind == 0) continue;
                var (k0, m0) = abs(move.After);
                if (m0 >= Heights || !IsExact(move.After, k0, m0) || !index.TryGetValue(k0, out var n0)) continue;
                rset.Add((n0, m0 - h, move.MaxY - h, move.Kind));
            }
            Interlocked.Add(ref dGraphEdges, gset.Count); Interlocked.Add(ref dRealEdges, rset.Count);
            var go = gset.Count(x => !rset.Contains(x)); var ro = rset.Count(x => !gset.Contains(x));
            if (p == TIndex) { Interlocked.Increment(ref dTSteps); Interlocked.Add(ref dGraphSpin, gset.Count); }
            Interlocked.Add(ref dGraphOnlySpin, gset.Count(x => x.Item4 != 0 && !rset.Contains(x)));
            Interlocked.Add(ref dRealOnlySpin, rset.Count(x => x.Item4 != 0 && !gset.Contains(x)));
            if (go + ro > 0 && p == TIndex) Interlocked.Increment(ref dDifferT);
            if (go + ro > 0) { Interlocked.Increment(ref dDiffer); if (buried) Interlocked.Increment(ref dDifferBuried); }
            Interlocked.Add(ref dGraphOnly, go); Interlocked.Add(ref dRealOnly, ro);
        }

        bool Play(ushort[] start, int hold0, int b0, int target, Random rng)
        {
            var rows = (ushort[])start.Clone();
            var hold = hold0; var set = b0 + 1; var achieved = 0;
            for (var step = 0; step < 300; step++)
            {
                // draw from the bag remainder (equivalent to a real 7-bag sequence)
                var k = rng.Next(System.Numerics.BitOperations.PopCount((uint)set));
                var p = 0;
                for (var q = 0; q < 7; q++) if ((set >> q & 1) != 0 && k-- == 0) { p = q; break; }
                var bn = bag.Next[set - 1, p];
                var need = target - achieved;
                var bestValue = -1f; ushort[]? bestRows = null; var bestHold = hold; var bestSpin = false;
                if (diag) Diagnose(rows, p);
                void Consider(int piece, int holdAfter)
                {
                    foreach (var move in Moves(rows, null, piece, null!, null!))
                    {
                        if (move.MaxY >= Ceiling) continue;
                        var spin = move.Kind != 0;
                        if (piece == TIndex && !spin) continue;
                        var remaining = need - (spin ? 1 : 0);
                        if (exactOnly)
                        {
                            var (k0, m0) = abs(move.After);
                            if (m0 >= Heights || !IsExact(move.After, k0, m0) || !index.ContainsKey(k0)) continue;
                        }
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

        // same policy on the exported graph itself (model play): checks indexing / bag / hold code, not the board
        bool PlayGraph(int s0, int h0, int hold0, int b0, int target, Random rng)
        {
            int s = s0, h = h0, hold = hold0, set = b0 + 1, achieved = 0;
            for (var step = 0; step < 300; step++)
            {
                var k = rng.Next(System.Numerics.BitOperations.PopCount((uint)set));
                var p = 0;
                for (var q = 0; q < 7; q++) if ((set >> q & 1) != 0 && k-- == 0) { p = q; break; }
                var bn = bag.Next[set - 1, p];
                var need = target - achieved;
                var bestValue = -1f; int bs = -1, bh = 0, bHold = hold; var bSpin = false;
                void Consider(int piece, int holdAfter)
                {
                    for (var t = gOff[s * 7 + piece]; t < gOff[s * 7 + piece + 1]; t++)
                    {
                        if (h + gMaxY[t] >= Ceiling || gNext[t] < 0) continue;
                        var spin = gKind[t] != 0;
                        if (piece == TIndex && !spin) continue;
                        var nh = h + gDh[t];
                        if (nh >= Heights) continue;
                        var remaining = need - (spin ? 1 : 0);
                        var value = remaining <= 0 ? 2f : layers[remaining][Idx(gNext[t], nh, holdAfter, bn)];
                        if (value > bestValue) { bestValue = value; bs = gNext[t]; bh = nh; bHold = holdAfter; bSpin = spin; }
                    }
                }
                Consider(p, hold);
                if (hold == HoldEmpty)
                {
                    var value = layers[need][Idx(s, h, p, bn)];
                    if (value > bestValue) { bestValue = value; bs = s; bh = h; bHold = p; bSpin = false; }
                }
                else if (hold != p) Consider(hold, p);
                if (bs < 0) return false;
                s = bs; h = bh; hold = bHold; set = bn + 1;
                if (bSpin) achieved++;
                if (achieved >= target) return true;
            }
            return false;
        }

        var results = new (double[] Pred, int[] Wins)[starts.Count];
        var graphWins = new int[starts.Count, maxN + 1];
        var done = 0;
        Parallel.For(0, starts.Count, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
        {
            var st = starts[i];
            var pred = new double[maxN + 1]; var wins = new int[maxN + 1];
            for (var n = 1; n <= maxN; n++)
            {
                pred[n] = layers[n][Idx(st.S, st.H, st.Hold, st.B)];
                var rng = new Random(st.Id * 31 + n);
                for (var g = 0; g < games; g++) if (Play(st.Rows, st.Hold, st.B, n, rng)) wins[n]++;
                var rngG = new Random(st.Id * 31 + n + 7);
                for (var g = 0; g < games; g++) if (PlayGraph(st.S, st.H, st.Hold, st.B, n, rngG)) graphWins[i, n]++;
            }
            results[i] = (pred, wins);
            var d = Interlocked.Increment(ref done);
            if (d % 100 == 0) Console.WriteLine($"  {d}/{starts.Count} starts ({clock.Elapsed.TotalSeconds:F0}s)");
        });

        if (diag) Console.WriteLine($"diag steps={dSteps} boardNotModelState={dInexactBoard} boardWithBuriedBelowMin={dBuriedBoard} stepsDiffer={dDiffer} (onBuriedBoard={dDifferBuried}) graphEdges={dGraphEdges} realEdges={dRealEdges} graphOnly={dGraphOnly} realOnly={dRealOnly} tSteps={dTSteps} tStepsDiffer={dDifferT} graphSpinEdges={dGraphSpin} graphOnlySpin={dGraphOnlySpin} realOnlySpin={dRealOnlySpin}");
        var summary = new JsonObject
        {
            ["layers"] = layersDir, ["abstraction"] = full ? "AbstractFull" : "Abstract", ["generator"] = "FastReach",
            ["shapes"] = shapeCount, ["replay_states"] = replayCount, ["random_states"] = randomStates,
            ["games_per_start_per_n"] = games, ["max_steps"] = 300,
            ["moves"] = exactOnly ? "exact" : "any", ["filler"] = varyFiller ? "vary" : "tallest",
        };
        foreach (var group in new[] { "replay", "random", "random_h0", "random_h>0", "all" })
        {
            var ids = Enumerable.Range(0, starts.Count).Where(i => group switch
            {
                "all" => true,
                "random_h0" => starts[i].Kind == "random" && starts[i].H == 0,
                "random_h>0" => starts[i].Kind == "random" && starts[i].H > 0,
                _ => starts[i].Kind == group,
            }).ToArray();
            if (ids.Length == 0) continue;
            var go = new JsonObject { ["starts"] = ids.Length };
            for (var n = 1; n <= maxN; n++)
            {
                var pred = ids.Select(i => results[i].Pred[n]).ToArray();
                var play = ids.Select(i => results[i].Wins[n] / (double)games).ToArray();
                var (lo, hi) = Wilson(ids.Sum(i => results[i].Wins[n]), (double)ids.Length * games);
                var diff = play.Zip(pred, (a, b) => a - b).ToArray();
                var dm = diff.Average();
                var dsd = Math.Sqrt(diff.Sum(x => (x - dm) * (x - dm)) / Math.Max(1, diff.Length - 1));
                var dh = 1.96 * dsd / Math.Sqrt(diff.Length);
                // starts whose own played rate excludes the prediction (per-start Wilson 95%)
                var gplay = ids.Select(i => graphWins[i, n] / (double)games).ToArray();
                var gd = gplay.Zip(pred, (a, b) => a - b).ToArray(); var gm = gd.Average();
                var gh = 1.96 * Math.Sqrt(gd.Sum(x => (x - gm) * (x - gm)) / Math.Max(1, gd.Length - 1)) / Math.Sqrt(gd.Length);
                var outside = ids.Count(i => { var (l, u) = Wilson(results[i].Wins[n], games); return results[i].Pred[n] < l || results[i].Pred[n] > u; });
                var o = new JsonObject
                {
                    ["pred_mean"] = Math.Round(pred.Average(), 4), ["played_mean"] = Math.Round(play.Average(), 4),
                    ["played_wilson95"] = new JsonArray(Math.Round(lo, 4), Math.Round(hi, 4)),
                    ["played_minus_pred"] = Math.Round(dm, 4), ["played_minus_pred_ci95_half"] = Math.Round(dh, 4),
                    ["mean_abs_diff"] = Math.Round(diff.Average(Math.Abs), 4), ["starts_pred_outside_wilson95"] = outside,
                    ["graph_played_mean"] = Math.Round(gplay.Average(), 4), ["graph_minus_pred"] = Math.Round(gm, 4), ["graph_minus_pred_ci95_half"] = Math.Round(gh, 4),
                };
                var bins = new JsonArray();
                double[] edges = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001];
                for (var e = 0; e + 1 < edges.Length; e++)
                {
                    var sel = Enumerable.Range(0, ids.Length).Where(j => pred[j] >= edges[e] && pred[j] < edges[e + 1]).ToArray();
                    if (sel.Length == 0) continue;
                    var (bl, bh) = Wilson(sel.Sum(j => results[ids[j]].Wins[n]), (double)sel.Length * games);
                    bins.Add(new JsonObject
                    {
                        ["bin"] = $"[{edges[e]:F1},{Math.Min(1, edges[e + 1]):F1})", ["starts"] = sel.Length,
                        ["pred"] = Math.Round(sel.Average(j => pred[j]), 4), ["played"] = Math.Round(sel.Average(j => play[j]), 4),
                        ["played_wilson95"] = new JsonArray(Math.Round(bl, 4), Math.Round(bh, 4)),
                    });
                }
                o["calibration"] = bins;
                go[$"P{n}"] = o;
                Console.WriteLine($"[{group} n={ids.Length}] P{n}: pred={pred.Average():F4} played={play.Average():F4} wilson[{lo:F4},{hi:F4}] played-pred={dm:+0.0000;-0.0000}±{dh:F4} mad={diff.Average(Math.Abs):F4} outside={outside} | graph={gplay.Average():F4} graph-pred={gm:+0.0000;-0.0000}±{gh:F4}");
            }
            summary[group] = go;
        }
        summary["starts"] = new JsonArray(Enumerable.Range(0, starts.Count).Select(i =>
        {
            var o = new JsonObject { ["kind"] = starts[i].Kind, ["id"] = starts[i].Id, ["s"] = starts[i].S, ["h"] = starts[i].H, ["hold"] = starts[i].Hold, ["bag"] = starts[i].B + 1 };
            for (var n = 1; n <= maxN; n++) { o[$"P{n}_pred"] = Math.Round(results[i].Pred[n], 5); o[$"P{n}_wins"] = results[i].Wins[n]; o[$"P{n}_graph_wins"] = graphWins[i, n]; }
            return (JsonNode)o;
        }).ToArray());
        summary["total_seconds"] = clock.Elapsed.TotalSeconds;
        File.WriteAllText(outPath, summary.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"done {clock.Elapsed.TotalSeconds:F0}s");
    }

    /// <summary>RepresentativeAt with each filler row's hole in a random column of relative height >= 1 (so it
    /// stays covered); null when the shape is flat (no such column).</summary>
    private static ushort[]? RepresentativeVary(long key, int h, Random rng)
    {
        var rel = Representative(key, out _);
        var heights = ColumnHeights(rel);
        var cols = Enumerable.Range(0, 10).Where(x => heights[x] >= 1).ToArray();
        if (h > 0 && cols.Length == 0) return null;
        var rows = new ushort[40];
        for (var y = 0; y < h; y++) rows[y] = (ushort)(0x3FF & ~(1 << cols[rng.Next(cols.Length)]));
        for (var y = 0; y + h < 40; y++) rows[y + h] = rel[y];
        return rows;
    }
}
