// bag-mc-diverge: same starts, policy and RNG streams as bag-mc (BagMc.cs), on concrete boards only, with per-step
// instrumentation of where real play leaves the model.
// While the real board is still exactly a model state (s, h) (AbstractFull + IsExact + in B4), each step compares the
// chosen real move with the model edges of (s, h, piece) (same filters as bag-mc's graph play):
//   match                     chosen child is exact, in B4, min < Heights, and (next, dh, maxY, kind) is a graph edge,
//                             and its value equals the model's best value Qm for the drawn piece
//   model_best_unavailable    chosen child matches an edge, but its value < Qm (the model's best edge is not
//                             realizable on the real board)
//   edge_not_in_graph         chosen child is an exact B4 state, but the tuple is not a graph edge of (s, h, piece)
//   inexact_exposed_below_min chosen child is in B4 by key but not IsExact, and its min < h (rows below the old
//                             min, absent from the model, are now at/above the surface)
//   inexact_other             not IsExact, min >= h
//   shape_bump                child key not in B4 and its bump sum > 4
//   shape_other               child key not in B4, bump sum <= 4 (e.g. more than one roof bit)
//   height                    child key in B4 but min >= Heights
// final_<reason>: the same classes for the spin that reaches the target (real play counts it as a win whatever the
// child; the model only credits final spins whose child is a graph edge, so there the model value is Qm < 1).
// The first non-match is the game's divergence. Decomposition of played - predicted:
//   played - pred = sum_r E[(win - Qm_tau) 1{first divergence = r}] + E[Qm_tau - pred]   (Qm capped at 1; for games
//   that never diverge Qm_tau is the last step's Qm); the second term is a model martingale (zero mean up to MC
//   noise) because until tau real play is model play.
// Spin stats: every chosen T-spin made from an exact board: does the post-clear child map exactly to a graph edge?
//
// Command
//   bag-mc-diverge <layersDir> <boards.jsonl> <out.json> <maxN> <randomStates> <games> <threads> --fast
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;

internal static partial class Pilot
{
    private static readonly string[] DivReasons =
        ["none", "model_best_unavailable", "edge_not_in_graph", "inexact_exposed_below_min", "inexact_other", "shape_bump", "shape_other", "height",
         "final_none", "final_model_best_unavailable", "final_edge_not_in_graph", "final_inexact_exposed_below_min", "final_inexact_other", "final_shape_bump", "final_shape_other", "final_height"];

    public static void BagMcDiverge(string layersDir, string boardsPath, string outPath, int maxN, int randomStates, int games, int threads)
    {
        if (!UseFast) throw new ArgumentException("bag-mc-diverge requires --fast (FastReach move generation)");
        var clock = Stopwatch.StartNew();
        var meta = JsonNode.Parse(File.ReadAllText(Path.Combine(layersDir, "meta.json")))!;
        if (meta["mode"]!.GetValue<string>() != "bag") throw new ArgumentException("layers are not bag mode");
        var shapeCount = meta["shapes"]!.GetValue<int>();
        var size = meta["size"]!.GetValue<long>();
        if (meta["max_n"]!.GetValue<int>() < maxN) throw new ArgumentException("maxN exceeds exported layers");
        var bag = MakeBag("full");
        long Idx(int s, int h, int hold, int b) => (((long)s * Heights + h) * 8 + hold) * 127 + b;
        if (size != (long)shapeCount * Heights * 8 * 127) throw new ArgumentException("size mismatch");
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
        if (gOff.Length != shapeCount * 7 + 1 || gNext.Length != gOff[^1]) throw new InvalidDataException("graph arrays");
        Console.WriteLine($"loaded {layersDir} shapes={shapeCount} layers={maxN} ({clock.Elapsed.TotalSeconds:F0}s)");

        // starts: identical to bag-mc (full abstraction)
        var starts = new List<(string Kind, int Id, ushort[] Rows, int S, int H, int Hold, int B)>();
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
            if (layers[1][Idx(s, h, hold, b)] < 0.02f) continue;
            var rows = RepresentativeAt(shapes[s], h);
            var key = AbstractFull(rows, out var min);
            if (key != shapes[s] || min != h || !IsExact(rows, key, min)) continue;
            starts.Add(("random", 1_000_000 + starts.Count, rows, s, h, hold, b));
        }
        Console.WriteLine($"starts replay={replayCount} random={randomStates} games/start/n={games}");

        int BumpSum(long key)
        {
            var idx = key >> 10; var bump = 0;
            for (var x = 0; x < 9; x++) { bump += Math.Abs((int)(idx % Base) - Clip); idx /= Base; }
            return bump;
        }
        float Lookup(ushort[] rows, int n, int hold, int b)
        {
            var key = AbstractFull(rows, out var min);
            return min < Heights && index.TryGetValue(key, out var s) ? layers[n][Idx(s, min, hold, b)] : 0f;
        }
        // classification of a child board relative to the model edges of (s, h, piece); 0 = maps to a graph edge
        int Classify(ushort[] after, int maxY, byte kind, int s, int h, int piece)
        {
            var key = AbstractFull(after, out var min);
            if (!index.TryGetValue(key, out var next)) return BumpSum(key) > 4 ? 5 : 6;
            if (min >= Heights) return 7;
            if (!IsExact(after, key, min)) return min < h ? 3 : 4;
            for (var t = gOff[s * 7 + piece]; t < gOff[s * 7 + piece + 1]; t++)
                if (gNext[t] == next && gDh[t] == min - h && gMaxY[t] == maxY - h && gKind[t] == kind && h + gMaxY[t] < Ceiling) return 0;
            return 2;
        }

        // per n: [reason] games, wins, sumQm ; plus flags at divergence
        var R = DivReasons.Length; const int RF = 8;
        var divGames = new long[maxN + 1, R]; var divWins = new long[maxN + 1, R]; var divQm = new double[maxN + 1, R];
        var divSpin = new long[maxN + 1, R]; var divQm0 = new long[maxN + 1, R]; var divAbove = new long[maxN + 1, R];
        var divStepSum = new long[maxN + 1, R]; var divAchieved = new long[maxN + 1, R, 4];
        var predSum = new double[maxN + 1]; var winSum = new long[maxN + 1]; var qmTauSum = new double[maxN + 1];
        // spin stats (every chosen spin from an exact board, all n): reason histogram; split by "target reached by it"
        var spinStat = new long[maxN + 1, R]; var spinStatFinal = new long[maxN + 1, R];
        var stepsExact = new long[maxN + 1]; var stepsAll = new long[maxN + 1];
        var perStart = new int[starts.Count, maxN + 1];
        var examples = new System.Collections.Concurrent.ConcurrentQueue<string>();
        var unavail = new long[maxN + 1, 4, 2, 2]; var unavailExposed = new long[maxN + 1];
        var unavailSub = new long[maxN + 1, 3]; var unavailBack = new long[maxN + 1]; var unavailExamples = new System.Collections.Concurrent.ConcurrentQueue<string>();
        var gate = new object();
        var done = 0;

        Parallel.For(0, starts.Count, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
        {
            var st = starts[i];
            var lGames = new long[maxN + 1, R]; var lWins = new long[maxN + 1, R]; var lQm = new double[maxN + 1, R];
            var lSpin = new long[maxN + 1, R]; var lQm0 = new long[maxN + 1, R]; var lAbove = new long[maxN + 1, R];
            var lStep = new long[maxN + 1, R]; var lAch = new long[maxN + 1, R, 4];
            var lSpinStat = new long[maxN + 1, R]; var lSpinFinal = new long[maxN + 1, R];
            var lPred = new double[maxN + 1]; var lWin = new long[maxN + 1]; var lQmTau = new double[maxN + 1];
            var lExact = new long[maxN + 1]; var lAll = new long[maxN + 1];
            for (var n = 1; n <= maxN; n++)
            {
                var pred = layers[n][Idx(st.S, st.H, st.Hold, st.B)];
                var rng = new Random(st.Id * 31 + n); // same stream as bag-mc's real play
                for (var g = 0; g < games; g++)
                {
                    var rows = (ushort[])st.Rows.Clone();
                    var hold = st.Hold; var set = st.B + 1; var achieved = 0; var win = false;
                    var diverged = false; var reason = 0; var qmTau = 0.0; var lastQm = 0.0; int ms = st.S, mh = st.H;
                    for (var step = 0; step < 300; step++)
                    {
                        var k = rng.Next(System.Numerics.BitOperations.PopCount((uint)set));
                        var p = 0;
                        for (var q = 0; q < 7; q++) if ((set >> q & 1) != 0 && k-- == 0) { p = q; break; }
                        var bn = bag.Next[set - 1, p];
                        var need = n - achieved;
                        // real policy (identical to bag-mc Play)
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
                        lAll[n]++;
                        if (!diverged)
                        {
                            lExact[n]++;
                            // model best value Qm from (ms, mh) (same filters as bag-mc graph play)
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
                            var qmCap = Math.Clamp(qm, 0f, 1f); lastQm = qmCap;
                            var cls = 0;
                            if (bestRows is null) cls = qm < 0 ? 0 : 1; // no real move: model had one -> unavailable
                            else if (bestPiece >= 0) cls = Classify(bestRows, bestMaxY, bestKind, ms, mh, bestPiece);
                            if (cls == 0 && bestRows is not null && Math.Min(bestValue, 1f) < qmCap) cls = 1;
                            if (cls == 1 && !(bestSpin && achieved + 1 >= n))
                            {
                                // why is the model's best edge missing on the real board?
                                // 0 hold action best (n/a), 1 same (next,dh,maxY) real move exists with another kind,
                                // 2 a real move of that piece with the same kind lands with a child that is not exact (exposes/keeps below-min info),
                                // 3 nothing comparable
                                var why = 0; var spinBest = false; var exposed = false; var dm = new List<Move>();
                                if (qmT >= 0)
                                {
                                    spinBest = gKind[qmT] != 0; why = 3;
                                    dm = Moves(rows, null, qmPiece, null!, null!).ToList();
                                    foreach (var move in dm)
                                    {
                                        if (move.MaxY >= Ceiling) continue;
                                        var key = AbstractFull(move.After, out var mn);
                                        var inIdx = index.TryGetValue(key, out var nx);
                                        if (inIdx && nx == gNext[qmT] && mn - mh == gDh[qmT] && move.MaxY - mh == gMaxY[qmT] && IsExact(move.After, key, mn)) { why = 1; break; }
                                        if (move.Kind == gKind[qmT] && move.MaxY - mh == gMaxY[qmT] && !IsExact(move.After, key, mn)) { why = Math.Min(why, 2); if (mn < mh) exposed = true; }
                                    }
                                }
                                if (why == 3)
                                {
                                    var sameMaxYOtherKind = dm.Any(m => m.MaxY - mh == gMaxY[qmT] && m.Kind != gKind[qmT]);
                                    var sameKindOtherMaxY = dm.Any(m => m.Kind == gKind[qmT] && m.MaxY - mh != gMaxY[qmT]);
                                    var sub = sameMaxYOtherKind ? 0 : sameKindOtherMaxY ? 1 : 2;
                                    // same rows at/above h, rows below h replaced by the model's filler: does the edge come back?
                                    var lifted = RepresentativeAt(shapes[ms], mh);
                                    var back = Moves(lifted, null, qmPiece, null!, null!).Any(m =>
                                    {
                                        var kk = AbstractFull(m.After, out var mm);
                                        return m.Kind == gKind[qmT] && m.MaxY - mh == gMaxY[qmT] && mm - mh == gDh[qmT] && index.TryGetValue(kk, out var nx2) && nx2 == gNext[qmT] && IsExact(m.After, kk, mm);
                                    });
                                    lock (gate) { unavailSub[n, sub]++; if (back) unavailBack[n]++; }
                                    if (unavailExamples.Count < 6 && n == 2)
                                        unavailExamples.Enqueue($"start={st.Id} h={mh} piece={qmPiece} edge(kind={gKind[qmT]},dh={gDh[qmT]},maxY={gMaxY[qmT]}) sub={sub} rows(bottom-up from max(0,h-3), bit0=x0)={string.Join(",", Enumerable.Range(Math.Max(0, mh - 3), mh + 7 - Math.Max(0, mh - 3)).Select(y => Convert.ToString(rows[y], 2).PadLeft(10, '0')))}");
                                }
                                lock (gate)
                                {
                                    unavail[n, why, spinBest ? 1 : 0, st.Kind == "replay" ? 1 : 0]++;
                                    if (exposed) unavailExposed[n]++;
                                }
                            }
                            if (bestSpin && bestRows is not null)
                            {
                                var c2 = Classify(bestRows, bestMaxY, bestKind, ms, mh, bestPiece);
                                if (achieved + 1 >= n) lSpinFinal[n, c2]++; else lSpinStat[n, c2]++;
                            }
                            var reachesTarget = bestSpin && achieved + 1 >= n;
                            if (cls != 0)
                            {
                                if (reachesTarget) cls += RF; // the winning spin itself is off-model: the model credits only Qm here
                                diverged = true; reason = cls; qmTau = qmCap;
                                lStep[n, cls] += step; lAch[n, cls, Math.Min(3, achieved)]++;
                                if (bestSpin) lSpin[n, cls]++;
                                if (qmCap <= 0f) lQm0[n, cls]++;
                                if (bestRows is not null && bestValue > qm) lAbove[n, cls]++;
                                if (examples.Count < 12 && cls % RF >= 2 && bestSpin && qm >= 0)
                                    examples.Enqueue($"n={n} start={st.Id} step={step} reason={DivReasons[cls]} spin={bestSpin} piece={bestPiece} h={mh} Qm={qm:F3} chosen={bestValue:F3}");
                            }
                            else if (bestRows is not null && !reachesTarget)
                            {
                                var key = AbstractFull(bestRows, out var nm);
                                ms = index[key]; mh = nm;
                            }
                        }
                        if (bestRows is null) break;
                        rows = bestRows; hold = bestHold; set = bn + 1;
                        if (bestSpin) achieved++;
                        if (achieved >= n) { win = true; break; }
                    }
                    if (!diverged) qmTau = lastQm;
                    lGames[n, reason]++; if (win) { lWins[n, reason]++; lWin[n]++; perStart[i, n]++; }
                    lQm[n, reason] += qmTau;
                    lPred[n] += pred; lQmTau[n] += qmTau;
                }
            }
            lock (gate)
            {
                for (var n = 1; n <= maxN; n++)
                {
                    predSum[n] += lPred[n]; winSum[n] += lWin[n]; qmTauSum[n] += lQmTau[n]; stepsExact[n] += lExact[n]; stepsAll[n] += lAll[n];
                    for (var r = 0; r < R; r++)
                    {
                        divGames[n, r] += lGames[n, r]; divWins[n, r] += lWins[n, r]; divQm[n, r] += lQm[n, r];
                        divSpin[n, r] += lSpin[n, r]; divQm0[n, r] += lQm0[n, r]; divAbove[n, r] += lAbove[n, r]; divStepSum[n, r] += lStep[n, r];
                        spinStat[n, r] += lSpinStat[n, r]; spinStatFinal[n, r] += lSpinFinal[n, r];
                        for (var a = 0; a < 4; a++) divAchieved[n, r, a] += lAch[n, r, a];
                    }
                }
            }
            var d = Interlocked.Increment(ref done);
            if (d % 100 == 0) Console.WriteLine($"  {d}/{starts.Count} starts ({clock.Elapsed.TotalSeconds:F0}s)");
        });

        var total = (double)starts.Count * games;
        var summary = new JsonObject
        {
            ["layers"] = layersDir, ["abstraction"] = "AbstractFull", ["replay_states"] = replayCount, ["random_states"] = randomStates,
            ["games_per_start_per_n"] = games, ["reasons"] = new JsonArray(DivReasons.Select(x => (JsonNode)x).ToArray()),
        };
        for (var n = 1; n <= maxN; n++)
        {
            var pred = predSum[n] / total; var played = winSum[n] / total; var mart = qmTauSum[n] / total - pred;
            Console.WriteLine($"P{n}: pred={pred:F4} played={played:F4} played-pred={played - pred:+0.0000;-0.0000} martingale(E[Qm_tau]-pred)={mart:+0.0000;-0.0000} stepsOnModel={stepsExact[n] / (double)stepsAll[n]:F3}");
            var o = new JsonObject
            {
                ["pred"] = Math.Round(pred, 5), ["played"] = Math.Round(played, 5), ["played_minus_pred"] = Math.Round(played - pred, 5),
                ["martingale_residual"] = Math.Round(mart, 5), ["steps_on_model_share"] = Math.Round(stepsExact[n] / (double)stepsAll[n], 4),
            };
            var dec = new JsonObject();
            for (var r = 0; r < R; r++)
            {
                if (divGames[n, r] == 0) continue;
                var contrib = (divWins[n, r] - divQm[n, r]) / total;
                var share = divGames[n, r] / total;
                var e = new JsonObject
                {
                    ["games_share"] = Math.Round(share, 5), ["win_rate"] = Math.Round(divWins[n, r] / (double)divGames[n, r], 4),
                    ["mean_Qm_at_divergence"] = Math.Round(divQm[n, r] / divGames[n, r], 4),
                    ["contribution"] = Math.Round(contrib, 5),
                    ["chosen_spin_share"] = Math.Round(divSpin[n, r] / (double)divGames[n, r], 4),
                    ["Qm_zero_share"] = Math.Round(divQm0[n, r] / (double)divGames[n, r], 4),
                    ["chosen_value_above_Qm_share"] = Math.Round(divAbove[n, r] / (double)divGames[n, r], 4),
                    ["mean_step"] = Math.Round(divStepSum[n, r] / (double)divGames[n, r], 2),
                    ["achieved_before"] = new JsonArray(Enumerable.Range(0, 4).Select(a => (JsonNode)divAchieved[n, r, a]).ToArray()),
                };
                dec[DivReasons[r]] = e;
                if (r > 0 && r != RF)
                    Console.WriteLine($"   {DivReasons[r],-26} games={share:F4} win={divWins[n, r] / (double)divGames[n, r]:F3} Qm={divQm[n, r] / divGames[n, r]:F3} contrib={contrib:+0.0000;-0.0000} spin={divSpin[n, r] / (double)divGames[n, r]:F2} Qm0={divQm0[n, r] / (double)divGames[n, r]:F2} above={divAbove[n, r] / (double)divGames[n, r]:F2} step={divStepSum[n, r] / (double)divGames[n, r]:F1} ach=[{string.Join(",", Enumerable.Range(0, 4).Select(a => divAchieved[n, r, a]))}]");
                else Console.WriteLine($"   {"none (never diverged)",-26} games={share:F4} win={divWins[n, r] / (double)divGames[n, r]:F3} Qm={divQm[n, r] / divGames[n, r]:F3} contrib={contrib:+0.0000;-0.0000}");
            }
            o["first_divergence"] = dec;
            string[] whyNames = ["hold_best", "same_child_other_kind", "same_kind_and_top_child_inexact", "none_comparable"];
            var ua = new JsonObject();
            for (var w = 0; w < 4; w++) for (var sk = 0; sk < 2; sk++) for (var rp = 0; rp < 2; rp++)
                if (unavail[n, w, sk, rp] > 0) ua[$"{whyNames[w]}|{(sk == 1 ? "spin" : "nonspin")}|{(rp == 1 ? "replay" : "random")}"] = unavail[n, w, sk, rp];
            ua["same_kind_child_min_below_h"] = unavailExposed[n];
            ua["none_comparable_same_maxY_other_kind"] = unavailSub[n, 0]; ua["none_comparable_same_kind_other_maxY_only"] = unavailSub[n, 1]; ua["none_comparable_nothing"] = unavailSub[n, 2]; ua["none_comparable_restored_with_model_filler_below_h"] = unavailBack[n];
            o["model_best_unavailable_detail"] = ua;
            Console.WriteLine($"   model_best_unavailable detail: {string.Join(" ", ua.Select(kv => $"{kv.Key}={kv.Value}"))}");
            var sp = new JsonObject(); var spf = new JsonObject();
            for (var r = 0; r < R; r++) { if (spinStat[n, r] > 0) sp[DivReasons[r]] = spinStat[n, r]; if (spinStatFinal[n, r] > 0) spf[DivReasons[r]] = spinStatFinal[n, r]; }
            o["nonfinal_spins_from_model_board"] = sp; o["final_spins_from_model_board"] = spf;
            Console.WriteLine($"   spins from model board (non-final): {string.Join(" ", Enumerable.Range(0, R).Where(r => spinStat[n, r] > 0).Select(r => $"{(r == 0 ? "match" : DivReasons[r])}={spinStat[n, r]}"))}");
            Console.WriteLine($"   spins from model board (final)    : {string.Join(" ", Enumerable.Range(0, R).Where(r => spinStatFinal[n, r] > 0).Select(r => $"{(r == 0 ? "match" : DivReasons[r])}={spinStatFinal[n, r]}"))}");
            summary[$"P{n}"] = o;
        }
        foreach (var e in examples) Console.WriteLine("  example " + e);
        foreach (var e in unavailExamples) Console.WriteLine("  unavailable " + e);
        summary["unavailable_examples"] = new JsonArray(unavailExamples.Select(x => (JsonNode)x).ToArray());
        summary["examples"] = new JsonArray(examples.Select(x => (JsonNode)x).ToArray());
        summary["per_start_wins"] = new JsonArray(Enumerable.Range(0, starts.Count).Select(i =>
            (JsonNode)new JsonArray(Enumerable.Range(1, maxN).Select(n => (JsonNode)perStart[i, n]).ToArray())).ToArray());
        summary["total_seconds"] = clock.Elapsed.TotalSeconds;
        File.WriteAllText(outPath, summary.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"done {clock.Elapsed.TotalSeconds:F0}s");
    }
}
