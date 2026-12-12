// Core table + runtime search outside it (research doc §9), on the pilot (B7, i.i.d. pieces, hold
// T-or-not) as the "world" whose exact values are the truth.
// Core = shapes with bump <= coreBump; its table is the DP solved on the core alone (moves leaving the
// core are dead ends, as a real core table would have to treat them).
// 1. Inside the core: core value vs truth (the core table itself is a lower bound near its boundary).
// 2. Outside: depth-limited expectimax (chance over the 7 pieces at every level = no preview, the worst
//    case) until a core state is reached; at the depth limit a non-core leaf is bounded by 0 (lower) and
//    1 (upper). Reports display mismatch of the lower bound vs truth, how often the bounds agree on the
//    display (the value is then certain), nodes and milliseconds per search.
using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;

internal static partial class Pilot
{
    public static void CoreSearch(string transPath, string boardsPath, string outPath, int coreBump, int maxDepth, int samples, int threads)
    {
        var g = Load(transPath);
        var world = new BagModel { G = g, Bag = MakeBag("iid"), FullHold = false };
        const int maxN = 3;
        var truth = new float[maxN + 1][];
        truth[0] = new float[world.Size]; Array.Fill(truth[0], 1f);
        for (var n = 1; n <= maxN; n++) { truth[n] = new float[world.Size]; BagLayer(world, truth[n], truth[n - 1], threads, out _); }

        var gc = Subset(g, coreBump);
        var core = new BagModel { G = gc, Bag = MakeBag("iid"), FullHold = false };
        var coreV = new float[maxN + 1][];
        coreV[0] = new float[core.Size]; Array.Fill(coreV[0], 1f);
        for (var n = 1; n <= maxN; n++) { coreV[n] = new float[core.Size]; BagLayer(core, coreV[n], coreV[n - 1], threads, out _); }
        var toCore = new int[g.Shapes.Length];
        for (var s = 0; s < g.Shapes.Length; s++) toCore[s] = gc.Index.TryGetValue(g.Shapes[s], out var c) ? c : -1;
        Console.WriteLine($"world shapes={g.Shapes.Length} core shapes={gc.Shapes.Length}");

        var result = new JsonObject { ["world"] = "pilot B7 iid hold-T", ["core_max_bump"] = coreBump, ["world_shapes"] = g.Shapes.Length, ["core_shapes"] = gc.Shapes.Length };

        // replay-board states of the world
        var replayStates = new List<(int S, int H)>();
        foreach (var line in File.ReadLines(boardsPath))
        {
            var item = JsonNode.Parse(line)!;
            var rows = item["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            var key = Abstract(rows, out var min);
            if (g.Index.TryGetValue(key, out var s) && min < Heights) replayStates.Add((s, min));
        }
        var replayInCore = replayStates.Count(x => toCore[x.S] >= 0);
        result["replay_states_in_world"] = replayStates.Count;
        result["replay_states_in_core_pct"] = Math.Round(100.0 * replayInCore / Math.Max(1, replayStates.Count), 1);

        // 1. inside the core
        var inside = new JsonObject();
        for (var n = 1; n <= maxN; n++)
        {
            long cnt = 0, mis = 0; double sum = 0;
            for (var s = 0; s < g.Shapes.Length; s++)
            {
                var c = toCore[s]; if (c < 0) continue;
                for (var h = 0; h < Heights; h++) for (var hold = 0; hold < 2; hold++)
                {
                    var t = truth[n][world.Idx(s, h, hold, 0)];
                    var v = coreV[n][core.Idx(c, h, hold, 0)];
                    if (t <= 0) continue;
                    cnt++; sum += t - v;
                    if (Disp100(v) != Disp100(t)) mis++;
                }
            }
            long rc = 0, rm = 0;
            foreach (var (s, h) in replayStates)
            {
                var c = toCore[s]; if (c < 0) continue;
                rc++;
                if (Disp100(coreV[n][core.Idx(c, h, 0, 0)]) != Disp100(truth[n][world.Idx(s, h, 0, 0)])) rm++;
            }
            inside[$"P{n}"] = new JsonObject
            {
                ["display_mismatch_pct_core_values"] = Math.Round(100.0 * mis / Math.Max(1, cnt), 2),
                ["mean_underestimate"] = Math.Round(sum / Math.Max(1, cnt), 4),
                ["display_mismatch_pct_replay_states"] = Math.Round(100.0 * rm / Math.Max(1, rc), 2),
            };
        }
        result["inside_core_table_vs_truth"] = inside;
        Console.WriteLine("inside " + inside.ToJsonString());

        // 2. outside: sample replay states outside the core (fall back to random outside states)
        var rng = new Random(5);
        var outsideStates = replayStates.Where(x => toCore[x.S] < 0).ToList();
        while (outsideStates.Count < samples)
        {
            var s = rng.Next(g.Shapes.Length);
            if (toCore[s] < 0) outsideStates.Add((s, rng.Next(Heights)));
        }
        outsideStates = outsideStates.OrderBy(_ => rng.Next()).Take(samples).ToList();
        result["outside_samples"] = outsideStates.Count;
        result["outside_samples_from_replays"] = Math.Min(samples, replayStates.Count(x => toCore[x.S] < 0));

        for (var depth = 1; depth <= maxDepth; depth++)
        {
            var node = new JsonObject();
            for (var n = 1; n <= maxN; n++)
            {
                long mis = 0, sure = 0, cnt = 0, nodesTotal = 0; double ms = 0; var nodeList = new List<long>();
                var lockObj = new object();
                var nn = n; var dd = depth;
                Parallel.ForEach(outsideStates, new ParallelOptions { MaxDegreeOfParallelism = threads }, st =>
                {
                    var t = truth[nn][world.Idx(st.S, st.H, 0, 0)];
                    var memo = new Dictionary<(int, int, int, int, int, int), double>();
                    long nodes = 0;
                    double Search(int s, int h, int hold, int need, int d, int leaf)
                    {
                        if (need <= 0) return 1;
                        var c = toCore[s];
                        if (c >= 0) return coreV[need][core.Idx(c, h, hold, 0)];
                        if (d == 0) return leaf;
                        var key = (s, h, hold, need, d, leaf);
                        if (memo.TryGetValue(key, out var cached)) return cached;
                        nodes++;
                        double total = 0;
                        for (var p = 0; p < 7; p++)
                        {
                            double best = 0;
                            void Moves(int piece, int holdAfter)
                            {
                                for (var tr = g.Offsets[s * 7 + piece]; tr < g.Offsets[s * 7 + piece + 1]; tr++)
                                {
                                    var kind = g.Kind[tr];
                                    if (piece == TIndex && kind == 0) continue;
                                    if (h + g.MaxY[tr] >= Ceiling || g.Next[tr] < 0) continue;
                                    var nh = h + g.DH[tr];
                                    if (nh >= Heights) continue;
                                    best = Math.Max(best, Search(g.Next[tr], nh, holdAfter, need - (kind != 0 ? 1 : 0), d - 1, leaf));
                                }
                            }
                            if (p != TIndex) { Moves(p, hold); if (hold == 1) Moves(TIndex, 0); }
                            else { Moves(TIndex, hold); if (hold == 0) best = Math.Max(best, Search(s, h, 1, need, d - 1, leaf)); }
                            total += best;
                        }
                        var v = total / 7;
                        memo[key] = v;
                        return v;
                    }
                    var clock = Stopwatch.StartNew();
                    var lo = Search(st.S, st.H, 0, nn, dd, 0);
                    var elapsed = clock.Elapsed.TotalMilliseconds;
                    var hi = Search(st.S, st.H, 0, nn, dd, 1);
                    lock (lockObj)
                    {
                        cnt++; nodesTotal += nodes; ms += elapsed; nodeList.Add(nodes);
                        if (Disp100((float)lo) != Disp100(t)) mis++;
                        if (Disp100((float)lo) == Disp100((float)hi)) sure++;
                    }
                });
                nodeList.Sort();
                node[$"P{n}"] = new JsonObject
                {
                    ["display_mismatch_pct_lower_bound"] = Math.Round(100.0 * mis / cnt, 2),
                    ["display_certain_pct"] = Math.Round(100.0 * sure / cnt, 2),
                    ["nodes_median"] = nodeList[nodeList.Count / 2], ["nodes_p90"] = nodeList[nodeList.Count * 9 / 10], ["nodes_max"] = nodeList[^1],
                    ["ms_mean"] = Math.Round(ms / cnt, 2),
                };
            }
            result[$"outside_search_depth_{depth}"] = node;
            Console.WriteLine($"depth {depth} " + node.ToJsonString());
        }
        File.WriteAllText(outPath, result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }
}
