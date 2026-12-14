// Impact of the SRS+ I-kick correction (docs/RULES_CHECK_20261214.md: Core's SrsPlusI has the L->0 and L->2
// rows swapped vs TETR.IO). Both tables are evaluated in one process with FastReach.ThreadTable
// (1 = Core table, 2 = corrected); FastReach's default (Core table) is unchanged.
//
// Commands
//   ikick-boards <boards.jsonl> <extraBoards> <seed> <threads> <out.json>
//     Boards: every distinct replay board of boards.jsonl (rows only; examples are reported as id:i), plus
//     <extraBoards> random boards (FastReachDiff samplers: random walks from replay boards, random columns,
//     dense garbage). For piece I on each board:
//       raw: grounded reachable poses (FastReach.Placements) and their cell sets, Core table vs corrected;
//       moves: FastReach.Moves (fullboard-expand rules: non-clearing I moves, after-rows + maxY), and for every
//       added / removed move whether the child has a T-spin move (FastReach.Moves(child, T) non-empty) and
//       whether it is a dead end under the 20-row ceiling (maxY >= 20).
//   ikick-pilot <trans.bin> <threads> <out.json>
//     Regenerates the I edges of every shape with the pilot-trans-full "full" rules (AbstractFull, IsExact,
//     stall rule, dead ends next=-1) with both tables, checks the Core-table set against the stored graph
//     and counts the edge differences (live edges, children with a T-spin edge in the graph).
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;

internal static partial class Pilot
{
    private const int IPiece = 0, TPiece = 5;

    private static long CellMask(int p, int r, int x, int y)
    {
        long m = 0;
        foreach (var (cx, cy) in FastReach.PoseCells(p, r, x, y)) m |= 1L << (cy * 10 + cx);
        return m;
    }

    private static string RowsKey(ushort[] rows, int maxY) => maxY + ":" + Convert.ToBase64String(System.Runtime.InteropServices.MemoryMarshal.AsBytes(rows.AsSpan()));

    public static void IKickBoards(string boardsPath, int extra, int seed, int threads, string outPath)
    {
        threads = Math.Clamp(threads, 1, 6);
        var clock = Stopwatch.StartNew();
        var boards = new List<ushort[]>(); var source = new List<byte>(); var tags = new List<string>();
        var seen = new HashSet<string>();
        var replay = new List<ushort[]>();
        foreach (var line in File.ReadLines(boardsPath))
        {
            var node = JsonNode.Parse(line)!;
            var rows = node["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            replay.Add(rows);
            if (seen.Add(string.Join(",", rows))) { boards.Add(rows); source.Add(0); tags.Add($"{node["id"]!.GetValue<string>()}:{node["i"]!.GetValue<int>()}"); }
        }
        var rng = new Random(seed);
        var target = boards.Count + extra; var guard = 0;
        while (boards.Count < target && guard++ < extra * 20)
        {
            var src = (byte)(rng.Next(3) + 1);
            var rows = src switch { 1 => IkWalk(replay[rng.Next(replay.Count)], rng), 2 => IkRandomColumns(rng), _ => IkDense(rng) };
            if (seen.Add(string.Join(",", rows))) { boards.Add(rows); source.Add(src); tags.Add(""); }
        }
        Console.WriteLine($"boards={boards.Count} (replay distinct={source.Count(s => s == 0)}) threads={threads}");

        string[] names = ["replay", "walk", "randomColumns", "dense"];
        // counters per source: [0] boards, [1] boards with pose diff, [2] poses old, [3] poses added, [4] poses removed,
        // [5] boards with cell-set diff, [6] cell sets old, [7] cell sets added, [8] cell sets removed,
        // [9] boards with move diff, [10] moves old, [11] moves added, [12] moves removed,
        // [13] added live (maxY<20), [14] removed live, [15] added live with T-spin child, [16] removed live with T-spin child,
        // [17] boards gaining a T-spin child (new after-board with T-spin), [18] boards losing one,
        // [19] boards whose "some live I child has a T-spin" flag flips false->true, [20] true->false,
        // [21] boards with legal spawn (I)
        const int K = 22;
        var counts = new long[4, K];
        var examples = new ConcurrentDictionary<string, ConcurrentQueue<string>>();
        void Example(string type, string text)
        {
            var q = examples.GetOrAdd(type, _ => new ConcurrentQueue<string>());
            if (q.Count < 5) q.Enqueue(text);
        }
        Parallel.For(0, boards.Count, new ParallelOptions { MaxDegreeOfParallelism = threads }, () => new long[4, K], (b, _, local) =>
        {
            var rows = boards[b]; var s = source[b];
            local[s, 0]++;
            FastReach.ThreadTable = 1;
            var po = FastReach.Placements(rows, IPiece);
            var mo = FastReach.Moves(rows, IPiece).ToList();
            FastReach.ThreadTable = 2;
            var pn = FastReach.Placements(rows, IPiece);
            var mn = FastReach.Moves(rows, IPiece).ToList();
            FastReach.ThreadTable = 0;
            if (po.Count > 0 || pn.Count > 0) local[s, 21]++;
            var so = po.Select(t => (t.R, t.X, t.Y)).ToHashSet(); var sn = pn.Select(t => (t.R, t.X, t.Y)).ToHashSet();
            var add = sn.Count(t => !so.Contains(t)); var rem = so.Count(t => !sn.Contains(t));
            local[s, 2] += so.Count; local[s, 3] += add; local[s, 4] += rem; if (add + rem > 0) local[s, 1]++;
            var co = po.Select(t => CellMask(IPiece, t.R, t.X, t.Y)).ToHashSet(); var cn = pn.Select(t => CellMask(IPiece, t.R, t.X, t.Y)).ToHashSet();
            add = cn.Count(t => !co.Contains(t)); rem = co.Count(t => !cn.Contains(t));
            local[s, 6] += co.Count; local[s, 7] += add; local[s, 8] += rem; if (add + rem > 0) local[s, 5]++;
            if (add + rem > 0 && s == 0) Example("replay_cellset_diff", $"{tags[b]} +{add} -{rem}");

            var ko = mo.GroupBy(m => RowsKey(m.After, m.MaxY)).ToDictionary(gr => gr.Key, gr => gr.First());
            var kn = mn.GroupBy(m => RowsKey(m.After, m.MaxY)).ToDictionary(gr => gr.Key, gr => gr.First());
            var added = kn.Where(kv => !ko.ContainsKey(kv.Key)).Select(kv => kv.Value).ToList();
            var removed = ko.Where(kv => !kn.ContainsKey(kv.Key)).Select(kv => kv.Value).ToList();
            local[s, 10] += ko.Count; local[s, 11] += added.Count; local[s, 12] += removed.Count;
            if (added.Count + removed.Count > 0) local[s, 9]++;
            static bool HasT(Move m) => FastReach.Moves(m.After, TPiece).Any();
            var gain = false; var lose = false;
            foreach (var m in added.Where(m => m.MaxY < 20))
            {
                local[s, 13]++;
                if (HasT(m)) { local[s, 15]++; gain = true; }
            }
            foreach (var m in removed.Where(m => m.MaxY < 20))
            {
                local[s, 14]++;
                if (HasT(m)) { local[s, 16]++; lose = true; }
            }
            if (gain) { local[s, 17]++; if (s == 0) Example("replay_gains_tspin_child", tags[b]); }
            if (lose) { local[s, 18]++; if (s == 0) Example("replay_loses_tspin_child", tags[b]); }
            if (added.Count + removed.Count > 0)
            {
                var flagO = mo.Any(m => m.MaxY < 20 && HasT(m)); var flagN = mn.Any(m => m.MaxY < 20 && HasT(m));
                if (!flagO && flagN) { local[s, 19]++; if (s == 0) Example("replay_tspin_flag_false_to_true", tags[b]); }
                if (flagO && !flagN) { local[s, 20]++; if (s == 0) Example("replay_tspin_flag_true_to_false", tags[b]); }
            }
            return local;
        }, local => { lock (counts) for (var s = 0; s < 4; s++) for (var k = 0; k < K; k++) counts[s, k] += local[s, k]; });

        string[] keys = ["boards", "boards_pose_diff", "poses_core", "poses_added", "poses_removed",
            "boards_cellset_diff", "cellsets_core", "cellsets_added", "cellsets_removed",
            "boards_move_diff", "moves_core", "moves_added", "moves_removed", "moves_added_live", "moves_removed_live",
            "moves_added_live_tspin_child", "moves_removed_live_tspin_child", "boards_gain_tspin_child", "boards_lose_tspin_child",
            "boards_tspin_child_flag_false_to_true", "boards_tspin_child_flag_true_to_false", "boards_i_spawn_legal"];
        var res = new JsonObject { ["command"] = "ikick-boards", ["seed"] = seed, ["extra"] = extra, ["piece"] = "I" };
        var bySource = new JsonObject();
        for (var s = 0; s < 4; s++)
        {
            var o = new JsonObject();
            for (var k = 0; k < K; k++) o[keys[k]] = counts[s, k];
            bySource[names[s]] = o;
        }
        res["by_source"] = bySource;
        res["examples"] = new JsonObject(examples.Select(kv => KeyValuePair.Create(kv.Key, (JsonNode?)new JsonArray(kv.Value.Select(v => (JsonNode)v).ToArray()))));
        res["seconds"] = Math.Round(clock.Elapsed.TotalSeconds, 1);
        File.WriteAllText(outPath, res.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine(res.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }

    public static void IKickPilot(string transPath, int threads, string outPath)
    {
        threads = Math.Clamp(threads, 1, 6);
        var clock = Stopwatch.StartNew();
        var g = Load(transPath);
        Console.WriteLine($"loaded shapes={g.Shapes.Length} transitions={g.Next.Length} ({clock.Elapsed.TotalSeconds:F0}s)");
        var tspinShape = new bool[g.Shapes.Length];
        for (var s = 0; s < g.Shapes.Length; s++)
            for (var e = g.Offsets[s * 7 + TPiece]; e < g.Offsets[s * 7 + TPiece + 1]; e++)
                if (g.Kind[e] != 0) { tspinShape[s] = true; break; }
        // [0] shapes, [1] stored I edges, [2] core-regenerated edges, [3] shapes where core set != stored,
        // [4] shapes with diff, [5] edges added, [6] edges removed, [7] added live, [8] removed live,
        // [9] added live to T-spin shape, [10] removed live to T-spin shape, [11] shapes whose live-edge count changes 0 <-> >0,
        // [12] added live edges whose (next, DH) was not reachable before via another I edge, [13] same for removed,
        // [14] shapes gaining a new live T-spin-capable child state (next, DH), [15] shapes losing one
        const int K = 16;
        var c = new long[K];
        var ex = new ConcurrentQueue<string>();
        Parallel.For(0, g.Shapes.Length, new ParallelOptions { MaxDegreeOfParallelism = threads }, () => new long[K], (s, loopState, local) =>
        {
            var rows = Representative(g.Shapes[s], out _);
            HashSet<(int, sbyte, sbyte, byte)> Edges(int table)
            {
                FastReach.ThreadTable = table;
                var set = new HashSet<(int, sbyte, sbyte, byte)>();
                foreach (var move in FastReach.Moves(rows, IPiece))
                {
                    var key = AbstractFull(move.After, out var min);
                    if (!IsExact(move.After, key, min)) continue;
                    var next = g.Index.TryGetValue(key, out var n) ? n : -1;
                    if (next == s && min == 0 && move.Kind == 0) continue;
                    set.Add((next, (sbyte)min, (sbyte)move.MaxY, move.Kind));
                }
                FastReach.ThreadTable = 0;
                return set;
            }
            var eo = Edges(1); var en = Edges(2);
            local[0]++;
            var stored = new HashSet<(int, sbyte, sbyte, byte)>();
            for (var e = g.Offsets[s * 7 + IPiece]; e < g.Offsets[s * 7 + IPiece + 1]; e++) stored.Add((g.Next[e], g.DH[e], g.MaxY[e], g.Kind[e]));
            local[1] += stored.Count; local[2] += eo.Count;
            if (!stored.SetEquals(eo)) local[3]++;
            var added = en.Where(t => !eo.Contains(t)).ToList(); var removed = eo.Where(t => !en.Contains(t)).ToList();
            if (added.Count + removed.Count == 0) return local;
            local[4]++; local[5] += added.Count; local[6] += removed.Count;
            var liveO = eo.Where(t => t.Item1 >= 0).Select(t => (t.Item1, t.Item2)).ToHashSet();
            var liveN = en.Where(t => t.Item1 >= 0).Select(t => (t.Item1, t.Item2)).ToHashSet();
            foreach (var t in added.Where(t => t.Item1 >= 0)) { local[7]++; if (tspinShape[t.Item1]) local[9]++; if (!liveO.Contains((t.Item1, t.Item2))) local[12]++; }
            foreach (var t in removed.Where(t => t.Item1 >= 0)) { local[8]++; if (tspinShape[t.Item1]) local[10]++; if (!liveN.Contains((t.Item1, t.Item2))) local[13]++; }
            if ((liveO.Count == 0) != (liveN.Count == 0)) local[11]++;
            if (liveN.Any(t => !liveO.Contains(t) && tspinShape[t.Item1])) local[14]++;
            if (liveO.Any(t => !liveN.Contains(t) && tspinShape[t.Item1])) local[15]++;
            if (ex.Count < 5) ex.Enqueue($"shape={s} key={g.Shapes[s]} +{added.Count} -{removed.Count}");
            return local;
        }, local => { lock (c) for (var k = 0; k < K; k++) c[k] += local[k]; });
        string[] keys = ["shapes", "stored_i_edges", "core_regenerated_i_edges", "shapes_core_regen_ne_stored", "shapes_with_diff",
            "edges_added", "edges_removed", "edges_added_live", "edges_removed_live", "edges_added_live_to_tspin_shape",
            "edges_removed_live_to_tspin_shape", "shapes_live_flag_flip", "edges_added_live_new_child_state", "edges_removed_live_lost_child_state",
            "shapes_gain_tspin_child_state", "shapes_lose_tspin_child_state"];
        var res = new JsonObject { ["command"] = "ikick-pilot", ["trans"] = transPath, ["piece"] = "I", ["total_edges_all_pieces"] = g.Next.Length };
        for (var k = 0; k < K; k++) res[keys[k]] = c[k];
        res["examples"] = new JsonArray(ex.Select(v => (JsonNode)v).ToArray());
        res["seconds"] = Math.Round(clock.Elapsed.TotalSeconds, 1);
        File.WriteAllText(outPath, res.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine(res.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }

    // ---------- board samplers (copies of the FastReachDiff samplers) ----------
    private static ushort[] IkWalk(ushort[] start, Random rng)
    {
        var rows = (ushort[])start.Clone();
        var steps = rng.Next(1, 10);
        for (var s = 0; s < steps; s++)
        {
            var p = rng.Next(7);
            var placements = FastReach.Placements(rows, p);
            if (placements.Count == 0) break;
            var (r, x, y, _) = placements[rng.Next(placements.Count)];
            var next = (ushort[])rows.Clone();
            foreach (var (cx, cy) in FastReach.PoseCells(p, r, x, y)) next[cy] |= (ushort)(1 << cx);
            var kept = new ushort[40];
            var k = 0;
            foreach (var row in next) if (row != 0x3FF) kept[k++] = row;
            if (kept[19] != 0) break;
            rows = kept;
        }
        return rows;
    }

    private static ushort[] IkRandomColumns(Random rng)
    {
        var rows = new ushort[40];
        var maxH = rng.Next(1, 19);
        var fill = rng.Next(3) switch { 0 => 1.0, 1 => 0.95, _ => 0.85 };
        var h = rng.Next(maxH + 1);
        for (var x = 0; x < 10; x++)
        {
            h = Math.Clamp(rng.Next(4) == 0 ? rng.Next(maxH + 1) : h + rng.Next(-2, 3), 0, maxH);
            for (var y = 0; y < h; y++)
                if (y == h - 1 || rng.NextDouble() < fill) rows[y] |= (ushort)(1 << x);
        }
        return IkFixFull(rows, rng);
    }

    private static ushort[] IkDense(Random rng)
    {
        var rows = new ushort[40];
        var baseH = rng.Next(1, 15);
        for (var y = 0; y < baseH; y++)
        {
            rows[y] = 0x3FF;
            var holes = rng.Next(1, 4);
            var x0 = rng.Next(10);
            for (var i = 0; i < holes; i++)
                rows[y] &= (ushort)~(1 << (rng.Next(3) == 0 ? rng.Next(10) : Math.Clamp(x0 + rng.Next(-1, 2), 0, 9)));
        }
        var top = rng.Next(0, 19 - baseH);
        for (var x = 0; x < 10; x++)
        {
            var h = rng.Next(top + 1);
            for (var y = baseH; y < baseH + h && y < 18; y++)
                if (rng.Next(8) != 0) rows[y] |= (ushort)(1 << x);
        }
        return IkFixFull(rows, rng);
    }

    private static ushort[] IkFixFull(ushort[] rows, Random rng)
    {
        for (var y = 0; y < 40; y++)
            if (rows[y] == 0x3FF) rows[y] &= (ushort)~(1 << rng.Next(10));
        return rows;
    }
}
