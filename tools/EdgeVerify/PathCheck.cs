// Does reachability (movement + SRS+ kicks + 180) or the spin class depend on rows a D=1 node does not
// know? For every board before every placement of every clean replay segment, the rows below
// (lowest column - 1) are replaced by random completions (one hole per row; "random" columns, "shaft"
// = the known row's column, "mixed" = random with 30% extra holes). The set of grounded reachable poses
// whose cells all lie in the known region (y >= lowest column - 1), with their spin class, is compared
// with the true board's set for all 7 pieces.
using System.Text.Json;
using System.Text.Json.Nodes;

internal static class PathCheck
{
    public static void Run(string edgesPath, string outPath, int completions)
    {
        var rng = new Random(11);
        long boards = 0, hiddenBoards = 0, boardsDiff = 0, boardsDiffT = 0, boardsSpinDiff = 0, actualAffected = 0;
        long setsCompared = 0, setsDiff = 0;
        var diffByPiece = new long[7];
        var diffByMode = new long[3];
        foreach (var line in File.ReadLines(edgesPath))
        {
            var edge = JsonNode.Parse(line)!;
            var a = edge["actual"];
            if (a is null) continue;
            var rows = a["from"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            var steps = a["setups"]!.AsArray().Select(s => (Piece: s!["p"]!.GetValue<string>(), Cells: s["cells"]!.AsArray().Select(c => (c![0]!.GetValue<int>(), c[1]!.GetValue<int>())).ToArray())).ToList();
            steps.Add(("t", a["t"]!.AsArray().Select(c => (c![0]!.GetValue<int>(), c[1]!.GetValue<int>())).ToArray()));
            foreach (var (pieceName, cells) in steps)
            {
                boards++;
                var heights = Pilot.ColumnHeights(rows);
                var m = heights.Min();
                if (m >= 2)
                {
                    hiddenBoards++;
                    var knownRow = rows[m - 1];
                    var knownHole = Enumerable.Range(0, 10).FirstOrDefault(x => (knownRow >> x & 1) == 0);
                    var truth = new HashSet<(int, int, int, int, int)>[7];
                    for (var p = 0; p < 7; p++) truth[p] = Known(rows, p, m);
                    bool anyDiff = false, tDiff = false, spinDiff = false, actualHit = false;
                    for (var c = 0; c < completions; c++)
                    {
                        var mode = c % 3;
                        var comp = (ushort[])rows.Clone();
                        for (var y = 0; y < m - 1; y++)
                        {
                            var hole = mode == 1 ? knownHole : rng.Next(10);
                            var row = (ushort)(0x3FF & ~(1 << hole));
                            if (mode == 2 && rng.NextDouble() < 0.3) row &= (ushort)~(1 << rng.Next(10));
                            comp[y] = row;
                        }
                        for (var p = 0; p < 7; p++)
                        {
                            setsCompared++;
                            var other = Known(comp, p, m);
                            if (other.SetEquals(truth[p])) continue;
                            setsDiff++;
                            diffByPiece[p]++;
                            diffByMode[mode]++;
                            anyDiff = true;
                            if (p == FastReach.TIndex) tDiff = true;
                            var poses = new HashSet<(int, int, int, int)>(truth[p].Select(t => (t.Item1, t.Item2, t.Item3, t.Item4)));
                            var poses2 = new HashSet<(int, int, int, int)>(other.Select(t => (t.Item1, t.Item2, t.Item3, t.Item4)));
                            if (poses.SetEquals(poses2)) spinDiff = true;
                            // is the real placement of this step among the differing poses?
                            var pi = "ijlostz".IndexOf(pieceName[0]);
                            if (pi == p)
                            {
                                var sym = truth[p].Concat(other).Except(truth[p].Intersect(other));
                                foreach (var t in sym)
                                {
                                    var pc = FastReach.PoseCells(p, t.Item1, t.Item2, t.Item3).OrderBy(z => z).ToArray();
                                    if (pc.SequenceEqual(cells.OrderBy(z => z))) actualHit = true;
                                }
                            }
                        }
                    }
                    if (anyDiff) boardsDiff++;
                    if (tDiff) boardsDiffT++;
                    if (spinDiff) boardsSpinDiff++;
                    if (actualHit) actualAffected++;
                }
                foreach (var (x, y) in cells) rows[y] |= (ushort)(1 << x);
                var kept = rows.Where(r => r != 0x3FF).ToList();
                while (kept.Count < 40) kept.Add(0);
                rows = kept.ToArray();
            }
        }
        var result = new JsonObject
        {
            ["boards"] = boards, ["boards_with_hidden_rows"] = hiddenBoards, ["completions_per_board"] = completions,
            ["boards_any_piece_differs"] = boardsDiff,
            ["boards_any_piece_differs_pct_of_hidden"] = Math.Round(100.0 * boardsDiff / Math.Max(1, hiddenBoards), 3),
            ["boards_T_differs"] = boardsDiffT, ["boards_only_spin_class_differs"] = boardsSpinDiff,
            ["boards_where_the_real_placement_is_affected"] = actualAffected,
            ["piece_sets_compared"] = setsCompared, ["piece_sets_differ"] = setsDiff,
            ["differ_by_piece_IJLOSTZ"] = new JsonArray(diffByPiece.Select(v => (JsonNode)v).ToArray()),
            ["differ_by_completion_random_shaft_mixed"] = new JsonArray(diffByMode.Select(v => (JsonNode)v).ToArray()),
        };
        File.WriteAllText(outPath, result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine(result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
    }

    private static HashSet<(int, int, int, int, int)> Known(ushort[] rows, int p, int m)
    {
        var set = new HashSet<(int, int, int, int, int)>();
        foreach (var (r, x, y, spin) in FastReach.Placements(rows, p))
            if (FastReach.PoseCells(p, r, x, y).All(c => c.Y >= m - 1)) set.Add((r, x, y, spin, p));
        return set;
    }
}
