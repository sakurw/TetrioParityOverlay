// Differential check of the research move generator FastReach against the production Core path
// (ReachableLockEnumerator + TSpinRuleEvaluator, all-mini+, SRS+ with 180) on full boards.
//
//   fastreach-diff <boards.jsonl> <totalBoards> <threads> [seed] [mutate 0|1|2]
//
// Boards: every replay board of boards.jsonl (rows only), random walks from replay boards (1..9 random
// raw placements with line clears), and synthetic boards (random columns with holes, and dense
// garbage-like rows), stacks up to row 18. For each board and each of the 7 pieces:
//   (1) raw: the set of grounded reachable poses (rotation, origin) and of cell sets, FastReach.Placements
//       vs Core locks; for T also the spin class per pose (none / mini / full; Core = best over all
//       incoming rotation edges, as the app does).
//   (2) moves: FastReach.Moves (the generator used by fullboard-expand and the MC checks) vs the same
//       filtered move set derived here from the Core result (after-rows with cleared lines, maxY, kind).
// Also compares the Core kick tables with an independent hard-coded copy of the TETR.IO SRS+ tables.
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text.Json.Nodes;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;

internal static class FastReachDiff
{
    private static readonly CellKind[] Pieces =
        [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.T, CellKind.Z];
    private const string Names = "IJLOSTZ";

    public static void Run(string boardsPath, int total, int threads, int seed, int mutate = 0)
    {
        // mutate (harness self-test, expected to produce mismatches): 1 = Core side uses plain SRS kicks,
        // 2 = Core side uses the "T-spins" profile (no immobile fallback)
        var movement = mutate == 1 ? MovementRuleProfile.TetrioSrs : MovementRuleProfile.TetrioSrsPlus;
        var spinProfile = mutate == 2 ? SpinRuleProfile.TetrioTSpins : SpinRuleProfile.TetrioAllMiniPlus;
        if (mutate != 0) Console.WriteLine($"SELF-TEST mutate={mutate}: mismatches are expected");
        threads = Math.Clamp(threads, 1, 6);
        CheckKickTables();
        var clock = Stopwatch.StartNew();
        var rng = new Random(seed);
        var seen = new HashSet<string>();
        var boards = new List<ushort[]>();
        var source = new List<byte>();
        void Add(ushort[] rows, byte src)
        {
            if (seen.Add(string.Join(",", rows))) { boards.Add(rows); source.Add(src); }
        }
        var replay = new List<ushort[]>();
        foreach (var line in File.ReadLines(boardsPath))
        {
            var rows = JsonNode.Parse(line)!["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>())
                .Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray();
            replay.Add(rows);
            Add(rows, 0);
        }
        var replayCount = boards.Count;
        var guard = 0;
        while (boards.Count < total && guard++ < total * 20)
        {
            switch (rng.Next(4))
            {
                case 0: case 1: Add(Walk(replay[rng.Next(replay.Count)], rng), 1); break;
                case 2: Add(RandomColumns(rng), 2); break;
                default: Add(Dense(rng), 3); break;
            }
        }
        var bySource = new int[4];
        foreach (var s in source) bySource[s]++;
        Console.WriteLine($"boards={boards.Count} replay={bySource[0]} walk={bySource[1]} randomColumns={bySource[2]} dense={bySource[3]} threads={threads} seed={seed}");

        var counts = new ConcurrentDictionary<string, long>();
        var examples = new ConcurrentDictionary<string, ConcurrentQueue<string>>();
        void Hit(string type, Func<string> example)
        {
            counts.AddOrUpdate(type, 1, (_, v) => v + 1);
            var q = examples.GetOrAdd(type, _ => new ConcurrentQueue<string>());
            if (q.Count < 3) q.Enqueue(example());
        }
        long poses = 0, pieceSets = 0, moveCount = 0;
        var cover = new long[16];
        Parallel.For(0, boards.Count, new ParallelOptions { MaxDegreeOfParallelism = threads },
            () => (new ReachableLockEnumerator(), new TSpinRuleEvaluator(), new long[16]),
            (b, _, local) =>
            {
                var rows = boards[b];
                var snapshot = new BoardSnapshot();
                for (var y = 0; y < 40; y++)
                    for (var x = 0; x < 10; x++)
                        if ((rows[y] >> x & 1) != 0) snapshot = snapshot.WithCell(x, y, CellKind.Garbage);
                var cov = local.Item3;
                for (var p = 0; p < 7; p++)
                {
                    var isT = Pieces[p] == CellKind.T;
                    var core = new Dictionary<(int R, int X, int Y), int>();
                    var coreCells = new HashSet<long>();
                    var coreMoves = new HashSet<string>();
                    foreach (var l in local.Item1.Enumerate(snapshot, Pieces[p], movement).Locks)
                    {
                        var cls = 0;
                        if (isT)
                        {
                            foreach (var edge in l.RotationEndEdges)
                            {
                                var res = local.Item2.Evaluate(new TSpinEvaluationRequest(snapshot, l.Pose, true,
                                    spinProfile, edge.KickEvidence));
                                if (!res.IsRuleSupported || !res.IsSpin) continue;
                                var c = res.Classification == TSpinClassification.Full ? 2 : 1;
                                cls = Math.Max(cls, c);
                                if (res.UpgradedByKick) cov[0]++;
                                else if (c == 2) cov[1]++;
                                else if (res.OccupiedCornerCount >= 3) cov[2]++;
                                else cov[3]++;
                                if (edge.Kind == ReachabilityEdgeKind.Rotate180) cov[4]++;
                                if (edge.KickEvidence.OverallAttemptIndex > 0) cov[5]++;
                            }
                        }
                        core[((int)l.Pose.Rotation, l.Pose.OriginX, l.Pose.OriginY)] = cls;
                        var cells = l.Pose.Cells.Select(c => (c.X, c.Y)).ToArray();
                        coreCells.Add(CellKey(cells));
                        var move = MoveKey(rows, cells, isT, cls, cov);
                        if (move is not null) coreMoves.Add(move);
                    }
                    var fast = new Dictionary<(int R, int X, int Y), int>();
                    var fastCells = new HashSet<long>();
                    foreach (var (r, x, y, spin) in FastReach.Placements(rows, p))
                    {
                        fast[(r, x, y)] = spin;
                        fastCells.Add(CellKey(FastReach.PoseCells(p, r, x, y).ToArray()));
                    }
                    var fastMoves = new HashSet<string>();
                    foreach (var m in FastReach.Moves(rows, p).ToList())
                        fastMoves.Add(string.Join(",", m.After) + $"|{m.MaxY}|{m.Kind}");
                    Interlocked.Add(ref poses, core.Count);
                    Interlocked.Add(ref moveCount, coreMoves.Count);
                    Interlocked.Increment(ref pieceSets);
                    var tag = $"src={source[b]} piece={Names[p]} rows=[{Show(rows)}]";
                    foreach (var k in core.Keys.Where(k => !fast.ContainsKey(k)))
                        Hit("pose missed by FastReach", () => $"{tag} pose(r,x,y)={k} cells={ShowCells(p, k)} coreSpin={core[k]}");
                    foreach (var k in fast.Keys.Where(k => !core.ContainsKey(k)))
                        Hit("pose spurious in FastReach", () => $"{tag} pose(r,x,y)={k} cells={ShowCells(p, k)} fastSpin={fast[k]}");
                    if (!coreCells.SetEquals(fastCells))
                        Hit("cell-set mismatch", () => $"{tag} coreOnly={coreCells.Except(fastCells).Count()} fastOnly={fastCells.Except(coreCells).Count()}");
                    if (isT)
                        foreach (var (k, cls) in core)
                            if (fast.TryGetValue(k, out var f) && f != cls)
                                Hit($"T spin class core={SpinName(cls)} fast={SpinName(f)}", () => $"{tag} pose(r,x,y)={k} cells={ShowCells(p, k)}");
                    if (!coreMoves.SetEquals(fastMoves))
                        Hit(isT ? "Moves mismatch (T: after-rows/lines/kind)" : "Moves mismatch (non-T)",
                            () => $"{tag} coreOnly={coreMoves.Except(fastMoves).Count()} fastOnly={fastMoves.Except(coreMoves).Count()} first={Trim(coreMoves.Except(fastMoves).Concat(fastMoves.Except(coreMoves)).First())}");
                }
                return local;
            },
            local => { lock (cover) for (var i = 0; i < 16; i++) cover[i] += local.Item3[i]; });

        Console.WriteLine($"pieceSets={pieceSets} corePoses={poses} coreFilteredMoves={moveCount} elapsed={clock.Elapsed.TotalSeconds:F1}s");
        Console.WriteLine($"coverage (Core, T rotation-end edges that are spins): upgradedByKick={cover[0]} fullByFrontCorners={cover[1]} mini3Corner={cover[2]} miniImmobile={cover[3]} via180={cover[4]} viaKick={cover[5]}");
        Console.WriteLine($"coverage (Core, T spin moves that clear lines): mini={cover[8]} single={cover[9]} double={cover[10]} triple={cover[11]}; T spin poses without clear={cover[12]}");
        if (counts.IsEmpty) Console.WriteLine("MISMATCHES: none");
        foreach (var (type, n) in counts.OrderBy(kv => kv.Key))
        {
            Console.WriteLine($"MISMATCH {type}: {n}");
            foreach (var e in examples[type]) Console.WriteLine("  " + e);
        }
    }

    private static string SpinName(int cls) => cls switch { 0 => "none", 1 => "mini", _ => "full" };

    private static string Show(ushort[] rows)
    {
        var top = 40;
        while (top > 0 && rows[top - 1] == 0) top--;
        return string.Join(" ", rows.Take(top).Select(r => Convert.ToString(r, 2).PadLeft(10, '0')));
    }

    private static string ShowCells(int p, (int R, int X, int Y) k) =>
        string.Join("", FastReach.PoseCells(p, k.R, k.X, k.Y).Select(c => $"({c.X},{c.Y})"));

    private static string Trim(string key) => key.Length > 160 ? key[..160] : key;

    private static long CellKey((int X, int Y)[] cells)
    {
        var ids = cells.Select(c => c.Y * 10 + c.X).OrderBy(v => v).ToArray();
        long key = 0;
        foreach (var id in ids) key = key * 512 + id;
        return key;
    }

    /// <summary>Filtered move of the research rules, derived from a Core lock (independent of FastReach.Moves).</summary>
    private static string? MoveKey(ushort[] rows, (int X, int Y)[] cells, bool isT, int cls, long[] cov)
    {
        var after = (ushort[])rows.Clone();
        var maxY = 0;
        foreach (var (x, y) in cells)
        {
            after[y] |= (ushort)(1 << x);
            maxY = Math.Max(maxY, y);
        }
        var full = 0;
        foreach (var row in after) if (row == 0x3FF) full++;
        var kind = 0;
        if (!isT)
        {
            if (full > 0) return null;
        }
        else
        {
            if (cls != 0 && full == 0) cov[12]++;
            if (cls == 0 || full == 0) return null;
            kind = cls == 1 ? 1 : 1 + Math.Min(full, 3);
            cov[7 + kind]++;
            var kept = new ushort[40];
            var k = 0;
            foreach (var row in after) if (row != 0x3FF) kept[k++] = row;
            after = kept;
        }
        return string.Join(",", after) + $"|{maxY}|{kind}";
    }

    // ---------- board samplers ----------
    private static ushort[] Walk(ushort[] start, Random rng)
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
            if (kept[19] != 0) break; // keep stacks at row index <= 18
            rows = kept;
        }
        return rows;
    }

    private static ushort[] RandomColumns(Random rng)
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
        return FixFull(rows, rng);
    }

    private static ushort[] Dense(Random rng)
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
        return FixFull(rows, rng);
    }

    private static ushort[] FixFull(ushort[] rows, Random rng)
    {
        for (var y = 0; y < 40; y++)
            if (rows[y] == 0x3FF) rows[y] &= (ushort)~(1 << rng.Next(10));
        return rows;
    }

    // ---------- independent copy of the TETR.IO SRS+ kick tables (y down, as in the game data) ----------
    private static void CheckKickTables()
    {
        var jlstz = new Dictionary<string, int[]>
        {
            ["01"] = [-1, 0, -1, -1, 0, 2, -1, 2], ["10"] = [1, 0, 1, 1, 0, -2, 1, -2],
            ["12"] = [1, 0, 1, 1, 0, -2, 1, -2], ["21"] = [-1, 0, -1, -1, 0, 2, -1, 2],
            ["23"] = [1, 0, 1, -1, 0, 2, 1, 2], ["32"] = [-1, 0, -1, 1, 0, -2, -1, -2],
            ["30"] = [-1, 0, -1, 1, 0, -2, -1, -2], ["03"] = [1, 0, 1, -1, 0, 2, 1, 2],
            ["02"] = [0, -1, 1, -1, -1, -1, 1, 0, -1, 0], ["13"] = [1, 0, 1, -2, 1, -1, 0, -2, 0, -1],
            ["20"] = [0, 1, -1, 1, 1, 1, -1, 0, 1, 0], ["31"] = [-1, 0, -1, -2, -1, -1, 0, -2, 0, -1],
        };
        var i = new Dictionary<string, int[]>
        {
            ["01"] = [1, 0, -2, 0, -2, 1, 1, -2], ["10"] = [-1, 0, 2, 0, -1, 2, 2, -1],
            ["12"] = [-1, 0, 2, 0, -1, -2, 2, 1], ["21"] = [-2, 0, 1, 0, -2, -1, 1, 2],
            ["23"] = [2, 0, -1, 0, 2, -1, -1, 2], ["32"] = [1, 0, -2, 0, 1, 2, -2, -1],
            ["30"] = [1, 0, -2, 0, 1, -2, -2, 1], ["03"] = [-1, 0, 2, 0, 2, 1, -1, -2],
            ["02"] = [0, -1], ["13"] = [1, 0], ["20"] = [0, 1], ["31"] = [-1, 0],
        };
        var provider = new SrsKickProvider(SrsKickVariant.SrsPlus);
        var bad = 0;
        foreach (var piece in Pieces)
        {
            if (piece == CellKind.O) continue;
            foreach (var (key, flat) in piece == CellKind.I ? i : jlstz)
            {
                var attempts = provider.GetKickAttempts(piece, (RotationState)(key[0] - '0'), (RotationState)(key[1] - '0'));
                var expected = new List<(int, int)> { (0, 0) };
                for (var k = 0; k < flat.Length; k += 2) expected.Add((flat[k], -flat[k + 1]));
                if (!attempts.Select(a => (a.Offset.X, a.Offset.Y)).SequenceEqual(expected))
                {
                    bad++;
                    Console.WriteLine($"KICK TABLE DIFF piece={piece} {key}: core={string.Join("", attempts.Select(a => $"({a.Offset.X},{a.Offset.Y})"))} expected={string.Join("", expected)}");
                }
            }
        }
        Console.WriteLine($"kick tables (Core SRS+ vs hard-coded TETR.IO copy, 6 pieces x 12 transitions): differences={bad}");
    }
}
