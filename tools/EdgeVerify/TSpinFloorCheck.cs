// Diagnosis of the T-spin mismatches reported by `fullboard-verify` (lifted part).
//   tspin-floor-check <trans.bin> <verifySamples> <shapes> <threads>
// Part A: replays the picks of fullboard-verify (same seed), finds the lifted mismatches that are not
//   start-board artifacts and classifies each by comparing T placements pose by pose between the pilot
//   board (Representative, floor under row 0) and the lifted board (RepresentativeAt).
// Part B: for <shapes> random shapes, compares every pilot T-spin edge (pose level) with the same pose
//   on boards whose row directly below the lowest column has its single hole in column c:
//     D1 world : row h-1 hole at c, deeper rows hole elsewhere (only the first row below min differs)
//     AL world : all rows below min have the hole at c (what RepresentativeAt does with c = tallest)
//     D1 model : pilot representative + ONE known row below min on a solid floor (state with D=1 info)
//   c ranges over the columns where such a hole leaves the pilot state unchanged (relative height >= 2).
using System.Text;

internal static partial class Pilot
{
    // BlindNext: state index when the abstraction does not look below the new lowest column (Abstract reads
    // the cell under the surface cell of a column of relative height 1, i.e. a cell in the row below min)
    private readonly record struct TOut(int Cls, int Kind, int Next, int DH, int MaxY, bool Exact, bool Dead, int BlindNext, bool BelowMin)
    {
        public (int, int, int, int) BlindTuple => (BlindNext, DH, MaxY, Kind);
        public bool Edge => Kind > 0 && Exact && !Dead;
        public bool Usable => Edge && Next >= 0;
        public (int, int, int, int) Tuple => (Next, DH, MaxY, Kind);
    }

    private static ushort[] LiftWithHoles(ushort[] rel, int h, int first, int deeper)
    {
        var rows = new ushort[40];
        for (var y = 0; y < h; y++) rows[y] = (ushort)(0x3FF & ~(1 << (y == h - 1 ? first : deeper)));
        for (var y = 0; y + h < 40; y++) rows[y + h] = rel[y];
        return rows;
    }

    /// <summary>All grounded reachable T poses that complete at least one row, keyed by (r, x, y - h).</summary>
    private static Dictionary<(int, int, int), TOut> TOutcomes(Graph g, ushort[] rows, int h)
    {
        var result = new Dictionary<(int, int, int), TOut>();
        foreach (var (r, x, y, cls) in FastReach.Placements(rows, TIndex))
        {
            var after = (ushort[])rows.Clone();
            var maxY = 0;
            foreach (var (cx, cy) in FastReach.PoseCells(TIndex, r, x, y))
            {
                after[cy] |= (ushort)(1 << cx);
                maxY = Math.Max(maxY, cy);
            }
            var full = after.Count(row => row == 0x3FF);
            if (full == 0) continue;
            var kind = cls == 0 ? 0 : cls == 2 ? 1 + Math.Min(full, 3) : 1;
            var kept = new ushort[40];
            var k = 0;
            foreach (var row in after) if (row != 0x3FF) kept[k++] = row;
            var key = Abstract(kept, out var min);
            var exact = IsExact(kept, key, min);
            var next = g.Index.TryGetValue(key, out var n) ? n : -1;
            var blindKey = Abstract(kept.Skip(min).Concat(new ushort[min]).ToArray(), out _);
            var blindNext = g.Index.TryGetValue(blindKey, out var bn) ? bn : -1;
            var belowMin = FastReach.PoseCells(TIndex, r, x, y).Any(c => c.Y < h);
            result[(r, x, y - h)] = new TOut(cls, kind, next, min - h, maxY - h, exact, maxY >= Ceiling, blindNext, belowMin);
        }
        return result;
    }

    private static string Picture(ushort[] rows, int h, (int, int, int)? pose, int top)
    {
        var cells = new HashSet<(int, int)>();
        if (pose is { } p) foreach (var c in FastReach.PoseCells(TIndex, p.Item1, p.Item2, p.Item3 + h)) cells.Add(c);
        var sb = new StringBuilder();
        for (var y = top; y >= Math.Max(0, h - 3); y--)
        {
            sb.Append($"    {y - h,3} |");
            for (var x = 0; x < 10; x++) sb.Append(cells.Contains((x, y)) ? 'T' : (rows[y] >> x & 1) != 0 ? '#' : '.');
            sb.Append('|').AppendLine(y == h ? "  <- lowest column level (rel 0)" : "");
        }
        if (h <= 3) sb.AppendLine("        +==========+  floor");
        return sb.ToString();
    }

    // cause of a pilot edge not holding on a lifted board:
    // 0 none, 1 corner (raw spin class differs), 2 roof-read (same board above the new min; a hole of row min-1 is now
    // directly under a surface cell and Abstract reads it as a roof), 3 exposed (lowest column drops below old min),
    // 4 other, 5 ceiling/unreachable
    private static int Cause(TOut pilot, TOut? world)
    {
        if (world is not { } w) return 5;
        if (w.Dead) return 5;
        if (w.Cls != pilot.Cls) return 1;
        if (w.Edge && w.Tuple == pilot.Tuple) return 0;
        if (w.Exact && w.BlindTuple == pilot.Tuple) return 2;
        if (w.DH < pilot.DH) return 3;
        return 4;
    }

    private static ushort[] AfterRows(ushort[] rows, int h, (int, int, int) pose)
    {
        var after = (ushort[])rows.Clone();
        foreach (var (cx, cy) in FastReach.PoseCells(TIndex, pose.Item1, pose.Item2, pose.Item3 + h)) after[cy] |= (ushort)(1 << cx);
        return after.Where(row => row != 0x3FF).Concat(new ushort[40]).Take(40).ToArray();
    }

    public static void TSpinFloorCheck(string transPath, int verifySamples, int shapeSamples, int threads)
    {
        var g = Load(transPath);
        Console.WriteLine($"loaded shapes={g.Shapes.Length} transitions={g.Next.Length}");
        string[] causeName = ["none", "corner-below-min", "roof-read(hole of row min-1 under a rel-height-1 column)", "exposed(column drops below min)", "other", "ceiling/unreachable", "T-cell-below-min(cavity under a roof, edge only on full board)", "fullOnly-other"];
        string[] kindName = ["-", "TSM", "TSS", "TSD", "TST"];

        // ---------- part A: the fullboard-verify mismatches ----------
        var rng = new Random(20261212);
        var picks = Enumerable.Range(0, verifySamples).Select(_ => (S: rng.Next(g.Shapes.Length), H: rng.Next(20))).ToArray();
        int mismT = 0, mismNonT = 0, artifactStates = 0;
        var causeCount = new int[8];
        var kindCount = new Dictionary<string, int>();
        var shown = new int[8];
        var holeUnderHeight = new SortedDictionary<int, int>();
        foreach (var (s, h0) in picks)
        {
            var rep = Representative(g.Shapes[s], out var relMax);
            var h = Math.Min(h0, Math.Max(0, 19 - relMax));
            var lifted = RepresentativeAt(g.Shapes[s], h);
            var liftedKey = Abstract(lifted, out var liftedMin);
            if (!(liftedKey == g.Shapes[s] && liftedMin == h && IsExact(lifted, liftedKey, liftedMin))) { artifactStates++; continue; }
            for (var p = 0; p < 7; p++)
            {
                var expected = new HashSet<(int, int, int, int)>();
                for (var t = g.Offsets[s * 7 + p]; t < g.Offsets[s * 7 + p + 1]; t++)
                    if (g.Next[t] >= 0 && h + g.MaxY[t] < Ceiling && h + g.DH[t] < Heights)
                        expected.Add((g.Next[t], g.DH[t], g.MaxY[t], g.Kind[t]));
                var live = new HashSet<(int, int, int, int)>();
                foreach (var move in FullBoardMoves(lifted, p))
                {
                    var key = Abstract(move.After, out var min);
                    if (!IsExact(move.After, key, min) || !g.Index.TryGetValue(key, out var next) || min >= Heights) continue;
                    if (next == s && min == h && move.Kind == 0) continue;
                    live.Add((next, min - h, move.MaxY - h, move.Kind));
                }
                if (expected.SetEquals(live)) continue;
                if (p != TIndex) { mismNonT++; continue; }
                mismT++;
                var heights = ColumnHeights(rep);
                var tallest = Array.IndexOf(heights, heights.Max());
                var pilot = TOutcomes(g, rep, 0);
                var world = TOutcomes(g, lifted, h);
                var causes = new HashSet<int>();
                (int, int, int)? examplePose = null;
                foreach (var pose in pilot.Keys.Union(world.Keys))
                {
                    var a = pilot.TryGetValue(pose, out var pa) ? pa : default;
                    TOut? b = world.TryGetValue(pose, out var wb) ? wb : null;
                    var aEdge = a.Edge; var bEdge = b is { Edge: true };
                    if (!aEdge && !bEdge) continue;
                    if (aEdge && bEdge && a.Tuple == b!.Value.Tuple) continue;
                    var c = aEdge ? Cause(a, b) : (b!.Value.BelowMin ? 6 : 7);
                    if (c == 0) continue;
                    causes.Add(c);
                    examplePose ??= pose;
                    var kn = kindName[aEdge ? a.Kind : b!.Value.Kind];
                    kindCount[kn] = kindCount.GetValueOrDefault(kn) + 1;
                }
                var cause = causes.Count == 0 ? 0 : causes.Min();
                causeCount[cause]++;
                holeUnderHeight[heights[tallest]] = holeUnderHeight.GetValueOrDefault(heights[tallest]) + 1;
                if (shown[cause]++ < 2 && examplePose is { } ep)
                {
                    var a = pilot.TryGetValue(ep, out var pa) ? pa : default;
                    var b = world.TryGetValue(ep, out var wb) ? wb : default;
                    Console.WriteLine($"  example cause={causeName[cause]} s={s} h={h} holeColumn(tallest)={tallest} relHeight={heights[tallest]} pose(r,x,yRel)={ep}");
                    Console.WriteLine($"    graphOnly={string.Join(";", expected.Except(live))} fullOnly={string.Join(";", live.Except(expected))}");
                    Console.WriteLine($"    pilot : cls={a.Cls} kind={kindName[a.Kind]} next={a.Next} DH={a.DH} exact={a.Exact}");
                    Console.WriteLine($"    lifted: cls={b.Cls} kind={kindName[b.Kind]} next={b.Next} DH={b.DH} exact={b.Exact} dead={b.Dead}");
                    Console.WriteLine(pilot.ContainsKey(ep) ? "    pilot board (h=0):" : "    pilot board (h=0), pose impossible here (T cell would be below the floor):");
                    Console.Write(Picture(rep, 0, pilot.ContainsKey(ep) ? ep : null, relMax + 1));
                    if (pilot.ContainsKey(ep)) { Console.WriteLine("    pilot after:"); Console.Write(Picture(AfterRows(rep, 0, ep), 0, null, relMax)); }
                    Console.WriteLine($"    lifted board (h={h}, only 3 filler rows shown):");
                    Console.Write(Picture(lifted, h, ep, h + relMax + 1));
                    Console.WriteLine("    lifted after:");
                    Console.Write(Picture(AfterRows(lifted, h, ep), h, null, h + relMax));
                }
            }
        }
        Console.WriteLine($"A: verify picks={picks.Length} artifactStates={artifactStates} mismatchT={mismT} mismatchNonT={mismNonT}");
        Console.WriteLine($"A: cause per mismatching shape: {string.Join(", ", causeCount.Select((c, i) => $"{causeName[i]}={c}"))}");
        Console.WriteLine($"A: differing poses by kind: {string.Join(", ", kindCount.Select(kv => $"{kv.Key}={kv.Value}"))}; relHeight of the hole column in mismatching shapes: {string.Join(", ", holeUnderHeight.Select(kv => $"h{kv.Key}={kv.Value}"))}");

        // ---------- part B: how often does the row below min matter ----------
        const int LiftH = 4;
        var rngB = new Random(1234567);
        var sample = Enumerable.Range(0, shapeSamples).Select(_ => rngB.Next(g.Shapes.Length)).ToArray();
        // counters
        long shapesWithC = 0, edgesAll = 0, edgesUsable = 0, edgesInShapesWithC = 0, pairs = 0, pairsSkipped = 0;
        long d1Affected = 0, alAffected = 0, edgesAnyC = 0, edgesAnyCBlind = 0, tallestBlind = 0;
        long pairsH1 = 0; var h1Cause = new long[6]; var d1Cause = new long[6]; var alCause = new long[6]; var tallestCause = new long[6];
        long tallestAffected = 0, tallestEdges = 0;
        long worldOnlyD1 = 0, modelPoses = 0, modelVsD1 = 0, modelVsAl = 0, modelVsAlOnAffected = 0;
        var byKindEdges = new long[5]; var byKindD1 = new long[5]; var byKindAny = new long[5]; var byKindTallest = new long[5];
        var cHeightAffected = new long[8];
        Parallel.For(0, sample.Length, new ParallelOptions { MaxDegreeOfParallelism = threads }, i =>
        {
            var s = sample[i];
            var rep = Representative(g.Shapes[s], out _);
            var heights = ColumnHeights(rep);
            var tallest = Array.IndexOf(heights, heights.Max());
            var pilot = TOutcomes(g, rep, 0);
            var usable = pilot.Where(kv => kv.Value.Usable).ToArray();
            Interlocked.Add(ref edgesAll, pilot.Count(kv => kv.Value.Edge));
            Interlocked.Add(ref edgesUsable, usable.Length);
            foreach (var kv in usable) Interlocked.Increment(ref byKindEdges[kv.Value.Kind]);
            var candidates = Enumerable.Range(0, 10).Where(x => heights[x] >= 2).ToArray();
            if (candidates.Length == 0) return;
            Interlocked.Increment(ref shapesWithC);
            Interlocked.Add(ref edgesInShapesWithC, usable.Length);
            // columns of relative height 1: a hole under them is already read as a roof by Abstract (the
            // "start-board artifact"), so only the below-min-blind causes are counted for them
            foreach (var c in Enumerable.Range(0, 10).Where(x => heights[x] == 1))
            {
                var w = TOutcomes(g, LiftWithHoles(rep, LiftH, c, c == tallest ? candidates[0] : tallest), LiftH);
                Interlocked.Add(ref pairsH1, usable.Length);
                foreach (var (pose, a) in usable)
                {
                    var c1 = Cause(a, w.TryGetValue(pose, out var o1) ? o1 : null);
                    if (c1 is not (0 or 2)) Interlocked.Increment(ref h1Cause[c1]);
                }
            }
            var any = new HashSet<(int, int, int)>();
            var anyBlind = new HashSet<(int, int, int)>();
            foreach (var c in candidates)
            {
                var deeper = Enumerable.Range(0, 10).Where(x => x != c && heights[x] >= 1).OrderByDescending(x => heights[x]).Cast<int?>().FirstOrDefault();
                if (deeper is null) { Interlocked.Add(ref pairsSkipped, usable.Length); continue; }
                var d1 = TOutcomes(g, LiftWithHoles(rep, LiftH, c, deeper.Value), LiftH);
                var al = TOutcomes(g, LiftWithHoles(rep, LiftH, c, c), LiftH);
                var model = TOutcomes(g, LiftWithHoles(rep, 1, c, c), 1);
                Interlocked.Add(ref pairs, usable.Length);
                foreach (var (pose, a) in usable)
                {
                    var c1 = Cause(a, d1.TryGetValue(pose, out var o1) ? o1 : null);
                    if (c1 != 0)
                    {
                        Interlocked.Increment(ref d1Affected);
                        Interlocked.Increment(ref d1Cause[c1]);
                        if (c1 != 2) anyBlind.Add(pose);
                        Interlocked.Increment(ref byKindD1[a.Kind]);
                        Interlocked.Increment(ref cHeightAffected[Math.Min(7, heights[c])]);
                        any.Add(pose);
                    }
                    var c2 = Cause(a, al.TryGetValue(pose, out var o2) ? o2 : null);
                    if (c2 != 0)
                    {
                        Interlocked.Increment(ref alAffected);
                        Interlocked.Increment(ref alCause[c2]);
                        if (c == tallest) { Interlocked.Increment(ref tallestAffected); Interlocked.Increment(ref byKindTallest[a.Kind]); Interlocked.Increment(ref tallestCause[c2]); if (c2 != 2) Interlocked.Increment(ref tallestBlind); }
                    }
                }
                if (c == tallest) Interlocked.Add(ref tallestEdges, usable.Length);
                foreach (var (pose, o) in d1)
                    if (o.Usable && !(pilot.TryGetValue(pose, out var a) && a.Edge)) Interlocked.Increment(ref worldOnlyD1);
                // D=1 model (one known row below min) against both worlds, every line-completing T pose
                foreach (var pose in model.Keys.Union(d1.Keys).Union(al.Keys))
                {
                    var hasM = model.TryGetValue(pose, out var m);
                    var has1 = d1.TryGetValue(pose, out var w1);
                    var has2 = al.TryGetValue(pose, out var w2);
                    if (!((hasM && m.Edge) || (has1 && w1.Edge) || (has2 && w2.Edge))) continue;
                    Interlocked.Increment(ref modelPoses);
                    static bool Same(bool ha, TOut a, bool hb, TOut b) =>
                        (ha && a.Edge) == (hb && b.Edge) && (!(ha && a.Edge) || a.Tuple == b.Tuple);
                    if (!Same(hasM, m, has1, w1)) Interlocked.Increment(ref modelVsD1);
                    if (!Same(hasM, m, has2, w2))
                    {
                        Interlocked.Increment(ref modelVsAl);
                        if (pilot.TryGetValue(pose, out var a) && a.Usable && Cause(a, has2 ? w2 : null) != 0) Interlocked.Increment(ref modelVsAlOnAffected);
                    }
                }
            }
            Interlocked.Add(ref edgesAnyC, any.Count);
            Interlocked.Add(ref edgesAnyCBlind, anyBlind.Count);
            foreach (var pose in any) Interlocked.Increment(ref byKindAny[pilot[pose].Kind]);
        });
        static string Pct(long a, long b) => b == 0 ? "n/a" : $"{100.0 * a / b:F3}%";
        Console.WriteLine($"B: shapes={sample.Length} shapesWithHoleCandidate(relHeight>=2)={shapesWithC} pilotTSpinPoseEdges(exact)={edgesAll} usable(next>=0)={edgesUsable} inShapesWithCandidate={edgesInShapesWithC}");
        Console.WriteLine($"B: usable edges by kind: {string.Join(", ", Enumerable.Range(1, 4).Select(k => $"{kindName[k]}={byKindEdges[k]}"))}");
        Console.WriteLine($"B: (edge, holeColumn c) pairs={pairs} skipped={pairsSkipped}");
        Console.WriteLine($"B: D1 world (only row min-1 has its hole at c): affected pairs={d1Affected} ({Pct(d1Affected, pairs)}) causes[{string.Join(", ", Enumerable.Range(1, 5).Select(k => $"{causeName[k].Split('(')[0]}={d1Cause[k]}"))}]; by kind {string.Join(", ", Enumerable.Range(1, 4).Select(k => $"{kindName[k]}={byKindD1[k]}"))}; by relHeight of c {string.Join(", ", Enumerable.Range(2, 6).Select(k => $"h{k}={cHeightAffected[k]}"))}");
        Console.WriteLine($"B: AL world (all rows below min have the hole at c): affected pairs={alAffected} ({Pct(alAffected, pairs)}) causes[{string.Join(", ", Enumerable.Range(1, 5).Select(k => $"{causeName[k].Split('(')[0]}={alCause[k]}"))}]");
        Console.WriteLine($"B: edges affected for at least one c (upper bound, single hole in row min-1): {edgesAnyC} = {Pct(edgesAnyC, edgesUsable)} of all usable T-spin edges; by kind {string.Join(", ", Enumerable.Range(1, 4).Select(k => $"{kindName[k]}={byKindAny[k]} ({Pct(byKindAny[k], byKindEdges[k])})"))}");
        Console.WriteLine($"B: same, not counting roof-read (abstraction blind below the new min): {edgesAnyCBlind} = {Pct(edgesAnyCBlind, edgesUsable)}; per (edge, c) pair D1 world {Pct(d1Affected - d1Cause[2], pairs)}");
        Console.WriteLine($"B: hole column of relative height 1 (state already outside the pilot range by Abstract): pairs={pairsH1} causes other than roof-read [{string.Join(", ", Enumerable.Range(1, 5).Where(k => k != 2).Select(k => $"{causeName[k].Split('(')[0]}={h1Cause[k]}"))}] = {Pct(h1Cause.Sum(), pairsH1)}");
        Console.WriteLine($"B: RepresentativeAt choice causes[{string.Join(", ", Enumerable.Range(1, 5).Select(k => $"{causeName[k].Split('(')[0]}={tallestCause[k]}"))}] withoutRoofRead={tallestBlind} ({Pct(tallestBlind, edgesUsable)})");
        Console.WriteLine($"B: RepresentativeAt choice (c = tallest, AL world): affected={tallestAffected} of {tallestEdges} edges in shapes with relMax>=2 = {Pct(tallestAffected, tallestEdges)}; of all usable edges = {Pct(tallestAffected, edgesUsable)}; by kind {string.Join(", ", Enumerable.Range(1, 4).Select(k => $"{kindName[k]}={byKindTallest[k]}"))}");
        Console.WriteLine($"B: T-spin edges that exist only on the lifted D1 board (pose not a pilot edge): {worldOnlyD1}");
        Console.WriteLine($"B: D=1 model (representative + one known row below min on a floor), line-completing T poses compared={modelPoses}: differs from D1 world={modelVsD1}, differs from AL world={modelVsAl} (of which on pilot-affected edges={modelVsAlOnAffected})");
    }
}
