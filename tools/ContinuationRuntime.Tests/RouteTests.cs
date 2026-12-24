using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Tests;

/// <summary>ContinuationRootResult.Routes: replayed move by move with the ordinary move generator; the values do not depend on them.</summary>
internal static class RouteTests
{
    public static void Replayed(string model, string starts)
    {
        var search = ContinuationQueueRootSearch.Load(model);
        var o = search.DisplayFor(1) with { Threads = 2, BudgetMilliseconds = 60_000 };
        var finder = new ContinuationRouteFinder(search);
        var moves = new ContinuationMoveGenerator(ContinuationRulesTable.TetrioCorrected);
        var (routes, found, holds, positions, both, proper, cleared) = (0, 0, 0, 0, 0, 0, 0);
        foreach (var s in GoldenTests.ReadStarts(starts))
        {
            var r = GoldenTests.ToRequest(s);
            var result = search.Evaluate(r, o with { Routes = true }, CancellationToken.None);
            if (positions % 25 == 0) // the values do not depend on it, and without the option nothing is collected
            {
                var plain = search.Evaluate(r, o, CancellationToken.None);
                Assert.True(plain.Routes.Count == 0 && plain.Mean == result.Mean && plain.Min == result.Min && plain.Max == result.Max, "values with and without routes");
            }
            Assert.True(result.Mean.P1 < 1 || result.Routes.Count > 0, "P_1 = 1 from the visible pieces without a route");
            var early = new List<IReadOnlyList<ContinuationRoute>>();
            var own = finder.Find(r, 4, 5000, early.Add, CancellationToken.None);
            Assert.True(early.All(e => e.Count > 0 && own.Count > 0 && !e[0].IsBetterThan(own[0]) && own.Min(q => q.Placements) <= e.Min(q => q.Placements)), "later lists are no worse, and the soonest way stays");
            if (own.Count == 0) Assert.True(result.Routes.Count == 0 || result.Routes[0].Pieces > 4, "the exact search misses what the beam has");
            else if (result.Routes.Count > 0) Assert.True(!result.Routes[0].IsBetterThan(own[0]) || own[0].Placements > ContinuationRoute.Near, $"the beam is better than the exact search: position {positions}, beam {result.Routes[0].Pieces}/{result.Routes[0].Kind}/{result.Routes[0].Lines}, exact {own[0].Pieces}/{own[0].Kind}/{own[0].Lines}, all {string.Join(" ", own.Select(q => $"{q.Pieces}/{q.Kind}"))}");
            result = result with { Routes = ContinuationRouteFinder.Merge([.. own, .. result.Routes]) };
            positions++;
            if (result.Routes.Count > 0) found++;
            Assert.True(result.Routes.Count <= 3 && result.Routes.All(q => !q.IsBetterThan(result.Routes[0])), "best first");
            if (result.Routes.Any(q => q.Placements < result.Routes[0].Placements)) { both++; Assert.True(result.Routes[1].Placements == result.Routes.Min(q => q.Placements) && result.Routes[1].Placements < result.Routes[0].Placements, "second: the soonest"); }
            if (result.Routes.Count > 0 && result.Routes[0].IsProper) proper++;
            foreach (var route in result.Routes)
            {
                routes++;
                var (rows, hold, drawn, locked) = ((ushort[])r.Rows.Clone(), r.Hold, 0, r.HoldUsed);
                int Draw() => drawn++ == 0 ? r.Current : r.Next[drawn - 2];
                for (var k = 0; k < route.Steps.Count; k++)
                {
                    var step = route.Steps[k];
                    var piece = Draw();
                    if (step.UsesHold)
                    {
                        Assert.True(!locked, "HOLD was used already");
                        holds++;
                        (piece, hold) = hold == 7 ? (Draw(), piece) : (hold, piece);
                    }
                    Assert.True(piece == step.Piece, $"piece {piece}, step {step.Piece}");
                    var last = k == route.Steps.Count - 1;
                    Assert.True(step.Cells.Count == 4 && step.Cells.All(c => (rows[c.Y] >> c.X & 1) == 0), "cells are free");
                    var poses = ContinuationRoutePoses.All(rows, piece);
                    Assert.True(poses.Any(p => p.Rotation == step.Rotation && p.X == step.X && p.Y == step.Y && p.Kind == (last ? route.Kind : 0)), $"step {k} can not be reached");
                    var list = new List<ContinuationMove>();
                    moves.Generate(rows, piece, list);
                    foreach (var (x, y) in step.Cells) rows[y] |= (ushort)(1 << x);
                    var left = rows.Where(v => v != 0x3FF).ToArray();
                    var lines = 40 - left.Length;
                    rows = [.. left, .. new ushort[lines]];
                    var after = ContinuationStateKey.Make(rows, 0, 0);
                    if (last || lines == 0 && piece != 5) Assert.True(list.Any(m => m.After.Equals(after) && m.Kind == (last ? route.Kind : 0)), $"step {k} is no move of the ordinary generator");
                    if (!last && lines > 0) cleared++;
                    Assert.True(lines == step.Lines && (!last || lines == route.Lines), "lines");
                    locked = false;
                }
                Assert.True(drawn == route.Pieces && route.Kind > 0 && drawn <= 6, "pieces");
            }
        }
        Program.Info($"{positions} positions, {found} with a route, {routes} routes, {holds} uses of HOLD, {proper} proper first, {both} with a sooner one second, {cleared} ordinary clears");
        Assert.True(routes > 300 && holds > 30, "enough cases");
    }

    /// <summary>The poses against ContinuationMoveGenerator on the same boards: same children without ordinary clears, same kinds.</summary>
    public static void Poses(string starts)
    {
        var moves = new ContinuationMoveGenerator(ContinuationRulesTable.TetrioCorrected);
        var fast = new ProverMoves();
        var random = new Random(4);
        var (compared, clears) = (0, 0);
        foreach (var s in GoldenTests.ReadStarts(starts))
        {
            var rows = (ushort[])GoldenTests.ToRequest(s).Rows.Clone();
            for (var i = 0; i < 4; i++) rows[random.Next(16)] ^= (ushort)(1 << random.Next(10));
            for (var y = 0; y < 20; y++) if (rows[y] == 0x3FF) rows[y] = 0x3DF;
            for (var p = 0; p < 7; p++)
            {
                var list = new List<ContinuationMove>();
                moves.Generate(rows, p, list);
                var poses = ContinuationRoutePoses.All(rows, p);
                var want = list.Select(m => (m.After, m.Kind)).ToHashSet();
                Assert.True(want.SetEquals(poses.Where(q => p == 5 ? q.Kind != 0 : q.Lines == 0).Select(q => (q.After, q.Kind))), $"piece {p}");
                // every ordinary placement, clears included, from the fast generator
                var board = ProverBoard.FromRows(rows);
                var all = new ProverBoards();
                fast.ExpandOrdinary(ref board, p, all);
                var buffer = new ushort[40];
                var got = Enumerable.Range(0, all.Count).Select(i => { ProverBoard.ToRows(all.Items[i], buffer); return ContinuationStateKey.Make(buffer, 0, 0); }).ToHashSet();
                Assert.True(got.SetEquals(poses.Select(q => q.After)), $"piece {p} with clears");
                compared++;
                clears += poses.Count(q => q.Lines > 0 && q.Kind == 0);
            }
        }
        Program.Info($"{compared} boards and pieces, {clears} ordinary clears");
        Assert.True(clears > 500, "clears");
    }

    /// <summary>With minimumLines a double is found whenever there is one, also when the search without it ends before with a single or a mini.</summary>
    public static void LeastLines(string starts)
    {
        var finder = new ContinuationRouteFinder();
        var (with, behind) = (0, 0);
        foreach (var r in GoldenTests.ReadStarts(starts).Where((_, i) => i % 2 == 0).Select(s => GoldenTests.ToRequest(s)))
        {
            var free = finder.Find(r, 4, 10000, null, CancellationToken.None);
            var two = finder.Find(r, 4, 10000, null, CancellationToken.None, minimumLines: 2);
            Assert.True(two.All(q => q.Lines >= 2), "at least two lines");
            Assert.True(two.Count > 0 || !free.Any(q => q.Lines >= 2), "a double of the free search is missing");
            if (two.Count == 0) continue;
            with++;
            if (free.All(q => q.Lines < 2)) behind++;
            var sooner = free.Where(q => q.Lines >= 2).ToList();
            Assert.True(sooner.Count == 0 || !sooner[0].IsBetterThan(two[0]), "a better double without the filter");
        }
        Program.Info($"{with} positions with two lines or more, {behind} where only the filtered search tells one");
        Assert.True(with > 40 && behind > 5, "enough cases");
    }
}
