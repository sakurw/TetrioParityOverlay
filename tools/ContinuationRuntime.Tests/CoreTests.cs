using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Tests;

/// <summary>The engine side of the T-spin core (store, carry-over, choice, budget) with ReferenceCore; and the comparison another core has to pass.</summary>
internal static class CoreTests
{
    private sealed class Free : ITSpinBudget { public int Workers => 8; public void WaitForChange(CancellationToken token) { } }

    private static IEnumerable<TSpinRoot> Roots(string starts, int every) =>
        GoldenTests.ReadStarts(starts).Where((_, i) => i % every == 0).Select(s => GoldenTests.ToRequest(s)).Where(r => r.Rows.Skip(20).All(v => v == 0) && r.Rows.All(v => v != 0x3FF))
            .Select(r => new TSpinRoot(r.Rows, (byte)r.Current, (byte)r.Hold, r.HoldUsed, true, r.Next.Select(p => (byte)p).ToArray()));

    private static TSpinFindStore Run(ITSpinCore core, TSpinRoot root, int most)
    {
        var store = new TSpinFindStore(root);
        Assert.True(core.Run(root, most, store, new Free(), CancellationToken.None) >= most && store.CompleteTo >= most, "complete");
        return store;
    }

    /// <summary>Every way is legal by the ordinary poses, its kind, lines and facts are right.</summary>
    private static void Check(TSpinRoot root, TSpinFind f)
    {
        for (var i = 0; i < f.Placements; i++)
        {
            var before = TSpinWays.Play(root, f.Way, i) ?? throw new InvalidOperationException("way");
            var (piece, r, x, y, _, clears) = f.Way[i];
            var pose = ContinuationRoutePoses.All(before.Rows, piece).Single(p => p.Rotation == r && p.X == x && p.Y == y);
            Assert.True(clears == pose.Lines > 0, "clear bit");
            if (i < f.Placements - 1) Assert.True(pose.Kind == 0, "a T-spin before the last placement");
            else Assert.True(f.Kind == (pose.Kind > 1 ? 2 : 1) && f.Lines == pose.Lines && pose.Kind != 0, "kind and lines");
        }
        Assert.True(TSpinWays.Facts(root, f.Way, f.Placements) == f.Facts, "facts");
    }

    public static void Engine(string starts)
    {
        var core = new ReferenceCore();
        var (positions, finds, carried, followed) = (0, 0, 0, 0);
        foreach (var root in Roots(starts, 15))
        {
            positions++;
            var store = Run(core, root, 3);
            var all = store.ToArray();
            finds += all.Length;
            Assert.True(all.Select(f => TSpinFindStore.Unit(f)).Distinct().Count() == all.Length, "units");
            foreach (var f in all.Where((_, i) => i % 7 == 0)) Check(root, f);
            // carried over the first placement: right ways of the next position, and every one is among those of a new search
            foreach (var group in all.Where(f => f.Placements > 1).GroupBy(f => f.Way.Low & 0xFFFF).Take(3))
            {
                var now = TSpinWays.Play(root, group.First().Way, 1)!;
                if (now.Current == 7) continue;
                var rest = store.After(now).ToArray();
                var known = Run(core, now, 2).ToArray().ToDictionary(f => TSpinFindStore.Unit(f), f => f.Placements);
                Assert.True(rest.Length > 0 && rest.All(f => known.TryGetValue(TSpinFindStore.Unit(f), out var p) && p <= f.Placements), "the rest of a way");
                foreach (var f in rest.Take(20)) Check(now, f);
                carried += rest.Length;
                followed++;
            }
        }
        Program.Info($"{positions} positions, {finds} finds, {carried} carried over {followed} placements");
        Assert.True(finds > 1000 && followed > 20, "enough cases");
    }

    /// <summary>The three ways chosen from the store against ContinuationRouteFinder on the same position: same first way in length and rank, same soonest.</summary>
    public static void Selection(string starts)
    {
        var (core, finder, same) = (new ReferenceCore(), new ContinuationRouteFinder(), 0);
        foreach (var s in GoldenTests.ReadStarts(starts).Where((_, i) => i % 23 == 0).Select(q => GoldenTests.ToRequest(q)).Where(r => r.Rows.Skip(20).All(v => v == 0) && r.Rows.All(v => v != 0x3FF)))
        {
            var root = new TSpinRoot(s.Rows, (byte)s.Current, (byte)s.Hold, s.HoldUsed, true, s.Next.Select(p => (byte)p).ToArray());
            var shown = TSpinFindSelection.Shown(Run(core, root, 3), s, null, 0, CancellationToken.None);
            var old = finder.Find(s, 4, 5000, null, CancellationToken.None).Where(r => r.Placements <= 3).ToList();
            if (shown.Count == 0) { Assert.True(old.Count == 0, "a way is missing"); continue; }
            Assert.True(!old.Any(r => r.IsBetterThan(shown[0])) && (old.Count == 0 || shown.Min(r => r.Placements) <= old.Min(r => r.Placements)), "worse than the present search");
            same++;
        }
        Program.Info($"{same} positions with ways");
        Assert.True(same > 5, "enough cases");
    }

    public static void Budget()
    {
        using var budget = new TSpinBudget(8, 1, 2, TimeSpan.FromMilliseconds(150));
        budget.Begin();
        var (a, b) = (budget.Urgent(), budget.Urgent());
        Assert.True(budget.Workers == 1, "reduced");
        var woken = Task.Run(() => { while (budget.Workers < 8) budget.WaitForChange(CancellationToken.None); });
        a.Dispose();
        a.Dispose();
        Assert.True(budget.Workers == 1 && !woken.Wait(50), "one is still urgent");
        b.Dispose();
        Assert.True(budget.Workers == 8 && woken.Wait(1000), "all may run");
        Assert.True(SpinWait.SpinUntil(() => budget.Workers == 2, 2000), "after the burst");
        using (budget.Urgent()) Assert.True(budget.Workers == 1, "urgent after the burst");
        Assert.True(budget.Workers == 2, "back to the lasting number");
        budget.Begin();
        Assert.True(budget.Workers == 8, "a new position");
    }

    /// <summary>What every ITSpinCore has to pass: the same units with the same fewest placements as ReferenceCore.</summary>
    public static void SameUnits(ITSpinCore core, string starts, int every, int most)
    {
        var reference = new ReferenceCore();
        foreach (var known in Roots(starts, every))
            foreach (var root in new[] { known, known with { HoldKnown = false, Hold = 7, HoldUsed = false }, known with { Next = known.Next[..2] } })
            {
                var want = Run(reference, root, most).ToArray().ToDictionary(f => TSpinFindStore.Unit(f), f => f.Placements);
                var got = Run(core, root, most).ToArray();
                foreach (var f in got) Check(root, f);
                Assert.True(got.Length == want.Count && got.All(f => want.TryGetValue(TSpinFindStore.Unit(f), out var p) && p == f.Placements), $"units {got.Length} against {want.Count}");
            }
    }
}
