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

    /// <summary>Two fast cores tell the same: the units with their fewest placements, on real boards, deeper than ReferenceCore can go.</summary>
    public static void SameAs(ITSpinCore core, ITSpinCore known, string starts, int every, int most)
    {
        var (units, roots) = (0, 0);
        foreach (var root in Roots(starts, every))
        {
            var want = Run(known, root, most).ToArray().ToDictionary(f => TSpinFindStore.Unit(f), f => f.Placements);
            var got = Run(core, root, most).ToArray();
            Assert.True(got.Length == want.Count && got.All(f => want.TryGetValue(TSpinFindStore.Unit(f), out var p) && p == f.Placements), $"position {roots}: units {got.Length} against {want.Count}");
            foreach (var f in got.Where((_, i) => i % 50 == 0)) Check(root, f);
            units += got.Length;
            roots++;
        }
        Program.Info($"{roots} positions, {units} units, at most {most} placements");
        Assert.True(units > 5000, "enough cases");
    }

    /// <summary>
    /// Cancelled at any moment: what was told is right and complete as far as it was said to be, the core comes back soon, and the next position is not disturbed.
    /// </summary>
    public static void Cancelled(ITSpinCore core, string starts)
    {
        var random = new Random(5);
        var late = new List<double>();
        var (cut, whole) = (0, 0);
        foreach (var root in Roots(starts, 11))
        {
            var full = Run(core, root, 5).ToArray().ToDictionary(f => TSpinFindStore.Unit(f), f => f.Placements);
            for (var round = 0; round < 4; round++)
            {
                var store = new TSpinFindStore(root);
                using var stop = new CancellationTokenSource();
                var wait = random.NextDouble() * 25;
                var asked = 0L;
                var stopper = new Thread(() =>
                {
                    var t = System.Diagnostics.Stopwatch.GetTimestamp();
                    while (System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds < wait) Thread.SpinWait(50);
                    asked = System.Diagnostics.Stopwatch.GetTimestamp();
                    stop.Cancel();
                });
                stopper.Start();
                var done = core.Run(root, 5, store, new Free(), stop.Token);
                var back = System.Diagnostics.Stopwatch.GetTimestamp();
                stopper.Join();
                if (back > asked) late.Add(System.Diagnostics.Stopwatch.GetElapsedTime(asked, back).TotalMilliseconds);
                if (done < 5) cut++; else whole++;
                var told = store.ToArray();
                Assert.True(done >= store.CompleteTo && told.All(f => full.TryGetValue(TSpinFindStore.Unit(f), out var p) && p <= f.Placements), "a find that is not in the whole result");
                var units = told.Select(f => TSpinFindStore.Unit(f)).ToHashSet();
                Assert.True(full.Where(f => f.Value <= store.CompleteTo).All(f => units.Contains(f.Key)), $"not complete up to {store.CompleteTo}");
            }
        }
        late.Sort();
        Program.Info($"{cut} runs cut, {whole} ended before; back after the cancel: median {late[late.Count / 2]:F2}, 95% {late[(int)(late.Count * .95)]:F1}, longest {late[^1]:F1} ms");
        Assert.True(cut > 20 && late[late.Count / 2] < 5, "cancel");
    }

    /// <summary>The number of threads jumps between none and all while it searches: the same result, and it does not hang.</summary>
    public static void JumpingBudget(ITSpinCore core, string starts, int threads)
    {
        var changes = 0;
        foreach (var root in Roots(starts, 11))
        {
            var want = Run(core, root, 4).ToArray().Select(f => (TSpinFindStore.Unit(f), f.Placements)).ToHashSet();
            var budget = new Jumping { Now = threads };
            using var end = new CancellationTokenSource();
            var random = new Random(3);
            var changer = Task.Run(() =>
            {
                while (!end.IsCancellationRequested) { budget.Now = random.Next(4) switch { 0 => 0, 1 => 1, _ => threads }; changes++; Thread.Sleep(random.Next(3)); }
                budget.Now = threads;
            });
            var store = new TSpinFindStore(root);
            var run = Task.Run(() => core.Run(root, 4, store, budget, CancellationToken.None));
            Assert.True(run.Wait(30000) && run.Result >= 4, "it hangs");
            end.Cancel();
            changer.Wait();
            Assert.True(store.ToArray().Select(f => (TSpinFindStore.Unit(f), f.Placements)).ToHashSet().SetEquals(want), "another result");
        }
        Program.Info($"{changes} changes of the number of threads");
    }

    /// <summary>In a pause the core gives its memory back, also after deep searches, and works on afterwards.</summary>
    public static void GivesMemoryBack(string starts)
    {
        var without = GC.GetTotalMemory(true);
        using var core = new TSpinCompleteCoreA1(4) { MaxBytes = 256L << 20 };
        var roots = Roots(starts, 40).ToList();
        foreach (var root in roots)
        {
            using var stop = new CancellationTokenSource(400);
            foreach (var most in new[] { 5, 6, 7 }) core.Run(root, most, new TSpinFindStore(root), new Free(), stop.Token);
        }
        var busy = GC.GetTotalMemory(true) - without;
        core.Trim(32L << 20);
        var idle = GC.GetTotalMemory(true) - without;
        Program.Info($"{busy / 1e6:F0} MB held while playing, {idle / 1e6:F0} MB in a pause");
        Assert.True(idle < 45e6, "memory in a pause");
        Assert.True(Run(core, roots[0], 4).Count >= 0, "works on");
    }

    /// <summary>Cancelled during active passes (including Merge) or while parked at Workers == 0: returns promptly without timer-tick sleep.</summary>
    public static void CancelLatency()
    {
        var rows = new ushort[40];
        rows[0] = 1019; rows[1] = 1009; rows[2] = 963; rows[3] = 897; rows[4] = 515; rows[5] = 66;
        var root = new TSpinRoot(rows, 0, 5, false, true, [1, 2, 3, 4, 6, 0, 2]);
        using var core = new TSpinCompleteCoreA1(4);
        Run(core, root, 4);
        var active = new List<double>();
        for (var i = 0; i < 60; i++)
        {
            using var stop = new CancellationTokenSource();
            var wait = 0.5 + (i % 20) * 0.5;
            var asked = 0L;
            var stopper = new Thread(() =>
            {
                var t = System.Diagnostics.Stopwatch.GetTimestamp();
                while (System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMilliseconds < wait) Thread.SpinWait(50);
                Volatile.Write(ref asked, System.Diagnostics.Stopwatch.GetTimestamp());
                stop.Cancel();
            });
            stopper.Start();
            var done = core.Run(root, 6, new TSpinFindStore(root), new Free(), stop.Token);
            var back = System.Diagnostics.Stopwatch.GetTimestamp();
            stopper.Join();
            var a = Volatile.Read(ref asked);
            if (done < 6 && a != 0 && back > a) active.Add(System.Diagnostics.Stopwatch.GetElapsedTime(a, back).TotalMilliseconds);
        }
        active.Sort();
        var paused = new List<double>();
        using (var budget = new TSpinBudget(4, 0))
        using (budget.Urgent())
            for (var i = 0; i < 8; i++)
            {
                using var stop = new CancellationTokenSource();
                var run = Task.Run(() => core.Run(root, 6, new TSpinFindStore(root), budget, stop.Token));
                Thread.Sleep(3);
                var asked = System.Diagnostics.Stopwatch.GetTimestamp();
                stop.Cancel();
                if (run.GetAwaiter().GetResult() < 6) paused.Add(System.Diagnostics.Stopwatch.GetElapsedTime(asked).TotalMilliseconds);
            }
        paused.Sort();
        Assert.True(active.Count >= 20 && paused.Count == 8, "cancelled runs");
        Program.Info($"active cut {active.Count}: median {active[active.Count / 2]:F2}, 95% {active[(int)(active.Count * .95)]:F2} ms; paused (Workers=0): median {paused[paused.Count / 2]:F2}, max {paused[^1]:F2} ms");
        Assert.True(active[active.Count / 2] < 2.0 && active[(int)(active.Count * .95)] < 5.0, "active cancel latency");
        Assert.True(paused[paused.Count / 2] < 2.0 && paused[^1] < 10.0, "paused budget cancel latency");
        using var refCore = new TSpinCompleteCore(4);
        Assert.True(Run(core, root, 4).ToArray().Select(f => (TSpinFindStore.Unit(f), f.Placements)).ToHashSet()
            .SetEquals(Run(refCore, root, 4).ToArray().Select(f => (TSpinFindStore.Unit(f), f.Placements)).ToHashSet()), "clean after cancel");
    }

    private sealed class Jumping : ITSpinBudget
    {
        public volatile int Now;
        public int Workers => Now;
        public void WaitForChange(CancellationToken token) => token.WaitHandle.WaitOne(1);
    }
}
