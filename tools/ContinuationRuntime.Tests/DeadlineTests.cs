using System.Diagnostics;
using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Tests;

/// <summary>The parts that make the search fast and end it in time; the values themselves are tested in QueueTests.</summary>
internal static class DeadlineTests
{
    /// <summary>No child that SpinFilter rules out has a T-spin, on boards of random play with holes and on the replay boards of the fixture.</summary>
    public static void FilterLosesNoSpin(string looks)
    {
        Assert.True(ProverMoves.KicksFit, "a kick goes farther than the coarse search");
        var data = File.ReadAllBytes(looks);
        var random = new Random(7);
        var (moves, filter, children) = (new ProverMoves(), new SpinFilter(), new ProverBoards());
        long tested = 0, spins = 0, kept = 0, skipped = 0;
        for (var i = 0; i < 6000; i++)
        {
            ProverBoard board;
            if (i % 2 == 0)
            {
                var rows = new ushort[20];
                for (var y = 0; y < 20; y++) rows[y] = BitConverter.ToUInt16(data, i / 2 * 148 % data.Length + 2 * y);
                board = ProverBoard.FromRows(rows);
            }
            else
            {
                var rows = new ushort[20];
                for (var y = random.Next(17); y >= 0; y--) while (int.PopCount(rows[y]) < random.Next(3, 10)) rows[y] |= (ushort)(1 << random.Next(10));
                for (var y = 0; y < 20; y++) if (rows[y] == 0x3FF) rows[y] ^= (ushort)(1 << random.Next(10));
                board = ProverBoard.FromRows(rows);
            }
            for (var depth = 0; depth < 4; depth++)
            {
                moves.Filter(ref board, filter);
                var before = children.Count = 0;
                for (var p = 0; p < 7; p++)
                {
                    if (p == ProverMoves.T) continue;
                    var from = children.Count;
                    moves.Expand(ref board, p, children);
                    for (var c = from; c < children.Count; c++)
                    {
                        var spin = moves.HasSpin(ref children.Items[c]);
                        Assert.True(moves.HasSpin(ref children.Items[c], filter) == spin, $"board {i}: test with the filter");
                        var possible = filter.Possible(ref children.Items[c]);
                        Assert.True(!spin || possible && filter.Possible(p), $"board {i}: a T-spin after piece {p} was ruled out");
                        tested++;
                        spins += spin ? 1 : 0;
                        kept += possible ? 1 : 0;
                        skipped += filter.Possible(p) ? 0 : 1;
                    }
                }
                if (children.Count == before) break;
                board = children.Items[random.Next(children.Count)];
            }
        }
        Program.Info($"{tested} children, {100.0 * spins / tested:F1}% with a T-spin, {100.0 * kept / tested:F1}% need the test, {100.0 * skipped / tested:F1}% need not be generated");
        Assert.True(spins > 10_000 && kept < tested / 2, "the filter does nothing");
    }

    /// <summary>A helper that stands still holds up neither the loop nor the result; errors and stops come out of the loop.</summary>
    public static void LateHelperIsReplaced()
    {
        var team = SearchTeam.Take();
        var lead = Environment.CurrentManagedThreadId;
        var runs = new int[64];
        using var release = new ManualResetEventSlim();
        var stuck = 0;
        var clock = Stopwatch.StartNew();
        team.For(runs.Length, 4, (i, _) =>
        {
            if (Environment.CurrentManagedThreadId != lead && Interlocked.Exchange(ref stuck, 1) == 0) release.Wait(5000);
            Interlocked.Increment(ref runs[i]);
            Thread.SpinWait(20_000); // long enough for the helpers to come
        });
        Assert.True(clock.ElapsedMilliseconds < 2500 && runs.All(r => r >= 1), $"loop {clock.ElapsedMilliseconds} ms, {runs.Count(r => r == 0)} parts missing");
        Assert.True(stuck == 1 && !team.IsIdle && team.TakenOver > 0, "a helper is still inside its part");
        team.For(runs.Length, 4, (i, _) => Interlocked.Increment(ref runs[i])); // goes on without it
        Assert.True(runs.All(r => r >= 2), "second loop");
        release.Set();
        Assert.True(SpinWait.SpinUntil(() => team.IsIdle, 5000), "idle after the late part");
        Assert.Throws<InvalidDataException>(() => team.For(8, 4, (i, _) => { if (i == 5) throw new InvalidDataException(); }), "error of a part");
        team.Stop = new SearchStop(Stopwatch.GetTimestamp(), CancellationToken.None);
        Assert.Throws<SearchStoppedException>(() => team.For(8, 4, (_, _) => { }), "time is up");
        team.Stop = new SearchStop(long.MaxValue, new CancellationToken(true));
        Assert.Throws<OperationCanceledException>(() => team.For(8, 1, (_, _) => { }), "cancelled");
        team.Stop = null;
        Assert.True(SpinWait.SpinUntil(() => team.IsIdle, 5000), "idle at the end");
        team.Return();

        // the clock: the ordinary waits would take 15.6 ms or more
        using var alarm = new Alarm();
        using var never = new ManualResetEvent(false);
        var waits = Enumerable.Range(0, 40).Select(_ =>
        {
            var from = Stopwatch.GetTimestamp();
            Assert.True(alarm.Wait(from + Stopwatch.Frequency / 200, never) == -1, "nothing was signalled");
            return Stopwatch.GetElapsedTime(from).TotalMilliseconds;
        }).Order().ToArray();
        Program.Info($"a wait of 5 ms takes {waits[20]:F1} ms (median), {waits[^1]:F1} ms at most");
        Assert.True(waits[0] >= 4.9 && (!OperatingSystem.IsWindows() || waits[20] < 8), "alarm");
    }

    /// <summary>A search that is not cut gives the same bits every time and the value of the plain search; a cut one gives the value of one of its steps.</summary>
    public static void ResultInTime(string model, string starts)
    {
        var search = ContinuationQueueRootSearch.Load(model);
        var requests = GoldenTests.ReadStarts(starts).Where((_, i) => i % 14 == 0).Select(s => GoldenTests.ToRequest(s)).ToArray();
        var shown = search.DisplayFor(1);
        Assert.True(shown is { BudgetMilliseconds: > 0 and <= 90, PairDepth: 0 } && search.DisplayFor(3).BudgetMilliseconds == shown.BudgetMilliseconds, "display settings");
        var whole = shown with { Threads = 2, BudgetMilliseconds = 60_000, WidestBeam = 48 };
        var steps = ContinuationQueueRootSearch.Steps(whole.Depth, whole);
        Assert.True(steps[0].Depth == 0 && steps[^1] == (whole.Depth, whole.WidestBeam) && steps[^2] == (whole.Depth, whole.Beam) && steps.Distinct().Count() == steps.Count, "steps");
        var none = CancellationToken.None;
        ContinuationRootResult Plain(ContinuationRootRequest r, (int Depth, int Width) x) => search.Evaluate(r, whole with { BudgetMilliseconds = 0, WidestBeam = 0, Depth = x.Depth, Beam = x.Width }, none);
        static double Far(ContinuationRootResult a, ContinuationRootResult b) => Enumerable.Range(1, 5).Max(n => Math.Abs((double)a.Mean[n] - b.Mean[n]));

        var first = requests.Select(r => search.Evaluate(r, whole, none)).ToArray();
        var max = 0.0;
        for (var i = 0; i < requests.Length; i++)
        {
            Assert.True(!first[i].IsCut && first[i].Beam == whole.WidestBeam && first[i].DepthUsed == whole.Depth, "complete");
            Assert.True(search.Evaluate(requests[i], whole with { Threads = 4 }, none).Mean == first[i].Mean, $"start {i}: another value the second time");
            max = Math.Max(max, Far(first[i], Plain(requests[i], steps[^1])));
        }
        Assert.True(max <= 1e-6, $"against the plain search: {max:E2}");

        // hardly any time: what is there is the value of a step, and the call is back in time; the next search is not disturbed
        const double budget = 4;
        var (late, cut, reached) = (new List<double>(), 0, new int[steps.Count]);
        for (var i = 0; i < requests.Length; i++)
        {
            var clock = Stopwatch.StartNew();
            var r = search.Evaluate(requests[i], whole with { BudgetMilliseconds = budget }, none);
            late.Add(clock.Elapsed.TotalMilliseconds - budget);
            if (r.IsDeadEnd) continue;
            var at = Enumerable.Range(0, steps.Count).Single(k => steps[k] == (r.DepthUsed, r.Beam));
            reached[at]++;
            Assert.True(r.IsCut == (at < steps.Count - 1), "mark");
            Assert.True(Far(r, Plain(requests[i], steps[at])) <= 1e-6, $"start {i}: not the value of step {at}");
            if (r.IsCut) cut++;
            if (i % 5 == 0) Assert.True(search.Evaluate(requests[i], whole, none).Mean == first[i].Mean, $"start {i}: another value after a cut search");
        }
        late.Sort();
        Program.Info($"{requests.Length} starts, plain search max|diff|={max:E2}; budget {budget} ms: {cut} cut, steps reached {string.Join("/", reached)}, over the time by {late[late.Count / 2]:F1} ms (median), {late[^1]:F1} ms at most");
        Assert.True(cut > 0, "nothing was cut");
        Assert.True(late[late.Count * 9 / 10] < 20, "too late");

        // cancelled in the middle
        for (var i = 0; i < 10; i++)
        {
            using var cancel = new CancellationTokenSource(1);
            try { search.Evaluate(requests[i], whole, cancel.Token); }
            catch (OperationCanceledException) { }
            Assert.True(search.Evaluate(requests[i], whole, none).Mean == first[i].Mean, $"start {i}: another value after a cancelled search");
        }
        Assert.Throws<ArgumentException>(() => search.Evaluate(requests[0] with { Next = [1] }, whole, none), "refused input");
    }

    /// <summary>PairDepth: P_2 is the value of the shallow beam, everything else (the chosen move and its metrics too) that of the deep one.</summary>
    public static void PairDepthChangesOnlyP2(string model, string metrics, string starts)
    {
        var search = new ContinuationQueueRootSearch(ContinuationQueueModel.Load(model), null, ContinuationQueueModel.Load(Path.Combine(model, "small")))
            { Metrics = ContinuationQueueModel.Load(metrics, buildInt8: false) };
        var deep = search.DisplayFor(1) with { Threads = 2, BudgetMilliseconds = 0, RootMonotone = ContinuationMonotone.None };
        var (changed, count) = (0, 0);
        foreach (var s in GoldenTests.ReadStarts(starts).Where((_, i) => i % 14 == 0))
        {
            var request = GoldenTests.ToRequest(s);
            ContinuationRootResult Run(ContinuationSearchOptions o) => search.Evaluate(request, o, CancellationToken.None);
            var (five, three, both) = (Run(deep), Run(deep with { Depth = 3 }), Run(deep with { PairDepth = 3 }));
            for (var n = 1; n <= 5; n++)
                Assert.True(Math.Abs(both.Mean[n] - (n == 2 ? three : five).Mean[n]) <= 1e-6, $"P{n}: {both.Mean[n]}");
            Assert.True(both.Metrics is { } a && five.Metrics is { } b && a.Attack.Concat(a.Within).Zip(b.Attack.Concat(b.Within)).All(x => Math.Abs(x.First - x.Second) <= 1e-5), "metrics of another move");
            if (Math.Abs(three.Mean.P2 - five.Mean.P2) > 1e-4) changed++;
            var shown = Run(search.DisplayFor(1) with { Threads = 2, BudgetMilliseconds = 0, PairDepth = 3 }).Mean;
            for (var n = 1; n < 5; n++) Assert.True(shown[n] >= shown[n + 1], "P_n increases");
            count++;
        }
        Program.Info($"{count} starts, P_2 of the two depths differs in {changed}");
        Assert.True(changed > 0, "the depths give the same P_2");
    }

    /// <summary>A proof that takes too long is given up: the call ends in time with the value of the search and says so.</summary>
    public static void ProofInTime(string model, string starts)
    {
        var search = ContinuationQueueRootSearch.Load(model);
        using var prover = new ContinuationProver();
        prover.WarmUp(1);
        using var slow = new ContinuationCertifiedEvaluator(search, prover, new ContinuationCertifiedOptions { Proof = new ContinuationProofOptions(3000, 1) });
        using var quick = new ContinuationCertifiedEvaluator(search, prover, new ContinuationCertifiedOptions { Proof = new ContinuationProofOptions(20, 1) });
        var options = search.DisplayFor(1) with { Threads = 2, BudgetMilliseconds = 60 };
        var (given, worst) = (0, 0.0);
        foreach (var s in GoldenTests.ReadStarts(starts).Where((_, i) => i % 25 == 0))
        {
            var request = GoldenTests.ToRequest(s);
            ContinuationRootResult? early = null;
            var clock = Stopwatch.StartNew();
            var r = slow.Evaluate(request, options, x => early = x, CancellationToken.None);
            worst = Math.Max(worst, clock.Elapsed.TotalMilliseconds);
            Assert.True(slow.LastProof is null == slow.LastError is TimeoutException, "no proof = not ready in time");
            if (slow.LastProof is null) { given++; Assert.True(early is not null && r.Mean == early.Mean, "the value of the search"); }
            Assert.True(clock.ElapsedMilliseconds < 1000, $"{clock.ElapsedMilliseconds} ms");
        }
        Assert.True(given > 0, "every proof was ready");
        var again = quick.Evaluate(GoldenTests.ToRequest(GoldenTests.ReadStarts(starts)[0]), options with { BudgetMilliseconds = 10_000 }, CancellationToken.None);
        Assert.True(quick.LastProof is { } proof && quick.LastError is null && proof.Clamp(again.Mean) == again.Mean, "the prover works after that");
        Program.Info($"{given} proofs given up, longest call {worst:F0} ms with 60 ms allowed");
    }
}
