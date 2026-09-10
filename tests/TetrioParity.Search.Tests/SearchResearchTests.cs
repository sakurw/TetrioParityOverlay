using TetrioParity.Core.Domain;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

internal static class SearchResearchTests
{
    internal static void Register(Action<string, Action> run)
    {
        run("research variants are opt-in and validate schedule input", Options);
        run("research novelty frontiers preserve exhaustive structural solution sets", Differential);
        run("research alternation cancellation and one-state resumption preserve witnesses", Resumption);
        run("research depth activation retains completed work and services new depth", Activation);
        run("research portfolio follows fixed segments without exhausting other classes", Schedule);
    }

    private static void Options()
    {
        foreach (var profile in Enum.GetValues<SearchExecutionProfile>())
            Require(PersistentSearchOptions.ForProfile(profile).Research is null, "A production default opted into research.");
        try { new SearchResearchOptions(SearchResearchMethod.PortfolioSchedule).Validate();
            throw new InvalidOperationException("Missing schedule accepted."); }
        catch (ArgumentException) { }
        try { new SearchResearchOptions(Schedule: [new(0, 100)]).Validate();
            throw new InvalidOperationException("Invalid clear accepted."); }
        catch (ArgumentException) { }
    }

    private static void Differential()
    {
        var fixtures = new List<Phase5OracleTests.StructuralFixture>
        {
            Phase5OracleTests.CreateFixture([], []),
            Phase5OracleTests.CreateFixture([CellKind.T], [1]),
            Phase5OracleTests.CreateFixture([CellKind.O, CellKind.O], [0, 1, 2, 3]),
            Phase5OracleTests.CreateFixture([CellKind.I, CellKind.O], [0, 1, 2, 3, 4, 5]),
        };
        var roof = Phase5Tests.CreateCornerScaffoldFixture();
        fixtures.Add(new(roof.Board, roof.Goal));
        var random = new Random(0x63A91);
        for (var i = 0; i < 24; i++)
        {
            CellKind[] pieces = i % 3 == 0 ? [CellKind.I, CellKind.O] :
                i % 3 == 1 ? [CellKind.T] : [CellKind.O, CellKind.T];
            var fixture = Phase5OracleTests.CreateFixture(pieces,
                Enumerable.Range(0, 6).Where(_ => random.Next(2) == 0).ToArray());
            if (i % 2 == 0) fixture = fixture with { Board = fixture.Board.WithCell(random.Next(6), 2) };
            fixtures.Add(fixture);
        }
        var witnessed = 0;
        foreach (var fixture in fixtures)
        {
            var expected = Drain(Cursor(fixture, SearchResearchMethod.None), 16);
            witnessed += expected.Count;
            foreach (var method in new[] { SearchResearchMethod.Bfws, SearchResearchMethod.AlternationNovelty })
            {
                var counters = new SearchResearchCounters();
                var cursor = Cursor(fixture, method, counters);
                Require(expected.SetEquals(Drain(cursor, 3)), $"Solution set changed for {method}.");
                Require(counters.Evaluations > 0, "Novelty code was not exercised.");
            }
        }
        Require(witnessed > 0, "Differential test had no actual solutions.");
    }

    private static void Resumption()
    {
        var fixture = Phase5OracleTests.CreateFixture([CellKind.I, CellKind.O], [0, 1, 2, 3, 4, 5]);
        var expected = Drain(Cursor(fixture, SearchResearchMethod.None), 32);
        var counters = new SearchResearchCounters();
        var cursor = Cursor(fixture, SearchResearchMethod.AlternationNovelty, counters);
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        try { cursor.Advance(SearchSliceBudget.Unlimited, cancelled.Token);
            throw new InvalidOperationException("Cancellation was ignored."); }
        catch (OperationCanceledException) { }
        Require(cursor.Diagnostics.LineFillStates == 0, "Cancelled call consumed a node.");
        Require(expected.SetEquals(Drain(cursor, 1)), "One-state slices lost solutions.");
        Require(counters.NoveltySelections > 0 && counters.HeuristicSelections > 0, "Both open lists must run.");
    }

    private static void Activation()
    {
        SearchBucketKey[] keys = [new(3, 3), new(5, 2), new(6, 3)];
        var scheduler = new GoalWorkScheduler(keys, research: new(SearchResearchMethod.IncrementalDepthReuse));
        scheduler.SetResearchElapsed(TimeSpan.FromMilliseconds(99));
        for (var i = 0; i < 20; i++)
        {
            Require(scheduler.TryNext(out var key) && key.TotalPieceCount <= 5, "Depth opened prematurely.");
            scheduler.ReportWork(key, 7, 0, 0, false);
        }
        var states = scheduler.BucketMetrics.Sum(m => m.States);
        scheduler.SetResearchElapsed(TimeSpan.FromMilliseconds(100));
        Require(scheduler.BucketMetrics.Sum(m => m.States) == states, "Activation reset old work.");
        Require(scheduler.TryNext(out var next) && next.TotalPieceCount == 6, "New frontier not serviced.");
        Require(scheduler.ResearchDepthActivations == 1, "Wrong activation count.");
        scheduler.SetResearchElapsed(TimeSpan.FromMilliseconds(200));
        Require(scheduler.ResearchDepthActivations == 1, "Depth activated twice.");
    }

    private static void Schedule()
    {
        var scheduler = new GoalWorkScheduler([new(3, 1), new(3, 2), new(3, 3)],
            research: new(SearchResearchMethod.PortfolioSchedule, Schedule: [new(1, 100), new(3, 200)]));
        scheduler.SetResearchElapsed(TimeSpan.Zero);
        for (var i = 0; i < 5; i++)
            Require(scheduler.TryNext(out var key) && key.TargetClearCount == 1, "Training schedule not applied.");
        scheduler.SetResearchElapsed(TimeSpan.FromMilliseconds(100));
        Require(scheduler.TryNext(out var three) && three.TargetClearCount == 3, "Segment transition failed.");
        scheduler.SetResearchElapsed(TimeSpan.FromMilliseconds(300));
        Require(scheduler.TryNext(out var two) && two.TargetClearCount == 2, "Unserved clear was lost.");
        Require(scheduler.BucketMetrics.All(m => !m.Completed), "Scheduling asserted completion.");
    }

    private static GoalFamilySearchCursor Cursor(Phase5OracleTests.StructuralFixture fixture,
        SearchResearchMethod method, SearchResearchCounters? counters = null) => new(fixture.Board,
            [new GoalPlanBinding(fixture.Goal.Geometry, [fixture.Goal.PieceFlowPlan])],
            new SearchBudget(2_000_000, 100_000, 200_000), null, true, method, counters);

    private static HashSet<string> Drain(GoalFamilySearchCursor cursor, int quantum)
    {
        var results = new HashSet<string>(StringComparer.Ordinal);
        for (var calls = 0; !cursor.IsComplete; calls++)
        {
            Require(calls < 200_000, "Research frontier did not exhaust its finite fixture.");
            var slice = cursor.Advance(new(TimeSpan.FromSeconds(1), quantum, 1000, 1000));
            results.UnionWith(slice.Constructions.Select(c => c.StableKey));
        }
        return results;
    }

    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
}
