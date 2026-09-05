using TetrioParity.Search.Heuristics;
using TetrioParity.Search.Models;
using TetrioParity.Search.Planning;

internal static class HeuristicSessionTests
{
    public static void Register(Action<string, Action> run)
    {
        run("persistent generator round robin visits every enabled lane with one-state slices", TinySliceFairness);
        run("heuristic work counts against cumulative limits and cannot finish the exact scope", LimitsAndCoverage);
        run("independent exact completion remains the only source of a strict session certificate", IndependentExactCompletion);
    }

    private static PersistentSearchOptions Options => PersistentSearchOptions.ForProfile(SearchExecutionProfile.LivePreview) with
    {
        EnableHeuristicPortfolio = true, CumulativeCpuLimit = TimeSpan.FromMinutes(2),
        CumulativeStateLimit = 2_000_000, CumulativeOrderedLimit = 100_000,
        MaxEstimatedResidentBytes = 512L * 1024 * 1024,
        HeuristicOptions = new(MaxPlansPerDepth: 1, MaxRestartsPerLane: 1, GoalLookaheadSteps: 4,
            GoalReservoirSize: 2, GoalsPerRestart: 1, MaxActiveFrontiers: 2,
            StructuralStatesPerRestart: 8, StructuralResultsPerRestart: 1,
            OrderedVerificationsPerRestart: 1, FrontierStateQuantum: 1),
    };

    private static void TinySliceFairness()
    {
        using var session = new PersistentTSpinSearchSession(SearchRerootTests.Request(maximum: 7),
            Options with { EnablePatternDatabase = true });
        PersistentSearchSnapshot? snapshot = null;
        for (var index = 0; index < 18 && session.CanContinue; index++)
            snapshot = session.Advance(new(TimeSpan.FromSeconds(1), 1, 1, 1));
        var schedule = snapshot!.Metrics.GeneratorSchedule;
        Require(new[] { CandidateGeneratorKind.GoalDirectedDfs, CandidateGeneratorKind.PatternDatabase,
            CandidateGeneratorKind.HeuristicPortfolio }.All(kind => schedule.Any(item => item.GeneratorKind == kind && item.Quanta > 0)),
            "Tiny slices starved an enabled generator.");
        Require(schedule.Sum(item => item.States) == snapshot.Metrics.StructuralStates &&
            schedule.Sum(item => item.OrderedCalls) == snapshot.Metrics.OrderedVerifications,
            "Generator work escaped cumulative accounting.");
        Require(snapshot.Metrics.Heuristics is { IsProvisional: true } && snapshot.CanContinue,
            "A heuristic visit was promoted into an exact scope proof.");
    }

    private static void LimitsAndCoverage()
    {
        using (var limited = new PersistentTSpinSearchSession(SearchRerootTests.Request(maximum: 7),
            Options with { CumulativeStateLimit = 6 }))
        {
            var snapshot = limited.Advance(new(TimeSpan.FromSeconds(1), 1, 1, 1));
            for (var index = 0; limited.CanContinue && index < 100; index++)
                snapshot = limited.Advance(new(TimeSpan.FromSeconds(1), 1, 1, 1));
            Require(!limited.CanContinue && snapshot.Result.CoverageStatus == SearchCoverageStatus.ResourceLimited &&
                snapshot.Metrics.Heuristics is { GoalEnumerationSteps: > 0 }, "Heuristic work bypassed the session state limit.");
        }
        using var session = new PersistentTSpinSearchSession(SearchRerootTests.Request(maximum: 7), Options);
        var current = session.Advance(new(TimeSpan.FromMilliseconds(100), 16, 4, 4));
        for (var index = 0; session.CanContinue && current.Metrics.Heuristics is not { IsExhausted: true } && index < 1_000; index++)
            current = session.Advance(new(TimeSpan.FromMilliseconds(100), 16, 4, 4));
        Require(current.Metrics.Heuristics is { IsExhausted: true, IsProvisional: true } && current.CanContinue &&
            current.Result.CoverageStatus is not (SearchCoverageStatus.CompleteInScope or SearchCoverageStatus.CertifiedBest or SearchCoverageStatus.CertifiedTopK),
            "Bounded restart exhaustion ended the unfinished exact search.");
    }

    private static void IndependentExactCompletion()
    {
        var request = SearchRerootTests.Request();
        using var heuristic = new PersistentTSpinSearchSession(request, Options);
        using var exact = new PersistentTSpinSearchSession(request, Options with { EnableHeuristicPortfolio = false });
        static PersistentSearchSnapshot Finish(PersistentTSpinSearchSession session)
        {
            var snapshot = session.Advance(new(TimeSpan.FromMilliseconds(100), 10_000, 100, 100));
            for (var index = 0; session.CanContinue && index < 2_000; index++)
                snapshot = session.Advance(new(TimeSpan.FromMilliseconds(100), 10_000, 100, 100));
            Require(!session.CanContinue, "Small exact scope failed to exhaust.");
            return snapshot;
        }
        var withAuxiliary = Finish(heuristic);
        var baseline = Finish(exact);
        Require(withAuxiliary.Result.CoverageStatus == SearchCoverageStatus.CompleteInScope &&
            withAuxiliary.Result.TopCandidates.Select(candidate => (candidate.Key, candidate.Rank))
                .SequenceEqual(baseline.Result.TopCandidates.Select(candidate => (candidate.Key, candidate.Rank))),
            "Independent exact work changed its strict winners or lost its justified completion.");
        Require(withAuxiliary.Metrics.Heuristics is { IsProvisional: true }, "Generator metadata claimed a proof of its own.");
    }

    private static void Require(bool value, string reason)
    { if (!value) throw new InvalidOperationException(reason); }
}
