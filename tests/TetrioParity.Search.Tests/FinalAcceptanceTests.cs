using TetrioParity.Search.Models;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;

internal static class FinalAcceptanceTests
{
    internal static void Register(Action<string, Action> run)
    {
        run("expanded rare TSD TST and five six seven piece fixtures have real exact witnesses", FixtureWitnesses);
        run("candidate retention metrics count paths clear classes and overlapping provenance exactly", RetentionMetrics);
        run("exact cursor metrics count real lifecycle and resumed advances", CursorMetrics);
        run("expanded difficult early fixture gives real work quanta to depths four through seven", DeepBuckets);
    }

    private static void FixtureWitnesses()
    {
        var corpus = AnytimeBenchmarkCorpus.Create();
        Require(corpus.Count >= 17 && corpus.Select(s => s.Id).Distinct().Count() == corpus.Count, "Expanded corpus is missing or duplicated.");
        var proofs = AnytimeFixtureVerification.Verify();
        Require(proofs.Count == 5 && proofs.All(proof => proof.VerifiedPaths > 0), "A named deep/rare fixture has no actual SRS/order proof.");
        Require(proofs.Where(proof => proof.ExpectedClearCount == 2).All(proof => proof.StrictEligibleVerifiedPaths > 0),
            "A strict TSD witness did not satisfy structural eligibility and ordered proof for the same goal.");
        Require(proofs.Where(proof => proof.ExpectedClearCount == 3).All(proof => proof.StructurallyEligibleGoals == 0 &&
            proof.StructuralStatuses.Contains("RedundantPlacement")), "The kicked TST witness must be labelled outside legacy strict scope, not a strict-search discovery.");
        Require(proofs.Select(proof => proof.TotalPieces).Contains(7), "No real seven-piece construction was checked.");
    }

    private static void RetentionMetrics()
    {
        var pool = new CandidatePool();
        var first = Phase7Tests.CreateRankedPath(3, 0, 0, TerrainQuality.Balanced, lineClearCount: 3);
        pool.Add(first);
        pool.Add(first.WithProvenance(new(CandidateGeneratorKind.HeuristicPortfolio, Seed: 1)));
        pool.Add(Phase7Tests.CreateRankedPath(2, 1, 0, TerrainQuality.OneSideDisturbed, lineClearCount: 2));
        var metrics = pool.GetMetrics();
        Require(metrics.RetainedPaths == 2 && metrics.TstPaths == 1 && metrics.TsdPaths == 1 &&
            metrics.TssPaths == 0 && metrics.TsmPaths == 0, "Metrics confused generators with distinct exact paths.");
        Require(metrics.GeneratorSources.Sum(source => source.RetainedPaths) == 3 &&
            metrics.DistinctFirstMoves == 2 && metrics.DisplayedFirstMoves == 2 && metrics.InternalCapacity == 64,
            "Source overlap or display/internal metrics are inaccurate.");
        Require(metrics.QualityConfirmedPaths == pool.Paths.Count(path => path.Rank.IsQualityConfirmed) &&
            metrics.ExactAffinePaths == pool.Paths.Count(path => path.Parity.Certainty == ParityEvaluationCertainty.ExactAffine),
            "Parity confidence was inferred instead of counted.");
    }

    private static void CursorMetrics()
    {
        // N2 uses its dedicated cursor; retain the structural lifecycle check at N3.
        using var session = new PersistentTSpinSearchSession(SearchRerootTests.Request(maximum: 3), Configuration());
        PersistentSearchSnapshot? snapshot = null;
        for (var i = 0; session.CanContinue && i < 30_000; i++)
            snapshot = session.Advance(new(TimeSpan.FromSeconds(1), 1, 1, 1));
        Require(snapshot is not null && snapshot.Result.CoverageStatus == SearchCoverageStatus.CompleteInScope, "Small exact cursor scope did not complete.");
        var metrics = snapshot!.Metrics;
        Require(metrics.Cursors.Created > 0 && metrics.Cursors.ResumeCalls > 0 && metrics.Cursors.Completed == metrics.Cursors.Created &&
            metrics.Cursors.Created == metrics.Solvers.DfsFamilies + metrics.Solvers.MitmFamilies && metrics.Cursors.Evicted == 0,
            "Lifecycle counters do not describe actual completed and resumed exact cursors.");
        Require(metrics.Candidates == session.CandidatePool.GetMetrics() ||
            metrics.Candidates.RetainedPaths == session.CandidatePool.Count, "Snapshot retained count is stale.");
    }

    private static void DeepBuckets()
    {
        var scenario = AnytimeBenchmarkCorpus.Create().First(s => s.Id == "difficult-early-goal");
        var request = new GoalDirectedSearchRequest(scenario.Board, scenario.Flow, AnytimeBenchmarkCorpus.Movement(scenario),
            TetrioParity.Core.Gameplay.SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 7));
        using var session = new PersistentTSpinSearchSession(request, Configuration());
        PersistentSearchSnapshot? snapshot = null;
        for (var i = 0; session.CanContinue && i < 100; i++)
        {
            snapshot = session.Advance(new(TimeSpan.FromMilliseconds(50), 64, 8, 4));
            if (Enumerable.Range(4,4).All(depth => snapshot.Metrics.Buckets.Any(bucket => bucket.Key.TotalPieceCount == depth && bucket.Quanta > 0))) break;
        }
        Require(snapshot is not null && Enumerable.Range(4,4).All(depth => snapshot.Metrics.Buckets.Any(bucket =>
            bucket.Key.TotalPieceCount == depth && bucket.Quanta > 0)), "Early expensive goals starved a real deeper bucket.");
        Require(snapshot!.Metrics.StructuralStates > 0 && !snapshot.Result.IsBestCertified, "No real structural work occurred, or a proof was invented.");
    }

    private static PersistentSearchOptions Configuration() => PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewDeep) with
    { ConstructionPolicy = ConstructionPolicy.StrictRelevant, CumulativeCpuLimit = TimeSpan.FromSeconds(30),
        CumulativeStateLimit = 2_000_000, CumulativeOrderedLimit = 100_000 };
    private static void Require(bool value, string reason) { if (!value) throw new InvalidOperationException(reason); }
}
