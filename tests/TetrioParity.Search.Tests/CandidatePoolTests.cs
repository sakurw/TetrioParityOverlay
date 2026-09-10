using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;

internal static partial class PersistentSearchTests
{
    private static void RegisterPoolTests(Action<string, Action> run)
    {
        run("candidate pool caps at 64 paths and five distinct displayed moves", PoolBounds);
        run("clear reserves preserve rare doubles and triples without changing winners", PoolReservations);
        run("CLEAR winner survives a full pool and reports improvement despite lower terrain quality", PoolClearWinner);
        run("heuristic and exact provenance deduplicate the physical gameplay path", PoolProvenanceDedup);
        run("discovery does not stop on one best or five balanced moves", DiscoveryContinues);
        run("certified top five does not stop at one certified best", CertifiedFiveContinues);
    }

    private static void PoolBounds()
    {
        var pool = new CandidatePool();
        for (var first = 0; first < 20; first++)
        for (var terminal = 0; terminal < 12; terminal++)
            pool.Add(Phase7Tests.CreateRankedPath(3, first, terminal, TerrainQuality.Balanced, usesHold: first >= 8));
        Equal(64, pool.Count);
        Equal(5, pool.TopCandidates.Count);
        Equal(5, pool.TopCandidates.Select(move => move.Key).Distinct().Count());
        True(pool.Paths.GroupBy(path => path.FirstMove).All(group => group.Count() <= 6));
        True(pool.EvictedPaths > 0);
    }

    private static void PoolReservations()
    {
        var pool = new CandidatePool();
        var all = new List<RankedTerminalPath>();
        for (var first = 0; first < 20; first++)
        for (var terminal = 0; terminal < 12; terminal++)
            all.Add(Phase7Tests.CreateRankedPath(3, first, terminal, TerrainQuality.Balanced, usesHold: first >= 8));
        all.Add(Phase7Tests.CreateRankedPath(4, 0, 0, TerrainQuality.OneSideDisturbed, lineClearCount: 2));
        all.Add(Phase7Tests.CreateRankedPath(4, 1, 0, TerrainQuality.OneSideDisturbed, lineClearCount: 3));
        foreach (var path in all) pool.Add(path);
        True(pool.Paths.Any(path => path.Construction.ActualClearCount == 2));
        True(pool.Paths.Any(path => path.Construction.ActualClearCount == 3));
        var expected = new FirstMoveAggregator().Aggregate(all).TakeTop(5);
        True(expected.Select(item => item.Key).SequenceEqual(pool.TopCandidates.Select(item => item.Key)));
        True(expected.Select(item => item.Rank).SequenceEqual(pool.TopCandidates.Select(item => item.Rank)));
    }

    private static void PoolClearWinner()
    {
        var pool = new CandidatePool(new CandidatePoolOptions(
            InternalCapacity: 5, PerClearClassCapacity: 1, PerFirstMoveTerminalCapacity: 1));
        for (var first = 0; first < 5; first++)
            pool.Add(Phase7Tests.CreateRankedPath(2, first, 0, TerrainQuality.Balanced, lineClearCount: 1));
        var triple = Phase7Tests.CreateRankedPath(2, 0, 1, TerrainQuality.OneSideDisturbed, lineClearCount: 3);
        var change = pool.Add(triple);
        True(change.Retained && change.BestImproved && !change.NewFirstMove);
        Equal(5, pool.Count);
        Equal(triple.GameplayPathKey, pool.TopCandidates[0].BestPath.GameplayPathKey);
        True(pool.Paths.All(path => path.FirstMove != triple.FirstMove || path.GameplayPathKey == triple.GameplayPathKey));
        True(pool.EvictedPaths > 0);
    }

    private static void PoolProvenanceDedup()
    {
        var path = Phase7Tests.CreateRankedPath(3, 0, 0, TerrainQuality.Balanced);
        var pool = new CandidatePool();
        pool.Add(path);
        var originalCount = pool.TopCandidates[0].TotalPathCount;
        pool.Add(path.WithProvenance(new CandidateProvenance(CandidateGeneratorKind.HeuristicPortfolio, Seed: 21)));
        pool.Add(path);
        Equal(1, pool.Count);
        Equal(2, pool.Entries.Single().Provenances.Count);
        Equal(originalCount, pool.TopCandidates[0].TotalPathCount);
    }

    private static void DiscoveryContinues()
    {
        foreach (var count in new[] { 1, 5 })
        {
            var explorer = new DiscoveryFixtureExplorer(count);
            var result = DiscoveryFixtureSearch(explorer, SearchObjective.CandidateDiscovery, enableProofs: count == 1);
            True(explorer.Visited.SequenceEqual(new[] { 1, 2, 3 }));
            Equal(SearchCoverageStatus.CompleteInScope, result.CoverageStatus);
            True(result.AllFirstMoves.Any(move => move.Key.Piece == CellKind.O));
        }
    }

    private static void CertifiedFiveContinues()
    {
        var explorer = new DiscoveryFixtureExplorer(1);
        _ = DiscoveryFixtureSearch(explorer, SearchObjective.CertifiedTopFive);
        True(explorer.Visited.SequenceEqual(new[] { 1, 2, 3 }));
    }

    private static GoalDirectedTSpinSearchResult DiscoveryFixtureSearch(DiscoveryFixtureExplorer explorer, SearchObjective objective, bool enableProofs = true)
    {
        var request = new GoalDirectedSearchRequest(SearchBoard.Empty,
            new PieceFlowInput(CellKind.I, Enumerable.Repeat(CellKind.I, 8)),
            MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioTSpins,
            new TSpinSearchOptions(MaxTotalPieces: 3),
            new TopKSearchOptions(EnableLayerBoundaryTopKCertification: enableProofs),
            objective: objective);
        return new GoalDirectedTSpinSearch(new DiscoveryFixtureFlow(), explorer).Search(request);
    }

    private sealed class DiscoveryFixtureFlow : IPieceFlowAnalyzer
    {
        public PieceFlowAnalysis Analyze(PieceFlowInput input, int maxTotalPieces) => new(
            Enumerable.Range(1, maxTotalPieces).Select(depth => new PieceFlowPlan(
                Enumerable.Range(0, depth).Select(turn => new PieceTurn(turn,
                    turn == depth - 1 ? CellKind.T : CellKind.I, PieceFlowHoldAction.None)), depth - 1)),
            PieceFlowAnalysisStatus.Complete);
    }

    private sealed class DiscoveryFixtureExplorer(int firstCount) : IGoalDirectedSearchLayerExplorer
    {
        public List<int> Visited { get; } = [];
        public SearchLayerExploration Explore(GoalDirectedSearchRequest request, int totalPieceCount,
            IReadOnlyList<PieceFlowPlan> plans, ISet<string> keys, SearchBudgetLedger ledger,
            CancellationToken cancellationToken = default)
        {
            Visited.Add(totalPieceCount);
            var paths = totalPieceCount == 1
                ? Enumerable.Range(0, firstCount).Select(first => Phase7Tests.CreateRankedPath(1, first, 0,
                    TerrainQuality.Balanced, lineClearCount: 3)).ToArray()
                : new[] { Phase7Tests.CreateRankedPath(totalPieceCount, totalPieceCount, 0, TerrainQuality.OneSideDisturbed) };
            return new(paths, new SearchLayerMetrics(totalPieceCount, 1, 1, 0, 0, 0,
                paths.Length, paths.Length, paths.Length, paths.Length, paths.Length, 0, 0, 0, TimeSpan.Zero, true));
        }
    }
}
