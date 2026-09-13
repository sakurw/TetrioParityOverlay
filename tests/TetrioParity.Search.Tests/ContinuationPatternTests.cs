using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Structural;

internal static class ContinuationPatternTests
{
    internal static void Register(Action<string, Action> run)
    {
        run("continuation cache key separates full piece-flow semantics", CacheKeyPieceFlow);
        run("continuation cache key separates rules and bounded search scope", CacheKeyScope);
        run("continuation projector replays exact CURRENT NEXT HOLD state after terminal lock", Projector);
        run("continuation ranking always prefers a verified follow-up T-spin", Ranking);
        run("continuation evaluator cache is exactly equal on repeated semantic state", EvaluatorCache);
    }

    private static SearchBoard Ready => AnytimeBenchmarkCorpus.Create().Single(item => item.Id == "one-parking").Board;

    private static GoalDirectedSearchRequest Request(PieceFlowInput flow, SearchBoard? board = null,
        SearchBudget? budget = null, MovementRuleProfile? movement = null) => new(
        board ?? Ready,
        flow,
        movement ?? MovementRuleProfile.TetrioSrsPlus,
        SpinRuleProfile.TetrioAllMiniPlus,
        new TSpinSearchOptions(MaxTotalPieces: 1),
        structuralBudget: budget ?? new SearchBudget(100_000, 10_000, 1_000));

    private static void CacheKeyPieceFlow()
    {
        var board = SearchBoard.Empty;
        var knownEmpty = ContinuationPatternKey.Create(Request(
            new PieceFlowInput(CellKind.T, [CellKind.I, CellKind.O], HoldKnowledge.KnownEmpty), board));
        var unknownHold = ContinuationPatternKey.Create(Request(
            new PieceFlowInput(CellKind.T, [CellKind.I, CellKind.O], HoldKnowledge.Unknown), board));
        var differentCurrent = ContinuationPatternKey.Create(Request(
            new PieceFlowInput(CellKind.I, [CellKind.T, CellKind.O], HoldKnowledge.KnownEmpty), board));
        var knownHeld = ContinuationPatternKey.Create(Request(
            new PieceFlowInput(CellKind.T, [CellKind.I, CellKind.O], HoldKnowledge.KnownPiece, CellKind.L), board));

        Require(knownEmpty != unknownHold, "Unknown HOLD aliased known-empty HOLD.");
        Require(knownEmpty != differentCurrent, "Different CURRENT/NEXT state aliased.");
        Require(knownEmpty != knownHeld, "Known held piece aliased known-empty HOLD.");
    }

    private static void CacheKeyScope()
    {
        var flow = new PieceFlowInput(CellKind.T, [CellKind.I, CellKind.O], holdAvailable: false);
        var baseline = ContinuationPatternKey.Create(Request(flow));
        var budget = ContinuationPatternKey.Create(Request(flow,
            budget: new SearchBudget(99_999, 10_000, 1_000)));
        var no180 = new MovementRuleProfile(
            MovementRuleProfile.TetrioSrsPlus.Id,
            MovementRuleProfile.TetrioSrsPlus.KickProvider,
            allow180: false,
            supportsTetrioSpinRecognition: true);
        var rules = ContinuationPatternKey.Create(Request(flow, movement: no180));

        Require(baseline != budget, "Different structural budget aliased.");
        Require(baseline != rules, "Different movement-rule identity aliased.");
    }

    private static void Projector()
    {
        CheckProjection(
            new PieceFlowInput(CellKind.T, [CellKind.I, CellKind.O], holdAvailable: false),
            PieceFlowHoldAction.None,
            CellKind.I,
            [CellKind.O],
            HoldKnowledge.KnownEmpty,
            null);
        CheckProjection(
            new PieceFlowInput(CellKind.I, [CellKind.O, CellKind.L], HoldKnowledge.KnownPiece, CellKind.T),
            PieceFlowHoldAction.SwapKnownPiece,
            CellKind.O,
            [CellKind.L],
            HoldKnowledge.KnownPiece,
            CellKind.I);
        CheckProjection(
            new PieceFlowInput(CellKind.I, [CellKind.T, CellKind.O, CellKind.L], HoldKnowledge.KnownEmpty),
            PieceFlowHoldAction.StoreCurrentAndTakeNext,
            CellKind.O,
            [CellKind.L],
            HoldKnowledge.KnownPiece,
            CellKind.I);
    }

    private static void CheckProjection(PieceFlowInput flow, PieceFlowHoldAction terminalAction,
        CellKind expectedCurrent, IReadOnlyList<CellKind> expectedNext, HoldKnowledge expectedKnowledge,
        CellKind? expectedHeld)
    {
        var request = Request(flow);
        var result = new GoalDirectedTSpinSearch().Search(request);
        var path = result.VerifiedTerminalPaths.FirstOrDefault(item =>
            item.Construction.TerminalStep.HoldAction == terminalAction)
            ?? throw new InvalidOperationException($"No immediate terminal path for {terminalAction}.");
        var projected = ContinuationPieceFlowProjector.Project(flow, path.Construction);
        Require(projected.CurrentPiece == expectedCurrent, $"{terminalAction}: CURRENT mismatch.");
        Require(projected.NextQueue.SequenceEqual(expectedNext), $"{terminalAction}: NEXT mismatch.");
        Require(projected.HoldKnowledge == expectedKnowledge && projected.HeldPiece == expectedHeld,
            $"{terminalAction}: HOLD mismatch.");
        Require(projected.HoldAvailable, $"{terminalAction}: HOLD must reset after lock.");
    }

    private static void Ranking()
    {
        var baseBest = Phase7Tests.CreateRankedPath(1, 0, 0, TerrainQuality.Balanced, lineClearCount: 3);
        var futureBest = Phase7Tests.CreateRankedPath(1, 1, 0, TerrainQuality.OneSideDisturbed, lineClearCount: 1);

        var noContinuation = new TSpinContinuationEvaluation(false, int.MaxValue, 0, null,
            SearchCompleteness.CompleteAutoScope, SearchCoverageStatus.CompleteInScope, false);
        var continuation = new TSpinContinuationEvaluation(true, 2, 1,
            new ParityRank(true, TerrainQuality.Balanced, 2, 2),
            SearchCompleteness.CompleteAutoScope, SearchCoverageStatus.CompleteInScope, true);
        var ranked = TSpinContinuationRanker.Rank([
            new TSpinContinuationPathScore(baseBest, noContinuation),
            new TSpinContinuationPathScore(futureBest, continuation),
        ]);

        Require(ranked.RankedFirstMoves[0].Key == futureBest.FirstMove,
            "A path without a continuation outranked a verified continuation.");
    }

    private static void EvaluatorCache()
    {
        var request = Request(new PieceFlowInput(CellKind.T, [CellKind.I, CellKind.O, CellKind.L], holdAvailable: false));
        var parent = new GoalDirectedTSpinSearch().Search(request);
        var path = parent.VerifiedTerminalPaths.FirstOrDefault()
            ?? throw new InvalidOperationException("Continuation cache fixture has no terminal T-spin.");
        var evaluator = new TSpinContinuationEvaluator();
        var uncached = evaluator.Evaluate(request, path);
        var cache = new ContinuationPatternCache();
        var first = evaluator.Evaluate(request, path, cache);
        var second = evaluator.Evaluate(request, path, cache);

        Require(uncached == first && first == second, "Cached continuation changed semantic result.");
        Require(cache.Misses == 1 && cache.Hits == 1 && cache.Stores == 1 && cache.Entries == 1,
            $"Unexpected cache accounting: hits={cache.Hits}, misses={cache.Misses}, stores={cache.Stores}, entries={cache.Entries}.");
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}
