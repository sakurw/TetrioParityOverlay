using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Search.Models;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Planning;

/// <summary>Composes goal generation, exact structure, ordering, SRS, and parity for one layer.</summary>
public sealed class GoalDirectedSearchLayerExplorer : IGoalDirectedSearchLayerExplorer
{
    private const int SharedReachabilityCacheCapacity = 16;
    private readonly ITerminalTGoalGenerator _goalGenerator;
    private readonly IStructuralExactSolver _structuralSolver;
    private readonly IOrderedConstructionVerifier _orderedVerifier;
    private readonly IOrderedParityEvaluator _parityEvaluator;

    internal bool UsesDefaultReachability =>
        _orderedVerifier is OrderedConstructionVerifier
        {
            UsesDefaultReachability: true,
        };

    public GoalDirectedSearchLayerExplorer(
        ITerminalTGoalGenerator? goalGenerator = null,
        IStructuralExactSolver? structuralSolver = null,
        IOrderedConstructionVerifier? orderedVerifier = null,
        IOrderedParityEvaluator? parityEvaluator = null)
    {
        _goalGenerator = goalGenerator ?? new TerminalTGoalGenerator();
        _structuralSolver = structuralSolver ?? new StructuralExactSolver();
        _orderedVerifier = orderedVerifier ?? new OrderedConstructionVerifier();
        _parityEvaluator = parityEvaluator ?? new OrderedParityEvaluator();
    }

    public SearchLayerExploration Explore(
        GoalDirectedSearchRequest request,
        int totalPieceCount,
        IReadOnlyList<PieceFlowPlan> plans,
        ISet<string> evaluatedGameplayPathKeys,
        SearchBudgetLedger budgetLedger,
        CancellationToken cancellationToken = default) =>
        ExploreCore(
            request,
            totalPieceCount,
            plans,
            evaluatedGameplayPathKeys,
            budgetLedger,
            requestReachabilityCache: null,
            cancellationToken);

    internal SearchLayerExploration ExploreWithCache(
        GoalDirectedSearchRequest request,
        int totalPieceCount,
        IReadOnlyList<PieceFlowPlan> plans,
        ISet<string> evaluatedGameplayPathKeys,
        SearchBudgetLedger budgetLedger,
        SearchReachabilityCache requestReachabilityCache,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(requestReachabilityCache);
        return ExploreCore(
            request,
            totalPieceCount,
            plans,
            evaluatedGameplayPathKeys,
            budgetLedger,
            requestReachabilityCache,
            cancellationToken);
    }

    private SearchLayerExploration ExploreCore(
        GoalDirectedSearchRequest request,
        int totalPieceCount,
        IReadOnlyList<PieceFlowPlan> plans,
        ISet<string> evaluatedGameplayPathKeys,
        SearchBudgetLedger budgetLedger,
        SearchReachabilityCache? requestReachabilityCache,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(plans);
        ArgumentNullException.ThrowIfNull(evaluatedGameplayPathKeys);
        ArgumentNullException.ThrowIfNull(budgetLedger);
        if (totalPieceCount is < 1 or > 7 ||
            plans.Any(plan => plan.TotalPieceCount != totalPieceCount))
        {
            throw new ArgumentOutOfRangeException(nameof(totalPieceCount));
        }

        var timer = Stopwatch.StartNew();
        var allocatedStart = GC.GetAllocatedBytesForCurrentThread();
        var paths = new Dictionary<string, RankedTerminalPath>(StringComparer.Ordinal);
        long generatedGoals = 0;
        long lineFillStates = 0;
        long roofStates = 0;
        long structuralCandidates = 0;
        long orderedCandidates = 0;
        long reachableTerminalTs = 0;
        long exactParityCandidates = 0;
        long transpositionHits = 0;
        var pruning = new SafePruningMetrics();
        SearchCompleteness? stopReason = null;
        string? diagnostic = null;
        var concreteOrderedVerifier = _orderedVerifier as OrderedConstructionVerifier;
        var sharedReachabilityCache = concreteOrderedVerifier is null
            ? null
            : requestReachabilityCache ??
                new SearchReachabilityCache(SharedReachabilityCacheCapacity);

        // Preserve piece-count iterative deepening and exact certificates, but
        // prioritize clear strength across ALL piece-flow plans in each layer.
        for (var targetClearCount = 3; targetClearCount >= 1; targetClearCount--)
        foreach (var plan in plans)
        {
            cancellationToken.ThrowIfCancellationRequested();
            foreach (var goal in _goalGenerator.GenerateForClearCount(
                         request.InitialBoard,
                         plan,
                         request.MovementRules,
                         request.SpinRules,
                         targetClearCount,
                         cancellationToken))
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (!budgetLedger.TryCreateRemainingBudget(out var remainingBudget))
                {
                    stopReason = SearchCompleteness.NodeLimitReached;
                    diagnostic = "The request-wide structural state/result budget was exhausted.";
                    goto Finished;
                }

                generatedGoals++;
                var structural = _structuralSolver.Solve(
                    new StructuralSearchRequest(
                        request.InitialBoard,
                        goal,
                        remainingBudget) { RequireConstructionRelevance = request.SearchOptions.RequireConstructionRelevance },
                    cancellationToken);
                budgetLedger.Consume(structural);
                pruning += structural.Diagnostics.Pruning;
                lineFillStates = SaturatingAdd(lineFillStates, structural.Diagnostics.LineFillStates);
                roofStates = SaturatingAdd(roofStates, structural.Diagnostics.ScaffoldStates);
                structuralCandidates = SaturatingAdd(
                    structuralCandidates,
                    structural.Constructions.Count);
                transpositionHits = SaturatingAdd(
                    transpositionHits,
                    structural.Diagnostics.TranspositionHits);

                foreach (var construction in structural.Constructions)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (concreteOrderedVerifier is not null &&
                        construction.Placements.All(placement => placement.Piece != CellKind.T))
                    {
                        var flowCheck = SetupOrderFeasibility.CheckPieceFlow(request.InitialBoard,
                            construction.Placements, request.PieceFlow, plan, cancellationToken);
                        pruning += new SafePruningMetrics(PieceFlowChecks: 1,
                            PieceFlowPrunes: flowCheck.CanPrune ? 1 : 0,
                            Inconclusive: flowCheck.Status == SafeFeasibilityStatus.Inconclusive ? 1 : 0);
                        if (flowCheck.CanPrune) continue;
                    }
                    var ordered = concreteOrderedVerifier is not null &&
                        sharedReachabilityCache is not null
                            ? concreteOrderedVerifier.VerifyWithOptions(
                                request.InitialBoard,
                                goal,
                                construction.Placements,
                                plan,
                                request.MovementRules,
                                request.SpinRules,
                                new OrderedVerificationOptions(request.SearchOptions.RequireConstructionRelevance),
                                sharedReachabilityCache,
                                cancellationToken)
                            : concreteOrderedVerifier is not null
                            ? concreteOrderedVerifier.VerifyWithOptions(request.InitialBoard, goal, construction.Placements,
                                plan, request.MovementRules, request.SpinRules,
                                new OrderedVerificationOptions(request.SearchOptions.RequireConstructionRelevance), cancellationToken)
                            : _orderedVerifier.Verify(
                                request.InitialBoard,
                                goal,
                                construction.Placements,
                                plan,
                                request.MovementRules,
                                request.SpinRules,
                                cancellationToken);
                    pruning += ordered.Diagnostics.Pruning;
                    orderedCandidates = SaturatingAdd(
                        orderedCandidates,
                        ordered.Constructions.Count);
                    reachableTerminalTs = SaturatingAdd(
                        reachableTerminalTs,
                        ordered.Diagnostics.ReachableTerminalTs);
                    transpositionHits = SaturatingAdd(
                        transpositionHits,
                        ordered.Diagnostics.TranspositionHits);

                    foreach (var terminal in ordered.Constructions.OrderByDescending(terminal => terminal.ActualClearCount))
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        // The same gameplay path can be generated through more
                        // than one goal or as Planned/Early provenance. Its
                        // provenance-free key is checked before parity evaluation.
                        if (!evaluatedGameplayPathKeys.Add(terminal.GameplayPathKey))
                        {
                            continue;
                        }

                        var ranked = _parityEvaluator.Evaluate(
                            terminal,
                            request.KnownEventAxisColumn);
                        paths.Add(terminal.GameplayPathKey, ranked);
                        if (ranked.Parity.Certainty == ParityEvaluationCertainty.ExactAffine)
                        {
                            exactParityCandidates++;
                        }
                    }
                }

                if (!structural.IsComplete)
                {
                    stopReason = structural.StopReason switch
                    {
                        StructuralSearchStopReason.MemoryBudgetExceeded =>
                            SearchCompleteness.MemoryLimitReached,
                        StructuralSearchStopReason.StateBudgetExceeded or
                            StructuralSearchStopReason.ResultBudgetExceeded =>
                            SearchCompleteness.NodeLimitReached,
                        _ => throw new InvalidOperationException(
                            $"Unsupported structural stop reason {structural.StopReason}."),
                    };
                    diagnostic = $"Structural search stopped at {structural.StopReason}.";
                    goto Finished;
                }
            }
        }

    Finished:
        timer.Stop();
        var aggregation = new FirstMoveAggregator().Aggregate(paths.Values);
        var metrics = new SearchLayerMetrics(
            totalPieceCount,
            plans.Count,
            generatedGoals,
            GoalsPrunedByBounds: null,
            lineFillStates,
            roofStates,
            structuralCandidates,
            orderedCandidates,
            reachableTerminalTs,
            exactParityCandidates,
            aggregation.DistinctFirstMoveCount,
            transpositionHits,
            PeakFrontier: null,
            AllocatedBytes: Math.Max(0, GC.GetAllocatedBytesForCurrentThread() - allocatedStart),
            timer.Elapsed,
            Completed: stopReason is null) { Pruning = pruning };
        return new SearchLayerExploration(
            paths.Values
                .OrderBy(static path => path, TerminalPathPresentationComparer.Instance),
            metrics,
            stopReason,
            diagnostic);
    }

    private static long SaturatingAdd(long left, long right) =>
        left > long.MaxValue - right ? long.MaxValue : left + right;
}
