using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Structural;

internal static class Phase7Tests
{
    public static void Register(Action<string, Action> run)
    {
        run("quality uses the asymmetric even and odd acceptance sets", QualityAcceptanceSets);
        run("post-spin quality comes from an independent direct recount", DirectRecountIsAuthoritative);
        run("invalid unified evidence fails closed despite a possible recount", InvalidTransitionFailsClosed);
        run("event axis never falls back to the post-board leftmost axis", EventAxisDoesNotUsePostTieBreak);
        run("first-move aggregation keeps its best path and counts all paths", AggregatesByFirstMove);
        run("presentation metadata and continuation count cannot change parity rank", PresentationDoesNotChangeRank);
        run("five paths with one first move cannot certify Top 5", FivePathsAreNotFiveMoves);
        run("early terminal stable keys are deduplicated across layers", CrossLayerEarlyTerminalDeduplication);
        run("cross-layer duplicate is removed before unified parity evaluation", CrossLayerDeduplicatesBeforeParity);
        run("Balanced five certifies only after every shallower layer", BalancedFiveCertification);
        run("disabled tie-subset stop exhausts MaxTotalPieces one through seven", IterativeDeepeningOneThroughSeven);
        run("resource and cancellation results remain provisional", ResourceAndCancellation);
        run("linked timeout cancels an in-progress search stage", LinkedTimeoutCancellation);
        run("same-current fast path remains a separate SAME count", SameCurrentMetric);
        run("same-current fast path never reuses the pre-event target frame", SameCurrentDoesNotReuseCurrentFrame);
        run("structural budget ledger is shared across the whole request", RequestWideBudgetLedger);
        run("piece-flow NoReachableTargetT exits before board exploration", NoReachableTargetTPrepass);
        run("layer-boundary Top K uses only an admissible semantic upper bound", LayerBoundaryTopKCertification);
    }

    private static void QualityAcceptanceSets()
    {
        var classifier = new TerrainQualityClassifier();
        Equal(TerrainQuality.Balanced, classifier.Classify(CreateParity(evenResidue: 3, oddResidue: 1)));
        Equal(TerrainQuality.Balanced, classifier.Classify(CreateParity(evenResidue: 0, oddResidue: 0)));
        Equal(TerrainQuality.OneSideDisturbed, classifier.Classify(CreateParity(evenResidue: 2, oddResidue: 1)));
        Equal(TerrainQuality.OneSideDisturbed, classifier.Classify(CreateParity(evenResidue: 1, oddResidue: 3)));
        Equal(TerrainQuality.BothSidesDisturbed, classifier.Classify(CreateParity(evenResidue: 2, oddResidue: 2)));
    }

    private static void DirectRecountIsAuthoritative()
    {
        var after = CreateResolvedAfterBoard();
        var terminal = CreateConstruction(
            totalPieces: 1,
            firstId: 0,
            afterBoard: after,
            lowerBandAxis: 4);
        var engine = new RecordingTransitionEngine(request =>
            CreateTransitionResult(request, TransitionScopeStatus.OutOfScope));
        var ranked = new OrderedParityEvaluator(transitionEngine: engine).Evaluate(terminal);

        Equal(1, engine.Requests.Count);
        Equal(4, engine.Requests[0].ExpectedAxisColumn);
        Equal(new ParityFrame(4, 2), ranked.Parity.FrameResolution.Frame);
        NotNull(ranked.Parity.DirectParity);
        Equal(TerrainQuality.Balanced, ranked.Parity.Quality);
        Equal(ParityEvaluationCertainty.QualityConfirmed, ranked.Parity.Certainty);
        True(ranked.Rank.IsQualityConfirmed);
    }

    private static void InvalidTransitionFailsClosed()
    {
        var terminal = CreateConstruction(
            totalPieces: 1,
            firstId: 0,
            afterBoard: CreateResolvedAfterBoard(),
            lowerBandAxis: 4);
        var engine = new RecordingTransitionEngine(request =>
            CreateTransitionResult(request, TransitionScopeStatus.Invalid));
        var ranked = new OrderedParityEvaluator(transitionEngine: engine).Evaluate(terminal);

        Equal(1, engine.Requests.Count);
        NotNull(ranked.Parity.DirectParity);
        Equal(TerrainQuality.Unknown, ranked.Parity.Quality);
        Equal(ParityEvaluationCertainty.Unknown, ranked.Parity.Certainty);
        False(ranked.Rank.IsQualityConfirmed);
        Equal(TransitionScopeStatus.Invalid.ToString(), ranked.Parity.Diagnostic);

        var noFrame = CreateConstruction(
            totalPieces: 1,
            firstId: 0,
            afterBoard: new BoardSnapshot(),
            lowerBandAxis: null);
        var noFrameRanked = new OrderedParityEvaluator(transitionEngine: engine).Evaluate(noFrame);
        Equal(PostSpinFrameResolutionStatus.ReferenceRowUnavailable,
            noFrameRanked.Parity.FrameResolution.Status);
        Equal(TransitionScopeStatus.Invalid.ToString(), noFrameRanked.Parity.Diagnostic);
    }

    private static void EventAxisDoesNotUsePostTieBreak()
    {
        var after = new BoardSnapshot();
        var early = CreateConstruction(
            totalPieces: 1,
            firstId: 0,
            afterBoard: after,
            lowerBandAxis: 4,
            terminalKind: OrderedTerminalKind.EarlySetupTSpin);
        var engine = new RecordingTransitionEngine(request =>
            CreateTransitionResult(request, TransitionScopeStatus.OutOfScope));
        var ranked = new OrderedParityEvaluator(transitionEngine: engine).Evaluate(early);

        Equal(0, ranked.Parity.FrameResolution.SelectedAxisColumn);
        Equal(PostSpinFrameResolutionStatus.ReferenceRowUnavailable, ranked.Parity.FrameResolution.Status);
        Equal(null, engine.Requests.Single().ExpectedAxisColumn);
        Equal(TerrainQuality.Unknown, ranked.Parity.Quality);

        _ = new OrderedParityEvaluator(transitionEngine: engine).Evaluate(early, knownEventAxisColumn: 6);
        Equal(6, engine.Requests[1].ExpectedAxisColumn);
    }

    private static void AggregatesByFirstMove()
    {
        var lower = CreateRankedPath(
            totalPieces: 2,
            firstId: 3,
            terminalVariant: 0,
            TerrainQuality.OneSideDisturbed,
            equivalentPaths: 2,
            routeCount: 2);
        var best = CreateRankedPath(
            totalPieces: 2,
            firstId: 3,
            terminalVariant: 1,
            TerrainQuality.Balanced,
            equivalentPaths: 3,
            routeCount: 1);
        var result = new FirstMoveAggregator().Aggregate([lower, best]);

        Equal(1, result.DistinctFirstMoveCount);
        var aggregated = result.RankedFirstMoves.Single();
        Same(best, aggregated.BestPath);
        Equal(7L, aggregated.TotalPathCount);
        Equal(2, aggregated.TerminalCandidateCount);
    }

    private static void PresentationDoesNotChangeRank()
    {
        var manyPaths = CreateRankedPath(
            totalPieces: 2,
            firstId: 1,
            terminalVariant: 0,
            TerrainQuality.Balanced,
            equivalentPaths: 1_000,
            routeCount: 2,
            usesHold: true,
            inputCost: null);
        var fewPaths = CreateRankedPath(
            totalPieces: 2,
            firstId: 2,
            terminalVariant: 0,
            TerrainQuality.Balanced,
            equivalentPaths: 1,
            routeCount: 1,
            usesHold: false,
            inputCost: 99);

        Equal(0, ParityRankComparer.Instance.Compare(manyPaths.Rank, fewPaths.Rank));
        True(TerminalPathPresentationComparer.Instance.Compare(fewPaths, manyPaths) < 0);
        True(manyPaths.PathMultiplicity > fewPaths.PathMultiplicity);
        Equal(null, manyPaths.InputCost);
    }

    private static void FivePathsAreNotFiveMoves()
    {
        var sameFirst = Enumerable.Range(0, 5)
            .Select(terminal => CreateRankedPath(
                2,
                firstId: 0,
                terminal,
                TerrainQuality.Balanced))
            .ToArray();
        var flow = CreateCompleteFlow(maxTotalPieces: 3);
        var explorer = new RecordingLayerExplorer(layer => layer switch
        {
            1 => CompletedLayer(1, []),
            2 => CompletedLayer(2, sameFirst),
            _ => StoppedLayer(3, SearchCompleteness.NodeLimitReached),
        });
        var result = CreateSearch(flow, explorer).Search(CreateRequest(
            maxTotalPieces: 3,
            enableLayerBoundaryTopKCertification: false));

        Equal(SearchCompleteness.NodeLimitReached, result.Completeness);
        Equal(1, result.DistinctFirstMoveCount);
        Equal(5L, result.TotalTerminalPathCount);
        SequenceEqual([1, 2, 3], explorer.VisitedLayers);
    }

    private static void BalancedFiveCertification()
    {
        var layerOne = Enumerable.Range(0, 4)
            .Select(id => CreateRankedPath(1, id, 0, TerrainQuality.Balanced))
            .ToArray();
        var layerTwo =
            new[] { CreateRankedPath(2, 7, 0, TerrainQuality.Balanced) };
        var flow = CreateCompleteFlow(maxTotalPieces: 3);
        var explorer = new RecordingLayerExplorer(layer => layer switch
        {
            1 => CompletedLayer(1, layerOne),
            2 => CompletedLayer(2, layerTwo),
            _ => throw new InvalidOperationException("Certification did not stop at layer two."),
        });
        var result = CreateSearch(flow, explorer).Search(CreateRequest(
            maxTotalPieces: 3,
            enableLayerBoundaryTopKCertification: false));

        Equal(SearchCompleteness.CertifiedParityMax5, result.Completeness);
        Equal(5, result.TopCandidates.Count);
        Equal(5, result.TopCandidates.Select(static item => item.Key).Distinct().Count());
        SequenceEqual([1, 2], explorer.VisitedLayers);
        True(result.LayerMetrics.Single(metrics => metrics.TotalPieceCount == 1).Completed);
        False(result.TieSetFullyEnumerated);
    }

    private static void CrossLayerEarlyTerminalDeduplication()
    {
        var planned = CreateRankedPath(
            1,
            0,
            0,
            TerrainQuality.OneSideDisturbed,
            terminalKind: OrderedTerminalKind.PlannedGoal);
        var early = CreateRankedPath(
            1,
            0,
            0,
            TerrainQuality.OneSideDisturbed,
            terminalKind: OrderedTerminalKind.EarlySetupTSpin);
        False(planned.StableKey == early.StableKey);
        Equal(planned.GameplayPathKey, early.GameplayPathKey);
        var flow = CreateCompleteFlow(maxTotalPieces: 2);
        var explorer = new RecordingLayerExplorer(layer => CompletedLayer(
            layer,
            layer == 1 ? [planned] : [early]));
        var result = CreateSearch(flow, explorer).Search(CreateRequest(
            maxTotalPieces: 2,
            allowParityMaxTieSubsetStop: false));

        Equal(SearchCompleteness.CompleteAutoScope, result.Completeness);
        Equal(1, result.DistinctFirstMoveCount);
        Equal(1L, result.TotalTerminalPathCount);
        Equal(1, explorer.DistinctRegistryInstances.Count);
    }

    private static void CrossLayerDeduplicatesBeforeParity()
    {
        var ranked = CreateRankedPath(
            1,
            0,
            0,
            TerrainQuality.Balanced,
            terminalKind: OrderedTerminalKind.PlannedGoal);
        var early = CreateConstruction(
            1,
            0,
            new BoardSnapshot(),
            lowerBandAxis: null,
            terminalKind: OrderedTerminalKind.EarlySetupTSpin);
        False(ranked.StableKey == early.StableKey);
        Equal(ranked.GameplayPathKey, early.GameplayPathKey);
        var goalGenerator = new FixedGoalGenerator(ranked.Construction.PlannedGoal);
        var structuralSolver = new FixedStructuralSolver();
        var parity = new RecordingParityEvaluator(ranked);
        var plannedExplorer = new GoalDirectedSearchLayerExplorer(
            goalGenerator,
            structuralSolver,
            new FixedOrderedVerifier(ranked.Construction),
            parity);
        var earlyExplorer = new GoalDirectedSearchLayerExplorer(
            goalGenerator,
            structuralSolver,
            new FixedOrderedVerifier(early),
            parity);
        var request = CreateRequest(maxTotalPieces: 2);
        var registry = new HashSet<string>(StringComparer.Ordinal);
        var ledger = new SearchBudgetLedger(request.StructuralBudget);

        var first = plannedExplorer.Explore(
            request,
            1,
            [CreatePlan(1)],
            registry,
            ledger);
        var second = earlyExplorer.Explore(
            request,
            2,
            [CreatePlan(2)],
            registry,
            ledger);

        Equal(1, first.Paths.Count);
        Equal(0, second.Paths.Count);
        Equal(1, parity.EvaluationCount);
        Equal(1, registry.Count);
    }

    private static void IterativeDeepeningOneThroughSeven()
    {
        var flow = CreateCompleteFlow(maxTotalPieces: 7);
        var explorer = new RecordingLayerExplorer(layer => CompletedLayer(layer, []));
        var request = CreateRequest(
            maxTotalPieces: 7,
            allowParityMaxTieSubsetStop: false);
        var result = CreateSearch(flow, explorer).Search(request);

        Equal(SearchCompleteness.CompleteAutoScope, result.Completeness);
        SequenceEqual(Enumerable.Range(1, 7), explorer.VisitedLayers);
        Equal(7, result.LayerMetrics.Count);
        True(result.LayerMetrics.All(static metrics => metrics.Completed));
        True(result.TieSetFullyEnumerated);
        False(result.HasAdmissibleTopKFrontierBound);
    }

    private static void ResourceAndCancellation()
    {
        var flow = CreateCompleteFlow(maxTotalPieces: 1);
        var resourceExplorer = new RecordingLayerExplorer(_ =>
            StoppedLayer(1, SearchCompleteness.MemoryLimitReached));
        var resource = CreateSearch(flow, resourceExplorer).Search(CreateRequest(maxTotalPieces: 1));
        Equal(SearchCompleteness.MemoryLimitReached, resource.Completeness);
        True(resource.IsProvisional);
        False(resource.TieSetFullyEnumerated);

        using var source = new CancellationTokenSource();
        source.Cancel();
        var cancellationExplorer = new RecordingLayerExplorer(layer => CompletedLayer(layer, []));
        var cancelled = CreateSearch(flow, cancellationExplorer).Search(
            CreateRequest(maxTotalPieces: 1),
            source.Token);
        Equal(SearchCompleteness.CancelledByNewerContext, cancelled.Completeness);
        True(cancelled.IsProvisional);
        Equal(0, cancellationExplorer.VisitedLayers.Count);
    }

    private static void LinkedTimeoutCancellation()
    {
        var flow = CreateCompleteFlow(maxTotalPieces: 1);
        var explorer = new BlockingLayerExplorer();
        var result = CreateSearch(flow, explorer).Search(CreateRequest(
            maxTotalPieces: 1,
            timeLimit: TimeSpan.FromMilliseconds(20)));

        Equal(SearchCompleteness.TimeLimitReached, result.Completeness);
        True(result.IsProvisional);
    }

    private static void SameCurrentMetric()
    {
        var construction = CreateConstruction(
            1,
            0,
            new BoardSnapshot(),
            lowerBandAxis: null);
        var candidate = new TetrioParity.Search.Evaluation.SameCurrentTSpinCandidate(
            construction.TerminalPose,
            construction.Routes.Select(route =>
                new TetrioParity.Search.Evaluation.SameCurrentTSpinRoute(
                    route.FinalRotationEdge,
                    route.SpinRuleResult)),
            construction.Simulation,
            CreateTransitionResult(null, TransitionScopeStatus.DirectRecountOnly));
        var same = new TetrioParity.Search.Evaluation.SameCurrentTSpinSearchResult(
            [candidate],
            reachableStateCount: 1,
            groundedPoseCount: 1,
            rotationEndedPoseCount: 1);
        var flow = CreateCompleteFlow(maxTotalPieces: 1);
        var search = new GoalDirectedTSpinSearch(
            new FixedPieceFlowAnalyzer(flow),
            new RecordingLayerExplorer(layer => CompletedLayer(layer, [])),
            new FirstMoveAggregator(),
            new FixedCurrentTerrainEvaluator(),
            new FixedSameCurrentAnalyzer(same));
        var result = search.Search(CreateRequest(maxTotalPieces: 1));

        Equal(1, result.SameCurrentTSpinCount);
        Same(same, result.SameCurrentSearch);
    }

    private static void SameCurrentDoesNotReuseCurrentFrame()
    {
        var before = FillAllExcept(new BoardSnapshot(), 0, 4, 5, 6)
            .WithCell(3, 1, CellKind.Garbage)
            .WithCell(6, 1, CellKind.Garbage);
        var transition = new RecordingTransitionEngine(request =>
            CreateTransitionResult(request, TransitionScopeStatus.OutOfScope));
        var analyzer = new SameCurrentTSpinAnalyzer(
            new TetrioParity.Search.Evaluation.SameCurrentTSpinSearch(
                transitionEngine: transition));
        var request = new GoalDirectedSearchRequest(
            SearchBoard.FromBoardSnapshot(before),
            new PieceFlowInput(CellKind.T, []),
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            new TSpinSearchOptions(MaxTotalPieces: 1));
        var current = new DirectTerrainAssessment(
            new PostSpinFrameResolution(
                PostSpinFrameResolutionStatus.Resolved,
                4,
                0,
                new ParityFrame(4, 7),
                null),
            CreateParity(0, 0),
            TerrainQuality.Balanced);

        var result = analyzer.Analyze(request, current);

        True(result.Candidates.Count > 0);
        True(transition.Requests.Count > 0);
        True(transition.Requests.All(static item => item.TargetFrames.Count == 0));
    }

    private static void RequestWideBudgetLedger()
    {
        var ledger = new SearchBudgetLedger(new SearchBudget(
            MaxVisitedStates: 10,
            MaxResults: 3,
            MaxMemoEntries: 10));
        True(ledger.TryCreateRemainingBudget(out var initial));
        Equal(10L, initial.MaxVisitedStates);
        Equal(3, initial.MaxResults);

        ledger.Consume(CreateStructuralResult(lineStates: 4, roofStates: 2, resultCount: 1));
        True(ledger.TryCreateRemainingBudget(out var second));
        Equal(4L, second.MaxVisitedStates);
        Equal(2, second.MaxResults);

        ledger.Consume(CreateStructuralResult(lineStates: 3, roofStates: 1, resultCount: 2));
        False(ledger.TryCreateRemainingBudget(out _));
        Equal(10L, ledger.UsedStructuralStates);
        Equal(3L, ledger.UsedStructuralResults);
    }

    private static void NoReachableTargetTPrepass()
    {
        var flow = new PieceFlowAnalysis([], PieceFlowAnalysisStatus.NoReachableTargetT);
        var explorer = new RecordingLayerExplorer(_ =>
            throw new InvalidOperationException("Board exploration must not run."));
        var result = CreateSearch(flow, explorer).Search(CreateRequest(maxTotalPieces: 7));

        Equal(SearchCompleteness.NoReachableTargetT, result.Completeness);
        Equal(0, explorer.VisitedLayers.Count);
        Equal(0, result.TopCandidates.Count);
    }

    private static void LayerBoundaryTopKCertification()
    {
        var flow = CreateCompleteFlow(maxTotalPieces: 2);
        var balanced = Enumerable.Range(0, 5)
            .Select(id => CreateRankedPath(1, id, 0, TerrainQuality.Balanced))
            .ToArray();
        var balancedExplorer = new RecordingLayerExplorer(layer =>
            layer == 1
                ? CompletedLayer(1, balanced)
                : throw new InvalidOperationException("CertifiedTopK did not stop at the boundary."));
        var certified = CreateSearch(flow, balancedExplorer).Search(CreateRequest(maxTotalPieces: 2));
        Equal(SearchCompleteness.CertifiedTopK, certified.Completeness);
        Equal(
            new ParityRank(true, TerrainQuality.Balanced, 2),
            certified.FrontierUpperBound);
        True(certified.HasAdmissibleTopKFrontierBound);
        SequenceEqual([1], balancedExplorer.VisitedLayers);

        var disturbed = Enumerable.Range(0, 5)
            .Select(id => CreateRankedPath(1, id, 0, TerrainQuality.OneSideDisturbed))
            .ToArray();
        var disturbedExplorer = new RecordingLayerExplorer(layer =>
            layer == 1 ? CompletedLayer(1, disturbed) : CompletedLayer(2, []));
        var searched = CreateSearch(flow, disturbedExplorer).Search(CreateRequest(maxTotalPieces: 2));
        Equal(SearchCompleteness.CompleteAutoScope, searched.Completeness);
        False(searched.HasAdmissibleTopKFrontierBound);
        SequenceEqual([1, 2], disturbedExplorer.VisitedLayers);

        var incompleteExplorer = new RecordingLayerExplorer(_ =>
            new SearchLayerExploration(
                balanced,
                CreateMetrics(1, balanced, completed: false),
                SearchCompleteness.NodeLimitReached,
                "fixture stop"));
        var incomplete = CreateSearch(flow, incompleteExplorer).Search(CreateRequest(
            maxTotalPieces: 2,
            allowParityMaxTieSubsetStop: false));
        Equal(SearchCompleteness.NodeLimitReached, incomplete.Completeness);
        False(incomplete.HasAdmissibleTopKFrontierBound);

        var disabledExplorer = new RecordingLayerExplorer(layer =>
            layer == 1
                ? CompletedLayer(1, balanced)
                : throw new InvalidOperationException("ParityMax5 did not stop."));
        var disabled = CreateSearch(flow, disabledExplorer).Search(CreateRequest(
            maxTotalPieces: 2,
            enableLayerBoundaryTopKCertification: false));
        Equal(SearchCompleteness.CertifiedParityMax5, disabled.Completeness);
    }

    private static GoalDirectedTSpinSearch CreateSearch(
        PieceFlowAnalysis flow,
        IGoalDirectedSearchLayerExplorer explorer) =>
        new(
            new FixedPieceFlowAnalyzer(flow),
            explorer,
            new FirstMoveAggregator(),
            new FixedCurrentTerrainEvaluator());

    private static GoalDirectedSearchRequest CreateRequest(
        int maxTotalPieces,
        bool allowParityMaxTieSubsetStop = true,
        bool enableLayerBoundaryTopKCertification = true,
        TimeSpan? timeLimit = null) =>
        new(
            SearchBoard.Empty,
            new PieceFlowInput(CellKind.I, Enumerable.Repeat(CellKind.I, 8)),
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            new TSpinSearchOptions(MaxTotalPieces: maxTotalPieces),
            new TopKSearchOptions(
                AllowParityMaxTieSubsetStop: allowParityMaxTieSubsetStop,
                EnableLayerBoundaryTopKCertification: enableLayerBoundaryTopKCertification),
            new SearchBudget(),
            timeLimit: timeLimit);

    private static PieceFlowAnalysis CreateCompleteFlow(int maxTotalPieces) =>
        new(
            Enumerable.Range(1, maxTotalPieces).Select(CreatePlan),
            PieceFlowAnalysisStatus.Complete);

    private static PieceFlowPlan CreatePlan(int totalPieces)
    {
        var turns = Enumerable.Range(0, totalPieces)
            .Select(index => new PieceTurn(
                index,
                index == totalPieces - 1 ? CellKind.T : CellKind.I,
                PieceFlowHoldAction.None));
        return new PieceFlowPlan(turns, totalPieces - 1);
    }

    private static SearchLayerExploration CompletedLayer(
        int layer,
        IEnumerable<RankedTerminalPath> paths)
    {
        var copy = paths.ToArray();
        return new SearchLayerExploration(copy, CreateMetrics(layer, copy, completed: true));
    }

    private static SearchLayerExploration StoppedLayer(
        int layer,
        SearchCompleteness reason) =>
        new(
            [],
            CreateMetrics(layer, [], completed: false),
            reason,
            "fixture stop");

    private static SearchLayerMetrics CreateMetrics(
        int layer,
        IReadOnlyCollection<RankedTerminalPath> paths,
        bool completed) =>
        new(
            layer,
            PieceFlowPlans: 1,
            GeneratedGoals: 1,
            GoalsPrunedByBounds: null,
            LineFillStates: 0,
            RoofStates: 0,
            StructuralCandidates: paths.Count,
            OrderedCandidates: paths.Count,
            ReachableTerminalTs: paths.Count,
            ExactParityCandidates: paths.Count(path => path.Parity.IsQualityConfirmed),
            DistinctFirstMoves: paths.Select(static path => path.FirstMove).Distinct().Count(),
            TranspositionHits: 0,
            PeakFrontier: null,
            AllocatedBytes: 0,
            Elapsed: TimeSpan.Zero,
            Completed: completed);

    private static RankedTerminalPath CreateRankedPath(
        int totalPieces,
        int firstId,
        int terminalVariant,
        TerrainQuality quality,
        long equivalentPaths = 1,
        int routeCount = 1,
        bool usesHold = false,
        int? inputCost = null,
        OrderedTerminalKind terminalKind = OrderedTerminalKind.PlannedGoal)
    {
        var construction = CreateConstruction(
            totalPieces,
            firstId,
            new BoardSnapshot(),
            lowerBandAxis: null,
            terminalKind,
            terminalVariant,
            equivalentPaths,
            routeCount,
            usesHold);
        return new RankedTerminalPath(
            construction,
            CreateAssessment(quality),
            inputCost);
    }

    private static PostSpinParityAssessment CreateAssessment(TerrainQuality quality)
    {
        var known = quality != TerrainQuality.Unknown;
        var frame = new ParityFrame(4, 2);
        return new(
            CreateTransitionResult(null, TransitionScopeStatus.DirectRecountOnly),
            new PostSpinFrameResolution(
                PostSpinFrameResolutionStatus.Resolved,
                4,
                0,
                frame,
                null),
            known ? CreateParity(0, 0) : null,
            quality,
            known
                ? ParityEvaluationCertainty.QualityConfirmed
                : ParityEvaluationCertainty.Unknown,
            null);
    }

    private static VerifiedOrderedConstruction CreateConstruction(
        int totalPieces,
        int firstId,
        BoardSnapshot afterBoard,
        int? lowerBandAxis,
        OrderedTerminalKind terminalKind = OrderedTerminalKind.PlannedGoal,
        int terminalVariant = 0,
        long equivalentPaths = 1,
        int routeCount = 1,
        bool usesHold = false)
    {
        var terminalRotation = (RotationState)(terminalVariant % 4);
        var terminalX = 3 + (terminalVariant % 3);
        var terminal = TetrominoGeometry.CreatePose(
            CellKind.T,
            terminalRotation,
            terminalX,
            0);
        var steps = new List<OrderedPlacementStep>();
        if (totalPieces == 1)
        {
            terminalRotation = (RotationState)(firstId % 4);
            terminalX = firstId % 7;
            terminal = TetrominoGeometry.CreatePose(CellKind.T, terminalRotation, terminalX, 0);
        }
        else
        {
            var first = TetrominoGeometry.CreatePose(
                CellKind.O,
                (RotationState)(firstId % 4),
                firstId % 8,
                0);
            steps.Add(new OrderedPlacementStep(
                0,
                usesHold ? PieceFlowHoldAction.SwapKnownPiece : PieceFlowHoldAction.None,
                first,
                null));
            for (var index = 1; index < totalPieces - 1; index++)
            {
                steps.Add(new OrderedPlacementStep(
                    index,
                    PieceFlowHoldAction.None,
                    TetrominoGeometry.CreatePose(CellKind.I, RotationState.Spawn, 0, index),
                    null));
            }
        }

        if (totalPieces == 1)
        {
            steps.Add(new OrderedPlacementStep(
                0,
                usesHold ? PieceFlowHoldAction.SwapKnownPiece : PieceFlowHoldAction.None,
                terminal,
                null));
        }
        else
        {
            steps.Add(new OrderedPlacementStep(
                totalPieces - 1,
                PieceFlowHoldAction.None,
                terminal,
                null));
        }

        var plan = new PieceFlowPlan(
            steps.Select(step => new PieceTurn(
                step.TurnIndex,
                step.Pose.Piece,
                step.HoldAction)),
            totalPieces - 1);
        var goal = new TSpinGoal(
            new TSpinGoalCore(
                terminal,
                [0],
                SearchBitboard.Empty,
                SearchBitboard.Empty,
                SearchBitboard.Empty,
                SearchBitboard.Empty,
                SearchBitboard.Empty),
            new AutoConstructionEnvelope(0, 10, 0, 4),
            plan,
            minLineFillPieces: 0,
            lowerBandAxis);
        var routes = Enumerable.Range(0, routeCount)
            .Select(_ => CreateRoute(terminal))
            .ToArray();
        var simulation = new LockedPlacementSimulationResult(
            true,
            afterBoard,
            afterBoard,
            [0],
            null);
        return new VerifiedOrderedConstruction(
            terminalKind,
            goal,
            steps,
            SearchBoard.Empty,
            routes,
            simulation,
            equivalentPaths);
    }

    private static OrderedTSpinRoute CreateRoute(PlacementPoseEvidence pose)
    {
        var fromRotation = (RotationState)(((int)pose.Rotation + 3) % 4);
        var from = new ReachabilityPose(fromRotation, pose.OriginX, pose.OriginY);
        var to = new ReachabilityPose(pose.Rotation, pose.OriginX, pose.OriginY);
        var kick = new RotationKickEvidence(
            SrsKickProvider.TetrioSrsPlusProfileId,
            new RotationTransition(fromRotation, pose.Rotation),
            new RotationKickAttempt(KickOffset.Zero, 0, null));
        return new OrderedTSpinRoute(
            new RotationEndEdge(from, to, ReachabilityEdgeKind.RotateClockwise, kick),
            new TSpinRuleResult(
                TSpinClassification.Full,
                IsGrounded: true,
                IsImmobile: false,
                OccupiedCornerCount: 3,
                OccupiedFrontCornerCount: 2,
                UpgradedByKick: false,
                Diagnostic: null));
    }

    private static BoardSnapshot CreateResolvedAfterBoard()
    {
        var board = new BoardSnapshot();
        for (var x = 0; x < board.Width; x++)
        {
            if (x != 4)
            {
                board = board.WithCell(x, 0, CellKind.Garbage);
            }
        }

        return board;
    }

    private static BoardSnapshot FillAllExcept(
        BoardSnapshot source,
        int row,
        params int[] emptyColumns)
    {
        var empty = emptyColumns.ToHashSet();
        var result = source;
        for (var x = 0; x < result.Width; x++)
        {
            if (!empty.Contains(x))
            {
                result = result.WithCell(x, row, CellKind.Garbage);
            }
        }

        return result;
    }

    private static StructuralSearchResult CreateStructuralResult(
        long lineStates,
        long roofStates,
        int resultCount)
    {
        var constructions = Enumerable.Range(0, resultCount)
            .Select(_ => new StructuralConstruction([], SearchBoard.Empty));
        return new StructuralSearchResult(
            constructions,
            StructuralSearchStopReason.Complete,
            new StructuralSearchDiagnostics(
                lineStates,
                roofStates,
                TranspositionHits: 0,
                MemoEntries: 0,
                CanonicalPlacements: 0,
                LineFillPartials: 0,
                StructuralCandidates: resultCount,
                FullRowPrunes: 0,
                RelevancePrunes: 0));
    }

    private static ParityAnalysis CreateParity(int evenResidue, int oddResidue) =>
        new(
            AxisColumn: 4,
            AxisSurfaceHeight: 0,
            ReferenceRow: 2,
            new SideParity(
                BoardSide.Left,
                Width: 4,
                SkyCount: evenResidue,
                YellowCount: 0,
                Difference: evenResidue,
                Residue: evenResidue,
                (ParityType)evenResidue),
            new SideParity(
                BoardSide.Right,
                Width: 5,
                SkyCount: oddResidue,
                YellowCount: 0,
                Difference: oddResidue,
                Residue: oddResidue,
                (ParityType)oddResidue));

    private static TerrainTransitionResult CreateTransitionResult(
        TerrainTransitionRequest? request,
        TransitionScopeStatus status)
    {
        var targets = request?.TargetFrames.Select(frame =>
            new TargetTerrainTransition(
                frame,
                null,
                null,
                null,
                null,
                null,
                status,
                status.ToString())).ToArray() ?? [];
        return new TerrainTransitionResult(
            1,
            SpinClearDisplayKind.Single,
            null,
            null,
            null,
            null,
            null,
            null,
            null,
            targets,
            [0],
            status,
            status.ToString());
    }

    private static void Equal<T>(T expected, T actual)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException($"Expected {expected}; actual {actual}.");
        }
    }

    private static void True(bool value)
    {
        if (!value)
        {
            throw new InvalidOperationException("Expected true; actual false.");
        }
    }

    private static void False(bool value) => True(!value);

    private static void NotNull(object? value)
    {
        if (value is null)
        {
            throw new InvalidOperationException("Expected non-null.");
        }
    }

    private static void Same(object expected, object actual)
    {
        if (!ReferenceEquals(expected, actual))
        {
            throw new InvalidOperationException("Expected the same object instance.");
        }
    }

    private static void SequenceEqual<T>(IEnumerable<T> expected, IEnumerable<T> actual)
    {
        if (!expected.SequenceEqual(actual))
        {
            throw new InvalidOperationException(
                $"Expected [{string.Join(',', expected)}]; actual [{string.Join(',', actual)}].");
        }
    }

    private sealed class RecordingTransitionEngine(
        Func<TerrainTransitionRequest, TerrainTransitionResult> handler)
        : IUnifiedTerrainTransitionEngine
    {
        public List<TerrainTransitionRequest> Requests { get; } = [];

        public TerrainTransitionResult Analyze(TerrainTransitionRequest request)
        {
            Requests.Add(request);
            return handler(request);
        }
    }

    private sealed class FixedPieceFlowAnalyzer(PieceFlowAnalysis analysis) : IPieceFlowAnalyzer
    {
        public PieceFlowAnalysis Analyze(PieceFlowInput input, int maxTotalPieces) => analysis;
    }

    private sealed class RecordingLayerExplorer(
        Func<int, SearchLayerExploration> handler) : IGoalDirectedSearchLayerExplorer
    {
        public List<int> VisitedLayers { get; } = [];

        public HashSet<ISet<string>> DistinctRegistryInstances { get; } =
            new(ReferenceEqualityComparer.Instance);

        public SearchLayerExploration Explore(
            GoalDirectedSearchRequest request,
            int totalPieceCount,
            IReadOnlyList<PieceFlowPlan> plans,
            ISet<string> evaluatedGameplayPathKeys,
            SearchBudgetLedger budgetLedger,
            CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            VisitedLayers.Add(totalPieceCount);
            DistinctRegistryInstances.Add(evaluatedGameplayPathKeys);
            return handler(totalPieceCount);
        }
    }

    private sealed class BlockingLayerExplorer : IGoalDirectedSearchLayerExplorer
    {
        public SearchLayerExploration Explore(
            GoalDirectedSearchRequest request,
            int totalPieceCount,
            IReadOnlyList<PieceFlowPlan> plans,
            ISet<string> evaluatedGameplayPathKeys,
            SearchBudgetLedger budgetLedger,
            CancellationToken cancellationToken = default)
        {
            cancellationToken.WaitHandle.WaitOne(TimeSpan.FromSeconds(2));
            cancellationToken.ThrowIfCancellationRequested();
            throw new InvalidOperationException("Timeout did not cancel the layer.");
        }
    }

    private sealed class FixedCurrentTerrainEvaluator : IDirectTerrainEvaluator
    {
        public DirectTerrainAssessment Evaluate(BoardSnapshot board) =>
            new(
                new PostSpinFrameResolution(
                    PostSpinFrameResolutionStatus.ReferenceRowUnavailable,
                    0,
                    0,
                    null,
                    null),
                null,
                TerrainQuality.Unknown);
    }

    private sealed class FixedSameCurrentAnalyzer(
        TetrioParity.Search.Evaluation.SameCurrentTSpinSearchResult result)
        : ISameCurrentTSpinAnalyzer
    {
        public TetrioParity.Search.Evaluation.SameCurrentTSpinSearchResult Analyze(
            GoalDirectedSearchRequest request,
            DirectTerrainAssessment currentTerrain,
            CancellationToken cancellationToken = default) => result;
    }

    private sealed class FixedGoalGenerator(TSpinGoal goal) : ITerminalTGoalGenerator
    {
        public IEnumerable<TSpinGoal> Generate(
            SearchBoard board,
            PieceFlowPlan plan,
            MovementRuleProfile movementRules,
            SpinRuleProfile spinRules) => [goal];
    }

    private sealed class FixedStructuralSolver : IStructuralExactSolver
    {
        public StructuralSearchResult Solve(
            StructuralSearchRequest request,
            CancellationToken cancellationToken = default) =>
            CreateStructuralResult(lineStates: 1, roofStates: 0, resultCount: 1);
    }

    private sealed class FixedOrderedVerifier(VerifiedOrderedConstruction terminal)
        : IOrderedConstructionVerifier
    {
        public OrderedConstructionResult Verify(
            SearchBoard initialBoard,
            TSpinGoal goal,
            IReadOnlyList<PlacedPieceTemplate> selectedPlacements,
            PieceFlowPlan pieceFlowPlan,
            MovementRuleProfile movementRules,
            SpinRuleProfile spinRules,
            CancellationToken cancellationToken = default) =>
            new(
                [terminal],
                new OrderedVerificationDiagnostics(
                    VisitedStates: 1,
                    TranspositionHits: 0,
                    ReachabilityEnumerations: 1,
                    ReachabilityCacheHits: 0,
                    PlacementAttempts: 1,
                    UnreachablePlacementPrunes: 0,
                    IntermediateLineClearPrunes: 0,
                    TerminalPoseChecks: 1,
                    ReachableTerminalTs: 1,
                    EarlyTerminalCandidates: 0,
                    RelevanceChecks: 0,
                    RelevancePrunes: 0));
    }

    private sealed class RecordingParityEvaluator(RankedTerminalPath ranked)
        : IOrderedParityEvaluator
    {
        public int EvaluationCount { get; private set; }

        public RankedTerminalPath Evaluate(
            VerifiedOrderedConstruction construction,
            int? knownEventAxisColumn = null,
            int? inputCost = null)
        {
            EvaluationCount++;
            return ranked;
        }
    }
}
