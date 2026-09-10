using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

internal static class Phase7Tests
{
    public static void Register(Action<string, Action> run)
    {
        run("quality uses the asymmetric even and odd acceptance sets", QualityAcceptanceSets);
        run("CLEAR rank compares clears before terrain quality and piece count", ClearCountRank);
        run("sole CLEAR ranking selects the best terminal for each first move", ClearOnlyRank);
        run("Full outranks Mini at equal clear count before piece count", MiniClearRank);
        run("post-spin holes follow SFinder one-row shadow semantics", SfinderHoleCount);
        run("holes precede quality and clears but never certainty", HoleRankAndCertification);
        run("post-spin quality comes from an independent direct recount", DirectRecountIsAuthoritative);
        run("reported one-move TSD retains proven event quality without a next-TSD frame", ReportedTsdQuality);
        run("invalid unified evidence fails closed despite a possible recount", InvalidTransitionFailsClosed);
        run("event axis never falls back to the post-board leftmost axis", EventAxisDoesNotUsePostTieBreak);
        run("first-move aggregation keeps its best path and counts all paths", AggregatesByFirstMove);
        run("presentation metadata and continuation count cannot change parity rank", PresentationDoesNotChangeRank);
        run("equal-quality moves prefer down then either side then up", OrientationTiePreference);
        run("five paths with one first move cannot certify Top 5", FivePathsAreNotFiveMoves);
        run("early terminal stable keys are deduplicated across layers", CrossLayerEarlyTerminalDeduplication);
        run("cross-layer duplicate is removed before unified parity evaluation", CrossLayerDeduplicatesBeforeParity);
        run("Balanced five certifies only after every shallower layer", BalancedFiveCertification);
        run("disabled tie-subset stop exhausts MaxTotalPieces one through seven", IterativeDeepeningOneThroughSeven);
        run("resource and cancellation results remain provisional", ResourceAndCancellation);
        run("linked timeout cancels an in-progress search stage", LinkedTimeoutCancellation);
        run("immediate exploration is charged to the same request time budget", ImmediateTimeBudget);
        run("same-current fast path remains a separate SAME count", SameCurrentMetric);
        run("immediate T spins bypass construction limits and survive unknown suffix/HOLD", ImmediateTSpinsBypassConstruction);
        run("a known held T can fire without knowing CURRENT or NEXT", ImmediateHeldT);
        run("same-current fast path never reuses the pre-event target frame", SameCurrentDoesNotReuseCurrentFrame);
        run("structural budget ledger is shared across the whole request", RequestWideBudgetLedger);
        run("piece-flow NoReachableTargetT exits before board exploration", NoReachableTargetTPrepass);
        run("layer-boundary Top K uses only an admissible semantic upper bound", LayerBoundaryTopKCertification);
        run("layer-boundary best certificate requires strict semantic dominance", LayerBoundaryBestCertification);
        run("real Balanced single still checks deeper layers for more clears", RealCurrentTBalancedOneMoveStopsEarly);
        run("logged max-three search retains SAME while bounding structural work", LoggedMaxThreeRetainsSameCandidate);
        run("request reachability cache is bounded and avoids duplicate BFS calls", RequestReachabilityCacheCallCount);
        run("default top-level search shares SAME and layer-one BFS once per request", DefaultTopLevelSharesSameAndLayerOneReachability);
        run("different custom reachability implementations never share results", CustomReachabilityImplementationsAreIsolated);
    }

    private static void SfinderHoleCount()
    {
        Equal(0, PostSpinHoleCounter.Count(new BoardSnapshot()));
        Equal(0, PostSpinHoleCounter.Count(BoardSnapshot.FromBottomRows("##########")));
        Equal(1, PostSpinHoleCounter.Count(BoardSnapshot.FromBottomRows("..........", "..........", "...T......")));
        Equal(3, PostSpinHoleCounter.Count(BoardSnapshot.FromBottomRows("..........", "...TTT....")));
        Equal(2, PostSpinHoleCounter.Count(BoardSnapshot.FromBottomRows("..........", "...T......", "..........", "...T......")));
        // An independent whole-board bit shift mirrors the upstream field operation.
        var random = new Random(5081);
        for (var sample = 0; sample < 200; sample++)
        {
            var board = new BoardSnapshot();
            var bits = System.Numerics.BigInteger.Zero;
            for (var y = 0; y < board.Height; y++)
            for (var x = 0; x < board.Width; x++)
                if (random.Next(4) == 0)
                {
                    board = board.WithCell(x, y, CellKind.Garbage);
                    bits |= System.Numerics.BigInteger.One << (y * board.Width + x);
                }
            var shadow = (bits >> board.Width) & ~bits;
            var expected = shadow.ToByteArray(isUnsigned: true).Sum(value => System.Numerics.BitOperations.PopCount((uint)value));
            Equal(expected, PostSpinHoleCounter.Count(board));
        }
    }

    private static void HoleRankAndCertification()
    {
        var withHole = CreateRankedPath(1, 0, 0, TerrainQuality.Balanced, lineClearCount: 3,
            afterBoard: BoardSnapshot.FromBottomRows("..........", "...T......"));
        var withoutHole = CreateRankedPath(2, 1, 0, TerrainQuality.OneSideDisturbed, lineClearCount: 1);
        var uncertain = CreateRankedPath(1, 2, 0, TerrainQuality.Unknown);
        Equal(1, withHole.Rank.PostSpinHoleCount);
        Equal(0, withoutHole.Rank.PostSpinHoleCount);
        var ordered = new FirstMoveAggregator().Aggregate([withHole, uncertain, withoutHole]);
        SequenceEqual(new[] { withoutHole, withHole, uncertain }, ordered.RankedFirstMoves.Select(move => move.BestPath));
        var explorer = new RecordingLayerExplorer(layer => layer == 1
            ? CompletedLayer(1, [withHole]) : CompletedLayer(2, [withoutHole]));
        var result = CreateSearch(CreateCompleteFlow(2), explorer).Search(CreateRequest(maxTotalPieces: 2));
        SequenceEqual(new[] { 1, 2 }, explorer.VisitedLayers);
        Equal(withoutHole.FirstMove, result.TopCandidates[0].Key);
        var five = Enumerable.Range(0, 5).Select(id => CreateRankedPath(1, id, 0,
            TerrainQuality.Balanced, lineClearCount: 3,
            afterBoard: BoardSnapshot.FromBottomRows("..........", "...T......"))).ToArray();
        var fiveExplorer = new RecordingLayerExplorer(layer => CompletedLayer(layer, layer == 1 ? five : []));
        _ = CreateSearch(CreateCompleteFlow(2), fiveExplorer).Search(CreateRequest(maxTotalPieces: 2));
        SequenceEqual(new[] { 1, 2 }, fiveExplorer.VisitedLayers);
        var spinOrder = new[] { new ParityRank(true, TerrainQuality.Balanced, 7, 3),
            new ParityRank(true, TerrainQuality.Balanced, 5, 2), new ParityRank(true, TerrainQuality.Balanced, 3, 1),
            new ParityRank(true, TerrainQuality.Balanced, 1, 1, IsMini: true) };
        SequenceEqual(spinOrder, spinOrder.Reverse().OrderBy(rank => rank, LineClearFirstParityRankComparer.Instance));
    }

    private static void MiniClearRank()
    {
        var miniSingle = new ParityRank(true, TerrainQuality.Balanced, 1, 1, IsMini: true);
        var fullSingle = new ParityRank(true, TerrainQuality.Balanced, 3, 1);
        var miniDouble = new ParityRank(true, TerrainQuality.Balanced, 2, 2, IsMini: true);
        True(LineClearFirstParityRankComparer.Instance.Compare(fullSingle, miniSingle) < 0);
        True(LineClearFirstParityRankComparer.Instance.Compare(miniDouble, fullSingle) < 0);
        True(LineClearFirstParityRankComparer.Instance.Compare(miniSingle,
            new ParityRank(false, TerrainQuality.Unknown, 1, 3)) < 0);
    }

    private static void ClearOnlyRank()
    {
        var balancedSingle = CreateRankedPath(
            1, 0, 0, TerrainQuality.Balanced, lineClearCount: 1);
        var disturbedTriple = CreateRankedPath(
            1, 1, 0, TerrainQuality.OneSideDisturbed, lineClearCount: 3);

        var ranked = new FirstMoveAggregator().Aggregate([balancedSingle, disturbedTriple]);
        Equal(disturbedTriple.FirstMove, ranked.RankedFirstMoves[0].Key);
        True(LineClearFirstParityRankComparer.Instance.Compare(disturbedTriple.Rank, balancedSingle.Rank) < 0);

        // Selecting one representative per move must use CLEAR before quality too.
        var sameFirstSingle = CreateRankedPath(
            2, 4, 0, TerrainQuality.Balanced, lineClearCount: 1);
        var sameFirstClear = CreateRankedPath(
            2, 4, 1, TerrainQuality.OneSideDisturbed, lineClearCount: 3);
        var competitor = CreateRankedPath(
            2, 5, 0, TerrainQuality.Balanced, lineClearCount: 2);
        var explorer = new RecordingLayerExplorer(layer => CompletedLayer(layer,
            layer == 2 ? [sameFirstSingle, sameFirstClear, competitor] : []));
        var result = CreateSearch(CreateCompleteFlow(2), explorer).Search(CreateRequest(
            maxTotalPieces: 2,
            allowParityMaxTieSubsetStop: false,
            enableLayerBoundaryTopKCertification: false));

        Equal(sameFirstSingle.FirstMove, result.TopCandidates[0].Key);
        Same(sameFirstClear, result.TopCandidates[0].BestPath);
        Same(sameFirstClear, result.AllFirstMoves[0].BestPath);

        // A balanced shallow single cannot certify away a later disturbed triple.
        var deeperTriple = CreateRankedPath(2, 1, 0, TerrainQuality.OneSideDisturbed, lineClearCount: 3);
        var deeperExplorer = new RecordingLayerExplorer(layer => CompletedLayer(layer,
            layer == 1 ? [balancedSingle] : [deeperTriple]));
        var deeperResult = CreateSearch(CreateCompleteFlow(2), deeperExplorer).Search(CreateRequest(maxTotalPieces: 2));
        SequenceEqual(new[] { 1, 2 }, deeperExplorer.VisitedLayers);
        Same(deeperTriple, deeperResult.TopCandidates[0].BestPath);
    }

    private static void ClearCountRank()
    {
        var single = CreateRankedPath(1, 0, 0, TerrainQuality.Balanced, lineClearCount: 1);
        var triple = CreateRankedPath(3, 1, 0, TerrainQuality.Balanced, lineClearCount: 3);
        var doubleFast = CreateRankedPath(1, 2, 0, TerrainQuality.Balanced, lineClearCount: 2);
        var doubleSlow = CreateRankedPath(2, 3, 0, TerrainQuality.Balanced, lineClearCount: 2);
        var worseTriple = CreateRankedPath(1, 4, 0, TerrainQuality.OneSideDisturbed, lineClearCount: 3);
        var unknownTriple = CreateRankedPath(1, 5, 0, TerrainQuality.Unknown, lineClearCount: 3);
        var ranked = new FirstMoveAggregator().Aggregate([single, unknownTriple, doubleSlow, worseTriple, triple, doubleFast]);
        SequenceEqual(new[] { triple, worseTriple, doubleFast, doubleSlow, single, unknownTriple },
            ranked.RankedFirstMoves.Select(item => item.BestPath));

        var explorer = new RecordingLayerExplorer(layer => layer == 1
            ? CompletedLayer(1, [single]) : CompletedLayer(2, [CreateRankedPath(2, 1, 0, TerrainQuality.Balanced, lineClearCount: 3)]));
        var result = CreateSearch(CreateCompleteFlow(2), explorer).Search(CreateRequest(maxTotalPieces: 2));
        SequenceEqual(new[] { 1, 2 }, explorer.VisitedLayers);
        Equal(3, result.TopCandidates[0].Rank.LineClearCount);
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

    private static void ImmediateTimeBudget()
    {
        var explorer = new RecordingLayerExplorer(_ => throw new InvalidOperationException("Expired budget entered a construction layer."));
        var search = new GoalDirectedTSpinSearch(layerExplorer: explorer);
        var result = search.Search(new GoalDirectedSearchRequest(
            SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows("OOLIIII.JJ", "OOLLLZ...J", ".....ZZ..J", "......Z...")),
            new PieceFlowInput(CellKind.T, [CellKind.O, CellKind.I]), MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 2),
            knownEventAxisColumn: 7, timeLimit: TimeSpan.FromTicks(1)));
        Equal(SearchCompleteness.TimeLimitReached, result.Completeness);
        True(result.TopCandidates.Any(move => move.BestPath.Construction.ActualClearCount == 2));
        Equal(0, explorer.VisitedLayers.Count);
    }

    private static void ReportedTsdQuality()
    {
        // User screenshot: five locked pieces; moving S and its outline ghost are excluded.
        var board = BoardSnapshot.FromBottomRows("OOLIIII.JJ", "OOLLLZ...J", ".....ZZ..J", "......Z...");
        foreach (var useHold in new[] { false, true })
        {
            var flow = useHold
                ? new PieceFlowInput(CellKind.S, [CellKind.T, CellKind.O, CellKind.S, CellKind.L, CellKind.J], HoldKnowledge.KnownPiece, CellKind.T)
                : new PieceFlowInput(CellKind.T, [CellKind.O, CellKind.S, CellKind.L, CellKind.J]);
            var result = new GoalDirectedTSpinSearch().Search(new GoalDirectedSearchRequest(
                SearchBoard.FromBoardSnapshot(board), flow, MovementRuleProfile.TetrioSrsPlus,
                SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 1), knownEventAxisColumn: 7));
            var candidate = result.TopCandidates.Single(move => move.BestPath.Construction.ActualClearCount == 2);
            var path = candidate.BestPath;
            var ordinaryFrame = new PostSpinFrameResolver().Resolve(path.Construction.Simulation.AfterBoard!);
            Equal(0, ordinaryFrame.SelectedAxisColumn);
            False(ordinaryFrame.IsResolved);
            Equal(useHold, candidate.Key.UsesHoldBeforePlacement);
            Equal(new ParityFrame(7, 0), path.Parity.Transition.EventFrame);
            Equal(new ParityFrame(7, 0), path.Parity.FrameResolution.Frame);
            Equal(ParityEvaluationCertainty.ExactAffine, path.Parity.Certainty);
            Equal(TerrainQuality.OneSideDisturbed, path.Rank.Quality);
            var expected = new CheckerboardParityAnalyzer().Analyze(path.Construction.Simulation.AfterBoard!, new ParityFrame(7, 0));
            Equal(expected.Left.Difference, path.Parity.DirectParity!.Left.Difference);
            Equal(expected.Right.Difference, path.Parity.DirectParity.Right.Difference);
        }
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

        Equal(0, LineClearFirstParityRankComparer.Instance.Compare(manyPaths.Rank, fewPaths.Rank));
        True(TerminalPathPresentationComparer.Instance.Compare(fewPaths, manyPaths) < 0);
        True(manyPaths.PathMultiplicity > fewPaths.PathMultiplicity);
        Equal(null, manyPaths.InputCost);
    }

    private static void OrientationTiePreference()
    {
        var paths = Enumerable.Range(0, 4)
            .Select(rotation => CreateRankedPath(1, rotation, 0, TerrainQuality.Balanced,
                inputCost: rotation == 2 ? 100 : 0)).ToArray();
        foreach (var order in new[] { paths, paths.Reverse().ToArray(), new[] { paths[3], paths[0], paths[2], paths[1] } })
        {
            var ranked = new FirstMoveAggregator().Aggregate(order).RankedFirstMoves;
            Equal(RotationState.Reverse, ranked[0].Key.Rotation);
            Equal(RotationState.Spawn, ranked[3].Key.Rotation);
            True(ranked.Skip(1).Take(2).All(item => item.Key.Rotation is RotationState.Left or RotationState.Right));
            True(ranked.All(item => LineClearFirstParityRankComparer.Instance.Compare(item.Rank, ranked[0].Rank) == 0));
        }

        var worseDown = CreateRankedPath(1, 2, 0, TerrainQuality.OneSideDisturbed);
        var extraPieceDown = CreateRankedPath(2, 2, 0, TerrainQuality.Balanced);
        foreach (var lower in new[] { worseDown, extraPieceDown })
        {
            Same(paths[0], new FirstMoveAggregator().Aggregate([lower, paths[0]])
                .RankedFirstMoves[0].BestPath);
        }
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
            .Select(id => CreateRankedPath(1, id, 0, TerrainQuality.Balanced, lineClearCount: 3))
            .ToArray();
        var layerTwo =
            new[] { CreateRankedPath(2, 7, 0, TerrainQuality.Balanced, lineClearCount: 3) };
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
        True(result.IsBestCertified);
        False(result.IsTopFiveCertified);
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
        True(result.IsBestCertified);
        True(result.IsTopFiveCertified);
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
        False(result.IsBestCertified);
        False(result.IsTopFiveCertified);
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
        var result = search.Search(new GoalDirectedSearchRequest(SearchBoard.Empty,
            new PieceFlowInput(CellKind.T, []), MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins, new TSpinSearchOptions(MaxTotalPieces: 1)));

        Equal(1, result.SameCurrentTSpinCount);
        Same(same, result.SameCurrentSearch);
    }

    private static void ImmediateTSpinsBypassConstruction()
    {
        var board = CreateLoggedCurrentTBoard();
        foreach (var maximum in new[] { 1, 7 })
        {
            var request = new GoalDirectedSearchRequest(board,
                new PieceFlowInput(CellKind.T, [], maximum == 1 ? HoldKnowledge.KnownEmpty : HoldKnowledge.Unknown),
                MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus,
                new TSpinSearchOptions(MaxTotalPieces: maximum),
                structuralBudget: new SearchBudget(MaxVisitedStates: 1, MaxResults: 1, MaxMemoEntries: 1),
                timeLimit: TimeSpan.FromTicks(1));
            var result = new GoalDirectedTSpinSearch().Search(request);
            Equal(1, result.SameCurrentTSpinCount);
            True(result.TopCandidates.Count > 0);
            True(result.TopCandidates.All(candidate => candidate.BestPath.Construction.ActualTotalPieceCount == 1));
            True(result.LayerMetrics.All(layer => layer.TotalPieceCount != 1 ||
                layer.LineFillStates + layer.RoofStates == 0));
            False(result.TopCandidates[0].Key.UsesHoldBeforePlacement);
        }
        var complete = new GoalDirectedTSpinSearch().Search(new GoalDirectedSearchRequest(board,
            new PieceFlowInput(CellKind.T, [], HoldKnowledge.Unknown, heldPiece: null, holdAvailable: false), MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 1),
            structuralBudget: new SearchBudget(MaxVisitedStates: 1, MaxResults: 1, MaxMemoEntries: 1)));
        Equal(SearchCompleteness.CompleteAutoScope, complete.Completeness);
        Equal(PieceFlowAnalysisStatus.Complete, complete.PieceFlowAnalysis!.Status);
        False(complete.PieceFlowAnalysis.IncompleteReasons.Contains(PieceFlowCompleteness.UnknownHold));
        Equal(0L, complete.LayerMetrics[0].LineFillStates + complete.LayerMetrics[0].RoofStates);
    }

    private static void ImmediateHeldT()
    {
        foreach (var current in new CellKind?[] { CellKind.I, null })
        {
            var request = new GoalDirectedSearchRequest(CreateLoggedCurrentTBoard(),
                new PieceFlowInput(current, [], HoldKnowledge.KnownPiece, CellKind.T),
                MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus,
                new TSpinSearchOptions(MaxTotalPieces: 1));
            var result = new GoalDirectedTSpinSearch().Search(request);
            Equal(0, result.SameCurrentTSpinCount);
            True(result.TopCandidates.Count > 0);
            True(result.TopCandidates.All(candidate => candidate.Key.UsesHoldBeforePlacement && candidate.Key.Piece == CellKind.T));
        }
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

    private static void RealCurrentTBalancedOneMoveStopsEarly()
    {
        var request = CreateLoggedCurrentTRequest(
            CreateLoggedCurrentTBoard().WithCell(6, 2));
        var result = new GoalDirectedTSpinSearch(layerExplorer: new GoalDirectedSearchLayerExplorer()).Search(request);

        Equal(1, result.SameCurrentTSpinCount);
        Equal(1, result.TopCandidates.Count);
        True(result.TopCandidates[0].Rank.IsQualityConfirmed);
        Equal(TerrainQuality.Balanced, result.TopCandidates[0].Rank.Quality);
        Equal(SearchCompleteness.CompleteAutoScope, result.Completeness);
        Equal(3, result.LayerMetrics.Count);
        True(result.LayerMetrics[0].Completed);
        Equal(null, result.FrontierUpperBound);
        False(result.IsProvisional);
        True(result.TieSetFullyEnumerated);
        True(result.IsBestCertified);
        True(result.IsTopFiveCertified);
        // Full legal N2 includes additional first moves. Five displayed results
        // cannot certify the still-unfinished cursor under the same 1,500-state cap.
        var expanded = new GoalDirectedTSpinSearch().Search(request);
        Equal(5, expanded.TopCandidates.Count);
        True(expanded.TwoPiece is { IsComplete: false, EmittedCandidates: > 0 });
        Equal(SearchCompleteness.NodeLimitReached, expanded.Completeness);
        True(expanded.IsProvisional);
        False(expanded.IsBestCertified);
        False(expanded.IsTopFiveCertified);
    }

    private static void LoggedMaxThreeRetainsSameCandidate()
    {
        // Preserve the original structural-budget characterization on the legacy
        // layer seam; default N2 now uses its independent finite movement scope.
        var result = new GoalDirectedTSpinSearch(layerExplorer: new GoalDirectedSearchLayerExplorer()).Search(
            CreateLoggedCurrentTRequest(CreateLoggedCurrentTBoard()));

        Equal(1, result.SameCurrentTSpinCount);
        Equal(1, result.TopCandidates.Count);
        Equal(TerrainQuality.OneSideDisturbed, result.TopCandidates[0].Rank.Quality);
        // Kick-dependent roofs now belong to the structural scope, so the
        // original 40-result budget again stops before exhausting that scope.
        Equal(SearchCompleteness.NodeLimitReached, result.Completeness);
        Equal(3, result.LayerMetrics.Count);
        True(result.LayerMetrics.Take(2).All(static layer => layer.Completed));
        Equal(40L, result.LayerMetrics.Sum(static layer => layer.StructuralCandidates));
        True(result.LayerMetrics.Sum(static layer =>
            layer.LineFillStates + layer.RoofStates) < 1_000);
    }

    private static void RequestReachabilityCacheCallCount()
    {
        var reachability = new CountingSearchReachability(
            new EmptySearchReachability());
        var cache = new SearchReachabilityCache(capacity: 2);
        var firstBoard = SearchBoard.Empty;
        var secondBoard = SearchBoard.Empty.WithCell(0, 0);
        var overflowBoard = SearchBoard.Empty.WithCell(1, 0);

        var first = cache.GetOrEnumerate(
            firstBoard,
            CellKind.T,
            MovementRuleProfile.TetrioSrsPlus,
            reachability,
            CancellationToken.None,
            out var firstHit);
        var repeated = cache.GetOrEnumerate(
            firstBoard,
            CellKind.T,
            MovementRuleProfile.TetrioSrsPlus,
            reachability,
            CancellationToken.None,
            out var repeatedHit);
        cache.GetOrEnumerate(
            secondBoard,
            CellKind.T,
            MovementRuleProfile.TetrioSrsPlus,
            reachability,
            CancellationToken.None,
            out var secondHit);
        cache.GetOrEnumerate(
            overflowBoard,
            CellKind.T,
            MovementRuleProfile.TetrioSrsPlus,
            reachability,
            CancellationToken.None,
            out var overflowFirstHit);
        cache.GetOrEnumerate(
            overflowBoard,
            CellKind.T,
            MovementRuleProfile.TetrioSrsPlus,
            reachability,
            CancellationToken.None,
            out var overflowRepeatedHit);

        False(firstHit);
        True(repeatedHit);
        Same(first, repeated);
        False(secondHit);
        False(overflowFirstHit);
        False(overflowRepeatedHit);
        Equal(1, reachability.GetCallCount(firstBoard, CellKind.T));
        Equal(1, reachability.GetCallCount(secondBoard, CellKind.T));
        Equal(2, reachability.GetCallCount(overflowBoard, CellKind.T));
        Equal(4, reachability.TotalCalls);

        using var cancellation = new CancellationTokenSource();
        cancellation.Cancel();
        Throws<OperationCanceledException>(() => cache.GetOrEnumerate(
            firstBoard,
            CellKind.T,
            MovementRuleProfile.TetrioSrsPlus,
            reachability,
            cancellation.Token,
            out _));
        Equal(4, reachability.TotalCalls);
    }

    private static void CustomReachabilityImplementationsAreIsolated()
    {
        var sameReachability = new EmptySearchReachability();
        var layerReachability = new CountingSearchReachability(
            new SearchBoardReachableLockEnumerator());
        var sameAnalyzer = new SameCurrentTSpinAnalyzer(
            new SameCurrentTSpinSearch(reachability: sameReachability));
        var layerExplorer = new GoalDirectedSearchLayerExplorer(
            orderedVerifier: new OrderedConstructionVerifier(
                reachability: layerReachability));
        False(sameAnalyzer.UsesDefaultReachability);
        False(layerExplorer.UsesDefaultReachability);

        // Limit this cache-identity test to N1. Deeper strict goals can now
        // legitimately revisit this board after retaining necessary kick roofs.
        var request = CreateLoggedCurrentTRequest(
            CreateLoggedCurrentTBoard().WithCell(6, 2), maxTotalPieces: 1);
        var result = new GoalDirectedTSpinSearch(
                layerExplorer: layerExplorer,
                sameCurrentAnalyzer: sameAnalyzer)
            .Search(request);

        Equal(0, result.SameCurrentTSpinCount);
        True(result.TopCandidates.Count > 0);
        Equal(TerrainQuality.Balanced, result.TopCandidates[0].Rank.Quality);
        Equal(
            1,
            layerReachability.GetCallCount(
                request.InitialBoard,
                CellKind.T));
    }

    private static void DefaultTopLevelSharesSameAndLayerOneReachability()
    {
        True(new SameCurrentTSpinAnalyzer().UsesDefaultReachability);
        True(new GoalDirectedSearchLayerExplorer().UsesDefaultReachability);
        var reachability = new CountingSearchReachability(
            new SearchBoardReachableLockEnumerator());
        var search = new GoalDirectedTSpinSearch(reachability);
        var request = CreateLoggedCurrentTRequest(
            CreateLoggedCurrentTBoard().WithCell(6, 2));

        var first = search.Search(request);
        Equal(SearchCompleteness.CompleteAutoScope, first.Completeness);
        Equal(1, first.SameCurrentTSpinCount);
        Equal(1, first.TopCandidates.Count);
        Equal(
            1,
            reachability.GetCallCount(
                request.InitialBoard,
                CellKind.T));

        var repeated = search.Search(request);
        Equal(SearchCompleteness.CompleteAutoScope, repeated.Completeness);
        SequenceEqual(
            first.TopCandidates.Select(static candidate => candidate.Key),
            repeated.TopCandidates.Select(static candidate => candidate.Key));
        Equal(
            2,
            reachability.GetCallCount(
                request.InitialBoard,
                CellKind.T));
    }

    private static GoalDirectedSearchRequest CreateLoggedCurrentTRequest(SearchBoard board, int maxTotalPieces = 3) =>
        new(
            board,
            new PieceFlowInput(
                CellKind.T,
                [CellKind.L, CellKind.J, CellKind.S, CellKind.I, CellKind.J],
                HoldKnowledge.KnownEmpty),
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus,
            new TSpinSearchOptions(MaxTotalPieces: maxTotalPieces),
            structuralBudget: new SearchBudget(
                MaxVisitedStates: 1_500,
                MaxResults: 40,
                MaxMemoEntries: 100));

    private static SearchBoard CreateLoggedCurrentTBoard()
    {
        const string rowsTopDown =
            "..........................................................................................................................................................................................................................................................................................................................................OOI.......OOI.....SSOOI....SSIOOI.....ZIZZLL...ZZIJZZL...ZJISSLJJJ.OOI";
        Equal(SearchBitboard.Width * SearchBitboard.Height, rowsTopDown.Length);
        var board = SearchBoard.Empty;
        for (var index = 0; index < rowsTopDown.Length; index++)
        {
            if (rowsTopDown[index] == '.')
            {
                continue;
            }

            var x = index % SearchBitboard.Width;
            var y = SearchBitboard.Height - 1 - (index / SearchBitboard.Width);
            board = board.WithCell(x, y);
        }

        return board;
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
            .Select(id => CreateRankedPath(1, id, 0, TerrainQuality.Balanced, lineClearCount: 3))
            .ToArray();
        var balancedExplorer = new RecordingLayerExplorer(layer =>
            layer == 1
                ? CompletedLayer(1, balanced)
                : throw new InvalidOperationException("CertifiedTopK did not stop at the boundary."));
        var certified = CreateSearch(flow, balancedExplorer).Search(CreateRequest(maxTotalPieces: 2));
        Equal(SearchCompleteness.CertifiedTopK, certified.Completeness);
        Equal(
            new ParityRank(true, TerrainQuality.Balanced, 2, LineClearCount: 3),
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

    private static void LayerBoundaryBestCertification()
    {
        var flow = CreateCompleteFlow(maxTotalPieces: 2);
        var balanced = CreateRankedPath(1, 0, 0, TerrainQuality.Balanced, lineClearCount: 3);
        var certifiedExplorer = new RecordingLayerExplorer(layer =>
            layer == 1
                ? CompletedLayer(1, [balanced])
                : throw new InvalidOperationException(
                    "CertifiedBest did not stop at the completed first layer."));
        var certified = CreateSearch(flow, certifiedExplorer).Search(
            CreateRequest(maxTotalPieces: 2));

        Equal(SearchCompleteness.CertifiedBest, certified.Completeness);
        Equal(1, certified.TopCandidates.Count);
        Equal(balanced.FirstMove, certified.TopCandidates[0].Key);
        Equal(
            new ParityRank(true, TerrainQuality.Balanced, 2, LineClearCount: 3),
            certified.FrontierUpperBound);
        SequenceEqual([1], certifiedExplorer.VisitedLayers);
        False(certified.TieSetFullyEnumerated);
        True(certified.IsBestCertified);
        False(certified.IsTopFiveCertified);

        var disturbed = CreateRankedPath(
            1,
            0,
            0,
            TerrainQuality.OneSideDisturbed);
        var nonDominatingExplorer = new RecordingLayerExplorer(layer =>
            layer == 1
                ? CompletedLayer(1, [disturbed])
                : StoppedLayer(2, SearchCompleteness.NodeLimitReached));
        var nonDominating = CreateSearch(flow, nonDominatingExplorer).Search(
            CreateRequest(maxTotalPieces: 2));
        Equal(SearchCompleteness.NodeLimitReached, nonDominating.Completeness);
        SequenceEqual([1, 2], nonDominatingExplorer.VisitedLayers);
        False(nonDominating.IsBestCertified);
        False(nonDominating.IsTopFiveCertified);

        var disabledExplorer = new RecordingLayerExplorer(layer =>
            CompletedLayer(layer, layer == 1 ? [balanced] : []));
        var disabled = CreateSearch(flow, disabledExplorer).Search(CreateRequest(
            maxTotalPieces: 2,
            enableLayerBoundaryTopKCertification: false));
        Equal(SearchCompleteness.CompleteAutoScope, disabled.Completeness);
        SequenceEqual([1, 2], disabledExplorer.VisitedLayers);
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
            timeLimit: timeLimit,
            objective: SearchObjective.CertifiedBest);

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

    internal static RankedTerminalPath CreateRankedPath(
        int totalPieces,
        int firstId,
        int terminalVariant,
        TerrainQuality quality,
        long equivalentPaths = 1,
        int routeCount = 1,
        bool usesHold = false,
        int? inputCost = null,
        OrderedTerminalKind terminalKind = OrderedTerminalKind.PlannedGoal,
        int lineClearCount = 1,
        BoardSnapshot? afterBoard = null)
    {
        var construction = CreateConstruction(
            totalPieces,
            firstId,
            afterBoard ?? new BoardSnapshot(),
            lowerBandAxis: null,
            terminalKind,
            terminalVariant,
            equivalentPaths,
            routeCount,
            usesHold,
            lineClearCount);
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
        bool usesHold = false,
        int lineClearCount = 1)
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
            Enumerable.Range(0, lineClearCount).ToArray(),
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

    private static void Throws<TException>(Action action)
        where TException : Exception
    {
        try
        {
            action();
        }
        catch (TException)
        {
            return;
        }

        throw new InvalidOperationException(
            $"Expected {typeof(TException).Name}.");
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

    private sealed class EmptySearchReachability : ISearchReachableLockEnumerator
    {
        public ReachabilityEnumeration Enumerate(
            SearchBoard board,
            CellKind piece,
            MovementRuleProfile movementRules,
            CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            return new ReachabilityEnumeration(piece, [], reachableStateCount: 0);
        }
    }

    private sealed class CountingSearchReachability(
        ISearchReachableLockEnumerator inner)
        : ISearchReachableLockEnumerator
    {
        private readonly Dictionary<(SearchBoard Board, CellKind Piece), int>
            _calls = [];

        public int TotalCalls { get; private set; }

        public int GetCallCount(SearchBoard board, CellKind piece) =>
            _calls.GetValueOrDefault((board, piece));

        public ReachabilityEnumeration Enumerate(
            SearchBoard board,
            CellKind piece,
            MovementRuleProfile movementRules,
            CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            TotalCalls++;
            var key = (board, piece);
            _calls[key] = _calls.GetValueOrDefault(key) + 1;
            return inner.Enumerate(
                board,
                piece,
                movementRules,
                cancellationToken);
        }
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
