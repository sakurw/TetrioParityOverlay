using System.Collections;
using System.Reflection;
using System.Windows.Controls;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Desktop;
using TetrioParity.Engine.Models;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.Heuristics;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Tracking;
using TetrioParity.Tracking.PieceFlow;
using RotationState = TetrioParity.Core.Gameplay.RotationState;

namespace TetrioParity.Desktop.Tests;

internal static class Phase12PresentationTests
{
    internal static void Run(MainWindow window)
    {
        AdvancedMetricsRemainDetailOnly(window);
        GhostSelectionUsesOnlyClearTopOne();
        ConditionalTerminalDoesNotCertifyCoverage();
        ExactLanesSurviveMissingLayerMetrics();
        HoldDiagnosticsAreBoundedAndReadOnly(window);
        Console.WriteLine("PASS phase12 presentation: exact/auxiliary/coverage separation, bounded HOLD diagnostics, Top1 ghost selection, stable Top 5");
    }

    private static void GhostSelectionUsesOnlyClearTopOne()
    {
        var telemetry = Phase8Tests.CreateRecommendation(
            SearchCompleteness.TimeLimitReached,
            5,
            SearchCoverageStatus.HighQualitySet);
        var result = telemetry.Result!;
        var firstMoves = result.AllFirstMoves.ToList();
        var template = firstMoves[0].BestPath;
        var construction = template.Construction;
        var tiedSteps = construction.Steps.ToArray();
        tiedSteps[0] = tiedSteps[0] with
        {
            Pose = TetrominoGeometry.CreatePose(CellKind.O, RotationState.Spawn, 7, 0),
        };
        var tiedConstruction = new VerifiedOrderedConstruction(
            construction.TerminalKind,
            construction.PlannedGoal,
            tiedSteps,
            construction.BeforeTerminalBoard,
            construction.Routes,
            construction.Simulation,
            construction.EquivalentPathCount);
        var tiedPath = new RankedTerminalPath(tiedConstruction, template.Parity, template.InputCost, template.Provenance);
        firstMoves.Add(new RankedFirstMove(tiedConstruction.FirstMove, tiedPath, 1, 1));

        var worseSteps = construction.Steps.ToArray();
        worseSteps[0] = worseSteps[0] with
        {
            Pose = TetrominoGeometry.CreatePose(CellKind.O, RotationState.Spawn, 8, 0),
        };
        var worseConstruction = new VerifiedOrderedConstruction(
            construction.TerminalKind,
            construction.PlannedGoal,
            worseSteps,
            construction.BeforeTerminalBoard,
            construction.Routes,
            construction.Simulation,
            construction.EquivalentPathCount);
        var worseParity = new PostSpinParityAssessment(
            template.Parity.Transition,
            template.Parity.FrameResolution,
            template.Parity.DirectParity,
            TerrainQuality.OneSideDisturbed,
            template.Parity.Certainty,
            "worse fixture");
        var worsePath = new RankedTerminalPath(worseConstruction, worseParity, template.InputCost, template.Provenance);
        firstMoves.Add(new RankedFirstMove(worseConstruction.FirstMove, worsePath, 1, 1));

        var expanded = new GoalDirectedTSpinSearchResult(
            result.Completeness,
            new FirstMoveAggregationResult(firstMoves),
            result.LayerMetrics,
            result.MaxTotalPieces,
            result.CurrentTerrain,
            result.SameCurrentSearch,
            result.PieceFlowAnalysis,
            result.Diagnostic,
            result.FrontierUpperBound,
            result.CoverageStatus,
            result.Objective);
        var projected = Create(telemetry with { Result = expanded });
        var selected = Property<IEnumerable>(projected, "SelectedFirstMoves").Cast<FirstMoveKey>().ToArray();
        var expected = new[] { expanded.TopCandidates[0].Key };
        Require(selected.SequenceEqual(expected) && !selected.Contains(tiedConstruction.FirstMove) &&
            !selected.Contains(worseConstruction.FirstMove) && expanded.TopCandidates.Count == 5,
            "Ghost selection included a semantic tie or failed to use only the CLEAR Top1 move.");
    }

    private static SearchSessionMetrics Metrics()
    {
        var stages = new TSpinStageCounters(11, 7, 5, 3, 2);
        var key = new FirstMoveKey(false, CellKind.O, RotationState.Spawn, 1, 0);
        return new(9, TimeSpan.FromMilliseconds(73), null, 128, 18, 22, 2_000, 3_000, 4_000,
            17, 5, 2, 8, [], [])
        {
            Immediate = new(true, [new(PieceFlowHoldAction.SwapKnownPiece, 1, stages, 2, 1,
                [new(2, stages, 2, 1)])]),
            TwoPiece = new(3, 3, true, false, 41, 13, 4, 121, 8, 2, 17, 9, 7, 4, 3, 2, TimeSpan.FromMilliseconds(12)),
            Pruning = new(RotationChecks: 101, RotationPrunes: 3, RotationAlternativesRemoved: 7,
                CapacityChecks: 102, CapacityPrunes: 4, Inconclusive: 5, SupportChecks: 103, SupportPrunes: 6,
                PieceFlowChecks: 104, PieceFlowPrunes: 7, LineSignatureQueries: 105, LineSignatureCacheHits: 8,
                LineSignaturePrunes: 9, IntermediateClearPrunes: 10, RedundancyPrunes: 11),
            GoalQueues = [new(GoalWorkQueue.TstScarcity, 11, 12, 13, 14, 15, 16, 17)],
            PortfolioQueues = [new(GoalWorkQueue.FirstMoveNovelty, 21, 22, 23, 24, 25, 26, 27)],
            PrefixKernel = new("Running", PrefixStates: 31, CanonicalPrefixStates: 29, PrefixTranspositionHits: 2,
                KernelEmbeddings: 41, KernelMatches: 7, JoinChecks: 11, BidirectionalJoins: 3,
                FinalRotationRejects: 9, OrderedCalls: 5, ExactVerifiedCandidates: 4, NewVerifiedPaths: 2,
                NewFirstMoves: 1, EstimatedResidentBytes: 2048, IsProvisional: true),
            BeamStack = new("Running", States: 51, ExpandedNodes: 52, DeferredNodes: 53, Backtracks: 54,
                OrderedCalls: 7, ExactVerifiedCandidates: 5, NewVerifiedPaths: 4, NewFirstMoves: 3, IsProvisional: true)
            {
                ImportedFrontiers = 2, ImportedPrefixLocks = 3, ImportedOrderedCalls = 4,
                ImportedVerifiedPaths = 5, ImportedExactVerifiedCandidates = 6,
                Partitions = Enumerable.Range(0, 13).Select(index => new BeamStackPartitionMetrics(
                    new(7, 3, key, RotationState.Right, index), 11, 12, 13, 14, false)).ToArray(),
            },
            VerifiedDag = new(61, 62, 63, 64, 65, 66, 67),
            PositiveDag = new(71, 72, 73, 74, 75, 76, 77, 4096),
            Reuse = new(ExactRerootAttempts: 1, ExactRerootSuccesses: 1, Status: SearchRerootStatus.ExactChild,
                ReusedPositiveFrontiers: 81, ReusedPrefixLocks: 82, FrontierOrderedVerifications: 83,
                FrontierVerifiedPaths: 84, FrontierExactVerifiedCandidates: 85),
            Candidates = new(8, 64, 5, 5, 2, 3, 2, 1, 7, 2, 3),
        };
    }

    private static void AdvancedMetricsRemainDetailOnly(MainWindow window)
    {
        var previous = LiveTestAccess.Get(window, "_snapshot");
        var metrics = Metrics();
        var settings = PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewDeep) with
            { EnableOrderedPrefixKernel = true, EnableBeamStack = true, PositiveFrontierCapacity = 321 };
        var baseline = Phase8Tests.CreateRecommendation(SearchCompleteness.TimeLimitReached, 5, SearchCoverageStatus.HighQualitySet);
        var telemetry = baseline with { State = DecisionAnalysisState.Searching, SessionMetrics = metrics, ExecutionOptions = settings };
        try
        {
            var projected = Create(telemetry);
            var detail = Property<string>(projected, "DetailText");
            foreach (var expected in new[]
            {
                "session exact lanes: N1 complete=True", "SwapKnownPiece:plans=1,locks=11", "2:locks=11",
                "N2 plans=3/3; knownPlansExhausted=True; scopeComplete=False", "cacheHits=4; reachableStates=121",
                "safe pruning: rotation=3/101", "alternativesRemoved=7", "capacity=4/102", "support=6/103",
                "pieceFlow=7/104", "lineSignature=9/105", "intermediateClear=10; redundancy=11",
                "goal queues (ordering only): TstScarcity[q=11,state=12,result=13,ordered=14,exact=15,new=16,first=17]",
                "portfolio queues (ordering only): FirstMoveNovelty[q=21,state=22,result=23,ordered=24,exact=25,new=26,first=27]",
                "prefix kernel: status=Running; provisional=True", "prefix=31; canonical=29; transposition=2",
                "finalRotation=9", "beam stack: status=Running; provisional=True", "deferred=53; backtracks=54",
                "beam imported: frontiers=2; prefixLocks=3; ordered=4; exactVerified=6; new=5", "(+1件省略)",
                "verified DAG: nodes=61; edges=62; sharedPrefix=63; transposition=64", "terminalSuffixRefs=67",
                "positive DAG: admissions=71; nodes=72; witnesses=73", "evictions=76; rejected=77",
                "positive reroot: frontiers=81; prefixLocks=82; ordered=83; exactVerified=85; newPaths=84",
                "prefix-kernel=on beam-stack=on; positive frontier capacity=321", "verification: FullyVerified",
                "proof boundary:", "coverage: HighQualitySet",
            }) Require(detail.Contains(expected, StringComparison.Ordinal), $"Detail missing {expected}");
            Require(!detail.Contains("band=12", StringComparison.Ordinal), "Unbounded beam partition output.");
            Require(Property<string>(projected, "CompletenessText").Contains("未証明", StringComparison.Ordinal),
                "Verified candidates promoted provisional coverage.");
            var candidates = Property<IEnumerable>(projected, "Candidates").Cast<object>().ToArray();
            Require(candidates.Length == 5 && candidates.Select(item => Property<RankedFirstMove>(item, "Source").Key).Distinct().Count() == 5,
                "Diagnostic projection changed five distinct first moves.");
            Require(Equals(Property<object>(Create(baseline), "SelectedFirstMove"), Property<object>(projected, "SelectedFirstMove")),
                "Metrics refresh changed the selected first move.");

            LiveTestAccess.Set(window, "_snapshot", new AnalysisSnapshot(null, [], 1, SyncState.Mock, null, 1)
                { CurrentDecisionAnalysis = telemetry });
            Invoke(window, "RenderAll");
            Require(Element<TextBlock>(window, "DecisionDetailText").Text.Contains("positive DAG: admissions=71", StringComparison.Ordinal),
                "Pure search diagnostics were not connected to the detail surface.");
            var guide = Element<TextBlock>(window, "DecisionMoveText").Text + Element<TextBlock>(window, "DecisionCompletenessText").Text;
            Require(!guide.Contains("positive DAG", StringComparison.Ordinal) && !guide.Contains("safe pruning", StringComparison.Ordinal),
                "Diagnostic internals leaked into the compact Guide.");
            Require(metrics.BeamStack.Partitions.Count == 13 && metrics.Reuse.ReusedPositiveFrontiers == 81 &&
                telemetry.Result!.TopCandidates.Count == 5, "Projection mutated search telemetry.");
        }
        finally
        {
            LiveTestAccess.Set(window, "_snapshot", previous);
            Invoke(window, "RenderAll");
        }
    }

    private static void ConditionalTerminalDoesNotCertifyCoverage()
    {
        // This is a presentation fixture; the search/oracle tests prove actual construction legality.
        var telemetry = Phase8Tests.CreateRecommendation(SearchCompleteness.UnknownQueueSuffix, 1,
            SearchCoverageStatus.UnknownPieceFlow,
            terminalPrerequisite: PieceFlowTerminalPrerequisite.UnknownFreshSpawnThenKnownHeldT);
        var projected = Create(telemetry);
        var candidate = Property<IEnumerable>(projected, "Candidates").Cast<object>().Single();
        foreach (var text in new[] { Property<string>(projected, "DetailText"), Property<string>(candidate, "DetailSummary") })
            Require(text.Contains("未知spawn全7種確認後、既知HOLD T", StringComparison.Ordinal) &&
                text.Contains("FullyVerified", StringComparison.Ordinal), "Conditional proof metadata was lost in candidate details.");
        Require(Property<string>(projected, "CompletenessText").Contains("続き未確定", StringComparison.Ordinal),
            "Conditional terminal was presented as full piece-flow coverage.");

        var construction = telemetry.Result!.TopCandidates[0].BestPath.Construction;
        var early = new VerifiedOrderedConstruction(OrderedTerminalKind.EarlySetupTSpin, construction.PlannedGoal,
            [construction.TerminalStep with { TurnIndex = 0, HoldAction = PieceFlowHoldAction.None }],
            construction.BeforeTerminalBoard, construction.Routes, construction.Simulation);
        var earlyText = (string)Static("SearchDiagnosticsPresentation", "FormatConstructionPrerequisite", early);
        Require(!earlyText.Contains("未知spawn", StringComparison.Ordinal), "An earlier terminal inherited an unused future condition.");
    }

    private static void ExactLanesSurviveMissingLayerMetrics()
    {
        var baseline = Phase8Tests.CreateRecommendation(SearchCompleteness.TimeLimitReached).Result!;
        var metrics = Metrics();
        var empty = new GoalDirectedTSpinSearchResult(SearchCompleteness.TimeLimitReached, new FirstMoveAggregationResult([]), [],
            7, baseline.CurrentTerrain, baseline.SameCurrentSearch, baseline.PieceFlowAnalysis)
            { Immediate = metrics.Immediate, TwoPiece = metrics.TwoPiece };
        var text = (string)Static("SearchDiagnosticsPresentation", "FormatLayerMetrics", empty);
        Require(text.Contains("N1 complete=True", StringComparison.Ordinal) && text.Contains("scopeComplete=False", StringComparison.Ordinal) &&
            text.Contains("layers —", StringComparison.Ordinal), "No layer entries hid actual immediate/two-piece diagnostics.");
        var legacy = (string)Static("SearchDiagnosticsPresentation", "FormatSessionMetrics", (object?)null);
        Require(legacy.Contains("unavailable (legacy one-shot)", StringComparison.Ordinal), "Legacy telemetry fabricated counters.");
    }

    private static void HoldDiagnosticsAreBoundedAndReadOnly(MainWindow window)
    {
        var before = new HoldTransactionBefore(CellKind.T, null, PieceFlowHoldKnowledge.Empty, true, 2)
            { Next = [CellKind.I, CellKind.L, CellKind.J, CellKind.S, CellKind.O] };
        var transactions = Enumerable.Range(1, 64).Select(index => new PendingHoldTransaction(index, 1000 + index,
            100 + index, 7, 2, before, false, index == 1 ? HoldTransactionStatus.StillPending : HoldTransactionStatus.Ambiguous,
            index == 1 ? HoldTransactionEvidence.None : HoldTransactionEvidence.HoldImage | HoldTransactionEvidence.AuthoritativeLock,
            200 + index, IsClosed: index != 1)
            { ExpectedTransitions = [new(HoldTransitionKind.Ignored, CellKind.T, null, PieceFlowHoldKnowledge.Empty)] }).ToArray();
        var snapshot = new CausalPieceFlowSnapshot(null, null, true, false, [], true, 10, 20, 2, 256, 300)
        {
            GameEpoch = 7, TurnId = 2, SessionId = 11, LayoutRevision = 12, EpochPhase = GameEpochPhase.Playing,
            RecentHoldTransactions = transactions, UnresolvedHoldTransactions = [transactions[0]],
            Freshness = new(10, 15, 20, 5),
        };
        var projected = Static("PieceFlowDiagnosticsPresentation", "Create", snapshot,
            new PieceFlowDiagnostics(StaleRejections: 3, ForeignRejections: 4, RepeatSuppressions: 5));
        var tooltip = Property<string>(projected, "HoldToolTip");
        foreach (var expected in new[] { "Epoch 7 / Turn 2", "session=11 / layout=12", "availability=未確定",
            "stale=3; foreign=4; repeat=5", "表示=8/64", "56件は省略", "physicalPress=1001", "state=StillPending",
            "state=Ambiguous", "evidence=HoldImage, AuthoritativeLock", "before: CURRENT=T", "expected=Ignored" })
            Require(tooltip.Contains(expected, StringComparison.Ordinal), $"HOLD tooltip omitted {expected}");
        Require(tooltip.Split("intent=").Length - 1 == 8 && tooltip.Length < 8000 && snapshot.RecentHoldTransactions.Count == 64 &&
            !snapshot.UnresolvedHoldTransactions[0].IsClosed, "HOLD diagnostics were unbounded or resolved a transaction.");
        var saved = LiveTestAccess.Get(window, "_pieceFlowHistory");
        try
        {
            var history = new CausalPieceFlowHistory(); history.Reset(0, true, 1);
            history.ObserveInput(new(GameAction.Hold, KeyTransition.Down, 10, 55));
            history.ObserveInput(new(GameAction.Hold, KeyTransition.Down, 11, 55, true));
            LiveTestAccess.Set(window, "_pieceFlowHistory", history); Invoke(window, "RenderPieceFlow");
            var attached = Element<Border>(window, "HoldPieceTile").ToolTip?.ToString() ?? "";
            Require(attached.Contains("physicalPress=55", StringComparison.Ordinal) && attached.Contains("repeat=1", StringComparison.Ordinal),
                "HOLD tile did not consume the pure diagnostics projection.");
            Require(history.Snapshot.UnresolvedHoldTransactions.Count == 1, "Rendering settled a pending HOLD.");
        }
        finally { LiveTestAccess.Set(window, "_pieceFlowHistory", saved); Invoke(window, "RenderPieceFlow"); }
    }

    private static object Create(DecisionAnalysisTelemetry telemetry) => Static("DecisionAnalysisPresentation", "Create", telemetry);
    private static object Static(string type, string method, params object?[] arguments) =>
        typeof(MainWindow).Assembly.GetType($"TetrioParity.Desktop.{type}")!
            .GetMethod(method, BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(null, arguments)!;
    private static T Property<T>(object value, string name) => (T)value.GetType().GetProperty(name)!.GetValue(value)!;
    private static T Element<T>(MainWindow window, string name) where T : class => (T)window.FindName(name);
    private static void Invoke(MainWindow window, string method) =>
        typeof(MainWindow).GetMethod(method, BindingFlags.Instance | BindingFlags.NonPublic)!.Invoke(window, null);
    private static void Require(bool condition, string message) { if (!condition) throw new InvalidOperationException(message); }
}
