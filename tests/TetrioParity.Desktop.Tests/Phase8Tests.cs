using System.Reflection;
using System.Windows;
using System.Windows.Controls;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Desktop;
using TetrioParity.Engine.Models;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;

namespace TetrioParity.Desktop.Tests;

internal static class Phase8Tests
{
    public static void Run(MainWindow window)
    {
        ArgumentNullException.ThrowIfNull(window);
        var originalBoard = GetPrivateField<BoardSnapshot>(window, "_board");
        var originalSnapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
        try
        {
            AssertMaxTotalPiecesSetting(window);
            AssertCurrentDecisionGuideAndDetail(window);
            AssertCurrentBoardWinsWhileSearching(window);
            AssertExplicitReasonWinsWithoutCurrentBoard(window);
            AssertNoPreviousOrIndependentNextMoveFields(window);
            Console.WriteLine("PASS phase8 Guide/Detail and OBS latest-decision presentation");
        }
        finally
        {
            SetPrivateField(window, "_board", originalBoard);
            SetPrivateField(window, "_snapshot", originalSnapshot);
            InvokePrivate(window, "RenderAll");
        }
    }

    private static void AssertMaxTotalPiecesSetting(MainWindow window)
    {
        var combo = RequireElement<ComboBox>(window, "MaxTotalPiecesCombo");
        Assert(combo.Items.Cast<int>().SequenceEqual(Enumerable.Range(1, 7)),
            "MaxTotalPieces setting was not exactly 1..7.");
        Assert(combo.SelectedItem is 7,
            "MaxTotalPieces did not default to the complete seven-piece horizon.");
    }

    private static void AssertCurrentDecisionGuideAndDetail(MainWindow window)
    {
        var currentParity = CreateParity(1, 2);
        var decision = CreateRecommendation(SearchCompleteness.CertifiedParityMax5);
        var snapshot = CreateSnapshot(currentParity, decision);
        SetPrivateField(window, "_board", new BoardSnapshot());
        SetPrivateField(window, "_snapshot", snapshot);
        InvokePrivate(window, "RenderAll");

        Assert(Text(window, "DecisionSearchStateText") == "候補あり",
            "Guide did not identify a current recommendation.");
        Assert(Text(window, "DecisionMoveText") == "Oを2列・上向き",
            "Guide did not show the current best placement in plain language.");
        Assert(Text(window, "DecisionTerminalText") == "TSDを評価",
            "Guide did not show the terminal clear kind.");
        Assert(Text(window, "DecisionTotalPiecesText") == "合計2ミノ後",
            "Guide did not show total consumed pieces including T.");
        Assert(Text(window, "DecisionQualityText") == "△ → ◎ 改善",
            "Guide did not show the current-to-post quality transition.");
        Assert(Text(window, "DecisionCompletenessText").Contains("同順位の全件列挙は未実施", StringComparison.Ordinal),
            "CertifiedParityMax5 was presented as complete tie enumeration.");
        Assert(Text(window, "DecisionCountsText") == "OBS 2 / SAME 0 / FIRST 1 / PATH 3 / GOAL 7",
            "ParityDetail lost one or more required telemetry counts.");

        var guide = string.Join(' ', new[]
        {
            Text(window, "DecisionMoveText"),
            Text(window, "DecisionTerminalText"),
            Text(window, "DecisionTotalPiecesText"),
            Text(window, "DecisionQualityText"),
            Text(window, "DecisionCompletenessText"),
        });
        foreach (var expertToken in new[] { "R1", "q=", "kick=", "16-state", "projection=" })
        {
            Assert(!guide.Contains(expertToken, StringComparison.Ordinal),
                $"Guide leaked expert-only token {expertToken}.");
        }

        var detail = Text(window, "DecisionDetailText");
        foreach (var required in new[]
        {
            "auto region / envelope",
            "piece-flow plan",
            "setup/order",
            "T pose",
            "source/target frame",
            "raw parity",
            "16-state=",
            "PT transform",
            "R/F=R1",
            "input cost=—",
            "frontier upper bound",
            "pruned=—",
            "frontier=—",
            "stop reason",
            "diagnostic",
        })
        {
            Assert(detail.Contains(required, StringComparison.Ordinal),
                $"ParityDetail omitted '{required}'.");
        }

        Assert(Text(window, "StatusText") == "PARITY BEST",
            "A retained historical transition or current parity hid PARITY BEST.");
        Assert(Text(window, "TransitionClearText") == "TSD",
            "Primary display did not use the recommendation's terminal clear.");
        Assert(Text(window, "TransitionFrameText") == "合計2ミノ",
            "Primary display did not use the recommendation's total pieces.");
        Assert(Text(window, "LeftTypeText") == "α" && Text(window, "RightTypeText") == "α",
            "Primary display showed current-board parity instead of recommended post parity.");

        var complete = CreateSnapshot(
            currentParity,
            CreateRecommendation(SearchCompleteness.CompleteAutoScope));
        SetPrivateField(window, "_snapshot", complete);
        InvokePrivate(window, "RenderAll");
        Assert(Text(window, "DecisionCompletenessText") == "自動範囲を完全探索",
            "CompleteAutoScope was not distinguished from certified top-five output.");

        AssertRecommendationOverlay(snapshot);
    }

    private static void AssertRecommendationOverlay(AnalysisSnapshot snapshot)
    {
        var overlay = new OverlayWindow();
        try
        {
            overlay.Present(snapshot);
            Assert(OverlayText(overlay, "OverlayLeftHeading") == "PARITY BEST",
                "OBS overlay did not identify the current best decision.");
            Assert(OverlayText(overlay, "OverlayRightHeading") == "2列 / 現在の最善手",
                "OBS overlay omitted the current best column.");
            Assert(OverlayText(overlay, "OverlayLeftType") == "O" &&
                   OverlayText(overlay, "OverlayRightType") == "上向き",
                "OBS overlay omitted the current best piece or rotation.");
            Assert(OverlayText(overlay, "OverlayAxisHeading") == "TOTAL" &&
                   OverlayText(overlay, "OverlayAxis") == "2",
                "OBS overlay omitted total pieces.");
            Assert(OverlayText(overlay, "OverlayTransitionClearHeading") == "TERMINAL" &&
                   OverlayText(overlay, "OverlayTransitionClear") == "TSD",
                "OBS overlay omitted terminal T-spin kind.");
            Assert(OverlayText(overlay, "OverlayTransitionResultHeading") == "QUALITY" &&
                   OverlayText(overlay, "OverlayTransitionResult") == "△ → ◎ 改善",
                "OBS overlay omitted the quality transition.");
            Assert(OverlayText(overlay, "OverlayTransitionFrameHeading") == "COMPLETENESS" &&
                   OverlayText(overlay, "OverlayTransitionFrame") == "最高5件確定",
                "OBS overlay omitted certified-search completeness.");
            Assert(OverlayText(overlay, "OverlayTransitionCandidateHeading") == "COUNTS" &&
                   OverlayText(overlay, "OverlayTransitionCandidate").Contains("O2/S0/F1/P3/G7", StringComparison.Ordinal),
                "OBS overlay omitted compact telemetry counts.");
        }
        finally
        {
            overlay.Close();
        }
    }

    private static void AssertCurrentBoardWinsWhileSearching(MainWindow window)
    {
        var currentParity = CreateParity(1, 2);
        var searching = new DecisionAnalysisTelemetry(
            92,
            DecisionAnalysisState.Searching,
            3,
            14,
            200,
            4,
            null,
            null,
            TimeSpan.Zero);
        var snapshot = CreateSnapshot(currentParity, searching);
        SetPrivateField(window, "_snapshot", snapshot);
        InvokePrivate(window, "RenderAll");

        Assert(Text(window, "DecisionMoveText") == "最新盤面を探索中",
            "Searching did not remain visible in Guide.");
        Assert(Text(window, "LeftHeadingText") == "LEFT 屋根" &&
               Text(window, "LeftTypeText") == currentParity.Left.Type.Symbol(),
            "Current board parity was hidden while the current decision was searching.");
        Assert(Text(window, "TransitionClearText") == "—" && Text(window, "StatusText") == "探索中",
            "Retained historical T-spin fields hid the current search boundary.");

        var overlay = new OverlayWindow();
        try
        {
            overlay.Present(snapshot);
            Assert(OverlayText(overlay, "OverlayLeftHeading") == "LEFT 屋根" &&
                   OverlayText(overlay, "OverlayLeftType") == currentParity.Left.Type.Symbol(),
                "OBS overlay hid current parity while searching.");
            Assert(OverlayText(overlay, "OverlayTransitionClearHeading") == "SEARCH" &&
                   OverlayText(overlay, "OverlayTransitionClear") == "—",
                "OBS overlay exposed a retained historical T-spin while searching.");
        }
        finally
        {
            overlay.Close();
        }
    }

    private static void AssertExplicitReasonWinsWithoutCurrentBoard(MainWindow window)
    {
        const string reason = "CURRENT/HOLD/NEXT未確定（推測なし）";
        var unavailable = DecisionAnalysisTelemetry.Unavailable(93, 3, 15, 201, reason);
        var snapshot = CreateSnapshot(null, unavailable);
        SetPrivateField(window, "_snapshot", snapshot);
        InvokePrivate(window, "RenderAll");

        Assert(Text(window, "DecisionMoveText") == reason,
            "Guide omitted the explicit fail-closed reason.");
        Assert(Text(window, "LeftTypeText") == "—" && Text(window, "TransitionClearText") == "—",
            "Unknown inputs guessed parity or exposed a retained T-spin.");

        var overlay = new OverlayWindow();
        try
        {
            overlay.Present(snapshot);
            Assert(OverlayText(overlay, "OverlayStatus") == reason,
                "OBS overlay omitted the explicit fail-closed reason.");
            Assert(OverlayText(overlay, "OverlayLeftType") == "—" &&
                   OverlayText(overlay, "OverlayTransitionClear") == "—",
                "OBS overlay guessed unknown parity or terminal data.");
        }
        finally
        {
            overlay.Close();
        }
    }

    private static void AssertNoPreviousOrIndependentNextMoveFields(MainWindow window)
    {
        var labels = Descendants(window)
            .SelectMany(item => item switch
            {
                TextBlock text => new[] { text.Text },
                ContentControl { Content: string content } => new[] { content },
                _ => Array.Empty<string>(),
            })
            .Where(static value => !string.IsNullOrWhiteSpace(value))
            .ToArray();
        Assert(!labels.Any(label => label.Contains("前回結果", StringComparison.Ordinal)),
            "A forbidden previous-result field was added.");
        Assert(!labels.Any(label => string.Equals(label, "次の一手", StringComparison.Ordinal)),
            "A separate next-move field was added outside PARITY BEST.");
    }

    private static AnalysisSnapshot CreateSnapshot(
        ParityAnalysis? parity,
        DecisionAnalysisTelemetry decision) =>
        new(
            parity,
            [CellKind.I, CellKind.T, CellKind.O],
            0.98,
            SyncState.Tracking,
            null,
            1234)
        {
            BoardAxisColumn = parity?.AxisColumn,
            BoardReferenceRow = parity?.ReferenceRow,
            CurrentDecisionAnalysis = decision,
            CommittedTerrainTransition = new TerrainTransitionTelemetry(
                [],
                [],
                new TransitionConsensus(
                    TransitionConsensusStatus.Unknown,
                    null,
                    null,
                    null,
                    "retained historical fixture"),
                null),
        };

    private static DecisionAnalysisTelemetry CreateRecommendation(SearchCompleteness completeness)
    {
        var sourceParity = CreateParity(1, 2);
        var targetParity = CreateParity(0, 0);
        var frame = new ParityFrame(4, 2);
        var frameResolution = new PostSpinFrameResolution(
            PostSpinFrameResolutionStatus.Resolved,
            4,
            2,
            frame,
            null);
        var transition = new TerrainTransitionResult(
            2,
            SpinClearDisplayKind.Double,
            frame,
            sourceParity,
            targetParity,
            null,
            null,
            null,
            ProjectedTransitionClass.R1,
            [new TargetTerrainTransition(
                frame,
                targetParity,
                null,
                null,
                null,
                null,
                TransitionScopeStatus.DirectRecountOnly,
                "fixture direct recount")],
            [0, 1],
            TransitionScopeStatus.DirectRecountOnly,
            "fixture transition");
        var parityAssessment = new PostSpinParityAssessment(
            transition,
            frameResolution,
            targetParity,
            TerrainQuality.Balanced,
            ParityEvaluationCertainty.QualityConfirmed,
            "fixture parity");

        var firstPose = TetrominoGeometry.CreatePose(CellKind.O, RotationState.Spawn, 1, 0);
        var terminalPose = TetrominoGeometry.CreatePose(CellKind.T, RotationState.Right, 4, 1);
        var steps = new[]
        {
            new OrderedPlacementStep(0, PieceFlowHoldAction.None, firstPose, null),
            new OrderedPlacementStep(1, PieceFlowHoldAction.None, terminalPose, null),
        };
        var plan = new PieceFlowPlan(
            [
                new PieceTurn(0, CellKind.O, PieceFlowHoldAction.None),
                new PieceTurn(1, CellKind.T, PieceFlowHoldAction.None),
            ],
            terminalTurnIndex: 1);
        var goal = new TSpinGoal(
            new TSpinGoalCore(
                terminalPose,
                [0, 1],
                SearchBitboard.Empty,
                SearchBitboard.Empty,
                SearchBitboard.Empty,
                SearchBitboard.Empty,
                SearchBitboard.Empty),
            new AutoConstructionEnvelope(0, 10, 0, 5),
            plan,
            minLineFillPieces: 0,
            lowerBandAxisColumn: 4);
        var kick = new RotationKickEvidence(
            SrsKickProvider.TetrioSrsPlusProfileId,
            new RotationTransition(RotationState.Spawn, RotationState.Right),
            new RotationKickAttempt(KickOffset.Zero, 0, null));
        var route = new OrderedTSpinRoute(
            new RotationEndEdge(
                new ReachabilityPose(RotationState.Spawn, 4, 1),
                new ReachabilityPose(RotationState.Right, 4, 1),
                ReachabilityEdgeKind.RotateClockwise,
                kick),
            new TSpinRuleResult(
                TSpinClassification.Full,
                IsGrounded: true,
                IsImmobile: false,
                OccupiedCornerCount: 3,
                OccupiedFrontCornerCount: 2,
                UpgradedByKick: false,
                Diagnostic: null));
        var emptyBoard = new BoardSnapshot();
        var construction = new VerifiedOrderedConstruction(
            OrderedTerminalKind.PlannedGoal,
            goal,
            steps,
            SearchBoard.Empty,
            [route],
            new LockedPlacementSimulationResult(
                true,
                emptyBoard,
                emptyBoard,
                [0, 1],
                null),
            equivalentPathCount: 3);
        var path = new RankedTerminalPath(construction, parityAssessment);
        var firstMove = new RankedFirstMove(
            construction.FirstMove,
            path,
            totalPathCount: 3,
            terminalCandidateCount: 1);
        var metrics = new SearchLayerMetrics(
            TotalPieceCount: 2,
            PieceFlowPlans: 1,
            GeneratedGoals: 7,
            GoalsPrunedByBounds: null,
            LineFillStates: 11,
            RoofStates: 5,
            StructuralCandidates: 3,
            OrderedCandidates: 2,
            ReachableTerminalTs: 1,
            ExactParityCandidates: 1,
            DistinctFirstMoves: 1,
            TranspositionHits: 4,
            PeakFrontier: null,
            AllocatedBytes: 1234,
            Elapsed: TimeSpan.FromMilliseconds(4),
            Completed: true);
        var result = new GoalDirectedTSpinSearchResult(
            completeness,
            new FirstMoveAggregationResult([firstMove]),
            [metrics],
            maxTotalPieces: 3,
            new DirectTerrainAssessment(
                frameResolution,
                sourceParity,
                TerrainQuality.OneSideDisturbed),
            new SameCurrentTSpinSearchResult([], 0, 0, 0),
            new PieceFlowAnalysis([plan], PieceFlowAnalysisStatus.Complete),
            "phase8 fixture",
            new ParityRank(true, TerrainQuality.Balanced, 3));
        return new DecisionAnalysisTelemetry(
            91,
            DecisionAnalysisState.Completed,
            3,
            13,
            199,
            2,
            result,
            result.Diagnostic,
            TimeSpan.FromMilliseconds(5));
    }

    private static ParityAnalysis CreateParity(int evenResidue, int oddResidue) =>
        new(
            AxisColumn: 4,
            AxisSurfaceHeight: 2,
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

    private static string Text(MainWindow window, string name) =>
        RequireElement<TextBlock>(window, name).Text;

    private static string OverlayText(OverlayWindow window, string name) =>
        window.FindName(name) is TextBlock text
            ? text.Text
            : throw new InvalidOperationException($"{name} was not found on the overlay.");

    private static T RequireElement<T>(MainWindow window, string name)
        where T : FrameworkElement =>
        window.FindName(name) as T ??
        throw new InvalidOperationException($"{name} was not found.");

    private static void SetPrivateField(object target, string name, object? value)
    {
        var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"Private field {name} was not found.");
        field.SetValue(target, value);
    }

    private static T GetPrivateField<T>(object target, string name)
    {
        var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"Private field {name} was not found.");
        return field.GetValue(target) is T value
            ? value
            : throw new InvalidOperationException($"Private field {name} did not contain {typeof(T).Name}.");
    }

    private static void InvokePrivate(object target, string name)
    {
        var method = target.GetType().GetMethod(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"Private method {name} was not found.");
        _ = method.Invoke(target, null);
    }

    private static IEnumerable<DependencyObject> Descendants(DependencyObject root)
    {
        foreach (var child in LogicalTreeHelper.GetChildren(root).OfType<DependencyObject>())
        {
            yield return child;
            foreach (var descendant in Descendants(child))
            {
                yield return descendant;
            }
        }
    }

    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }
}
