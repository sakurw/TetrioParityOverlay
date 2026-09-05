using System.Collections.ObjectModel;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Engine.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.Models;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;

namespace TetrioParity.Desktop;

internal sealed record DecisionCandidatePresentation(
    int Rank,
    string FirstMove,
    string Terminal,
    string TotalPieces,
    string PostState,
    string Quality,
    string EventClass,
    string ReflectionClass,
    string Completeness,
    RankedFirstMove Source)
{
    public string Holes => $"hole {Source.Rank.PostSpinHoleCount}";
    public string Summary =>
        $"{Rank}. {FirstMove}  |  {Terminal} / {Holes} / {TotalPieces} / {PostState} / {Quality} / " +
        $"{EventClass}{(string.IsNullOrEmpty(ReflectionClass) ? string.Empty : $" / {ReflectionClass}")} / {Completeness}";
}

/// <summary>Pure projection shared by the main Guide/Detail view and OBS overlay.</summary>
internal sealed class DecisionAnalysisPresentation
{
    private DecisionAnalysisPresentation(
        string moveText,
        string terminalText,
        string totalPiecesText,
        string qualityText,
        string completenessText,
        string countsText,
        string detailText,
        IReadOnlyList<DecisionCandidatePresentation> candidates,
        FirstMoveKey? selectedFirstMove,
        ParityAnalysis? selectedPostParity,
        bool hasRecommendation)
    {
        MoveText = moveText;
        TerminalText = terminalText;
        TotalPiecesText = totalPiecesText;
        QualityText = qualityText;
        CompletenessText = completenessText;
        CountsText = countsText;
        DetailText = detailText;
        Candidates = candidates;
        SelectedFirstMove = selectedFirstMove;
        SelectedPostParity = selectedPostParity;
        HasRecommendation = hasRecommendation;
    }

    public string MoveText { get; }

    public string TerminalText { get; }

    public string TotalPiecesText { get; }

    public string QualityText { get; }

    public string CompletenessText { get; }

    public string CountsText { get; }

    public string DetailText { get; }

    public IReadOnlyList<DecisionCandidatePresentation> Candidates { get; }

    public FirstMoveKey? SelectedFirstMove { get; }

    public ParityAnalysis? SelectedPostParity { get; }

    public bool HasRecommendation { get; }

    public static DecisionAnalysisPresentation Create(DecisionAnalysisTelemetry telemetry)
    {
        ArgumentNullException.ThrowIfNull(telemetry);
        if (telemetry.State == DecisionAnalysisState.Searching && telemetry.Result is null)
        {
            return Empty(
                "最新盤面を探索中",
                $"Tを含む最大{telemetry.MaxTotalPieces}ミノ",
                "探索中",
                telemetry);
        }

        if (telemetry.State is DecisionAnalysisState.Unavailable or DecisionAnalysisState.Failed ||
            telemetry.Result is null)
        {
            var reason = string.IsNullOrWhiteSpace(telemetry.Reason)
                ? "探索条件を確定できません"
                : telemetry.Reason!;
            return Empty(reason, "—", "探索不能", telemetry);
        }

        var result = telemetry.Result;
        var completeness = result.CoverageStatus == SearchCoverageMapping.FromLegacy(result.Completeness)
            ? FormatCompleteness(result.Completeness, result.MaxTotalPieces)
            : FormatCoverage(result.CoverageStatus, result.MaxTotalPieces);
        var counts = FormatCounts(telemetry, result);
        var candidates = result.TopCandidates
            .Select((candidate, index) => CreateCandidate(
                candidate,
                index + 1,
                completeness))
            .ToArray();
        if (candidates.Length == 0)
        {
            return new DecisionAnalysisPresentation(
                "候補なし",
                "—",
                $"最大{result.MaxTotalPieces}ミノ",
                FormatQualityTransition(result.CurrentTerrain.Quality, TerrainQuality.Unknown),
                completeness,
                counts,
                BuildEmptyDetail(telemetry, result, completeness),
                Array.Empty<DecisionCandidatePresentation>(),
                null,
                null,
                false);
        }

        var best = candidates[0];
        var bestPath = best.Source.BestPath;
        return new DecisionAnalysisPresentation(
            best.FirstMove,
            $"{best.Terminal}を評価",
            $"合計{bestPath.Construction.ActualTotalPieceCount}ミノ後",
            FormatQualityTransition(result.CurrentTerrain.Quality, bestPath.Parity.Quality),
            completeness,
            counts,
            BuildDetail(telemetry, result, best.Source, completeness),
            new ReadOnlyCollection<DecisionCandidatePresentation>(candidates),
            best.Source.Key,
            bestPath.Parity.DirectParity,
            true);
    }

    public static string FormatFirstMove(FirstMoveKey move)
    {
        var hold = move.UsesHoldBeforePlacement ? "HOLD後 " : string.Empty;
        return $"{hold}{move.Piece}を{move.OriginX + 1}列・{FormatRotation(move.Rotation)}";
    }

    public static string FormatCompleteness(
        SearchCompleteness completeness,
        int maxTotalPieces) => completeness switch
        {
            SearchCompleteness.NoReachableTargetT => $"最大{maxTotalPieces}ミノ内にTなし",
            SearchCompleteness.CompleteAutoScope => "自動範囲を完全探索",
            SearchCompleteness.CertifiedBest => "最善手を確定（Top 5は未確定）",
            SearchCompleteness.CertifiedTopK => "最高評価5件を確定",
            SearchCompleteness.CertifiedParityMax5 => "最高評価候補5件を確定（同順位の全件列挙は未実施）",
            SearchCompleteness.UnknownCurrentPiece => "CURRENT未確定（推測なし）",
            SearchCompleteness.UnknownHold => "既知手のみ探索（HOLD未取得）",
            SearchCompleteness.UnknownQueueSuffix => "既知NEXTまで探索（続き未取得）",
            SearchCompleteness.UnsupportedMovementRules => "移動規則が未対応",
            SearchCompleteness.UnsupportedSpinRules => "T-Spin規則が未対応",
            SearchCompleteness.NodeLimitReached => "暫定（ノード上限）",
            SearchCompleteness.TimeLimitReached => "暫定（時間上限）",
            SearchCompleteness.MemoryLimitReached => "暫定（探索メモ上限）",
            SearchCompleteness.CancelledByNewerContext => "新しい盤面へ更新",
            _ => "探索状態不明",
        };

    public static string FormatCoverage(SearchCoverageStatus status, int maxTotalPieces) => status switch
    {
        SearchCoverageStatus.Searching => "候補を探索中",
        SearchCoverageStatus.BestFound => "発見済み最善 / 未証明",
        SearchCoverageStatus.HighQualitySet => "良好候補あり / 上位集合は未証明",
        SearchCoverageStatus.CertifiedBest => "最善手を確定（Top 5は未確定）",
        SearchCoverageStatus.CertifiedTopK => "最高評価5件を確定",
        SearchCoverageStatus.CompleteInScope => "設定範囲を完全探索",
        SearchCoverageStatus.NoReachableTargetT => $"最大{maxTotalPieces}ミノ内にTなし",
        SearchCoverageStatus.ResourceLimited => "暫定（累積資源上限）",
        SearchCoverageStatus.UnknownPieceFlow => "既知手のみ探索（続き未確定）",
        SearchCoverageStatus.Cancelled => "探索を停止",
        SearchCoverageStatus.Superseded => "新しい盤面へ更新",
        SearchCoverageStatus.UnsupportedRules => "探索規則が未対応",
        _ => "探索状態不明",
    };

    public static string FormatTerminal(int clearCount, TSpinClassification classification = TSpinClassification.Full) =>
        classification == TSpinClassification.Mini
            ? clearCount == 1 ? "TSM" : $"TSM {clearCount}"
            : clearCount switch
    {
        1 => "TSS",
        2 => "TSD",
        3 => "TST",
        _ => "T-SPIN",
    };

    private static DecisionCandidatePresentation CreateCandidate(
        RankedFirstMove candidate,
        int rank,
        string completeness)
    {
        var path = candidate.BestPath;
        var transition = path.Parity.Transition;
        var projection = transition.Targets
            .Select(static target => target.Projection)
            .FirstOrDefault(static value => value?.Sign == -1);
        return new DecisionCandidatePresentation(
            rank,
            FormatFirstMove(candidate.Key),
            FormatTerminal(path.Construction.ActualClearCount, path.Construction.BestClassification),
            $"合計{path.Construction.ActualTotalPieceCount}ミノ",
            path.Parity.DirectParity?.StateName ?? "状態—",
            FormatQuality(path.Parity.Quality),
            transition.EventClass?.ToString() ?? "R/F—",
            projection is { } reflected ? FormatReflectionClass(reflected) : string.Empty,
            completeness,
            candidate);
    }

    private static DecisionAnalysisPresentation Empty(
        string move,
        string total,
        string completeness,
        DecisionAnalysisTelemetry telemetry) =>
        new(
            move,
            "—",
            total,
            "品質 —",
            completeness,
            $"OBS {telemetry.ObservationInterpretationCount} / SAME — / FIRST — / PATH — / GOAL —",
            $"context={telemetry.ContextId} / board revision={telemetry.SourceBoardRevision}\n" +
            $"stop reason={completeness}\nsource timestamp={telemetry.SourceTimestampTicks}",
            Array.Empty<DecisionCandidatePresentation>(),
            null,
            null,
            false);

    private static string BuildEmptyDetail(
        DecisionAnalysisTelemetry telemetry,
        GoalDirectedTSpinSearchResult result,
        string completeness) =>
        $"{FormatCounts(telemetry, result)}\n" +
        $"auto region / envelope: 候補なし\n" +
        $"piece-flow plans: {result.PieceFlowAnalysis?.Plans.Count.ToString() ?? "—"}\n" +
        $"frontier upper bound: {FormatFrontierUpperBound(result)}\n" +
        $"{FormatLayerMetrics(result)}\n" +
        $"stop reason: {completeness}\n" +
        $"diagnostic: {result.Diagnostic ?? "—"}";

    private static string BuildDetail(
        DecisionAnalysisTelemetry telemetry,
        GoalDirectedTSpinSearchResult result,
        RankedFirstMove selected,
        string completeness)
    {
        var path = selected.BestPath;
        var construction = path.Construction;
        var goal = construction.PlannedGoal;
        var envelope = goal.Envelope;
        var transition = path.Parity.Transition;
        var route = construction.Routes[0];
        var kick = route.FinalRotationEdge.KickEvidence;
        var sourceParity = transition.SourceParity;
        var targetParity = path.Parity.DirectParity;
        var targetProjection = transition.Targets
            .Select(static target => target.Projection)
            .FirstOrDefault(static value => value is not null);
        var pieceFlow = string.Join(
            " > ",
            goal.PieceFlowPlan.Turns.Select(turn =>
                $"{turn.TurnIndex + 1}:{turn.Piece}/{turn.HoldAction}"));
        var placements = string.Join(
            " > ",
            construction.Steps.Select(step =>
                $"{step.TurnIndex + 1}:{step.Pose.Piece}@({step.Pose.OriginX + 1},{step.Pose.OriginY + 1})/{step.Pose.Rotation}"));
        var targetTransform = transition.Targets.FirstOrDefault()?.TotalTransform;
        var projectionText = targetProjection is { } projected
            ? $"sign={projected.Sign}, offset={projected.Offset}" +
              (projected.Sign == -1 ? $", class={FormatReflectionClass(projected)}" : string.Empty)
            : "—";

        return
            $"{FormatCounts(telemetry, result)}\n" +
            $"post-spin hole: {path.Rank.PostSpinHoleCount} (SFinder: empty cells immediately below occupied cells)\n" +
            $"auto region / envelope: X{envelope.MinX + 1}..{envelope.MaxXExclusive}, " +
            $"Y{envelope.MinY + 1}..{envelope.MaxYExclusive}; " +
            $"fill={string.Join(',', goal.TargetClearRows.Select(static row => row + 1))}; " +
            $"axis={(goal.LowerBandAxisColumn is { } axis ? axis + 1 : "—")}\n" +
            $"piece-flow plan: {pieceFlow}\n" +
            $"setup/order: {placements}\n" +
            $"T pose: ({construction.TerminalPose.OriginX + 1},{construction.TerminalPose.OriginY + 1})/" +
            $"{construction.TerminalPose.Rotation}; corners={route.SpinRuleResult.OccupiedCorners}/" +
            $"front={route.SpinRuleResult.OccupiedFrontCorners}; reachable=yes; " +
            $"kick={kick.From}->{kick.To} ({kick.Offset.X},{kick.Offset.Y}) index={kick.OverallAttemptIndex}\n" +
            $"source/target frame: {FormatFrame(transition.EventFrame)} -> {FormatFrame(path.Parity.FrameResolution.Frame)}\n" +
            $"quality frame basis: {path.Parity.FrameResolution.Status}\n" +
            $"raw parity: {FormatRaw(sourceParity)} -> {FormatRaw(targetParity)}; " +
            $"16-state={targetParity?.StateName ?? "—"}; {FormatProjectedParity(targetParity)}\n" +
            $"PT transform: {FormatTransform(targetTransform)}; R/F={transition.EventClass?.ToString() ?? "—"}; " +
            $"projection={projectionText}\n" +
            $"paths={selected.TotalPathCount}; terminal candidates={selected.TerminalCandidateCount}; " +
            $"input cost={path.InputCost?.ToString() ?? "—"}\n" +
            $"coverage: {result.CoverageStatus}; objective: {result.Objective}; " +
            $"verification: {path.VerificationStatus}; provenance: {path.Provenance.GeneratorKind}\n" +
            $"frontier upper bound: {FormatFrontierUpperBound(result)}\n" +
            $"{FormatLayerMetrics(result)}\n" +
            $"stop reason: {completeness}\n" +
            $"diagnostic: {result.Diagnostic ?? path.Parity.Diagnostic ?? "—"}";
    }

    private static string FormatCounts(
        DecisionAnalysisTelemetry telemetry,
        GoalDirectedTSpinSearchResult result) =>
        $"OBS {telemetry.ObservationInterpretationCount} / " +
        $"SAME {result.SameCurrentTSpinCount} / " +
        $"FIRST {result.DistinctFirstMoveCount} / " +
        $"PATH {result.TotalTerminalPathCount} / " +
        $"GOAL {result.GeneratedGoalCount}";

    private static string FormatLayerMetrics(GoalDirectedTSpinSearchResult result)
    {
        if (result.LayerMetrics.Count == 0)
        {
            return $"M={result.MaxTotalPieces} / layers — / metrics —";
        }

        return string.Join(
            Environment.NewLine,
            result.LayerMetrics.Select(metric =>
                $"M={metric.TotalPieceCount} / " +
                $"plans={metric.PieceFlowPlans} goals={metric.GeneratedGoals} " +
                $"pruned={metric.GoalsPrunedByBounds?.ToString() ?? "—"} " +
                $"line={metric.LineFillStates} roof={metric.RoofStates} " +
                $"structural={metric.StructuralCandidates} ordered={metric.OrderedCandidates} " +
                $"SRS={metric.ReachableTerminalTs} parity={metric.ExactParityCandidates} " +
                $"first={metric.DistinctFirstMoves} transposition={metric.TranspositionHits} " +
                $"frontier={metric.PeakFrontier?.ToString() ?? "—"} " +
                $"alloc={metric.AllocatedBytes} elapsed={metric.Elapsed.TotalMilliseconds:F1}ms " +
                $"completed={metric.Completed}"));
    }

    private static string FormatFrontierUpperBound(GoalDirectedTSpinSearchResult result) =>
        result.FrontierUpperBound is { } bound
            ? $"confirmed={bound.IsQualityConfirmed}, minimum hole={bound.PostSpinHoleCount}, quality={bound.Quality}, " +
              $"maximum clear={bound.LineClearCount}, minimum total={bound.TotalPieceCount}"
            : "—";

    private static string FormatQualityTransition(TerrainQuality before, TerrainQuality after)
    {
        var direction = before == TerrainQuality.Unknown || after == TerrainQuality.Unknown
            ? "判定保留"
            : after > before
                ? "改善"
                : after < before
                    ? "悪化"
                    : "維持";
        return $"{QualitySymbol(before)} → {QualitySymbol(after)} {direction}";
    }

    private static string FormatQuality(TerrainQuality quality) =>
        $"{QualitySymbol(quality)} {quality switch
        {
            TerrainQuality.Balanced => "良好",
            TerrainQuality.OneSideDisturbed => "片側乱れ",
            TerrainQuality.BothSidesDisturbed => "両側乱れ",
            _ => "未確定",
        }}";

    private static string QualitySymbol(TerrainQuality quality) => quality switch
    {
        TerrainQuality.Balanced => "◎",
        TerrainQuality.OneSideDisturbed => "△",
        TerrainQuality.BothSidesDisturbed => "×",
        _ => "—",
    };

    private static string FormatRotation(RotationState rotation) => rotation switch
    {
        RotationState.Spawn => "上向き",
        RotationState.Right => "右向き",
        RotationState.Reverse => "下向き",
        RotationState.Left => "左向き",
        _ => "向き不明",
    };

    private static string FormatReflectionClass(ProjectedTransform transform) => transform.Offset switch
    {
        1 => "P",
        3 => "X",
        0 => "E",
        2 => "O",
        _ => "—",
    };

    private static string FormatFrame(ParityFrame? frame) => frame is { } value
        ? $"axis {value.AxisColumn + 1}, row {value.ReferenceRow + 1}"
        : "—";

    private static string FormatRaw(ParityAnalysis? parity) => parity is null
        ? "—"
        : $"({parity.EvenWidthSide.Difference},{parity.OddWidthSide.Difference})";

    private static string FormatProjectedParity(ParityAnalysis? parity)
    {
        if (parity is null)
        {
            return "q/group/phase=—";
        }

        var projection = PttProjection.Project(new PtVector(
            parity.EvenWidthSide.Difference,
            parity.OddWidthSide.Difference));
        return $"q={projection.Q}, group={projection.Group}, phase={projection.Phase}";
    }

    private static string FormatTransform(PtTransform? transform) => transform is { } value
        ? $"linear={value.LinearPart}, translation=({value.Translation.Even},{value.Translation.Odd})"
        : "—";
}
