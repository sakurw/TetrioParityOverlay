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
    string ProjectedState,
    string Quality,
    string EventClass,
    string ReflectionClass,
    string Certainty,
    string Completeness,
    RankedFirstMove Source)
{
    public string Holes => $"hole {Source.Rank.PostSpinHoleCount}";
    public string Summary =>
        $"{Rank}. {FirstMove}  |  {Terminal} / {Holes} / {TotalPieces} / " +
        $"{PostState}/{ProjectedState} / {EventClass}" +
        $"{(string.IsNullOrEmpty(ReflectionClass) ? string.Empty : $"/{ReflectionClass}")} / " +
        $"{Quality} / {Certainty}";
    public string DetailSummary =>
        $"{Summary}{Environment.NewLine}post parity={PostState}; projected={ProjectedState}; " +
        $"verification={Source.BestPath.VerificationStatus}; coverage={Completeness}; " +
        $"generator={Source.BestPath.Provenance.GeneratorKind}";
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
        bool hasRecommendation,
        bool isRerooted)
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
        IsRerooted = isRerooted;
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

    public bool IsRerooted { get; }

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
        // Coverage is the publication contract. Legacy completeness is retained
        // for diagnostics only and must not promote a provisional candidate set.
        var baseCompleteness = FormatCoverage(
            result.CoverageStatus,
            result.MaxTotalPieces);
        var rerooted = IsSuccessfulReroot(telemetry);
        var completeness = FormatSearchStatus(
            telemetry,
            result,
            baseCompleteness,
            rerooted);
        var counts = FormatCounts(telemetry, result);
        var candidates = result.TopCandidates
            .Select((candidate, index) => CreateCandidate(
                candidate,
                index + 1,
                completeness,
                rerooted))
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
                false,
                rerooted);
        }

        var best = candidates[0];
        var bestPath = best.Source.BestPath;
        return new DecisionAnalysisPresentation(
            best.FirstMove,
            $"{best.Terminal}を評価",
            $"{(rerooted ? "残り" : "合計")}{bestPath.Construction.ActualTotalPieceCount}ミノ後",
            FormatQualityTransition(result.CurrentTerrain.Quality, bestPath.Parity.Quality),
            completeness,
            counts,
            BuildDetail(telemetry, result, best.Source, completeness),
            new ReadOnlyCollection<DecisionCandidatePresentation>(candidates),
            best.Source.Key,
            bestPath.Parity.DirectParity,
            true,
            rerooted);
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
            SearchCompleteness.CertifiedTopK => "上位5件を確定",
            SearchCompleteness.CertifiedParityMax5 => "良好候補あり / 上位集合は未証明",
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
        SearchCoverageStatus.Searching => "探索継続中",
        SearchCoverageStatus.BestFound => "発見済み最善 / 未証明",
        SearchCoverageStatus.HighQualitySet => "良好候補あり / 上位集合は未証明",
        SearchCoverageStatus.CertifiedBest => "最善手を確定（Top 5は未確定）",
        SearchCoverageStatus.CertifiedTopK => "上位5件を確定",
        SearchCoverageStatus.CompleteInScope => "自動範囲を完全探索",
        SearchCoverageStatus.NoReachableTargetT => $"最大{maxTotalPieces}ミノ内にTなし",
        SearchCoverageStatus.ResourceLimited => "resource上限 / 暫定",
        SearchCoverageStatus.UnknownPieceFlow => "既知手のみ探索（続き未確定）",
        SearchCoverageStatus.Cancelled => "探索を停止",
        SearchCoverageStatus.Superseded => "新しい盤面へ更新",
        SearchCoverageStatus.UnsupportedRules => "探索規則が未対応",
        _ => "探索状態不明",
    };

    public static string FormatCertainty(
        ParityEvaluationCertainty certainty) => certainty switch
        {
            ParityEvaluationCertainty.ExactAffine =>
                "ExactAffine（遷移まで厳密）",
            ParityEvaluationCertainty.QualityConfirmed =>
                "QualityConfirmed（品質を直接確認）",
            _ => "未確定",
        };

    private static string FormatSearchStatus(
        DecisionAnalysisTelemetry telemetry,
        GoalDirectedTSpinSearchResult result,
        string baseCompleteness,
        bool rerooted)
    {
        var displayed = telemetry.SessionMetrics?.Candidates.DisplayedFirstMoves;
        if (displayed is null or <= 0)
            displayed = result.TopCandidates.Count;
        var status = telemetry.State == DecisionAnalysisState.Searching
            ? result.CoverageStatus switch
            {
                SearchCoverageStatus.BestFound =>
                    "発見済み最善 / 未証明 / 探索継続中",
                SearchCoverageStatus.HighQualitySet =>
                    $"高評価候補{displayed}件 / 上位集合は未証明 / 探索継続中",
                _ when displayed > 0 =>
                    $"候補{displayed}件 / 未証明 / 探索継続中",
                _ => "探索継続中",
            }
            : baseCompleteness;
        return rerooted ? $"手順を引継ぎ / {status}" : status;
    }

    private static bool IsSuccessfulReroot(
        DecisionAnalysisTelemetry telemetry)
    {
        var status = telemetry.SessionMetrics?.Reuse.Status ??
            telemetry.RerootStatus;
        return status is SearchRerootStatus.ExactChild or
            SearchRerootStatus.ExactTransposition;
    }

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
        string completeness,
        bool rerooted)
    {
        var path = candidate.BestPath;
        var transition = path.Parity.Transition;
        var projection = transition.Targets
            .Select(static target => target.Projection)
            .FirstOrDefault(static value => value?.Sign == -1);
        var projectedState = path.Parity.DirectParity is { } directParity
            ? PttProjection.Project(new PtVector(
                directParity.EvenWidthSide.Difference,
                directParity.OddWidthSide.Difference)).StateName
            : "A/B—";
        return new DecisionCandidatePresentation(
            rank,
            FormatFirstMove(candidate.Key),
            FormatTerminal(path.Construction.ActualClearCount, path.Construction.BestClassification),
            $"{(rerooted ? "残り" : "合計")}{path.Construction.ActualTotalPieceCount}ミノ",
            path.Parity.DirectParity?.StateName ?? "状態—",
            projectedState,
            FormatQuality(path.Parity.Quality),
            transition.EventClass?.ToString() ?? "R/F—",
            projection is { } reflected ? FormatReflectionClass(reflected) : string.Empty,
            FormatCertainty(path.Parity.Certainty),
            completeness,
            candidate);
    }

    private static DecisionAnalysisPresentation Empty(
        string move,
        string total,
        string completeness,
        DecisionAnalysisTelemetry telemetry)
    {
        var rerooted = IsSuccessfulReroot(telemetry);
        return new(
            move,
            "—",
            total,
            "品質 —",
            completeness,
            $"OBS {telemetry.ObservationInterpretationCount} / SAME — / FIRST — / PATH — / GOAL —",
            $"context={telemetry.ContextId} / board revision={telemetry.SourceBoardRevision}\n" +
            $"reroot publication={telemetry.RerootStatus}\n" +
            $"{FormatExecutionOptions(telemetry.ExecutionOptions)}\n" +
            $"{FormatSessionMetrics(telemetry.SessionMetrics)}\n" +
            $"stop reason={completeness}\nsource timestamp={telemetry.SourceTimestampTicks}",
            Array.Empty<DecisionCandidatePresentation>(),
            null,
            null,
            false,
            rerooted);
    }

    private static string BuildEmptyDetail(
        DecisionAnalysisTelemetry telemetry,
        GoalDirectedTSpinSearchResult result,
        string completeness) =>
        $"{FormatCounts(telemetry, result)}\n" +
        $"auto region / envelope: 候補なし\n" +
        $"piece-flow plans: {result.PieceFlowAnalysis?.Plans.Count.ToString() ?? "—"}\n" +
        $"frontier upper bound: {FormatFrontierUpperBound(result)}\n" +
        $"{FormatLayerMetrics(result)}\n" +
        $"{FormatExecutionOptions(telemetry.ExecutionOptions)}\n" +
        $"{FormatSessionMetrics(telemetry.SessionMetrics)}\n" +
        $"reroot publication: {telemetry.RerootStatus}\n" +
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
            $"verification: {path.VerificationStatus}; certainty: {FormatCertainty(path.Parity.Certainty)}\n" +
            $"{FormatProvenance(path.Provenance)}\n" +
            $"frontier upper bound: {FormatFrontierUpperBound(result)}\n" +
            $"{FormatLayerMetrics(result)}\n" +
            $"{FormatExecutionOptions(telemetry.ExecutionOptions)}\n" +
            $"{FormatSessionMetrics(telemetry.SessionMetrics)}\n" +
            $"reroot publication: {telemetry.RerootStatus}\n" +
            $"stop reason: {completeness}\n" +
            $"diagnostic: {result.Diagnostic ?? path.Parity.Diagnostic ?? "—"}";
    }

    private static string FormatCounts(
        DecisionAnalysisTelemetry telemetry,
        GoalDirectedTSpinSearchResult result)
    {
        var legacy =
            $"OBS {telemetry.ObservationInterpretationCount} / " +
            $"SAME {result.SameCurrentTSpinCount} / " +
            $"FIRST {result.DistinctFirstMoveCount} / " +
            $"PATH {result.TotalTerminalPathCount} / " +
            $"GOAL {result.GeneratedGoalCount}";
        if (telemetry.SessionMetrics is not { } metrics) return legacy;
        return $"{legacy} / RETAINED {metrics.Candidates.RetainedPaths}/{metrics.Candidates.InternalCapacity} / " +
            $"DISPLAY {metrics.Candidates.DisplayedFirstMoves}";
    }

    private static string FormatLayerMetrics(GoalDirectedTSpinSearchResult result)
    {
        if (result.LayerMetrics.Count == 0)
        {
            return $"M={result.MaxTotalPieces} / layers — / metrics —";
        }

        return $"N1 complete={result.Immediate.IsComplete}: {result.Immediate.Describe()}\n" +
            (result.TwoPiece is { } two ?
                $"N2 plans={two.CompletedPlans}/{two.Plans} complete={two.IsComplete} " +
                $"setup={two.SetupLocks} intermediate-clear={two.IntermediateClearPrunes} " +
                $"locks={two.TerminalLocks} rotation={two.RotationEnded} spin={two.SpinValid} " +
                $"clear={two.ClearValid} parity={two.ParityEvaluated} emitted={two.EmittedCandidates}\n" : "") +
            string.Join(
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

    private static string FormatProvenance(CandidateProvenance provenance) =>
        $"provenance: generator={provenance.GeneratorKind}; policy={provenance.ConstructionPolicy}; " +
        $"seed={(provenance.Seed is { } seed ? $"0x{seed:X16}" : "—")}; " +
        $"restart={provenance.RestartIndex}; pattern={provenance.PatternId ?? "—"}";

    private static string FormatExecutionOptions(
        PersistentSearchOptions? options)
    {
        if (options is null)
            return "execution profile: legacy one-shot / persistent options unavailable";
        return $"execution profile: {options.Profile}; policy={options.ConstructionPolicy}; " +
            $"slice={options.Slice.TimeQuantum.TotalMilliseconds:F0}ms/" +
            $"{options.Slice.StructuralStateQuantum} states/" +
            $"{options.Slice.StructuralResultQuantum} results/" +
            $"{options.Slice.OrderedVerificationQuantum} ordered; " +
            $"cumulative CPU={options.CumulativeCpuLimit.TotalSeconds:F1}s/" +
            $"{options.CumulativeStateLimit} states/{options.CumulativeOrderedLimit} ordered; " +
            $"resident limit={FormatBytes(options.MaxEstimatedResidentBytes)}; " +
            $"cache limit={FormatBytes(options.ReachabilityCacheBytes)}; duty={options.DutyCycle:P0}; " +
            $"MITM={OnOff(options.EnableMitm)} DB={OnOff(options.EnablePatternDatabase)} " +
            $"heuristic={OnOff(options.EnableHeuristicPortfolio)}";
    }

    private static string FormatSessionMetrics(
        SearchSessionMetrics? metrics)
    {
        if (metrics is null)
            return "session metrics: unavailable (legacy one-shot)";
        var candidates = metrics.Candidates;
        var reuse = metrics.Reuse;
        var sharing = metrics.Sharing;
        var solvers = metrics.Solvers;
        var parking = metrics.Parking;
        var patterns = metrics.Patterns;
        var cursor = metrics.Cursors;
        var lines = new List<string>
        {
            $"session: slices={metrics.SliceCount}; active={metrics.ActiveElapsed.TotalMilliseconds:F1}ms; " +
            $"cpu={(metrics.Cpu is { } cpu ? $"{cpu.TotalMilliseconds:F1}ms" : "—")}; " +
            $"states={metrics.StructuralStates}; structural={metrics.StructuralResults}; " +
            $"ordered={metrics.OrderedVerifications}",
            $"memory: alloc={FormatBytes(metrics.AllocatedBytes)}; resident estimate={FormatBytes(metrics.EstimatedResidentBytes)}; " +
            $"peak estimate={FormatBytes(metrics.PeakEstimatedResidentBytes)}",
            $"reachability cache: hit={metrics.ReachabilityHits}; miss={metrics.ReachabilityMisses}; " +
            $"evict={metrics.ReachabilityEvictions}",
            $"candidate pool: retained paths={candidates.RetainedPaths}/{candidates.InternalCapacity}; " +
            $"displayed FirstMove={candidates.DisplayedFirstMoves}; distinct FirstMove={candidates.DistinctFirstMoves}; " +
            $"terminal paths: " +
            $"TST={candidates.TstPaths}; TSD={candidates.TsdPaths}; TSS={candidates.TssPaths}; " +
            $"TSM={candidates.TsmPaths}; evicted={candidates.EvictedPaths}",
            $"candidate certainty: quality confirmed (includes ExactAffine)={candidates.QualityConfirmedPaths}; " +
            $"ExactAffine={candidates.ExactAffinePaths}",
            $"candidate generator retained paths (sources may overlap): " +
            $"{FormatGeneratorSources(candidates.GeneratorSources)}",
            $"reroot: status={reuse.Status}; attempts={reuse.ExactRerootAttempts}; " +
            $"success={reuse.ExactRerootSuccesses}; transposition={reuse.TranspositionRerootSuccesses}; " +
            $"suffixes={reuse.ReusedTerminalSuffixes}; reusedStates={reuse.ReusedStructuralStates}; " +
            $"suffixOrdered={reuse.SuffixOrderedVerifications}; reason={reuse.Reason ?? "—"}",
            $"cursors (exact structural): created={cursor.Created}; resumed={cursor.ResumeCalls}; " +
            $"completed={cursor.Completed}; evicted={cursor.Evicted}",
            $"solvers: DFS={solvers.DfsFamilies}; MITM={solvers.MitmFamilies}; " +
            $"halves={solvers.MitmLeftHalves}+{solvers.MitmRightHalves}; " +
            $"joins={solvers.MitmJoinAttempts}/{solvers.MitmAcceptedJoins}",
            $"sharing: families={sharing.GeometryFamilies}; planSolvesAvoided={sharing.PlanSolvesAvoided}; " +
            $"lineFillReuses={sharing.LineFillReuses}; catalog=" +
            $"{sharing.CatalogHits}/{sharing.CatalogMisses}/{sharing.CatalogEvictions}; " +
            $"catalogBytes={FormatBytes(sharing.CatalogEstimatedBytes)}",
            $"parking: locks={parking.AttemptedParkingLocks}/{parking.AcceptedParkingLocks}; " +
            $"states={parking.VisitedStates}; beamPrunes={parking.BeamPrunes}; " +
            $"ordered={parking.ExactVerifierCalls}; verified={parking.GeneratedVerifiedCandidates}; " +
            $"provisional={parking.IsProvisional}",
            $"pattern DB: status={patterns.Status}; templates={patterns.DatabaseTemplates}; " +
            $"offlineScopeComplete={patterns.PatternScopeComplete}; embeddings=" +
            $"{patterns.EmbeddingsChecked}/{patterns.MatchedEmbeddings}; ordered={patterns.OrderedCalls}; " +
            $"verified={patterns.VerifiedConstructions}; new={patterns.NewVerifiedPaths}; " +
            $"resident={FormatBytes(patterns.EstimatedResidentBytes)}; diagnostic={patterns.Diagnostic ?? "—"}",
            $"generator schedule: {FormatGeneratorSchedule(metrics.GeneratorSchedule)}",
            $"generator depth/clear: {FormatGeneratorDepthClear(metrics.Generators)}",
            $"depth/clear buckets: {FormatBuckets(metrics.Buckets)}",
        };
        if (metrics.Heuristics is { } heuristic)
            lines.Add(
                $"heuristic portfolio: seed=0x{heuristic.RootSeed:X16}; status={heuristic.Status}; " +
                $"provisional={heuristic.IsProvisional}; exhausted={heuristic.IsExhausted}; " +
                $"plans={heuristic.PlansConsidered - heuristic.PlansNotSelected}/{heuristic.PlansConsidered}; " +
                $"goals={heuristic.GoalsSelected}/{heuristic.GoalsConsidered}; restarts={heuristic.RestartsStarted}; " +
                $"frontierDrops={heuristic.GoalEnumerationFrontiersDropped + heuristic.StructuralFrontiersDropped}; " +
                $"states={heuristic.StructuralStates}; ordered={heuristic.OrderedCalls}; " +
                $"verified={heuristic.ExactVerifiedCandidates}; new={heuristic.NewVerifiedPaths}; " +
                $"resident={FormatBytes(heuristic.EstimatedResidentBytes)}");
        else
            lines.Add("heuristic portfolio: disabled / no metrics");
        return string.Join(Environment.NewLine, lines);
    }

    private static string FormatGeneratorSources(
        IReadOnlyList<CandidateGeneratorPathCount> sources) =>
        sources.Count == 0
            ? "—"
            : string.Join(", ", sources.Select(source =>
                $"{source.GeneratorKind}={source.RetainedPaths}"));

    private static string FormatGeneratorSchedule(
        IReadOnlyList<GeneratorSchedulingMetrics> schedule) =>
        schedule.Count == 0
            ? "—"
            : string.Join(", ", schedule.Select(item =>
                $"{item.GeneratorKind}[q={item.Quanta},state={item.States}," +
                $"result={item.StructuralResults},ordered={item.OrderedCalls},new={item.NewVerifiedPaths}]"));

    private static string FormatGeneratorDepthClear(
        IReadOnlyList<GeneratorExecutionMetrics> generators) =>
        generators.Count == 0
            ? "—"
            : string.Join(", ", generators.Select(item =>
                $"{item.GeneratorKind}/N{item.TotalPieceCount}/C{item.TargetClearCount}" +
                $"[q={item.Advances},state={item.StructuralStates},result={item.StructuralResults}," +
                $"ordered={item.OrderedCalls},new={item.NewVerifiedPaths}]"));

    private static string FormatBuckets(
        IReadOnlyList<GoalWorkBucketMetrics> buckets) =>
        buckets.Count == 0
            ? "—"
            : string.Join(", ", buckets.Select(item =>
                $"N{item.Key.TotalPieceCount}/C{item.Key.TargetClearCount}/{item.Key.GeneratorKind}" +
                $"[q={item.Quanta},state={item.States},new={item.NewPaths},done={item.Completed}]"));

    private static string FormatBytes(long value) =>
        value >= 1024 * 1024
            ? $"{value / (1024d * 1024d):F1} MiB"
            : value >= 1024
                ? $"{value / 1024d:F1} KiB"
                : $"{value} B";

    private static string OnOff(bool value) => value ? "on" : "off";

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
        return $"state={projection.StateName}, q={projection.Q}, " +
            $"group={projection.Group}, phase={projection.Phase}";
    }

    private static string FormatTransform(PtTransform? transform) => transform is { } value
        ? $"linear={value.LinearPart}, translation=({value.Translation.Even},{value.Translation.Odd})"
        : "—";
}
