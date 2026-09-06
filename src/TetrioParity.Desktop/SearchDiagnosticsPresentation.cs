using TetrioParity.Search.Models;
using TetrioParity.Search.Planning;
using TetrioParity.Search.PieceFlow;

namespace TetrioParity.Desktop;

/// <summary>Pure, read-only diagnostic projection; no search state or coverage decisions.</summary>
internal static class SearchDiagnosticsPresentation
{
    internal static string FormatLayerMetrics(GoalDirectedTSpinSearchResult result)
    {
        return FormatExactLanes(result.Immediate, result.TwoPiece) + "\n" +
            (result.LayerMetrics.Count == 0 ? $"M={result.MaxTotalPieces} / layers — / metrics —" : string.Join(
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
                $"completed={metric.Completed}")));
    }

    internal static string FormatProvenance(CandidateProvenance provenance) =>
        $"provenance: generator={provenance.GeneratorKind}; policy={provenance.ConstructionPolicy}; " +
        $"seed={(provenance.Seed is { } seed ? $"0x{seed:X16}" : "—")}; " +
        $"restart={provenance.RestartIndex}; pattern={provenance.PatternId ?? "—"}";

    internal static string FormatExecutionOptions(
        PersistentSearchOptions? options)
    {
        if (options is null)
            return "execution profile: legacy one-shot / persistent options unavailable";
        return $"execution profile: {options.Profile}; policy={options.ConstructionPolicy}; " +
            $"slice={options.Slice.TimeQuantum.TotalMilliseconds:F0}ms/" +
            $"{options.Slice.StructuralStateQuantum} states/" +
            $"{options.Slice.StructuralResultQuantum} results/" +
            $"{options.Slice.OrderedVerificationQuantum} ordered; " +
            $"cumulative {FormatCumulativeLimits(options)}; " +
            $"resident limit={FormatBytes(options.MaxEstimatedResidentBytes)}; " +
            $"cache limit={FormatBytes(options.ReachabilityCacheBytes)}; duty={options.DutyCycle:P0}; " +
            $"MITM={OnOff(options.EnableMitm)} DB={OnOff(options.EnablePatternDatabase)} " +
            $"heuristic={OnOff(options.EnableHeuristicPortfolio)} " +
            $"prefix-kernel={OnOff(options.EnableOrderedPrefixKernel)} beam-stack={OnOff(options.EnableBeamStack)}; " +
            $"positive frontier capacity={options.PositiveFrontierCapacity}";
    }

    internal static string FormatSessionMetrics(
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
            $"positive reroot: frontiers={reuse.ReusedPositiveFrontiers}; prefixLocks={reuse.ReusedPrefixLocks}; " +
            $"ordered={reuse.FrontierOrderedVerifications}; exactVerified={reuse.FrontierExactVerifiedCandidates}; " +
            $"newPaths={reuse.FrontierVerifiedPaths} (frontier reuse alone is not a terminal proof)",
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
            $"session exact lanes: {FormatExactLanes(metrics.Immediate, metrics.TwoPiece)}",
            FormatPruning(metrics.Pruning),
            $"goal queues (ordering only): {FormatQueues(metrics.GoalQueues)}",
            $"portfolio queues (ordering only): {FormatQueues(metrics.PortfolioQueues)}",
            FormatPrefixKernel(metrics.PrefixKernel),
            FormatBeamStack(metrics.BeamStack),
            $"verified DAG: nodes={metrics.VerifiedDag.CanonicalNodes}; edges={metrics.VerifiedDag.Edges}; " +
            $"sharedPrefix={metrics.VerifiedDag.SharedPrefixHits}; transposition={metrics.VerifiedDag.TranspositionHits}; " +
            $"duplicatePaths={metrics.VerifiedDag.DuplicatePaths}; paths={metrics.VerifiedDag.Paths}; " +
            $"terminalSuffixRefs={metrics.VerifiedDag.TerminalSuffixReferences}",
            $"positive DAG: admissions={metrics.PositiveDag.Admissions}; nodes={metrics.PositiveDag.CanonicalNodes}; " +
            $"witnesses={metrics.PositiveDag.RetainedWitnesses}; transposition={metrics.PositiveDag.TranspositionHits}; " +
            $"duplicates={metrics.PositiveDag.DuplicateWitnesses}; evictions={metrics.PositiveDag.Evictions}; " +
            $"rejected={metrics.PositiveDag.RejectedRecords}; resident={FormatBytes(metrics.PositiveDag.EstimatedResidentBytes)} " +
            "(合法prefixの再利用であり、終端成功・探索全体の完全性の証明ではありません)",
            "proof boundary: 候補の厳密検証と、探索全体のcoverage / Provisionalは別の情報です。",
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

    internal static string FormatTerminalPrerequisite(PieceFlowTerminalPrerequisite prerequisite) => prerequisite switch
    {
        PieceFlowTerminalPrerequisite.None => "追加spawn条件なし",
        PieceFlowTerminalPrerequisite.UnknownFreshSpawnThenKnownHeldT =>
            "未知spawn全7種確認後、既知HOLD T（CURRENTやNEXT末尾を推測しません）",
        _ => "未対応の終端条件（推測なし）",
    };

    internal static string FormatConstructionPrerequisite(TetrioParity.Search.Ordering.VerifiedOrderedConstruction construction) =>
        FormatTerminalPrerequisite(construction.TerminalKind == TetrioParity.Search.Ordering.OrderedTerminalKind.PlannedGoal &&
            construction.ActualTotalPieceCount == construction.PlannedGoal.PieceFlowPlan.TotalPieceCount
                ? construction.PlannedGoal.PieceFlowPlan.TerminalPrerequisite : PieceFlowTerminalPrerequisite.None);

    private static string FormatExactLanes(ImmediateTSpinDiagnostics immediate, TwoPieceExactDiagnostics? two) =>
        $"N1 complete={immediate.IsComplete}: {immediate.Describe()}\n" +
        (two is null ? "N2 metrics: unavailable" :
            $"N2 plans={two.CompletedPlans}/{two.Plans}; knownPlansExhausted={two.KnownPlansExhausted}; " +
            $"scopeComplete={two.IsComplete}; work={two.WorkItems}; reachability={two.ReachabilityCalls}; " +
            $"cacheHits={two.CacheHits}; reachableStates={two.ReachableStates}; setup={two.SetupLocks}; " +
            $"intermediate-clear={two.IntermediateClearPrunes}; locks={two.TerminalLocks}; " +
            $"rotation={two.RotationEnded}; spin={two.SpinValid}; clear={two.ClearValid}; " +
            $"parity={two.ParityEvaluated}; emitted={two.EmittedCandidates}; elapsed={two.Elapsed.TotalMilliseconds:F1}ms");

    private static string FormatPruning(SafePruningMetrics pruning) =>
        $"safe pruning: rotation={pruning.RotationPrunes}/{pruning.RotationChecks}; " +
        $"alternativesRemoved={pruning.RotationAlternativesRemoved}; capacity={pruning.CapacityPrunes}/{pruning.CapacityChecks}; " +
        $"inconclusive={pruning.Inconclusive}; support={pruning.SupportPrunes}/{pruning.SupportChecks}; " +
        $"pieceFlow={pruning.PieceFlowPrunes}/{pruning.PieceFlowChecks}; " +
        $"lineSignature={pruning.LineSignaturePrunes}/{pruning.LineSignatureQueries}; cacheHits={pruning.LineSignatureCacheHits}; " +
        $"intermediateClear={pruning.IntermediateClearPrunes}; redundancy={pruning.RedundancyPrunes}";

    private static string FormatQueues(IReadOnlyList<GoalWorkQueueMetrics> queues) => BoundedJoin(queues, item =>
        $"{item.Queue}[q={item.Quanta},state={item.States},result={item.Results},ordered={item.OrderedCalls}," +
        $"exact={item.ExactVerified},new={item.NewPaths},first={item.NewFirstMoves}]", 16);

    private static string FormatPrefixKernel(OrderedPrefixKernelMetrics metric) =>
        $"prefix kernel: status={metric.Status}; provisional={metric.IsProvisional}; exhausted={metric.IsExhausted}; " +
        $"prefix={metric.PrefixStates}; canonical={metric.CanonicalPrefixStates}; transposition={metric.PrefixTranspositionHits}; " +
        $"duplicateWitnesses={metric.DuplicatePrefixWitnesses}; embeddings={metric.KernelEmbeddings}; matches={metric.KernelMatches}; " +
        $"joins={metric.BidirectionalJoins}/{metric.JoinChecks}; states={metric.States}; " +
        $"ordered={metric.OrderedCalls}; exactVerified={metric.ExactVerifiedCandidates}; duplicates={metric.DuplicatePaths}; " +
        $"new={metric.NewVerifiedPaths}; first={metric.NewFirstMoves}; resident={FormatBytes(metric.EstimatedResidentBytes)}; " +
        $"frontierPeak={FormatBytes(metric.PeakEstimatedFrontierBytes)}\n" +
        $"prefix rejects: empty={metric.EmptyConflictRejects}; coverage={metric.CoverageRejects}; support={metric.SupportRejects}; " +
        $"pieceFlow={metric.PieceFlowRejects}; finalRotation={metric.FinalRotationRejects}; " +
        $"intermediateClear={metric.IntermediateClearRejects}; goal={metric.GoalRejects}; diagnostic={metric.Diagnostic ?? "—"}";

    private static string FormatBeamStack(TetrioParity.Search.Heuristics.BeamStackMetrics metric) =>
        $"beam stack: status={metric.Status}; provisional={metric.IsProvisional}; exhausted={metric.IsExhausted}; " +
        $"states={metric.States}; goals={metric.Goals}; expanded={metric.ExpandedNodes}; deferred={metric.DeferredNodes}; " +
        $"backtracks={metric.Backtracks}; structural={metric.StructuralResults}; ordered={metric.OrderedCalls}; " +
        $"exactVerified={metric.ExactVerifiedCandidates}; new={metric.NewVerifiedPaths}; first={metric.NewFirstMoves}; " +
        $"duplicates={metric.DuplicatePaths}; resident={FormatBytes(metric.EstimatedResidentBytes)}; " +
        $"frontierPeak={FormatBytes(metric.PeakEstimatedFrontierBytes)}\n" +
        $"beam rejects: empty={metric.EmptyRejects}; coverage={metric.CoverageRejects}; rotation={metric.RotationRejects}; " +
        $"intermediateClear={metric.IntermediateClearRejects}; pieceFlow={metric.PieceFlowRejects}\n" +
        $"beam imported: frontiers={metric.ImportedFrontiers}; prefixLocks={metric.ImportedPrefixLocks}; " +
        $"ordered={metric.ImportedOrderedCalls}; exactVerified={metric.ImportedExactVerifiedCandidates}; new={metric.ImportedVerifiedPaths}\n" +
        "beam partitions: " + BoundedJoin(metric.Partitions, item =>
            $"N{item.Key.TotalPieceCount}/C{item.Key.TargetClearCount}/first={DecisionAnalysisPresentation.FormatFirstMove(item.Key.FirstMove)}/" +
            $"orientation={item.Key.TerminalOrientation}/band={item.Key.PivotBand}" +
            $"[state={item.States},deferred={item.DeferredNodes},backtrack={item.Backtracks},result={item.Results},done={item.IsExhausted}]", 12);

    private static string BoundedJoin<T>(IReadOnlyList<T> items, Func<T, string> format, int limit) =>
        items.Count == 0 ? "—" : string.Join(", ", items.Take(limit).Select(format)) +
            (items.Count > limit ? $" … (+{items.Count - limit}件省略)" : string.Empty);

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

    private static string FormatCumulativeLimits(PersistentSearchOptions options) =>
        options.HasUnlimitedCumulativeWork
            ? "CPU/states/ordered=unlimited (resident limit still enforced)"
            : $"CPU={options.CumulativeCpuLimit.TotalSeconds:F1}s/" +
              $"{options.CumulativeStateLimit} states/{options.CumulativeOrderedLimit} ordered";

    internal static string FormatFrontierUpperBound(GoalDirectedTSpinSearchResult result) =>
        result.FrontierUpperBound is { } bound
            ? $"confirmed={bound.IsQualityConfirmed}, minimum hole={bound.PostSpinHoleCount}, quality={bound.Quality}, " +
              $"maximum clear={bound.LineClearCount}, minimum total={bound.TotalPieceCount}"
            : "—";

}
