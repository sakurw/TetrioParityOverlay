using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Benchmarking;
using TetrioParity.Search.Models;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

if (args.Contains("--hold7-vision", StringComparer.Ordinal))
{
    await HoldVisionBenchmark.RunAsync(BenchmarkOptions.Parse(args.Where(arg => arg != "--hold7-vision").ToArray()));
    return;
}
if (args.Contains("--hold7-frontier", StringComparer.Ordinal))
{
    PositiveFrontierBenchmark.Run(BenchmarkOptions.Parse(args.Where(arg => arg != "--hold7-frontier").ToArray()));
    return;
}
if (args.Contains("--anytime-audit", StringComparer.Ordinal))
{
    var remaining = args.Where(arg => arg != "--anytime-audit").ToList();
    var inputs = new List<string>();
    while (remaining.IndexOf("--audit-input") is var index && index >= 0)
    {
        if (index + 1 >= remaining.Count) throw new ArgumentException("Missing audit input path.");
        inputs.Add(remaining[index + 1]); remaining.RemoveRange(index,2);
    }
    AnytimeCandidateAudit.Run(BenchmarkOptions.Parse(remaining),inputs);
    return;
}
if (args.Contains("--persistent-exact-corpus", StringComparer.Ordinal))
{
    PersistentExactCorpusBenchmark.Run(BenchmarkOptions.Parse(args.Where(arg => arg != "--persistent-exact-corpus").ToArray()));
    return;
}
if (args.Contains("--anytime-mitm", StringComparer.Ordinal))
{
    MitmStructuralBenchmark.Run(BenchmarkOptions.Parse(args.Where(arg => arg != "--anytime-mitm").ToArray()));
    return;
}
if (args.Contains("--anytime-reroot", StringComparer.Ordinal))
{
    RerootTransitionBenchmark.Run(BenchmarkOptions.Parse(args.Where(arg => arg != "--anytime-reroot").ToArray()));
    return;
}
if (args.Contains("--hold7-search", StringComparer.Ordinal))
{
    PersistentAnytimeBenchmark.Run(BenchmarkOptions.Parse(args.Where(arg => arg != "--hold7-search").ToArray()), "hold7");
    return;
}
if (args.Contains("--persistent-anytime", StringComparer.Ordinal) || args.Contains("--anytime-ablation", StringComparer.Ordinal) || args.Contains("--anytime-profiles", StringComparer.Ordinal))
{
    var mode = args.Contains("--anytime-ablation", StringComparer.Ordinal) ? "ablation" :
        args.Contains("--anytime-profiles", StringComparer.Ordinal) ? "profiles" : "corpus";
    PersistentAnytimeBenchmark.Run(BenchmarkOptions.Parse(args.Where(arg => arg is not ("--persistent-anytime" or "--anytime-ablation" or "--anytime-profiles")).ToArray()), mode);
    return;
}
if (args.Contains("--legacy-anytime", StringComparer.Ordinal) || args.Contains("--exact-corpus", StringComparer.Ordinal))
{
    LegacyAnytimeBenchmark.Run(BenchmarkOptions.Parse(args.Where(arg => arg is not ("--legacy-anytime" or "--exact-corpus")).ToArray()),
        args.Contains("--exact-corpus", StringComparer.Ordinal));
    return;
}
if (args.Contains("--anytime-fixtures", StringComparer.Ordinal))
{
    var receipts = AnytimeFixtureVerification.Verify();
    Console.WriteLine(JsonSerializer.Serialize(receipts, new JsonSerializerOptions { WriteIndented = true }));
    if (receipts.Any(receipt => receipt.VerifiedPaths == 0)) Environment.ExitCode = 1;
    return;
}
if (args.Contains("--pattern-database", StringComparer.Ordinal))
{
    PatternDatabaseBenchmark.Run(BenchmarkOptions.Parse(args.Where(arg => arg != "--pattern-database").ToArray()));
    return;
}
if (args.Contains("--continuation", StringComparer.Ordinal))
{
    ContinuationBenchmark.Run(BenchmarkOptions.Parse(args.Where(arg => arg != "--continuation").ToArray()));
    return;
}
var options = BenchmarkOptions.Parse(args);
var corpus = BenchmarkCorpus.Create();

for (var warmup = 0; warmup < options.WarmupIterations; warmup++)
{
    foreach (var scenario in corpus)
    {
        _ = RunSearch(
            scenario,
            TSpinSearchOptions.MaximumTotalPieces,
            sampleIndex: -1,
            options);
    }
}

var samples = new List<SearchRunMeasurement>(
    TSpinSearchOptions.MaximumTotalPieces * options.SamplesPerScenario * corpus.Count);
for (var maxTotalPieces = TSpinSearchOptions.MinimumTotalPieces;
     maxTotalPieces <= TSpinSearchOptions.MaximumTotalPieces;
     maxTotalPieces++)
{
    for (var sampleIndex = 0; sampleIndex < options.SamplesPerScenario; sampleIndex++)
    {
        foreach (var scenario in corpus)
        {
            samples.Add(RunSearch(scenario, maxTotalPieces, sampleIndex, options));
        }
    }
}

ValidateProtocol(samples, corpus.Count, options.SamplesPerScenario);
var corpusExercise = MeasureCorpusExercise(samples);
ValidateCorpusExercise(corpusExercise);
using var benchmarkProcess = Process.GetCurrentProcess();
var gcMemory = GC.GetGCMemoryInfo();
var document = new
{
    schema = "tetrio-parity-goal-directed-search-benchmark-v2",
    measurement = "GoalDirectedTSpinSearch.Search",
    generatedAtUtc = DateTimeOffset.UtcNow,
    runtime = Environment.Version.ToString(),
    framework = RuntimeInformation.FrameworkDescription,
    os = Environment.OSVersion.ToString(),
    osArchitecture = RuntimeInformation.OSArchitecture.ToString(),
    processArchitecture = RuntimeInformation.ProcessArchitecture.ToString(),
    processorCount = Environment.ProcessorCount,
    processorIdentifier = Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER"),
    sourceRevision = options.SourceRevision,
    searchAssembly = new
    {
        version = typeof(GoalDirectedTSpinSearch).Assembly.GetName().Version?.ToString(),
        sha256 = FileSha256(typeof(GoalDirectedTSpinSearch).Assembly.Location),
    },
    benchmarkAssembly = new
    {
        version = Assembly.GetExecutingAssembly().GetName().Version?.ToString(),
        sha256 = FileSha256(Assembly.GetExecutingAssembly().Location),
    },
    stopwatchFrequency = Stopwatch.Frequency,
    allocationCounter = "GC.GetAllocatedBytesForCurrentThread",
    searchProtocolMemory = new
    {
        processLifetimePeakWorkingSetBytes = benchmarkProcess.PeakWorkingSet64,
        managedHeapSizeBytes = gcMemory.HeapSizeBytes,
        managedTotalCommittedBytes = gcMemory.TotalCommittedBytes,
        managedTotalAllocatedBytes = GC.GetTotalAllocatedBytes(precise: true),
        note = "Process/GC snapshot after all search samples and before JSON serialization; it is not a per-sample peak.",
    },
    protocol = new
    {
        options.SamplesPerScenario,
        options.WarmupIterations,
        options.TimeoutMilliseconds,
        structuralBudget = new
        {
            options.MaxVisitedStates,
            options.MaxResults,
            options.MaxMemoEntries,
            enableMemoization = true,
        },
        maxTotalPieces = new { minimum = 1, maximum = 7 },
        allowIntermediateLineClears = false,
        movementProfile = MovementRuleProfile.TetrioSrsPlus.Id,
        spinProfile = SpinRuleProfile.TetrioAllMiniPlus.Id,
        notes = new[]
        {
            "Every timed run creates a fresh planner and request; planner construction is outside the timed region.",
            "Warm-up runs MaxTotalPieces=7 once per scenario per warm-up iteration and are discarded.",
            "No forced GC is performed. Per-sample allocated bytes cover the current benchmark thread, not retained memory or peak RSS.",
            "Timeout/resource-limited samples remain in distributions and are separated by completeness counts.",
            "A cancelled in-progress layer is not returned by the search result; workMetricsComplete=false marks all reported work counters as observable lower bounds.",
            "The same fixed budget is used at every depth, so deeper values describe bounded operational cost, not exhaustive asymptotic scaling.",
            "P50/P95/P99 use the nearest-rank estimator over raw Stopwatch ticks; inspect sampleCount before interpreting high percentiles.",
            "Completeness and stopReason are aliases in the current search API; both are emitted to keep the result contract explicit.",
        },
    },
    corpus = corpus.Select(static scenario => new
    {
        scenario.Id,
        scenario.Description,
        boardHash = scenario.Board.StableHash64.ToString("X16"),
        occupiedCells = scenario.Board.OccupiedCount,
        current = scenario.PieceFlow.CurrentPiece?.ToString(),
        holdKnowledge = scenario.PieceFlow.HoldKnowledge.ToString(),
        held = scenario.PieceFlow.HeldPiece?.ToString(),
        scenario.PieceFlow.HoldAvailable,
        next = scenario.PieceFlow.NextQueue.Select(static piece => piece.ToString()).ToArray(),
        rowMasksBottomUp = Enumerable.Range(0, SearchBitboard.Height)
            .Select(row => scenario.Board.GetRowMask(row).ToString("X3"))
            .ToArray(),
    }),
    corpusExercise,
    byMaxTotalPieces = samples
        .GroupBy(static sample => sample.MaxTotalPieces)
        .OrderBy(static group => group.Key)
        .Select(group => Aggregate(group.Key, scenarioId: null, group.ToArray())),
    byScenarioAndMaxTotalPieces = samples
        .GroupBy(static sample => new { sample.ScenarioId, sample.MaxTotalPieces })
        .OrderBy(static group => group.Key.ScenarioId, StringComparer.Ordinal)
        .ThenBy(static group => group.Key.MaxTotalPieces)
        .Select(group => Aggregate(
            group.Key.MaxTotalPieces,
            group.Key.ScenarioId,
            group.ToArray())),
    samples,
};

var jsonOptions = new JsonSerializerOptions
{
    WriteIndented = options.IndentedJson,
    PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
};
var json = JsonSerializer.Serialize(document, jsonOptions);
if (options.OutputPath is { } outputPath)
{
    var fullPath = Path.GetFullPath(outputPath);
    Directory.CreateDirectory(Path.GetDirectoryName(fullPath)!);
    File.WriteAllText(fullPath, json + Environment.NewLine);
}

if (!options.SuppressStandardOutput)
{
    Console.WriteLine(json);
}
return;

static SearchRunMeasurement RunSearch(
    SearchBenchmarkScenario scenario,
    int maxTotalPieces,
    int sampleIndex,
    BenchmarkOptions options)
{
    var request = new GoalDirectedSearchRequest(
        scenario.Board,
        scenario.PieceFlow,
        MovementRuleProfile.TetrioSrsPlus,
        SpinRuleProfile.TetrioAllMiniPlus,
        new TSpinSearchOptions(MaxTotalPieces: maxTotalPieces),
        structuralBudget: new SearchBudget(
            options.MaxVisitedStates,
            options.MaxResults,
            options.MaxMemoEntries),
        timeLimit: TimeSpan.FromMilliseconds(options.TimeoutMilliseconds));
    var search = new GoalDirectedTSpinSearch();

    var allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
    var started = Stopwatch.GetTimestamp();
    var result = search.Search(request);
    var elapsedTicks = Stopwatch.GetTimestamp() - started;
    var allocatedBytes = Math.Max(
        0,
        GC.GetAllocatedBytesForCurrentThread() - allocatedBefore);
    var metrics = result.LayerMetrics.Select(static layer => new LayerWorkMeasurement(
        layer.TotalPieceCount,
        layer.PieceFlowPlans,
        layer.GeneratedGoals,
        layer.GoalsPrunedByBounds,
        layer.LineFillStates,
        layer.RoofStates,
        layer.StructuralCandidates,
        layer.OrderedCandidates,
        layer.ReachableTerminalTs,
        layer.ExactParityCandidates,
        layer.DistinctFirstMoves,
        layer.TranspositionHits,
        layer.PeakFrontier,
        layer.AllocatedBytes,
        layer.Elapsed.TotalMilliseconds,
        layer.Completed)).ToArray();
    var top = result.TopCandidates.Select(static candidate => new TopCandidateMeasurement(
        candidate.Key.UsesHoldBeforePlacement,
        candidate.Key.Piece.ToString(),
        candidate.Key.Rotation.ToString(),
        candidate.Key.OriginX,
        candidate.Key.OriginY,
        candidate.Rank.IsQualityConfirmed,
        candidate.Rank.Quality.ToString(),
        candidate.Rank.TotalPieceCount,
        candidate.Rank.LineClearCount,
        candidate.Rank.IsMini,
        candidate.Rank.PostSpinHoleCount,
        candidate.TotalPathCount)).ToArray();

    var workMetricsComplete = result.Completeness is not
        (SearchCompleteness.TimeLimitReached or
            SearchCompleteness.CancelledByNewerContext);
    long? requestWideStructuralStates = workMetricsComplete
        ? metrics.Aggregate(
            0L,
            static (sum, layer) => SaturatingAdd(
                sum,
                SaturatingAdd(layer.LineFillStates, layer.RoofStates)))
        : null;
    long? requestWideStructuralResults = workMetricsComplete
        ? metrics.Aggregate(
            0L,
            static (sum, layer) => SaturatingAdd(sum, layer.StructuralCandidates))
        : null;

    return new SearchRunMeasurement(
        scenario.Id,
        maxTotalPieces,
        sampleIndex,
        options.TimeoutMilliseconds,
        options.MaxVisitedStates,
        options.MaxResults,
        options.MaxMemoEntries,
        elapsedTicks,
        TicksToMilliseconds(elapsedTicks),
        allocatedBytes,
        result.Completeness.ToString(),
        result.StopReason.ToString(),
        workMetricsComplete,
        result.Diagnostic,
        result.SameCurrentTSpinCount,
        result.DistinctFirstMoveCount,
        result.TotalTerminalPathCount,
        result.GeneratedGoalCount,
        requestWideStructuralStates,
        requestWideStructuralResults,
        result.FrontierUpperBound is { } bound
            ? new RankMeasurement(
                bound.IsQualityConfirmed,
                bound.Quality.ToString(),
                bound.TotalPieceCount,
                bound.LineClearCount,
                bound.IsMini,
                bound.PostSpinHoleCount)
            : null,
        metrics,
        top);
}

static object Aggregate(
    int maxTotalPieces,
    string? scenarioId,
    IReadOnlyList<SearchRunMeasurement> samples)
{
    var elapsed = samples.Select(static sample => sample.ElapsedTicks).ToArray();
    var allocated = samples.Select(static sample => sample.AllocatedBytes).ToArray();
    return new
    {
        scenarioId,
        maxTotalPieces,
        sampleCount = samples.Count,
        elapsed = new
        {
            p50Ticks = SearchBenchmarkHarness.Percentile(elapsed, 0.50),
            p95Ticks = SearchBenchmarkHarness.Percentile(elapsed, 0.95),
            p99Ticks = SearchBenchmarkHarness.Percentile(elapsed, 0.99),
            p50Milliseconds = TicksToMilliseconds(
                SearchBenchmarkHarness.Percentile(elapsed, 0.50)),
            p95Milliseconds = TicksToMilliseconds(
                SearchBenchmarkHarness.Percentile(elapsed, 0.95)),
            p99Milliseconds = TicksToMilliseconds(
                SearchBenchmarkHarness.Percentile(elapsed, 0.99)),
        },
        allocatedBytes = new
        {
            p50 = SearchBenchmarkHarness.Percentile(allocated, 0.50),
            p95 = SearchBenchmarkHarness.Percentile(allocated, 0.95),
            p99 = SearchBenchmarkHarness.Percentile(allocated, 0.99),
            maximum = allocated.Max(),
        },
        completenessCounts = samples
            .GroupBy(static sample => sample.Completeness)
            .OrderBy(static group => group.Key, StringComparer.Ordinal)
            .ToDictionary(static group => group.Key, static group => group.Count()),
        stopReasonCounts = samples
            .GroupBy(static sample => sample.StopReason)
            .OrderBy(static group => group.Key, StringComparer.Ordinal)
            .ToDictionary(static group => group.Key, static group => group.Count()),
        workTotals = new
        {
            completeSampleCount = samples.Count(
                static sample => sample.WorkMetricsComplete),
            incompleteSampleCount = samples.Count(
                static sample => !sample.WorkMetricsComplete),
            sameCurrentTSpins = samples.Sum(static sample => (long)sample.SameCurrentTSpinCount),
            distinctFirstMoves = samples.Sum(static sample => (long)sample.DistinctFirstMoveCount),
            terminalPaths = samples.Sum(static sample => sample.TotalTerminalPathCount),
            generatedGoals = samples.Sum(static sample => sample.GeneratedGoalCount),
            requestWideStructuralStates = KnownWorkAggregate(
                samples.Select(static sample => sample.RequestWideStructuralStates)),
            requestWideStructuralResults = KnownWorkAggregate(
                samples.Select(static sample => sample.RequestWideStructuralResults)),
            pieceFlowPlans = samples.Sum(static sample => sample.Layers.Sum(static layer => layer.PieceFlowPlans)),
            lineFillStates = samples.Sum(static sample => sample.Layers.Sum(static layer => layer.LineFillStates)),
            roofStates = samples.Sum(static sample => sample.Layers.Sum(static layer => layer.RoofStates)),
            structuralCandidates = samples.Sum(static sample => sample.Layers.Sum(static layer => layer.StructuralCandidates)),
            orderedCandidates = samples.Sum(static sample => sample.Layers.Sum(static layer => layer.OrderedCandidates)),
            reachableTerminalTs = samples.Sum(static sample => sample.Layers.Sum(static layer => layer.ReachableTerminalTs)),
            exactParityCandidates = samples.Sum(static sample => sample.Layers.Sum(static layer => layer.ExactParityCandidates)),
            transpositionHits = samples.Sum(static sample => sample.Layers.Sum(static layer => layer.TranspositionHits)),
        },
    };
}

static void ValidateProtocol(
    IReadOnlyCollection<SearchRunMeasurement> samples,
    int scenarioCount,
    int samplesPerScenario)
{
    var expectedPerLayer = checked(scenarioCount * samplesPerScenario);
    for (var maxTotalPieces = 1; maxTotalPieces <= 7; maxTotalPieces++)
    {
        var layer = samples.Where(sample => sample.MaxTotalPieces == maxTotalPieces).ToArray();
        if (layer.Length != expectedPerLayer ||
            layer.Select(static sample => sample.ScenarioId).Distinct().Count() != scenarioCount ||
            layer.GroupBy(static sample => sample.ScenarioId)
                .Any(group => group.Count() != samplesPerScenario) ||
            layer.Any(static sample =>
                string.IsNullOrWhiteSpace(sample.Completeness) ||
                string.IsNullOrWhiteSpace(sample.StopReason) ||
                sample.TopCandidates.Count > TSpinSearchOptions.RequiredResultLimit))
        {
            throw new InvalidOperationException(
                $"Benchmark protocol validation failed for MaxTotalPieces={maxTotalPieces}.");
        }
    }
}

static CorpusExerciseMeasurement MeasureCorpusExercise(
    IEnumerable<SearchRunMeasurement> samples)
{
    var copy = samples.ToArray();
    return new(
        SumSaturating(copy.Select(static sample => (long)sample.SameCurrentTSpinCount)),
        SumSaturating(copy.Select(static sample => sample.GeneratedGoalCount)),
        SumSaturating(copy.SelectMany(static sample => sample.Layers)
            .Select(static layer => layer.LineFillStates)),
        SumSaturating(copy.SelectMany(static sample => sample.Layers)
            .Select(static layer => layer.RoofStates)),
        SumSaturating(copy.SelectMany(static sample => sample.Layers)
            .Select(static layer => layer.StructuralCandidates)),
        SumSaturating(copy.SelectMany(static sample => sample.Layers)
            .Select(static layer => layer.OrderedCandidates)),
        SumSaturating(copy.SelectMany(static sample => sample.Layers)
            .Select(static layer => layer.ReachableTerminalTs)),
        SumSaturating(copy.Select(static sample => sample.TotalTerminalPathCount)),
        SumSaturating(copy.Select(static sample => (long)sample.DistinctFirstMoveCount)),
        SumSaturating(copy.SelectMany(static sample => sample.Layers)
            .Select(static layer => layer.ExactParityCandidates)));
}

static void ValidateCorpusExercise(CorpusExerciseMeasurement coverage)
{
    var missing = new List<string>();
    if (coverage.SameCurrentTSpins == 0) missing.Add("same-current");
    if (coverage.GeneratedGoals == 0) missing.Add("goal-generation");
    if (coverage.LineFillStates == 0) missing.Add("line-fill");
    if (coverage.RoofStates == 0) missing.Add("scaffold/roof");
    if (coverage.StructuralCandidates == 0) missing.Add("structural-results");
    if (coverage.OrderedCandidates == 0) missing.Add("ordering");
    if (coverage.ReachableTerminalTs == 0) missing.Add("terminal-reachability");
    if (coverage.RepresentedTerminalPaths == 0) missing.Add("parity-ranking");
    if (coverage.DistinctFirstMoves == 0) missing.Add("first-move-aggregation");
    if (missing.Count != 0)
    {
        throw new InvalidOperationException(
            $"Benchmark corpus did not exercise: {string.Join(", ", missing)}.");
    }
}

static double TicksToMilliseconds(long ticks) =>
    Math.Round((ticks * 1000d) / Stopwatch.Frequency, 6);

static long SaturatingAdd(long left, long right) =>
    left > long.MaxValue - right ? long.MaxValue : left + right;

static long SumSaturating(IEnumerable<long> values) =>
    values.Aggregate(0L, SaturatingAdd);

static string FileSha256(string path) =>
    Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path)));

static object KnownWorkAggregate(IEnumerable<long?> values)
{
    var copy = values.ToArray();
    return new
    {
        availableSampleCount = copy.Count(static value => value.HasValue),
        unavailableSampleCount = copy.Count(static value => !value.HasValue),
        totalOfAvailableSamples = copy
            .Where(static value => value.HasValue)
            .Aggregate(
                0L,
                static (sum, value) => SaturatingAdd(sum, value!.Value)),
    };
}

internal sealed record BenchmarkOptions(
    int SamplesPerScenario,
    int WarmupIterations,
    int TimeoutMilliseconds,
    long MaxVisitedStates,
    int MaxResults,
    int MaxMemoEntries,
    string? SourceRevision,
    string? OutputPath,
    bool IndentedJson,
    bool SuppressStandardOutput)
{
    public static BenchmarkOptions Parse(IReadOnlyList<string> args)
    {
        var samples = 3;
        var warmup = 1;
        var timeout = 250;
        long maxStates = 2_500;
        var maxResults = 100;
        var maxMemo = 1_000;
        string? sourceRevision = null;
        string? output = null;
        var indented = true;
        var suppressStandardOutput = false;

        for (var index = 0; index < args.Count; index++)
        {
            var name = args[index];
            string Value() => index + 1 < args.Count
                ? args[++index]
                : throw new ArgumentException($"Missing value for {name}.");
            switch (name)
            {
                case "--samples":
                    samples = int.Parse(Value());
                    break;
                case "--warmup":
                    warmup = int.Parse(Value());
                    break;
                case "--timeout-ms":
                    timeout = int.Parse(Value());
                    break;
                case "--max-states":
                    maxStates = long.Parse(Value());
                    break;
                case "--max-results":
                    maxResults = int.Parse(Value());
                    break;
                case "--max-memo":
                    maxMemo = int.Parse(Value());
                    break;
                case "--output":
                    output = Value();
                    break;
                case "--source-revision":
                    sourceRevision = Value();
                    break;
                case "--compact":
                    indented = false;
                    break;
                case "--no-stdout":
                    suppressStandardOutput = true;
                    break;
                default:
                    throw new ArgumentException($"Unknown benchmark option: {name}");
            }
        }

        if (samples <= 0 || warmup < 0 || timeout <= 0 ||
            maxStates <= 0 || maxResults <= 0 || maxMemo <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(args),
                "Samples/timeout/budgets must be positive and warm-up must be non-negative.");
        }

        return new(
            samples,
            warmup,
            timeout,
            maxStates,
            maxResults,
            maxMemo,
            sourceRevision,
            output,
            indented,
            suppressStandardOutput);
    }
}

internal sealed record SearchRunMeasurement(
    string ScenarioId,
    int MaxTotalPieces,
    int SampleIndex,
    int TimeLimitMilliseconds,
    long MaxVisitedStates,
    int MaxResults,
    int MaxMemoEntries,
    long ElapsedTicks,
    double ElapsedMilliseconds,
    long AllocatedBytes,
    string Completeness,
    string StopReason,
    bool WorkMetricsComplete,
    string? Diagnostic,
    int SameCurrentTSpinCount,
    int DistinctFirstMoveCount,
    long TotalTerminalPathCount,
    long GeneratedGoalCount,
    long? RequestWideStructuralStates,
    long? RequestWideStructuralResults,
    RankMeasurement? FrontierUpperBound,
    IReadOnlyList<LayerWorkMeasurement> Layers,
    IReadOnlyList<TopCandidateMeasurement> TopCandidates);

internal sealed record LayerWorkMeasurement(
    int TotalPieceCount,
    long PieceFlowPlans,
    long GeneratedGoals,
    long? GoalsPrunedByBounds,
    long LineFillStates,
    long RoofStates,
    long StructuralCandidates,
    long OrderedCandidates,
    long ReachableTerminalTs,
    long ExactParityCandidates,
    long DistinctFirstMoves,
    long TranspositionHits,
    long? PeakFrontier,
    long AllocatedBytes,
    double ElapsedMilliseconds,
    bool Completed);

internal sealed record CorpusExerciseMeasurement(
    long SameCurrentTSpins,
    long GeneratedGoals,
    long LineFillStates,
    long RoofStates,
    long StructuralCandidates,
    long OrderedCandidates,
    long ReachableTerminalTs,
    long RepresentedTerminalPaths,
    long DistinctFirstMoves,
    long ExactParityCandidates);

internal sealed record RankMeasurement(
    bool IsQualityConfirmed,
    string Quality,
    int TotalPieceCount,
    int LineClearCount,
    bool IsMini,
    int PostSpinHoleCount);

internal sealed record TopCandidateMeasurement(
    bool UsesHoldBeforePlacement,
    string Piece,
    string Rotation,
    int OriginX,
    int OriginY,
    bool IsQualityConfirmed,
    string Quality,
    int TotalPieceCount,
    int LineClearCount,
    bool IsMini,
    int PostSpinHoleCount,
    long TotalPathCount);
