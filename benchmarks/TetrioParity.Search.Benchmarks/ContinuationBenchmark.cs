using System.Diagnostics;
using System.Text.Json;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Benchmarking;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

internal static class ContinuationBenchmark
{
    private static readonly string[] ScenarioIds =
    [
        "current-t-immediate",
        "held-t",
        "one-parking",
    ];

    internal static void Run(BenchmarkOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        var scenarios = AnytimeBenchmarkCorpus.Create()
            .Where(scenario => ScenarioIds.Contains(scenario.Id, StringComparer.Ordinal))
            .OrderBy(scenario => Array.IndexOf(ScenarioIds, scenario.Id))
            .ToArray();
        if (scenarios.Length != ScenarioIds.Length)
            throw new InvalidOperationException("Continuation benchmark corpus is incomplete.");

        // Keep the root and nested search scope identical across all methods. A deterministic
        // structural quota is used instead of a wall-clock timeout so repeated semantic states
        // are comparable and resource-limited continuation results remain cache-safe.
        var budget = new SearchBudget(options.MaxVisitedStates, options.MaxResults, options.MaxMemoEntries);
        var cache = new ContinuationPatternCache(capacity: 16_384);

        for (var warmup = 0; warmup < options.WarmupIterations; warmup++)
        {
            foreach (var scenario in scenarios)
                _ = Measure(scenario, "current", -1, budget, null);

            // One continuation scenario is enough to JIT the evaluator/ranker. Repeating the
            // expensive uncached N=7 continuation over every corpus row would warm the workload
            // rather than the runtime and would distort benchmark turnaround substantially.
            _ = Measure(scenarios[0], "depth-1", -1, budget, null);
            _ = Measure(scenarios[0], "depth-1+cache", -1, budget, new ContinuationPatternCache());
        }

        var samples = new List<ContinuationBenchmarkSample>();
        for (var sampleIndex = 0; sampleIndex < options.SamplesPerScenario; sampleIndex++)
        {
            foreach (var scenario in scenarios)
            {
                samples.Add(Measure(scenario, "current", sampleIndex, budget, null));
                samples.Add(Measure(scenario, "depth-1", sampleIndex, budget, null));
                samples.Add(Measure(scenario, "depth-1+cache", sampleIndex, budget, cache));
            }
        }

        Validate(samples, scenarios, options.SamplesPerScenario);

        var document = new
        {
            schema = "tetrio-parity-continuation-benchmark-v1",
            generatedAtUtc = DateTimeOffset.UtcNow,
            runtime = Environment.Version.ToString(),
            stopwatchFrequency = Stopwatch.Frequency,
            protocol = new
            {
                methods = new[] { "current", "depth-1", "depth-1+cache" },
                options.SamplesPerScenario,
                options.WarmupIterations,
                maxTotalPieces = TSpinSearchOptions.MaximumTotalPieces,
                structuralBudget = new
                {
                    options.MaxVisitedStates,
                    options.MaxResults,
                    options.MaxMemoEntries,
                },
                continuationCacheCapacity = cache.Capacity,
                notes = new[]
                {
                    "Every sample performs the same root GoalDirectedTSpinSearch; continuation is post-search ranking only.",
                    "current measures the existing search without continuation evaluation.",
                    "depth-1 evaluates one additional bounded T-spin search for every retained verified terminal path.",
                    "depth-1+cache evaluates the same semantic requests through one cache shared across measured repeated frames.",
                    "No wall-clock search timeout is used in this benchmark; deterministic structural quotas keep repeated states comparable.",
                    "Elapsed time includes the identical root search. continuationElapsed isolates the added ranking/evaluation cost.",
                },
            },
            scenarios = scenarios.Select(static scenario => new
            {
                scenario.Id,
                scenario.Purpose,
                boardHash = scenario.Board.StableHash64.ToString("X16"),
                current = scenario.Flow.CurrentPiece?.ToString(),
                holdKnowledge = scenario.Flow.HoldKnowledge.ToString(),
                held = scenario.Flow.HeldPiece?.ToString(),
                scenario.Flow.HoldAvailable,
                next = scenario.Flow.NextQueue.Select(static piece => piece.ToString()).ToArray(),
            }),
            aggregate = samples
                .GroupBy(static sample => sample.Method)
                .OrderBy(static group => MethodOrder(group.Key))
                .Select(group => Aggregate(group.Key, group.ToArray())),
            byScenario = samples
                .GroupBy(static sample => new { sample.ScenarioId, sample.Method })
                .OrderBy(static group => Array.IndexOf(ScenarioIds, group.Key.ScenarioId))
                .ThenBy(static group => MethodOrder(group.Key.Method))
                .Select(group => Aggregate(group.Key.Method, group.ToArray(), group.Key.ScenarioId)),
            cache = new
            {
                cache.Entries,
                cache.Hits,
                cache.Misses,
                cache.Stores,
                cache.SkippedStores,
                cache.Lookups,
                cache.HitRate,
            },
            samples,
        };

        var json = JsonSerializer.Serialize(document, new JsonSerializerOptions
        {
            WriteIndented = options.IndentedJson,
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        });
        if (options.OutputPath is { } outputPath)
        {
            var fullPath = Path.GetFullPath(outputPath);
            Directory.CreateDirectory(Path.GetDirectoryName(fullPath)!);
            File.WriteAllText(fullPath, json + Environment.NewLine);
        }
        if (!options.SuppressStandardOutput) Console.WriteLine(json);
    }

    private static ContinuationBenchmarkSample Measure(
        AnytimeScenario scenario,
        string method,
        int sampleIndex,
        SearchBudget budget,
        ContinuationPatternCache? cache)
    {
        var request = new GoalDirectedSearchRequest(
            scenario.Board,
            scenario.Flow,
            AnytimeBenchmarkCorpus.Movement(scenario),
            SpinRuleProfile.TetrioAllMiniPlus,
            new TSpinSearchOptions(MaxTotalPieces: TSpinSearchOptions.MaximumTotalPieces),
            structuralBudget: budget,
            timeLimit: null,
            objective: SearchObjective.CertifiedBest);

        var allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
        var totalStarted = Stopwatch.GetTimestamp();
        var root = new GoalDirectedTSpinSearch().Search(request);
        var rootFinished = Stopwatch.GetTimestamp();

        TSpinContinuationRankingResult? ranking = null;
        var hitsBefore = cache?.Hits ?? 0;
        var missesBefore = cache?.Misses ?? 0;
        var storesBefore = cache?.Stores ?? 0;
        if (method != "current" && root.VerifiedTerminalPaths.Count != 0)
        {
            ranking = new TSpinContinuationRanker().Rank(
                request,
                root.VerifiedTerminalPaths,
                method == "depth-1+cache" ? cache : null);
        }
        var finished = Stopwatch.GetTimestamp();
        var allocated = Math.Max(0, GC.GetAllocatedBytesForCurrentThread() - allocatedBefore);

        return new ContinuationBenchmarkSample(
            scenario.Id,
            method,
            sampleIndex,
            finished - totalStarted,
            TicksToMilliseconds(finished - totalStarted),
            rootFinished - totalStarted,
            TicksToMilliseconds(rootFinished - totalStarted),
            finished - rootFinished,
            TicksToMilliseconds(finished - rootFinished),
            allocated,
            root.Completeness.ToString(),
            root.CoverageStatus.ToString(),
            root.IsBestCertified,
            root.VerifiedTerminalPaths.Count,
            root.DistinctFirstMoveCount,
            root.TotalTerminalPathCount,
            root.GeneratedGoalCount,
            root.LayerMetrics.Sum(static layer => layer.LineFillStates + layer.RoofStates),
            root.LayerMetrics.Sum(static layer => layer.StructuralCandidates),
            ranking?.PathScores.Count ?? 0,
            ranking?.PathScores.Count(static score => score.Continuation.HasVerifiedContinuation) ?? 0,
            ranking?.RankedFirstMoves.Count ?? 0,
            ranking is null ? null : Fingerprint(ranking),
            cache is null ? 0 : cache.Hits - hitsBefore,
            cache is null ? 0 : cache.Misses - missesBefore,
            cache is null ? 0 : cache.Stores - storesBefore,
            cache?.Entries ?? 0);
    }

    private static void Validate(
        IReadOnlyList<ContinuationBenchmarkSample> samples,
        IReadOnlyList<AnytimeScenario> scenarios,
        int samplesPerScenario)
    {
        foreach (var scenario in scenarios)
        for (var sampleIndex = 0; sampleIndex < samplesPerScenario; sampleIndex++)
        {
            var group = samples.Where(sample => sample.ScenarioId == scenario.Id && sample.SampleIndex == sampleIndex).ToArray();
            if (group.Length != 3) throw new InvalidOperationException($"Missing benchmark method for {scenario.Id}/{sampleIndex}.");

            var root = group[0];
            if (group.Any(sample =>
                    sample.RootCompleteness != root.RootCompleteness ||
                    sample.RootCoverageStatus != root.RootCoverageStatus ||
                    sample.RootIsBestCertified != root.RootIsBestCertified ||
                    sample.RootVerifiedTerminalPaths != root.RootVerifiedTerminalPaths ||
                    sample.RootDistinctFirstMoves != root.RootDistinctFirstMoves ||
                    sample.RootTerminalPathCount != root.RootTerminalPathCount ||
                    sample.RootGeneratedGoalCount != root.RootGeneratedGoalCount ||
                    sample.RootStructuralStates != root.RootStructuralStates ||
                    sample.RootStructuralCandidates != root.RootStructuralCandidates))
            {
                throw new InvalidOperationException($"Root exploration changed between methods for {scenario.Id}/{sampleIndex}.");
            }

            var uncached = group.Single(sample => sample.Method == "depth-1");
            var cached = group.Single(sample => sample.Method == "depth-1+cache");
            if (uncached.ContinuationFingerprint != cached.ContinuationFingerprint ||
                uncached.ContinuationEvaluations != cached.ContinuationEvaluations ||
                uncached.VerifiedContinuationCount != cached.VerifiedContinuationCount)
            {
                throw new InvalidOperationException($"Cached continuation changed semantics for {scenario.Id}/{sampleIndex}.");
            }
        }
    }

    private static object Aggregate(string method, IReadOnlyList<ContinuationBenchmarkSample> samples, string? scenarioId = null)
    {
        var elapsed = samples.Select(static sample => sample.ElapsedTicks).ToArray();
        var continuation = samples.Select(static sample => sample.ContinuationElapsedTicks).ToArray();
        var allocated = samples.Select(static sample => sample.AllocatedBytes).ToArray();
        return new
        {
            scenarioId,
            method,
            sampleCount = samples.Count,
            elapsed = Distribution(elapsed),
            continuationElapsed = Distribution(continuation),
            allocatedBytes = Distribution(allocated),
            rootVerifiedTerminalPaths = samples.Sum(static sample => (long)sample.RootVerifiedTerminalPaths),
            continuationEvaluations = samples.Sum(static sample => (long)sample.ContinuationEvaluations),
            verifiedContinuations = samples.Sum(static sample => (long)sample.VerifiedContinuationCount),
            cacheHits = samples.Sum(static sample => sample.CacheHits),
            cacheMisses = samples.Sum(static sample => sample.CacheMisses),
            cacheStores = samples.Sum(static sample => sample.CacheStores),
        };
    }

    private static object Distribution(IReadOnlyList<long> values) => new
    {
        p50 = SearchBenchmarkHarness.Percentile(values, 0.50),
        p95 = SearchBenchmarkHarness.Percentile(values, 0.95),
        p99 = SearchBenchmarkHarness.Percentile(values, 0.99),
        mean = values.Average(),
        minimum = values.Min(),
        maximum = values.Max(),
    };

    private static string Fingerprint(TSpinContinuationRankingResult ranking) => string.Join('|',
        ranking.RankedFirstMoves.Select(static item => string.Join(':',
            FirstMove(item.Key),
            item.BestPath.GameplayPathKey,
            item.Continuation.HasVerifiedContinuation,
            item.Continuation.MinimumLocksToNextTSpin,
            item.Continuation.VerifiedFirstMoveCount,
            item.Continuation.BestNextRank?.ToString() ?? "none",
            item.Continuation.Completeness,
            item.Continuation.CoverageStatus,
            item.Continuation.IsBestCertified)));

    private static string FirstMove(FirstMoveKey key) =>
        $"{key.UsesHoldBeforePlacement}/{key.Piece}/{key.Rotation}/{key.OriginX}/{key.OriginY}";

    private static int MethodOrder(string method) => method switch
    {
        "current" => 0,
        "depth-1" => 1,
        "depth-1+cache" => 2,
        _ => 3,
    };

    private static double TicksToMilliseconds(long ticks) => ticks * 1000d / Stopwatch.Frequency;
}

internal sealed record ContinuationBenchmarkSample(
    string ScenarioId,
    string Method,
    int SampleIndex,
    long ElapsedTicks,
    double ElapsedMilliseconds,
    long RootElapsedTicks,
    double RootElapsedMilliseconds,
    long ContinuationElapsedTicks,
    double ContinuationElapsedMilliseconds,
    long AllocatedBytes,
    string RootCompleteness,
    string RootCoverageStatus,
    bool RootIsBestCertified,
    int RootVerifiedTerminalPaths,
    int RootDistinctFirstMoves,
    long RootTerminalPathCount,
    long RootGeneratedGoalCount,
    long RootStructuralStates,
    long RootStructuralCandidates,
    int ContinuationEvaluations,
    int VerifiedContinuationCount,
    int ContinuationFirstMoveCount,
    string? ContinuationFingerprint,
    long CacheHits,
    long CacheMisses,
    long CacheStores,
    int CacheEntriesAfter);
