using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Models;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;

internal static class PatternDatabaseBenchmark
{
    private static readonly int[] Checkpoints = [100, 500, 1_000, 2_000];

    public static void Run(BenchmarkOptions options)
    {
        var seeds = PatternSeedCorpus.Smoke();
        for (var warmup = 0; warmup < options.WarmupIterations; warmup++)
        foreach (var seed in seeds)
        foreach (var enabled in new[] { false, true }) _ = Measure(seed, enabled, -1);
        var samples = new List<object>();
        for (var sample = 0; sample < options.SamplesPerScenario; sample++)
        foreach (var seed in seeds)
        // Alternate the enabled/disabled run order to reduce systematic order bias.
        foreach (var enabled in sample % 2 == 0 ? new[] { false, true } : new[] { true, false })
            samples.Add(Measure(seed, enabled, sample));
        using var process = Process.GetCurrentProcess();
        var report = new
        {
            Schema = "tetrio-pattern-database-ablation-v1", options.SourceRevision,
            GeneratedAtUtc = DateTimeOffset.UtcNow, Runtime = RuntimeInformation.FrameworkDescription,
            Os = Environment.OSVersion.ToString(), ProcessorCount = Environment.ProcessorCount,
            ProcessorIdentifier = Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER"),
            AssemblySha256 = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(typeof(PatternDatabaseSource).Assembly.Location))),
            options.SamplesPerScenario, options.WarmupIterations,
            Protocol = "Fresh MaxN=7 StrictRelevant ReviewDeep sessions; only Pattern DB flag differs. Includes first Advance initialization. " +
                "10ms/512-state/8-result/4-ordered observation quanta, cumulative 3s/2M states/100k ordered/512MiB; no forced GC or duty-cycle sleeps. " +
                "TSD/TST counts are retained exact paths (pool cap 64), not all possible solutions. First-result is an upper bound at slice publication. " +
                "Completed sessions are sampled without artificial waiting; actual elapsed and CanContinue are retained. " +
                "Process peak is process-lifetime, not per-sample. This mode does not use the legacy --timeout/budget options.",
            ProcessLifetimePeakWorkingSetBytes = process.PeakWorkingSet64,
            Seeds = seeds.Select(seed => new { seed.Id, BoardHash = seed.Board.StableHash64.ToString("X16") }), Samples = samples,
        };
        var jsonOptions = new JsonSerializerOptions { WriteIndented = options.IndentedJson, PropertyNamingPolicy = JsonNamingPolicy.CamelCase };
        jsonOptions.Converters.Add(new JsonStringEnumConverter());
        var json = JsonSerializer.Serialize(report, jsonOptions);
        if (options.OutputPath is { } output)
        {
            var path = Path.GetFullPath(output);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            File.WriteAllText(path, json + Environment.NewLine);
        }
        if (!options.SuppressStandardOutput) Console.WriteLine(json);
    }

    private static object Measure(PatternSeedBoard seed, bool enabled, int sample)
    {
        var flow = seed.Id == "one-setup-fixed-well"
            ? new PieceFlowInput(CellKind.L, [CellKind.I, CellKind.O, CellKind.S, CellKind.Z, CellKind.J, CellKind.T],
                HoldKnowledge.KnownPiece, CellKind.T)
            : new PieceFlowInput(CellKind.T, [CellKind.I, CellKind.O, CellKind.S, CellKind.Z, CellKind.L, CellKind.T], holdAvailable: false);
        var request = new GoalDirectedSearchRequest(seed.Board, flow, MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 7));
        var configuration = PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewDeep) with
        { ConstructionPolicy = ConstructionPolicy.StrictRelevant, EnablePatternDatabase = enabled,
            CumulativeCpuLimit = TimeSpan.FromSeconds(3), CumulativeStateLimit = 2_000_000,
            CumulativeOrderedLimit = 100_000, MaxEstimatedResidentBytes = 512L * 1024 * 1024 };
        var allocated = GC.GetAllocatedBytesForCurrentThread();
        var started = Stopwatch.GetTimestamp();
        using var session = new PersistentTSpinSearchSession(request, configuration);
        PersistentSearchSnapshot? snapshot = null;
        double? firstResult = null;
        var checkpoints = new List<object>();
        foreach (var target in Checkpoints)
        {
            while (session.CanContinue && (snapshot is null || Stopwatch.GetElapsedTime(started).TotalMilliseconds < target))
            {
                var remaining = Math.Max(0.1, Math.Min(10, target - Stopwatch.GetElapsedTime(started).TotalMilliseconds));
                snapshot = session.Advance(new(TimeSpan.FromMilliseconds(remaining), 512, 8, 4));
                if (firstResult is null && session.CandidatePool.Count > 0) firstResult = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
            }
            snapshot ??= session.Advance(new(TimeSpan.FromMilliseconds(1), 1, 1, 1));
            var paths = session.CandidatePool.Paths;
            checkpoints.Add(new
            {
                TargetMs = target, ActualElapsedMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds,
                snapshot.CanContinue, snapshot.Result.CoverageStatus, FirstResultMs = firstResult,
                RetainedVerifiedPaths = paths.Count, DistinctFirstMoves = paths.Select(path => path.FirstMove).Distinct().Count(),
                Tst = paths.Count(path => path.Construction.ActualClearCount == 3),
                Tsd = paths.Count(path => path.Construction.ActualClearCount == 2),
                Singles = paths.Count(path => path.Construction.ActualClearCount == 1),
                TopFiveRankVector = snapshot.Result.TopCandidates.Select(candidate => candidate.Rank).ToArray(),
                MaximumDepthVisited = snapshot.Metrics.Buckets.Where(bucket => bucket.Quanta > 0)
                    .Select(bucket => bucket.Key.TotalPieceCount).DefaultIfEmpty(1).Max(),
                AllocatedBytes = GC.GetAllocatedBytesForCurrentThread() - allocated,
                snapshot.Metrics.StructuralStates, snapshot.Metrics.OrderedVerifications, snapshot.Metrics.VerifiedPathsSeen,
                snapshot.Metrics.EstimatedResidentBytes, snapshot.Metrics.PeakEstimatedResidentBytes,
                snapshot.Metrics.Patterns, snapshot.Metrics.Solvers, snapshot.Metrics.Generators,
            });
        }
        return new { SeedId = seed.Id, PatternDatabaseEnabled = enabled, Sample = sample, Checkpoints = checkpoints };
    }
}
