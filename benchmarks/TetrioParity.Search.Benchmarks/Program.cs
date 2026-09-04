using System.Diagnostics;
using System.Text.Json;
using TetrioParity.Search.Benchmarking;
using TetrioParity.Search.Models;

var samplesPerLayer = args.Length == 0 ? 25 : int.Parse(args[0]);
var measurements = SearchBenchmarkHarness.Measure(
    total => new TSpinSearchOptions(MaxTotalPieces: total).Validate().MaxSetupPieces,
    samplesPerLayer);

Console.WriteLine(JsonSerializer.Serialize(new
{
    schema = "tetrio-parity-search-benchmark-v1",
    measurement = "harness-overhead-only",
    runtime = Environment.Version.ToString(),
    stopwatchFrequency = Stopwatch.Frequency,
    samplesPerLayer,
    layers = measurements
        .GroupBy(static sample => sample.MaxTotalPieces)
        .Select(group => new
        {
            maxTotalPieces = group.Key,
            p50Ticks = SearchBenchmarkHarness.Percentile(
                group.Select(static sample => sample.ElapsedTicks), 0.50),
            p95Ticks = SearchBenchmarkHarness.Percentile(
                group.Select(static sample => sample.ElapsedTicks), 0.95),
            p99Ticks = SearchBenchmarkHarness.Percentile(
                group.Select(static sample => sample.ElapsedTicks), 0.99),
            peakAllocatedBytes = group.Max(static sample => sample.AllocatedBytes),
        }),
}));
