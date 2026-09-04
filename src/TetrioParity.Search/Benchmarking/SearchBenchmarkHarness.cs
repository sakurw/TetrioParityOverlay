using System.Diagnostics;
using TetrioParity.Search.Models;

namespace TetrioParity.Search.Benchmarking;

/// <summary>One raw measurement from a search layer.</summary>
public readonly record struct SearchBenchmarkMeasurement(
    int MaxTotalPieces,
    long ElapsedTicks,
    long AllocatedBytes,
    long WorkUnits);

/// <summary>
/// Runs a supplied search probe with a fixed warm-up and sample protocol. The
/// harness deliberately does not label its own overhead as search performance.
/// </summary>
public static class SearchBenchmarkHarness
{
    public static IReadOnlyList<SearchBenchmarkMeasurement> Measure(
        Func<int, long> probe,
        int samplesPerLayer,
        int warmupIterations = 3)
    {
        ArgumentNullException.ThrowIfNull(probe);
        if (samplesPerLayer <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(samplesPerLayer));
        }

        if (warmupIterations < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(warmupIterations));
        }

        for (var index = 0; index < warmupIterations; index++)
        {
            _ = probe(TSpinSearchOptions.MaximumTotalPieces);
        }

        var measurements = new List<SearchBenchmarkMeasurement>(
            TSpinSearchOptions.MaximumTotalPieces * samplesPerLayer);
        for (var maxTotalPieces = TSpinSearchOptions.MinimumTotalPieces;
             maxTotalPieces <= TSpinSearchOptions.MaximumTotalPieces;
             maxTotalPieces++)
        {
            for (var sample = 0; sample < samplesPerLayer; sample++)
            {
                var allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
                var started = Stopwatch.GetTimestamp();
                var workUnits = probe(maxTotalPieces);
                var elapsed = Stopwatch.GetTimestamp() - started;
                var allocated = GC.GetAllocatedBytesForCurrentThread() - allocatedBefore;
                measurements.Add(new SearchBenchmarkMeasurement(
                    maxTotalPieces,
                    elapsed,
                    allocated,
                    workUnits));
            }
        }

        return measurements.AsReadOnly();
    }

    public static long Percentile(IEnumerable<long> values, double percentile)
    {
        ArgumentNullException.ThrowIfNull(values);
        if (percentile is < 0 or > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(percentile));
        }

        var ordered = values.Order().ToArray();
        if (ordered.Length == 0)
        {
            throw new ArgumentException("At least one sample is required.", nameof(values));
        }

        var rank = (int)Math.Ceiling(percentile * ordered.Length) - 1;
        return ordered[Math.Clamp(rank, 0, ordered.Length - 1)];
    }
}
