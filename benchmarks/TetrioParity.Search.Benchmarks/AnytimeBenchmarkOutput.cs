using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using TetrioParity.Search.Planning;

internal static class AnytimeBenchmarkOutput
{
    internal static readonly int[] Checkpoints = [100, 500, 1000, 2000];
    internal static object EnvironmentReceipt(BenchmarkOptions options)
    {
        using var process = Process.GetCurrentProcess();
        return new
        {
            options.SourceRevision, GeneratedAtUtc = DateTimeOffset.UtcNow,
            Runtime = RuntimeInformation.FrameworkDescription, Os = Environment.OSVersion.ToString(),
            ProcessorCount = Environment.ProcessorCount,
            ProcessorIdentifier = Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER"),
            PowerScheme = Environment.GetEnvironmentVariable("TETRIO_BENCH_POWER_SCHEME"),
            SearchAssemblySha256 = Hash(typeof(GoalDirectedTSpinSearch).Assembly.Location),
            HarnessAssemblySha256 = Hash(Assembly.GetExecutingAssembly().Location),
            options.SamplesPerScenario, options.WarmupIterations,
            ProcessLifetimePeakWorkingSetBytes = process.PeakWorkingSet64,
            ManagedTotalAllocatedBytes = GC.GetTotalAllocatedBytes(precise: true),
        };
    }
    internal static object[] CorpusReceipt(IEnumerable<AnytimeScenario>? corpus = null) => (corpus ?? AnytimeBenchmarkCorpus.Create()).Select(scenario => (object)new
    {
        scenario.Id, scenario.Purpose, scenario.MaxTotalPieces, scenario.Policy, scenario.Allow180,
        BoardRowsBottomUp = Enumerable.Range(0, 40).Select(y => scenario.Board.Occupancy.GetRowMask(y)).ToArray(),
        Current = scenario.Flow.CurrentPiece, Next = scenario.Flow.NextQueue, Held = scenario.Flow.HeldPiece,
        scenario.Flow.HoldKnowledge, scenario.Flow.HoldAvailable,
    }).ToArray();
    internal static void Write(object report, BenchmarkOptions options)
    {
        var json = JsonSerializer.Serialize(report, new JsonSerializerOptions
        { WriteIndented = options.IndentedJson, Converters = { new JsonStringEnumConverter() } });
        if (options.OutputPath is { } path)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
            File.WriteAllText(path, json + Environment.NewLine);
        }
        if (!options.SuppressStandardOutput) Console.WriteLine(json);
    }
    private static string Hash(string path) => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path)));
}
