using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using TetrioParity.Search.Patterns;

internal static class ProductionPatternCommand
{
    internal static bool TryRun(IReadOnlyDictionary<string, string> values)
    {
        if (!values.ContainsKey("production"))
        {
            if (values.ContainsKey("provisional-two-parking"))
                throw new ArgumentException("--provisional-two-parking requires --production.");
            return false;
        }
        string[] allowed = ["production", "provisional-two-parking", "output", "report", "source-revision",
            "max-states", "max-ordered", "max-patterns", "memory-mib", "overwrite"];
        if (values.Keys.Any(key => !allowed.Contains(key)))
            throw new ArgumentException("Production mode accepts deterministic work limits only; --time-ms and mixed modes are not supported.");
        if (!values.TryGetValue("source-revision", out var revision) || string.IsNullOrWhiteSpace(revision))
            throw new ArgumentException("Production generation requires an explicit --source-revision.");
        var provisional = values.ContainsKey("provisional-two-parking");
        var name = provisional ? "provisional-two-parking-v1" : "production-tsd-tst-v1";
        var output = Path.GetFullPath(values.GetValueOrDefault("output", $"artifacts/patterns/{name}.tspdb"));
        var report = Path.GetFullPath(values.GetValueOrDefault("report", $"artifacts/patterns/{name}.manifest.json"));
        var overwrite = values.ContainsKey("overwrite");
        if (string.Equals(output, report, StringComparison.OrdinalIgnoreCase) ||
            !Path.GetExtension(output).Equals(".tspdb", StringComparison.OrdinalIgnoreCase) ||
            !Path.GetExtension(report).Equals(".json", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Production output .tspdb and manifest .json must be distinct paths.");
        if (!overwrite && (File.Exists(output) || File.Exists(report)))
            throw new IOException("A production output already exists; pass --overwrite explicitly.");
        var defaults = ProductionPatternDatabase.DefaultOptions(provisional);
        var options = defaults with
        {
            MaxStates = Number("max-states", defaults.MaxStates),
            MaxOrderedCalls = Number("max-ordered", defaults.MaxOrderedCalls),
            MaxPatterns = checked((int)Number("max-patterns", defaults.MaxPatterns)),
            MaxEstimatedResidentBytes = checked(Number("memory-mib", 256) * 1024 * 1024),
        };
        Console.WriteLine($"Compiling finite {name}; deterministic work limits, no wall-clock cutoff.");
        var build = ProductionPatternDatabase.Build(revision, options, provisional);
        Directory.CreateDirectory(Path.GetDirectoryName(output)!);
        Directory.CreateDirectory(Path.GetDirectoryName(report)!);
        PatternDatabaseEditor.Save(build.Database, output, overwrite);
        var bytes = File.ReadAllBytes(output);
        using var roundtrip = new MemoryStream(bytes);
        var decoded = PatternDatabaseCodec.Read(roundtrip);
        var manifest = new
        {
            Format = "Production pattern generation receipt v1", Dataset = name,
            OutputFile = Path.GetFileName(output), Sha256 = Convert.ToHexStringLower(SHA256.HashData(bytes)),
            PayloadChecksum = decoded.Checksum, decoded.SchemaVersion,
            Grammar = ProductionPatternCorpus.GrammarId, Compiler = ProductionPatternDatabase.CompilerVersion,
            SourceRevision = revision, Runtime = System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription,
            Options = options, build.InputCount, build.InputChecksum, decoded.Scope,
            build.Result.PatternScopeComplete, build.Result.StopReason,
            Patterns = decoded.Patterns.Count,
            Counts = decoded.Patterns.GroupBy(pattern => new { TotalPieces = pattern.SetupPieces.Count + 1,
                pattern.ClearCount, pattern.Policy }).OrderBy(group => group.Key.TotalPieces)
                .ThenByDescending(group => group.Key.ClearCount).ThenBy(group => group.Key.Policy)
                .Select(group => new { group.Key.TotalPieces, group.Key.ClearCount, Policy = group.Key.Policy.ToString(), Count = group.Count() }),
            build.Result.States, build.Result.OrderedCalls, build.Result.VerifiedConstructions,
            build.Result.ExaminedConstructions, build.Result.PeakEstimatedResidentBytes,
            ElapsedMs = build.Result.Elapsed.TotalMilliseconds, build.Result.Rejections, build.Result.Sources,
        };
        var json = JsonSerializer.Serialize(manifest, new JsonSerializerOptions { WriteIndented = true });
        using (var file = new FileStream(report, overwrite ? FileMode.Create : FileMode.CreateNew, FileAccess.Write, FileShare.None))
        using (var writer = new StreamWriter(file)) writer.Write(json);
        Console.WriteLine(JsonSerializer.Serialize(new { Output = output, Manifest = report,
            Patterns = decoded.Patterns.Count, manifest.Sha256, build.Result.PatternScopeComplete,
            build.Result.StopReason, build.Result.States, build.Result.OrderedCalls, manifest.ElapsedMs },
            new JsonSerializerOptions { WriteIndented = true }));
        return true;

        long Number(string key, long fallback) => values.TryGetValue(key, out var value)
            ? long.Parse(value, CultureInfo.InvariantCulture) : fallback;
    }
}
