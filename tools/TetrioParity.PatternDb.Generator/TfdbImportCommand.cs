using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using TetrioParity.Search.Patterns;

internal static class TfdbImportCommand
{
    public static bool TryRun(IReadOnlyDictionary<string, string> values)
    {
        if (!values.TryGetValue("import-tfdb", out var source)) return false;
        var allowed = new[] { "import-tfdb", "base-db", "output", "report", "source-url", "overwrite" };
        if (values.Keys.Any(key => !allowed.Contains(key))) throw new ArgumentException("Unsupported TFDB import option.");
        if (!values.TryGetValue("output", out var output)) throw new ArgumentException("--output PATH is required.");
        source = Path.GetFullPath(source); output = Path.GetFullPath(output);
        var reportPath = Path.GetFullPath(values.GetValueOrDefault("report", output + ".import.json"));
        var baseName = values.GetValueOrDefault("base-db", "embedded");
        var inputs = new[] { source }.Concat(baseName is "embedded" or "empty" ? [] : new[] { Path.GetFullPath(baseName) }).ToArray();
        if (!Path.GetExtension(output).Equals(".tspdb", StringComparison.OrdinalIgnoreCase) ||
            !Path.GetExtension(reportPath).Equals(".json", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(output, reportPath, StringComparison.OrdinalIgnoreCase) ||
            inputs.Any(path => string.Equals(path, output, StringComparison.OrdinalIgnoreCase) ||
                string.Equals(path, reportPath, StringComparison.OrdinalIgnoreCase)))
            throw new ArgumentException("Use distinct CSV/base DB/output .tspdb/report .json paths.");
        var overwrite = values.ContainsKey("overwrite");
        if (!overwrite && (File.Exists(output) || File.Exists(reportPath)))
            throw new IOException("An output exists; choose another path or pass --overwrite explicitly.");
        if (new FileInfo(source).Length > 64L * 1024 * 1024) throw new InvalidDataException("TFDB CSV must be at most 64 MiB.");
        var sourceSha = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(source)));
        var original = baseName == "empty" ? PatternDatabaseEditor.CreateEmpty() :
            PatternDatabaseEditor.Load(baseName == "embedded" ? null : baseName);
        using var cancellation = new CancellationTokenSource();
        ConsoleCancelEventHandler cancel = (_, e) => { e.Cancel = true; cancellation.Cancel(); };
        Console.CancelKeyPress += cancel;
        var started = Stopwatch.GetTimestamp();
        try
        {
            using var reader = File.OpenText(source);
            var pages = TfdbPatternImporter.Read(reader);
            var result = TfdbPatternImporter.Import(pages, original,
                progress => Console.Error.WriteLine($"TFDB {progress.ProcessedRows}/{progress.TotalRows}: " +
                    $"unique boards={progress.UniqueBoards}, new shapes={progress.AddedPatterns}"), cancellation.Token);
            var merged = result.Database;
            var scope = new PatternGenerationScope("tfdb-immediate-minimized-v1",
                "TFDB occupancy fields; one terminal T, exact source rotation/clear proof; deletion-minimized local shapes. " +
                "No setup-order or exhaustive pattern-space claim. SeedSetChecksum identifies the source CSV.",
                sourceSha, merged.Scope.MaxTotalPieces, merged.Scope.ClearCounts, merged.Scope.TerminalOrientations,
                merged.Scope.MaxWindowWidth, merged.Scope.MaxWindowHeight, merged.Scope.Rules, merged.Scope.Policy);
            var database = new PatternDatabase(merged.SchemaVersion, scope,
                new("tfdb-importer-v1", sourceSha, result.UniqueBoards, merged.Patterns.Count), false, merged.Patterns);
            Directory.CreateDirectory(Path.GetDirectoryName(output)!);
            Directory.CreateDirectory(Path.GetDirectoryName(reportPath)!);
            PatternDatabaseEditor.Save(database, output, overwrite);
            var summary = new
            {
                Importer = "tfdb-importer-v1", Source = source, SourceUrl = values.GetValueOrDefault("source-url"),
                SourceSha256 = sourceSha, BaseDatabase = baseName, BasePatterns = original.Patterns.Count,
                Output = output, OutputSha256 = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(output))),
                result.SourceRows, result.UniqueBoards, result.DuplicateBoardRows, result.InvalidRows,
                result.EmptyBoards, result.PreexistingFullRowBoards, result.NoImmediateSpinBoards,
                result.BoardsWithImmediateSpin, result.VerifiedSourceOutcomes, result.MinimizationCalls, result.CachedSourceShapes,
                result.DuplicateShapeOutcomes, result.ExistingShapeOutcomes, result.RepeatedImportedShapeOutcomes,
                result.AddedPatterns, result.RowsWithGarbageCells,
                Patterns = database.Patterns.Count, database.PatternScopeComplete,
                PatternIndexEstimatedBytes = new PatternDatabaseIndex(database).EstimatedMemoryBytes,
                ClearKinds = database.Patterns.GroupBy(pattern => $"{pattern.Classification}-{pattern.ClearCount}")
                    .ToDictionary(group => group.Key, group => group.Count()),
                Windows = database.Patterns.GroupBy(pattern => $"{pattern.WindowWidth}x{pattern.WindowHeight}")
                    .ToDictionary(group => group.Key, group => group.Count()),
                ElapsedMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds,
                ValidationScope = "Actual source board -> one reachable final T rotation -> 1..3 real clears; " +
                    "same pose/clear rows/Mini-Full after deletion. No speculative setup moves or fabricated source filler.",
                Minimization = "Delete non-clear-row cells to a fixed point with full re-proof; choose smallest " +
                    "single-witness window; trim irrelevant outer rows/columns, reflection/translation dedup. " +
                    "Deletion-minimal, not a global topology-rewrite optimum.",
            };
            var json = JsonSerializer.Serialize(new { Summary = summary, result.Origins, result.Pages },
                new JsonSerializerOptions { WriteIndented = true });
            using (var report = new FileStream(reportPath, overwrite ? FileMode.Create : FileMode.CreateNew, FileAccess.Write))
            using (var writer = new StreamWriter(report)) writer.Write(json);
            Console.WriteLine(JsonSerializer.Serialize(summary, new JsonSerializerOptions { WriteIndented = true }));
            return true;
        }
        finally { Console.CancelKeyPress -= cancel; }
    }
}
