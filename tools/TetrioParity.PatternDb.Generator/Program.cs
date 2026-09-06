using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.Patterns;

try
{
    var values = Parse(args);
    if (values.ContainsKey("help"))
    {
        Console.WriteLine("閲覧: --inspect embedded|PATH [--export-json PATH] [--overwrite]\n" +
            "Production: --production --source-revision REV [--output PATH] [--report PATH] [--provisional-two-parking] [--overwrite]\n" +
            "手入力: --add-manual INPUT.json --output PATH [--base-db embedded|empty|PATH] [--overwrite]\n" +
            "TFDB取込: --import-tfdb INPUT.csv --output PATH [--base-db embedded|empty|PATH] [--report PATH] [--source-url URL] [--overwrite]\n");
        Console.WriteLine("--output PATH [--max-total-pieces 1..7] [--clear-counts 1,2,3] [--orientations Spawn,Right,Reverse,Left] " +
            "[--window-width 10] [--window-height 8] [--policy StrictRelevant|ExactOneParking|HeuristicTwoParking] " +
            "[--seed-mode smoke|fixed-wells] [--boards-json PATH] [--time-ms 30000] [--max-states 2000000] " +
            "[--max-ordered 100000] [--max-patterns 10000] [--memory-mib 256] [--source-revision HASH] [--report PATH] [--overwrite]");
        return;
    }
    if (ProductionPatternCommand.TryRun(values)) return;
    if (TfdbImportCommand.TryRun(values)) return;
    if (values.ContainsKey("source-url")) throw new ArgumentException("--source-url needs --import-tfdb.");
    if (PatternDatabaseCommands.TryRun(values)) return;
    var output = Path.GetFullPath(Get("output", "artifacts/patterns/test-patterns-v1.tspdb"));
    if (File.Exists(output) && !values.ContainsKey("overwrite"))
        throw new IOException("Output already exists; pass --overwrite explicitly to replace it.");
    var reportPath = values.TryGetValue("report", out var requestedReport) ? Path.GetFullPath(requestedReport) : null;
    if (reportPath is not null)
    {
        if (string.Equals(output, reportPath, StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("The report and binary database must use distinct paths.");
        if (File.Exists(reportPath) && !values.ContainsKey("overwrite"))
            throw new IOException("Report already exists; pass --overwrite explicitly to replace it.");
    }
    var movement = Get("movement", "tetrio-srs-plus") == "tetrio-srs-plus" ? MovementRuleProfile.TetrioSrsPlus :
        throw new ArgumentException("Only the built-in tetrio-srs-plus movement is supported.");
    var spin = Get("spin", "all-mini-plus") switch
    { "all-mini-plus" => SpinRuleProfile.TetrioAllMiniPlus, "t-spins" => SpinRuleProfile.TetrioTSpins,
        _ => throw new ArgumentException("Supported spin profiles: all-mini-plus, t-spins.") };
    var clears = Get("clear-counts", "1,2,3").Split(',').Select(int.Parse).ToArray();
    var orientations = Get("orientations", "Spawn,Right,Reverse,Left").Split(',')
        .Select(value => Enum.Parse<RotationState>(value, ignoreCase: true)).ToArray();
    var options = new OfflinePatternGenerationOptions(MaxTotalPieces: Number("max-total-pieces", 2),
        WindowWidth: Number("window-width", 10), WindowHeight: Number("window-height", 8),
        Policy: Enum.Parse<ConstructionPolicy>(Get("policy", "StrictRelevant"), true),
        MaxStates: Long("max-states", 2_000_000), MaxOrderedCalls: Long("max-ordered", 100_000),
        MaxPatterns: Number("max-patterns", 10_000), MaxEstimatedResidentBytes: Long("memory-mib", 256) * 1024 * 1024,
        TimeLimit: TimeSpan.FromMilliseconds(Long("time-ms", 30_000)), ClearCounts: clears, TerminalOrientations: orientations).Validate();
    IReadOnlyList<PatternSeedBoard> seeds = values.TryGetValue("boards-json", out var input)
        ? (JsonSerializer.Deserialize<SeedInput[]>(File.ReadAllText(input), new JsonSerializerOptions { PropertyNameCaseInsensitive = true })
            ?? throw new InvalidDataException("The seed JSON must contain an array.")).Select(seed => new PatternSeedBoard(seed.Id,
                SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows(seed.BottomRows)))).ToArray()
        : Get("seed-mode", "smoke") switch { "smoke" => PatternSeedCorpus.Smoke(), "fixed-wells" => PatternSeedCorpus.FixedWellVariants(),
            _ => throw new ArgumentException("Supported seed modes: smoke, fixed-wells.") };
    var seedText = string.Join('\n', seeds.OrderBy(seed => seed.Id, StringComparer.Ordinal).Select(seed =>
        seed.Id + ":" + string.Join(',', Enumerable.Range(0, 40).Select(row => seed.Board.GetRowMask(row).ToString("X3", CultureInfo.InvariantCulture)))));
    var seedSha = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(seedText)));
    var result = new OfflinePatternGenerator().Generate(seeds, options, movement, spin);
    var scope = new PatternGenerationScope("finite-seeds-no-hold-v1",
        "Explicit seed boards x all setup multisets x all distinct no-HOLD orders x selected planned-terminal goals; reflection-normalized.",
        seedSha, options.MaxTotalPieces, clears, orientations, options.WindowWidth, options.WindowHeight,
        PatternRuleSignature.From(movement, spin), options.Policy);
    var database = new PatternDatabase(PatternDatabaseFormat.CurrentSchemaVersion, scope,
        new("offline-generator-v1", Get("source-revision", "working-tree"), options.MaxStates, options.MaxPatterns),
        result.PatternScopeComplete, result.Templates);
    Directory.CreateDirectory(Path.GetDirectoryName(output)!);
    using (var stream = new FileStream(output, values.ContainsKey("overwrite") ? FileMode.Create : FileMode.CreateNew,
        FileAccess.Write, FileShare.None)) PatternDatabaseCodec.Write(stream, database);
    var report = new { Output = output, Sha256 = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(output))),
        SourceRevision = Get("source-revision", "working-tree"), SeedSetSha256 = seedSha, SeedBoards = seeds.Count,
        Scope = scope.ScopeId, Options = options, result.PatternScopeComplete, result.StopReason,
        Patterns = result.Templates.Count, ClearCounts = result.Templates.GroupBy(template => template.ClearCount)
            .ToDictionary(group => group.Key, group => group.Count()),
        TotalPieceCounts = result.Templates.GroupBy(template => template.SetupPieces.Count + 1)
            .ToDictionary(group => group.Key, group => group.Count()), result.States, result.OrderedCalls,
        result.VerifiedConstructions, result.Goals, result.PeakEstimatedResidentBytes, ElapsedMs = result.Elapsed.TotalMilliseconds };
    var json = JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true });
    if (reportPath is not null)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(reportPath)!);
        File.WriteAllText(reportPath, json);
    }
    Console.WriteLine(json);

    string Get(string key, string fallback) => values.GetValueOrDefault(key, fallback);
    int Number(string key, int fallback) => int.Parse(Get(key, fallback.ToString(CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture);
    long Long(string key, long fallback) => long.Parse(Get(key, fallback.ToString(CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture);
}
catch (Exception exception)
{
    Console.Error.WriteLine($"Pattern generation failed: {exception.Message}");
    Environment.ExitCode = 1;
}

static Dictionary<string, string> Parse(string[] arguments)
{
    var values = new Dictionary<string, string>(StringComparer.Ordinal);
    var allowed = new HashSet<string>(["output", "max-total-pieces", "clear-counts", "orientations", "window-width", "window-height",
        "policy", "seed-mode", "boards-json", "time-ms", "max-states", "max-ordered", "max-patterns", "memory-mib", "source-revision",
        "report", "overwrite", "help", "movement", "spin", "inspect", "export-json", "add-manual", "base-db", "import-tfdb", "source-url",
        "production", "provisional-two-parking"], StringComparer.Ordinal);
    for (var index = 0; index < arguments.Length; index++)
    {
        if (!arguments[index].StartsWith("--", StringComparison.Ordinal)) throw new ArgumentException("Every argument must name an option.");
        var key = arguments[index][2..];
        if (!allowed.Contains(key) || values.ContainsKey(key)) throw new ArgumentException($"Unknown or duplicate option: {key}.");
        if (key is "help" or "overwrite" or "production" or "provisional-two-parking") values.Add(key, "true");
        else if (++index < arguments.Length) values.Add(key, arguments[index]);
        else throw new ArgumentException($"Missing value for {key}.");
    }
    return values;
}

internal sealed record SeedInput(string Id, string[] BottomRows);
