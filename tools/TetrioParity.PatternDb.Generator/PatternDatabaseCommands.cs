using System.Text.Json;
using System.Text.Json.Serialization;
using TetrioParity.Search.Models;
using TetrioParity.Search.Patterns;

internal static class PatternDatabaseCommands
{
    public static bool TryRun(IReadOnlyDictionary<string, string> values)
    {
        var inspect = values.ContainsKey("inspect");
        var add = values.ContainsKey("add-manual");
        if (!inspect && !add)
        {
            if (values.ContainsKey("export-json") || values.ContainsKey("base-db"))
                throw new ArgumentException("--export-json は --inspect と、--base-db は --add-manual と使用してください。");
            return false;
        }
        if (inspect && add) throw new ArgumentException("--inspect と --add-manual は別々に実行してください。");
        var allowed = inspect ? new[] { "inspect", "export-json", "overwrite" } : new[] { "add-manual", "output", "base-db", "overwrite" };
        if (values.Keys.Any(key => !allowed.Contains(key))) throw new ArgumentException("このモードで使用できない引数があります。");
        var overwrite = values.ContainsKey("overwrite");
        if (inspect)
        {
            var source = values["inspect"];
            var database = PatternDatabaseEditor.Load(source == "embedded" ? null : source);
            var json = PatternDatabaseEditor.ExportJson(database);
            if (values.TryGetValue("export-json", out var jsonPath))
            {
                if (!Path.GetExtension(jsonPath).Equals(".json", StringComparison.OrdinalIgnoreCase) ||
                    source != "embedded" && SamePath(source, jsonPath))
                    throw new ArgumentException("閲覧用JSONはDBと異なる .json ファイルへ出力してください。");
                if (!overwrite && File.Exists(jsonPath)) throw new IOException("JSON保存先が存在します。別名にするか --overwrite を指定してください。");
                Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(jsonPath))!);
                using var output = new FileStream(jsonPath, overwrite ? FileMode.Create : FileMode.CreateNew, FileAccess.Write, FileShare.None);
                using var writer = new StreamWriter(output);
                writer.Write(json);
                Console.WriteLine($"{database.Patterns.Count} patterns exported: {Path.GetFullPath(jsonPath)}");
            }
            else Console.WriteLine(json);
            return true;
        }
        if (!values.TryGetValue("output", out var databasePath)) throw new ArgumentException("--output PATH が必要です。");
        if (!Path.GetExtension(databasePath).Equals(".tspdb", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("DBの保存先には .tspdb を指定してください。");
        if (!overwrite && File.Exists(databasePath)) throw new IOException("DB保存先が存在します。別名にするか --overwrite を指定してください。");
        var inputPath = values["add-manual"];
        if (SamePath(inputPath, databasePath)) throw new ArgumentException("入力JSONと出力DBは別ファイルにしてください。");
        if (new FileInfo(inputPath).Length > 64 * 1024) throw new ArgumentException("手入力JSONは64 KiB以下にしてください。");
        var input = JsonSerializer.Deserialize<ManualInput>(File.ReadAllText(inputPath), new JsonSerializerOptions
        {
            PropertyNameCaseInsensitive = true, UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
        }) ?? throw new ArgumentException("手入力JSONを読み取れません。");
        if (input.BoardTopDown is null || input.Steps is null) throw new ArgumentException("BoardTopDown と Steps の配列が必要です。");
        var policy = Enum.Parse<ConstructionPolicy>(input.Policy ?? "StrictRelevant", true);
        var baseName = values.GetValueOrDefault("base-db", "embedded");
        var original = baseName == "empty" ? PatternDatabaseEditor.CreateEmpty() :
            PatternDatabaseEditor.Load(baseName == "embedded" ? null : baseName);
        using var cancellation = new CancellationTokenSource(TimeSpan.FromSeconds(15));
        var template = PatternDatabaseEditor.CreateFromManual(string.Join('\n', input.BoardTopDown), string.Join('\n', input.Steps), policy, cancellation.Token);
        var updated = PatternDatabaseEditor.AddTemplates(original, [template]);
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(databasePath))!);
        PatternDatabaseEditor.Save(updated, databasePath, overwrite);
        Console.WriteLine(JsonSerializer.Serialize(new { Output = Path.GetFullPath(databasePath), template.PatternId,
            Added = updated.Patterns.Count - original.Patterns.Count, Patterns = updated.Patterns.Count,
            updated.PatternScopeComplete }, new JsonSerializerOptions { WriteIndented = true }));
        return true;
    }

    private static bool SamePath(string left, string right) =>
        string.Equals(Path.GetFullPath(left), Path.GetFullPath(right), StringComparison.OrdinalIgnoreCase);
    private sealed record ManualInput(string[]? BoardTopDown, string[]? Steps, string? Policy);
}
