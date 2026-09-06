using System.Text.Json;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Models;
using TetrioParity.Search.Patterns;

internal static class PatternDatabaseEditorTests
{
    internal const string ReadyTsd = "......#...\n.....##..#\n######...#\n#######.##";
    internal const string SetupTsd = ".........#\n#####....#\n#######.##";
    internal const string TsdSteps = "Z Right 4 1\nT Reverse 6 0";

    public static void Register(Action<string, Action> run)
    {
        run("pattern editor reads embedded entries with named enums and exact mask cells", Inspection);
        run("pattern editor manually proves real setup and ready TSD via Core rules", ManualTsd);
        run("pattern editor rejects malformed unreachable and intermediate-clear manual input", RejectsInput);
        run("pattern editor preserves input order for same-kind placements", PreservesOrder);
        run("pattern editor verifies explicit parking and does not bypass strict relevance", Parking);
        run("pattern editor merges additively without claiming complete scope", Merge);
        run("pattern editor saves atomically and requires explicit overwrite", Persistence);
    }

    private static void Inspection()
    {
        var database = PatternDatabaseEditor.Load(null);
        Require(database.Patterns.Count == 1526, "Default catalog must preserve 113 reference plus 1413 production patterns.");
        using var json = JsonDocument.Parse(PatternDatabaseEditor.ExportJson(database));
        Require(json.RootElement.GetProperty("PatternCount").GetInt32() == database.Patterns.Count, "JSON lost patterns.");
        foreach (var item in json.RootElement.GetProperty("Patterns").EnumerateArray())
        {
            Require(item.GetProperty("Policy").GetString() is "StrictRelevant" or "ExactOneParking", "Enum is not readable or provisional corpus leaked into default.");
            var pattern = database.Patterns.Single(pattern => pattern.PatternId == item.GetProperty("PatternId").GetString());
            var mask = item.GetProperty("RequiredExistingSupport");
            var rows = mask.GetProperty("RowsTopDown").EnumerateArray().Select(row => row.GetString()!).ToArray();
            Require(rows.Length == 40 && rows.All(row => row.Length == 10), "Mask omitted rows.");
            for (var y = 0; y < 40; y++)
            for (var x = 0; x < 10; x++)
                Require((rows[39 - y][x] == '#') == pattern.RequiredExistingSupport.IsOccupied(x, y), "Mask orientation changed.");
            Require(mask.GetProperty("OccupiedCells").GetArrayLength() == rows.Sum(row => row.Count(cell => cell == '#')),
                "Cell list does not match mask.");
        }
    }

    private static void ManualTsd()
    {
        var ready = PatternDatabaseEditor.CreateFromManual(ReadyTsd, "T Reverse 6 0", ConstructionPolicy.StrictRelevant);
        Require(ready.ClearCount == 2 && ready.Placements.Count == 0 && ready.Terminal.FinalRotationWitnesses.Count > 0,
            "Ready TSD missing exact proof.");
        var setup = PatternDatabaseEditor.CreateFromManual(SetupTsd, TsdSteps, ConstructionPolicy.StrictRelevant);
        Require(setup.ClearCount == 2 && setup.Placements.Count == 1 && setup.Policy == ConstructionPolicy.StrictRelevant,
            "Setup TSD missing exact proof.");
        Require(setup.PatternId == PatternDatabaseEditor.CreateFromManual(SetupTsd, TsdSteps,
            ConstructionPolicy.ExactOneParking).PatternId, "Maximum policy changed a zero-parking proof.");
        using var cancellation = new CancellationTokenSource();
        cancellation.Cancel();
        Throws<OperationCanceledException>(() => PatternDatabaseEditor.CreateFromManual(SetupTsd, TsdSteps,
            ConstructionPolicy.StrictRelevant, cancellation.Token));
    }

    private static void RejectsInput()
    {
        foreach (var board in new[] { "..........X", "##########", ".........", "....?.....",
            string.Join('\n', Enumerable.Repeat("..........", 41)) })
            Throws<ArgumentException>(() => PatternDatabaseEditor.CreateFromManual(board, "T Reverse 6 0", ConstructionPolicy.StrictRelevant));
        foreach (var steps in new[] { "Q Spawn 0 0\nT Reverse 6 0", "Z Unknown 4 1\nT Reverse 6 0",
            "Z 1 4 1\nT Reverse 6 0", "Z Right 4 1\nT Reverse 6 0 park", "Z Right 4 1",
            "Z Right 4 20\nT Reverse 6 0", "Z Right 4 1\nT Reverse 7 0",
            "Z Right 2147483647 1\nT Reverse 6 0", "Z Right 4 1 park\nT Reverse 6 0" })
            Throws<ArgumentException>(() => PatternDatabaseEditor.CreateFromManual(SetupTsd, steps, ConstructionPolicy.StrictRelevant));
        Throws<ArgumentException>(() => PatternDatabaseEditor.CreateFromManual("######....",
            "I Spawn 6 -2\nT Reverse 6 0", ConstructionPolicy.ExactOneParking));
        Throws<ArgumentException>(() => PatternDatabaseEditor.CreateFromManual("..........", "T Spawn 3 -1", ConstructionPolicy.StrictRelevant));
    }

    private static void PreservesOrder()
    {
        // Same-kind parking placements stack. Reversed input must not be repaired
        // by the verifier's internal exchange/permutation of identical kinds.
        var legal = PatternDatabaseEditor.CreateFromManual(ReadyTsd,
            "O Spawn -1 1 park\nO Spawn -1 3 park\nT Reverse 6 0", ConstructionPolicy.HeuristicTwoParking);
        Require(legal.Placements.Count == 2 && legal.Placements.All(piece => piece.IsParking), "Two-parking proof failed.");
        Throws<ArgumentException>(() => PatternDatabaseEditor.CreateFromManual(ReadyTsd,
            "O Spawn -1 3 park\nO Spawn -1 1 park\nT Reverse 6 0", ConstructionPolicy.HeuristicTwoParking));
    }

    private static void Parking()
    {
        var parked = PatternDatabaseEditor.CreateFromManual(ReadyTsd,
            "O Spawn -1 1 park\nT Reverse 6 0", ConstructionPolicy.ExactOneParking);
        Require(parked.Policy == ConstructionPolicy.ExactOneParking && parked.Placements.Single().IsParking,
            "Parking proof metadata lost.");
        Throws<ArgumentException>(() => PatternDatabaseEditor.CreateFromManual(ReadyTsd,
            "O Spawn -1 1\nT Reverse 6 0", ConstructionPolicy.StrictRelevant));
    }

    private static void Merge()
    {
        var database = PatternDatabaseEditor.Load(null);
        Require(ReferenceEquals(database, PatternDatabaseEditor.AddTemplates(database, database.Patterns)), "Duplicates mutated DB metadata.");
        var pattern = PatternDatabaseEditor.CreateFromManual(ReadyTsd,
            "O Spawn -1 1 park\nO Spawn -1 3 park\nT Reverse 6 0", ConstructionPolicy.HeuristicTwoParking);
        Require(database.Patterns.All(item => item.PatternId != pattern.PatternId), "Merge fixture must be outside the default exact catalog.");
        var merged = PatternDatabaseEditor.AddTemplates(database, [pattern, pattern]);
        Require(merged.Patterns.Count == database.Patterns.Count + 1 && !merged.PatternScopeComplete && merged.Checksum is null,
            "Merge lost entries or retained stale complete/checksum metadata.");
        Require(merged.Scope.Policy == ConstructionPolicy.HeuristicTwoParking &&
            merged.Scope.MaxWindowWidth >= pattern.WindowWidth && merged.Scope.MaxWindowHeight >= pattern.WindowHeight,
            "Merge scope did not grow to contain actual patterns.");
        var empty = PatternDatabaseEditor.CreateEmpty();
        Require(empty.Patterns.Count == 0 && !empty.PatternScopeComplete, "Empty DB claims completion.");
        var differentRules = PatternRuleSignature.From(MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioTSpins);
        var scope = new PatternGenerationScope("different-rules", "fixture", new string('0', 64), 7,
            [1, 2, 3], Enum.GetValues<RotationState>(), 10, 40, differentRules, ConstructionPolicy.HeuristicTwoParking);
        var other = new PatternDatabase(1, scope, new("test", "test", 1, 1), false, []);
        Throws<ArgumentException>(() => PatternDatabaseEditor.AddTemplates(other, [pattern]));
    }

    private static void Persistence()
    {
        var directory = Path.Combine(Path.GetTempPath(), "pattern-editor-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        var path = Path.Combine(directory, "manual.tspdb");
        try
        {
            var source = PatternDatabaseEditor.Load(null);
            PatternDatabaseEditor.Save(source, path);
            var bytes = File.ReadAllBytes(path);
            Throws<IOException>(() => PatternDatabaseEditor.Save(PatternDatabaseEditor.CreateEmpty(), path));
            Require(bytes.SequenceEqual(File.ReadAllBytes(path)), "Rejected overwrite altered the original file.");
            var loaded = PatternDatabaseEditor.Load(path);
            Require(loaded.Patterns.Select(pattern => pattern.PatternId).SequenceEqual(source.Patterns.Select(pattern => pattern.PatternId)),
                "Saved pack did not roundtrip.");
            PatternDatabaseEditor.Save(PatternDatabaseEditor.CreateEmpty(), path, overwrite: true);
            Require(PatternDatabaseEditor.Load(path).Patterns.Count == 0 && Directory.GetFiles(directory).Length == 1,
                "Explicit replacement failed or leaked temporary files.");
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
            Directory.Delete(directory);
        }
    }

    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
    private static void Throws<T>(Action action) where T : Exception
    {
        try { action(); }
        catch (T) { return; }
        throw new InvalidOperationException($"Expected {typeof(T).Name}.");
    }
}
