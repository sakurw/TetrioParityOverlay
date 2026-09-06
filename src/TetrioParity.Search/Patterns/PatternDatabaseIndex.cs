using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;

namespace TetrioParity.Search.Patterns;

public sealed record PatternVariant(TSpinConstructionTemplate Template, bool Reflected, PieceMultiset SetupPieces,
    TSpinConstructionTemplate PreparedTemplate);

/// <summary>Immutable multiset/rule index. Reflections get their own exact piece-kind key.</summary>
public sealed class PatternDatabaseIndex
{
    private readonly IReadOnlyDictionary<(PieceMultiset Pieces, string RuleKey), IReadOnlyList<PatternVariant>> _index;

    public PatternDatabaseIndex(PatternDatabase database, long maxEstimatedBytes = 64L * 1024 * 1024)
    {
        Database = database ?? throw new ArgumentNullException(nameof(database));
        if (database.SchemaVersion != PatternDatabaseFormat.CurrentSchemaVersion)
            throw new InvalidDataException("Unsupported pattern database schema.");
        EstimatedMemoryBytes = 4096 + database.Patterns.Sum(template =>
            8192L + template.Placements.Count * 2048L + template.Terminal.FinalRotationWitnesses.Count * 512L +
            template.Rules.RuleKey.Length * 4L);
        if (maxEstimatedBytes <= 0 || EstimatedMemoryBytes > maxEstimatedBytes)
            throw new InvalidDataException("The pattern index exceeds its configured retained-payload allowance.");
        _index = database.Patterns.SelectMany(template =>
            {
                var reflected = PatternNormalizer.ReflectTemplate(template);
                return new[] { new PatternVariant(template, false, template.SetupPieces, template),
                    new PatternVariant(template, true, reflected.SetupPieces, reflected) };
            })
            .GroupBy(variant => (variant.SetupPieces, variant.Template.Rules.RuleKey))
            .ToDictionary(group => group.Key, group => (IReadOnlyList<PatternVariant>)Array.AsReadOnly(group
                .OrderByDescending(variant => variant.Template.ClearCount)
                .ThenBy(variant => variant.Template.PatternId, StringComparer.Ordinal)
                .ThenBy(variant => variant.Reflected).ToArray()));
    }

    public PatternDatabase Database { get; }
    public long EstimatedMemoryBytes { get; }
    public IReadOnlyList<PatternVariant> Find(PieceMultiset setup, PatternRuleSignature rules, ConstructionPolicy policy) =>
        _index.TryGetValue((setup, rules.RuleKey), out var variants)
            ? Array.AsReadOnly(variants.Where(variant => (int)variant.Template.Policy <= (int)policy).ToArray()) : [];

}

public sealed record PatternDatabaseLoadResult(PatternDatabaseIndex? Index, string Status, string? Diagnostic, TimeSpan Elapsed);

public static class PatternDatabaseSource
{
    public const string EmbeddedResourceName = "TetrioParity.Search.Patterns.test-patterns-v1.tspdb";
    public const string DefaultEmbeddedResourceName = "TetrioParity.Search.Patterns.tfdb-minimal-v1.tspdb";

    public static PatternDatabaseLoadResult Load(string? path, long maxEstimatedBytes)
    {
        var started = Stopwatch.GetTimestamp();
        try
        {
            using var stream = path is null
                ? typeof(PatternDatabaseSource).Assembly.GetManifestResourceStream(DefaultEmbeddedResourceName)
                : File.OpenRead(path);
            if (stream is null) return new(null, "Unavailable", "No embedded pattern database is installed; exact search remains active.", Stopwatch.GetElapsedTime(started));
            var database = PatternDatabaseCodec.Read(stream, maxPayloadBytes: Math.Min(256L * 1024 * 1024, maxEstimatedBytes));
            return new(new(database, maxEstimatedBytes), "Loaded", null, Stopwatch.GetElapsedTime(started));
        }
        catch (Exception exception) when (exception is InvalidDataException or IOException or UnauthorizedAccessException or
            ArgumentException or NotSupportedException or System.Security.Cryptography.CryptographicException)
        {
            return new(null, "Rejected", exception.Message, Stopwatch.GetElapsedTime(started));
        }
    }
}
