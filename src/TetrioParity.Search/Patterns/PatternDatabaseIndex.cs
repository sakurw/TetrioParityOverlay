using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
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
    public const string ProductionEmbeddedResourceName = "TetrioParity.Search.Patterns.production-tsd-tst-v1.tspdb";
    public const string ProvisionalEmbeddedResourceName = "TetrioParity.Search.Patterns.provisional-two-parking-v1.tspdb";

    /// <summary>The legacy 113 shapes remain present. The production component
    /// is complete for its own grammar, not for this union or runtime search.
    /// The two-parking corpus is intentionally NOT in the default catalog.</summary>
    public static PatternDatabase LoadEmbeddedCatalog(long maxPayloadBytes = PatternDatabaseCodec.DefaultMaxPayloadBytes)
    {
        PatternDatabase Read(string resource)
        {
            using var stream = typeof(PatternDatabaseSource).Assembly.GetManifestResourceStream(resource)
                ?? throw new InvalidDataException($"Missing embedded pattern component: {resource}.");
            return PatternDatabaseCodec.Read(stream, maxPayloadBytes);
        }
        var reference = Read(DefaultEmbeddedResourceName);
        var production = Read(ProductionEmbeddedResourceName);
        if (reference.SchemaVersion != production.SchemaVersion || !reference.Scope.Rules.Equals(production.Scope.Rules))
            throw new InvalidDataException("Embedded catalog components must use identical schema and rules.");
        var patterns = reference.Patterns.Concat(production.Patterns).DistinctBy(pattern => pattern.PatternId).ToArray();
        var digest = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(
            $"embedded-catalog-v1\n{reference.Checksum!.HexDigest}\n{production.Checksum!.HexDigest}")));
        var scope = new PatternGenerationScope("embedded-production-and-tfdb-v1",
            "Union of the preserved TFDB/reference pack and the finite production construction pack. " +
            "Production component completeness is " + production.PatternScopeComplete +
            "; this composite and the runtime search are not certified complete. Provisional two-parking remains separate.",
            digest, patterns.Max(pattern => pattern.SetupPieces.Count + 1), patterns.Select(pattern => pattern.ClearCount),
            patterns.Select(pattern => pattern.Terminal.Rotation), patterns.Max(pattern => pattern.WindowWidth),
            patterns.Max(pattern => pattern.WindowHeight), production.Scope.Rules, patterns.Max(pattern => pattern.Policy));
        return new(production.SchemaVersion, scope, new("embedded-catalog-v1", production.GenerationOptions.SourceRevision,
            production.GenerationOptions.MaxVisitedStates, patterns.Length), false, patterns);
    }

    public static PatternDatabaseLoadResult Load(string? path, long maxEstimatedBytes)
    {
        var started = Stopwatch.GetTimestamp();
        try
        {
            var limit = Math.Min(256L * 1024 * 1024, maxEstimatedBytes);
            PatternDatabase database;
            if (path is null) database = LoadEmbeddedCatalog(limit);
            else
            {
                using var stream = File.OpenRead(path);
                database = PatternDatabaseCodec.Read(stream, maxPayloadBytes: limit);
            }
            return new(new(database, maxEstimatedBytes), "Loaded", null, Stopwatch.GetElapsedTime(started));
        }
        catch (Exception exception) when (exception is InvalidDataException or IOException or UnauthorizedAccessException or
            ArgumentException or NotSupportedException or System.Security.Cryptography.CryptographicException)
        {
            return new(null, "Rejected", exception.Message, Stopwatch.GetElapsedTime(started));
        }
    }
}
