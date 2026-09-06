using System.Text.Json;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Models;

namespace TetrioParity.Search.Patterns;

public sealed record ProductionPatternBuild(PatternDatabase Database,
    OfflinePatternGenerationResult Result, int InputCount, string InputChecksum);

/// <summary>Packages the finite, fully specified production input grammar using
/// the existing schema. Settings live in both the scope description and receipt;
/// elapsed time never enters deterministic binary metadata.</summary>
public static class ProductionPatternDatabase
{
    public const string CompilerVersion = "production-construction-compiler-v1";
    public static OfflinePatternGenerationOptions DefaultOptions(bool provisionalTwoParking = false) => new(
        MaxTotalPieces: 7, WindowWidth: 10, WindowHeight: 12,
        Policy: provisionalTwoParking ? ConstructionPolicy.HeuristicTwoParking : ConstructionPolicy.ExactOneParking,
        MaxStates: 200_000_000, MaxOrderedCalls: 100_000, MaxPatterns: 10_000,
        MaxEstimatedResidentBytes: 256L * 1024 * 1024, ClearCounts: [2, 3],
        TerminalOrientations: Enum.GetValues<RotationState>());

    public static ProductionPatternBuild Build(string sourceRevision, OfflinePatternGenerationOptions? options = null,
        bool provisionalTwoParking = false, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sourceRevision);
        options ??= DefaultOptions(provisionalTwoParking);
        options = options.Snapshot().Validate();
        if (options.Policy != (provisionalTwoParking ? ConstructionPolicy.HeuristicTwoParking : ConstructionPolicy.ExactOneParking))
            throw new ArgumentException("Production and provisional two-parking corpora must use separate policies/packs.", nameof(options));
        var seeds = ProductionPatternCorpus.Create(provisionalTwoParking);
        var result = new OfflinePatternGenerator().GenerateConstructions(seeds, options,
            MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus, cancellationToken);
        var checksum = OfflinePatternGenerator.ConstructionSeedChecksum(seeds);
        return new(Package(seeds, result, options, sourceRevision), result, seeds.Count, checksum);
    }

    internal static PatternDatabase Package(IReadOnlyList<PatternConstructionSeed> seeds,
        OfflinePatternGenerationResult result, OfflinePatternGenerationOptions options, string sourceRevision)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sourceRevision);
        var description = "Finite mother/subset/roof input constructions, preserving each explicit input order; " +
            "not arbitrary boards, tilings, NEXT permutations or the runtime scope. Minimum total pieces=2. " +
            "Two-parking inputs are separate and always provisional. Deterministic settings=" + JsonSerializer.Serialize(options);
        var scope = new PatternGenerationScope(ProductionPatternCorpus.GrammarId +
            (options.Policy == ConstructionPolicy.HeuristicTwoParking ? "/two-parking" : "/strict-and-one"),
            description, OfflinePatternGenerator.ConstructionSeedChecksum(seeds), options.MaxTotalPieces,
            options.ClearCounts ?? [2, 3], options.TerminalOrientations ?? Enum.GetValues<RotationState>(),
            options.WindowWidth, options.WindowHeight,
            PatternRuleSignature.From(MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus), options.Policy);
        return new(PatternDatabaseFormat.CurrentSchemaVersion, scope,
            new(CompilerVersion, sourceRevision, options.MaxStates, options.MaxPatterns),
            result.PatternScopeComplete, result.Templates);
    }
}
