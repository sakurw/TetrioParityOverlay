namespace TetrioParity.Search.Models;

/// <summary>The requested search outcome, independent of candidate legality.</summary>
public enum SearchObjective
{
    CandidateDiscovery,
    CertifiedBest,
    CertifiedTopFive,
    ExhaustiveInScope,
}

/// <summary>Coverage of the declared scope, never a substitute for exact verification.</summary>
public enum SearchCoverageStatus
{
    Searching,
    HighQualitySet,
    BestFound,
    CertifiedBest,
    CertifiedTopK,
    CompleteInScope,
    NoReachableTargetT,
    ResourceLimited,
    UnknownPieceFlow,
    Cancelled,
    Superseded,
    UnsupportedRules,
}

public enum CandidateVerificationStatus
{
    FullyVerified,
    Invalid,
}

public enum CandidateGeneratorKind
{
    SameCurrentExact,
    GoalDirectedDfs,
    GoalDirectedMitm,
    PatternDatabase,
    ExactOneParking,
    HeuristicTwoParking,
    HeuristicPortfolio,
    TwoPieceExact,
    OrderedPrefixKernel,
    BeamStack,
}

/// <summary>Parking changes the declared construction scope, not movement or spin rules.</summary>
public enum ConstructionPolicy
{
    StrictRelevant,
    ExactOneParking,
    HeuristicTwoParking,
}

/// <summary>Discovery evidence only; none of these fields participates in ParityRank.</summary>
public sealed record CandidateProvenance(
    CandidateGeneratorKind GeneratorKind,
    ConstructionPolicy ConstructionPolicy = ConstructionPolicy.StrictRelevant,
    ulong? Seed = null,
    int RestartIndex = 0,
    string? PatternId = null)
{
    public bool IsHeuristic => ConstructionPolicy == ConstructionPolicy.HeuristicTwoParking || GeneratorKind is
        CandidateGeneratorKind.HeuristicTwoParking or CandidateGeneratorKind.HeuristicPortfolio or
        CandidateGeneratorKind.OrderedPrefixKernel or CandidateGeneratorKind.BeamStack;

    public static CandidateProvenance GoalDirectedDfs { get; } =
        new(CandidateGeneratorKind.GoalDirectedDfs);

    public static CandidateProvenance SameCurrentExact { get; } =
        new(CandidateGeneratorKind.SameCurrentExact);

    // Lane B permits any one legal setup, independently of structural sampling.
    public static CandidateProvenance TwoPieceExact { get; } =
        new(CandidateGeneratorKind.TwoPieceExact, ConstructionPolicy.ExactOneParking);
}
