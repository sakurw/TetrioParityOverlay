namespace TetrioParity.Search.Planning;

/// <summary>Operational limits of an auxiliary lane, never a coverage certificate.</summary>
public sealed record OrderedPrefixKernelOptions(int MaximumPrefixDepth = 3,
    long MaxWorkStates = 250_000, long MaxJoinChecks = 100_000,
    long MaxEstimatedFrontierBytes = 16L * 1024 * 1024, int PrefixTranspositionCapacity = 256)
{
    public OrderedPrefixKernelOptions Validate()
    {
        if (MaximumPrefixDepth is < 2 or > 3 || MaxWorkStates < 1 || MaxJoinChecks < 1 ||
            MaxEstimatedFrontierBytes < 1 || PrefixTranspositionCapacity is < 1 or > 65_536)
            throw new ArgumentOutOfRangeException(nameof(MaximumPrefixDepth));
        return this;
    }
}

public sealed record OrderedPrefixKernelMetrics(string Status = "Disabled", string? Diagnostic = null,
    long PrefixStates = 0, long CanonicalPrefixStates = 0, long PrefixTranspositionHits = 0,
    long DuplicatePrefixWitnesses = 0, long KernelEmbeddings = 0, long KernelMatches = 0,
    long JoinChecks = 0, long BidirectionalJoins = 0, long EmptyConflictRejects = 0,
    long CoverageRejects = 0, long SupportRejects = 0, long PieceFlowRejects = 0,
    long FinalRotationRejects = 0, long IntermediateClearRejects = 0, long GoalRejects = 0,
    long OrderedCalls = 0, long ExactVerifiedCandidates = 0, long DuplicatePaths = 0,
    long NewVerifiedPaths = 0, long NewFirstMoves = 0, long States = 0,
    long EstimatedResidentBytes = 0, long PeakEstimatedFrontierBytes = 0,
    bool IsExhausted = false, bool IsProvisional = true);
