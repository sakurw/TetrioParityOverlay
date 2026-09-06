using TetrioParity.Search.Planning;

namespace TetrioParity.Search.Heuristics;

/// <summary>
/// Operational bounds for the optional restart/novelty lane. Exhausting these
/// bounds never proves that the exact search scope is complete. GoalReservoirSize
/// bounds each independent queue view; shared goal payload is conservatively
/// charged per view. No queue preference changes final ParityRank.
/// </summary>
public sealed record HeuristicPortfolioOptions(
    int MaxPlansPerDepth = 4,
    int MaxRestartsPerLane = 4,
    int GoalLookaheadSteps = 64,
    int GoalReservoirSize = 8,
    int GoalsPerRestart = 2,
    int MaxActiveFrontiers = 8,
    long StructuralStatesPerRestart = 512,
    int StructuralResultsPerRestart = 8,
    long OrderedVerificationsPerRestart = 8,
    int FrontierStateQuantum = 64,
    ulong SeedSalt = 0)
{
    public HeuristicPortfolioOptions Validate()
    {
        if (MaxPlansPerDepth is < 1 or > 64 ||
            MaxRestartsPerLane is < 1 or > 1_024 ||
            GoalLookaheadSteps is < 1 or > 1_000_000 ||
            GoalReservoirSize is < 1 or > 4_096 ||
            GoalsPerRestart < 1 || GoalsPerRestart > GoalReservoirSize ||
            MaxActiveFrontiers is < 1 or > 1_024 ||
            StructuralStatesPerRestart <= 0 ||
            StructuralResultsPerRestart <= 0 ||
            OrderedVerificationsPerRestart < StructuralResultsPerRestart ||
            FrontierStateQuantum <= 0 ||
            FrontierStateQuantum > StructuralStatesPerRestart)
            throw new ArgumentOutOfRangeException(
                nameof(MaxPlansPerDepth),
                "Heuristic portfolio bounds are invalid or internally inconsistent.");
        return this;
    }
}

/// <summary>
/// Counters for a supplementary heuristic lane. <see cref="IsProvisional"/>
/// is always true: even operational exhaustion supplies no coverage proof.
/// </summary>
public sealed record HeuristicPortfolioMetrics(
    ulong RootSeed,
    long PlansConsidered,
    long PlansNotSelected,
    long GoalEnumerationSteps,
    long GoalsConsidered,
    long GoalsSelected,
    long GoalsNotSelected,
    long ReservoirReplacements,
    long RestartsStarted,
    long RestartWindowsCompleted,
    long GoalEnumerationFrontiersDropped,
    long StructuralFrontiersCompleted,
    long StructuralFrontiersDropped,
    long StructuralStates,
    long StructuralResults,
    long DuplicateStructuralCandidates,
    long OrderedCandidatesDropped,
    long OrderedCalls,
    long ExactVerifiedCandidates,
    long DuplicateGameplayPaths,
    long NewVerifiedPaths,
    long DistinctFirstMoves,
    long EstimatedResidentBytes,
    bool IsExhausted,
    bool IsProvisional = true,
    string Status = "Running");
