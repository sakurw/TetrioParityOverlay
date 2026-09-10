namespace TetrioParity.Search.Planning;

/// <summary>Opt-in paper adaptations for controlled experiments; never a profile default.</summary>
public enum SearchResearchMethod
{
    None,
    IncrementalDepthReuse,
    Bfws,
    AlternationNovelty,
    PortfolioSchedule,
    RectangleSearch,
    ExplicitEstimation,
    MemoryBoundedBestFirstBeam,
    AnytimeMultiHeuristic,
    CompleteAnytimeBeam,
}

public sealed record ResearchBudgetSegment(int ClearCount, double Milliseconds);

public sealed record SearchResearchOptions(
    SearchResearchMethod Method = SearchResearchMethod.None,
    int InitialDepth = 5,
    double ActivateAfterMilliseconds = 100,
    IReadOnlyList<ResearchBudgetSegment>? Schedule = null)
{
    public SearchResearchOptions Validate()
    {
        if (!Enum.IsDefined(Method) || InitialDepth is < 1 or > 7 ||
            !double.IsFinite(ActivateAfterMilliseconds) || ActivateAfterMilliseconds < 0)
            throw new ArgumentOutOfRangeException(nameof(Method));
        if (Method == SearchResearchMethod.PortfolioSchedule && (Schedule is null || Schedule.Count == 0))
            throw new ArgumentException("A portfolio requires an explicit, prelearned schedule.", nameof(Schedule));
        if (Schedule is not null && Schedule.Any(s => s is null || s.ClearCount is < 1 or > 3 ||
                !double.IsFinite(s.Milliseconds) || s.Milliseconds <= 0))
            throw new ArgumentException("Schedule segments require a clear class and positive finite duration.", nameof(Schedule));
        return this;
    }
}

public sealed record SearchResearchMetrics(long NoveltyEvaluations = 0, long NoveltyOne = 0,
    long NoveltySelections = 0, long HeuristicSelections = 0, int DepthActivations = 0,
    long CursorsPresentAtActivation = 0);

internal sealed class SearchResearchCounters
{
    internal long Evaluations, Novel, NoveltySelections, HeuristicSelections;
    internal SearchResearchMetrics Snapshot(int activations = 0, long reused = 0) =>
        new(Evaluations, Novel, NoveltySelections, HeuristicSelections, activations, reused);
}
