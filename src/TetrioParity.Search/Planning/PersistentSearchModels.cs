using System.Runtime.CompilerServices;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Heuristics;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;

namespace TetrioParity.Search.Planning;

public enum SearchExecutionProfile { LivePreview, ReviewBalanced, ReviewDeep, ReviewUnlimited }

/// <summary>
/// Selects whether a session lifetime is bounded by cumulative CPU/state/ordered work.
/// Slices and retained-memory protection are independent and always remain in force.
/// </summary>
public enum CumulativeSearchLimitPolicy
{
    EnforceCpuStateAndOrdered,
    UnlimitedCpuStateAndOrdered,
}

/// <summary>Slice limits and session lifetime limits are deliberately independent.</summary>
public sealed record PersistentSearchOptions(
    SearchExecutionProfile Profile,
    SearchSliceBudget Slice,
    TimeSpan CumulativeCpuLimit,
    long CumulativeStateLimit,
    long CumulativeOrderedLimit,
    long MaxEstimatedResidentBytes,
    long ReachabilityCacheBytes,
    double DutyCycle,
    ConstructionPolicy ConstructionPolicy = ConstructionPolicy.StrictRelevant,
    bool EnablePatternDatabase = false,
    bool EnableHeuristicPortfolio = false,
    bool EnableMitm = false,
    ParkingSearchOptions? ParkingOptions = null,
    string? PatternDatabasePath = null,
    HeuristicPortfolioOptions? HeuristicOptions = null,
    bool EnableOrderedPrefixKernel = false,
    OrderedPrefixKernelOptions? PrefixKernelOptions = null,
    bool EnableBeamStack = false,
    BeamStackOptions? BeamOptions = null,
    int PositiveFrontierCapacity = 256)
{
    /// <summary>
    /// Explicit lifetime policy. The numeric cumulative fields remain calibrated values for
    /// finite profiles; this policy, rather than sentinel values, decides whether they apply.
    /// </summary>
    public CumulativeSearchLimitPolicy CumulativeLimitPolicy { get; init; } =
        CumulativeSearchLimitPolicy.EnforceCpuStateAndOrdered;

    public bool HasUnlimitedCumulativeWork =>
        CumulativeLimitPolicy == CumulativeSearchLimitPolicy.UnlimitedCpuStateAndOrdered;

    public static PersistentSearchOptions ForProfile(SearchExecutionProfile profile) => profile switch
    {
        // Phase-A measured 1,500 states / 40 results / 100ms with p95 105.2ms.
        // Phase K: 64/128 MiB stopped held-T at ~73/135 MiB after 0.18/0.31s.
        // 128/192/256 MiB retain useful work; optional MITM/DB/heuristics stay off
        // pending a repeatable end-to-end gain. See TSPIN_ANYTIME_FINAL_BENCHMARKS.md.
        SearchExecutionProfile.LivePreview => Create(profile, 20, 128, 8, 0.50),
        SearchExecutionProfile.ReviewBalanced => Create(profile, 80, 192, 16, 0.65) with
            { ConstructionPolicy = ConstructionPolicy.ExactOneParking },
        SearchExecutionProfile.ReviewDeep => Create(profile, 300, 256, 32, 0.75) with
            { ConstructionPolicy = ConstructionPolicy.ExactOneParking },
        // This is intentionally not TimeSpan.MaxValue/long.MaxValue. Short slices preserve
        // cancellation and UI responsiveness; memory remains a real terminal protection.
        SearchExecutionProfile.ReviewUnlimited => Create(profile, 300, 256, 32, 0.75) with
        {
            ConstructionPolicy = ConstructionPolicy.ExactOneParking,
            CumulativeLimitPolicy = CumulativeSearchLimitPolicy.UnlimitedCpuStateAndOrdered,
        },
        _ => throw new ArgumentOutOfRangeException(nameof(profile)),
    };

    private static PersistentSearchOptions Create(SearchExecutionProfile profile, int quanta,
        int memoryMiB, int cacheMiB, double duty) => new(profile,
        new SearchSliceBudget(TimeSpan.FromMilliseconds(100), 1_500, 40, 40),
        TimeSpan.FromMilliseconds(100 * quanta), 1_500L * quanta, 40L * quanta,
        memoryMiB * 1024L * 1024, cacheMiB * 1024L * 1024, duty);

    public PersistentSearchOptions Validate()
    {
        Slice.Validate();
        ParkingOptions?.Validate();
        HeuristicOptions?.Validate();
        PrefixKernelOptions?.Validate();
        BeamOptions?.Validate();
        if (PositiveFrontierCapacity is < 0 or > 65_536) throw new ArgumentOutOfRangeException(nameof(PositiveFrontierCapacity));
        if (PatternDatabasePath is not null && string.IsNullOrWhiteSpace(PatternDatabasePath))
            throw new ArgumentException("A pattern database path must be nonempty when supplied.", nameof(PatternDatabasePath));
        if (!Enum.IsDefined(Profile) || !Enum.IsDefined(ConstructionPolicy) ||
            !Enum.IsDefined(CumulativeLimitPolicy) ||
            CumulativeCpuLimit <= TimeSpan.Zero || CumulativeStateLimit <= 0 ||
            CumulativeOrderedLimit <= 0 || MaxEstimatedResidentBytes <= 0 || ReachabilityCacheBytes < 0 ||
            ReachabilityCacheBytes > MaxEstimatedResidentBytes || !double.IsFinite(DutyCycle) ||
            DutyCycle is <= 0 or > 1) throw new ArgumentOutOfRangeException(nameof(CumulativeCpuLimit));
        return this;
    }

    public TimeSpan YieldAfter(TimeSpan activeElapsed) => TimeSpan.FromTicks(Math.Max(TimeSpan.TicksPerMillisecond,
        (long)Math.Min(TimeSpan.FromSeconds(1).Ticks, activeElapsed.Ticks * (1 / DutyCycle - 1))));
}

/// <summary>Reference equality is mandatory for custom providers, even if they override Equals.</summary>
public readonly struct ProviderReferenceIdentity(object value) : IEquatable<ProviderReferenceIdentity>
{
    private readonly object _value = value;
    public bool Equals(ProviderReferenceIdentity other) => ReferenceEquals(_value, other._value);
    public override bool Equals(object? obj) => obj is ProviderReferenceIdentity other && Equals(other);
    public override int GetHashCode() => _value is null ? 0 : RuntimeHelpers.GetHashCode(_value);
}

public sealed record SearchRuleKey(string MovementId, string KickProfileId, SrsKickVariant? SrsVariant,
    ProviderReferenceIdentity? CustomProvider, bool Allow180, bool SupportsTetrioRecognition,
    int SpawnX, int SpawnY, string SpinId, SpinRecognitionRule Recognition, MiniPolicy Mini,
    string SpinUpgrades)
{
    public static SearchRuleKey Create(MovementRuleProfile movement, SpinRuleProfile spin) => new(
        movement.Id, movement.KickProvider.ProfileId, (movement.KickProvider as SrsKickProvider)?.Variant,
        movement.KickProvider is SrsKickProvider ? null : new ProviderReferenceIdentity(movement.KickProvider),
        movement.Allow180, movement.SupportsTetrioSpinRecognition, TetrominoGeometry.SpawnX,
        TetrominoGeometry.SpawnY, spin.Id, spin.RecognitionRule, spin.MiniPolicy,
        string.Join(';', spin.UpgradeRules.Select(rule => rule is null ? "<unsupported-null>" :
                $"{rule.MovementProfileId.Length}:{rule.MovementProfileId}:{(byte)rule.Transition.From}:{(byte)rule.Transition.To}:" +
                $"{rule.DirectExcludedKickIndex}:{rule.RequiredOffset.X}:{rule.RequiredOffset.Y}")
            .Order(StringComparer.Ordinal)));
}

/// <summary>Full structural equality; the board hash alone never identifies a session.</summary>
public sealed record SearchSessionKey(SearchBoard Board, CellKind? CurrentPiece, string KnownNextPrefix,
    int NextIndex, CellKind? HeldPiece, HoldKnowledge HoldKnowledge, bool HoldAvailable,
    TSpinSearchOptions Scope, SearchRuleKey Rules, SearchObjective Objective,
    ConstructionPolicy ConstructionPolicy, int? KnownEventAxisColumn)
{
    public static SearchSessionKey Create(GoalDirectedSearchRequest request,
        ConstructionPolicy policy = ConstructionPolicy.StrictRelevant, int nextIndex = 0) => new(
        request.InitialBoard, request.PieceFlow.CurrentPiece,
        new string(request.PieceFlow.NextQueue.Select(piece => (char)piece).ToArray()), nextIndex,
        request.PieceFlow.HeldPiece, request.PieceFlow.HoldKnowledge, request.PieceFlow.HoldAvailable,
        request.SearchOptions, SearchRuleKey.Create(request.MovementRules, request.SpinRules),
        request.Objective, policy, request.KnownEventAxisColumn);
}

public sealed record SearchSliceMetrics(long SliceIndex, TimeSpan Elapsed, TimeSpan? Cpu,
    long StructuralStates, int StructuralResults, long OrderedVerifications,
    int NewVerifiedPaths, int NewFirstMoves, int CandidateImprovements, long AllocatedBytes,
    long EstimatedResidentBytes, long ReachabilityHits, long ReachabilityMisses, long ReachabilityEvictions);

public sealed record SearchSessionMetrics(long SliceCount, TimeSpan ActiveElapsed, TimeSpan? Cpu,
    long StructuralStates, long StructuralResults, long OrderedVerifications, long AllocatedBytes,
    long EstimatedResidentBytes, long PeakEstimatedResidentBytes, long ReachabilityHits,
    long ReachabilityMisses, long ReachabilityEvictions, long VerifiedPathsSeen,
    IReadOnlyList<SearchSliceMetrics> RecentSlices, IReadOnlyList<GoalWorkBucketMetrics> Buckets)
{
    public SearchReuseMetrics Reuse { get; init; } = new();
    public StructuralSharingMetrics Sharing { get; init; } = new();
    public StructuralSolverMetrics Solvers { get; init; } = new();
    public ParkingMetrics Parking { get; init; } = new(0, 0, 0, 0, 0, 0, false);
    public PatternRuntimeMetrics Patterns { get; init; } = new();
    public HeuristicPortfolioMetrics? Heuristics { get; init; }
    public OrderedPrefixKernelMetrics PrefixKernel { get; init; } = new();
    public BeamStackMetrics BeamStack { get; init; } = new();
    public IReadOnlyList<GoalWorkQueueMetrics> GoalQueues { get; init; } = [];
    public IReadOnlyList<GoalWorkQueueMetrics> PortfolioQueues { get; init; } = [];
    public VerifiedPlanTrieMetrics VerifiedDag { get; init; } = new(0, 0, 0, 0, 0, 0, 0);
    public PositiveFrontierMetrics PositiveDag { get; init; } = new();
    public IReadOnlyList<GeneratorSchedulingMetrics> GeneratorSchedule { get; init; } = [];
    public IReadOnlyList<GeneratorExecutionMetrics> Generators { get; init; } = [];
    public CandidateRetentionMetrics Candidates { get; init; } = new();
    public StructuralCursorReuseMetrics Cursors { get; init; } = new();
    public ImmediateTSpinDiagnostics Immediate { get; init; } = ImmediateTSpinDiagnostics.NotStarted;
    public TwoPieceExactDiagnostics? TwoPiece { get; init; }
    public SafePruningMetrics Pruning { get; init; } = new();
}

/// <summary>Counts retained exact paths, not a coverage proof. Source counts may overlap.</summary>
public sealed record CandidateRetentionMetrics(int RetainedPaths = 0, int InternalCapacity = 64,
    int DisplayedFirstMoves = 0, int DistinctFirstMoves = 0, int TstPaths = 0, int TsdPaths = 0,
    int TssPaths = 0, int TsmPaths = 0, int QualityConfirmedPaths = 0, int ExactAffinePaths = 0,
    long EvictedPaths = 0)
{
    public IReadOnlyList<CandidateGeneratorPathCount> GeneratorSources { get; init; } = [];
}

public sealed record CandidateGeneratorPathCount(CandidateGeneratorKind GeneratorKind, int RetainedPaths);

/// <summary>Exact structural cursor lifecycle calls. Resume excludes the first Advance.</summary>
public sealed record StructuralCursorReuseMetrics(long Created = 0, long ResumeCalls = 0,
    long Completed = 0, long Evicted = 0);

public sealed record GeneratorSchedulingMetrics(CandidateGeneratorKind GeneratorKind, long Quanta,
    TimeSpan ActiveElapsed, long States, long StructuralResults, long OrderedCalls, long NewVerifiedPaths);

public sealed record StructuralSolverMetrics(long DfsFamilies = 0, long MitmFamilies = 0,
    long MitmLeftHalves = 0, long MitmRightHalves = 0, long MitmJoinAttempts = 0, long MitmAcceptedJoins = 0);

public sealed record GeneratorExecutionMetrics(int TotalPieceCount, int TargetClearCount,
    CandidateGeneratorKind GeneratorKind, long Advances, long StructuralStates,
    long StructuralResults, long OrderedCalls, long NewVerifiedPaths);

public sealed record StructuralSharingMetrics(long GeometryFamilies = 0, long PlanSolvesAvoided = 0,
    long LineFillReuses = 0, long CatalogHits = 0, long CatalogMisses = 0,
    long CatalogEvictions = 0, long CatalogEstimatedBytes = 0);

public sealed record PersistentSearchSnapshot(GoalDirectedTSpinSearchResult Result,
    SearchSessionMetrics Metrics, bool PublicationChanged, bool CanContinue);

public interface IPersistentTSpinSearchSession : IDisposable
{
    PersistentSearchOptions Options { get; }
    bool CanContinue { get; }
    PersistentSearchSnapshot Advance(SearchSliceBudget budget, CancellationToken cancellationToken = default);
}
