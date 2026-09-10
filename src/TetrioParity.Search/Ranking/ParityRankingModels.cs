using System.Collections.ObjectModel;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.Models;

namespace TetrioParity.Search.Ranking;

/// <summary>Quality derived only from a direct recount in the post-spin frame.</summary>
public enum TerrainQuality : byte
{
    Unknown,
    BothSidesDisturbed,
    OneSideDisturbed,
    Balanced,
}

/// <summary>
/// Describes why a directly recounted quality may be consumed. ExactAffine is
/// stronger diagnostic evidence, but both known values occupy the same
/// confirmed bucket in <see cref="ParityRank"/>.
/// </summary>
public enum ParityEvaluationCertainty : byte
{
    Unknown,
    QualityConfirmed,
    ExactAffine,
}

public enum PostSpinFrameResolutionStatus : byte
{
    Resolved,
    ReferenceRowUnavailable,
    ResolvedEventFrame,
}

/// <summary>The deterministic next-terrain frame resolution for one after-board.</summary>
public sealed record PostSpinFrameResolution(
    PostSpinFrameResolutionStatus Status,
    int SelectedAxisColumn,
    int AxisSurfaceHeight,
    ParityFrame? Frame,
    string? Diagnostic)
{
    public bool IsResolved => Status is PostSpinFrameResolutionStatus.Resolved or
        PostSpinFrameResolutionStatus.ResolvedEventFrame && Frame is not null;
}

/// <summary>A direct frame/recount assessment for a board without any event semantics.</summary>
public sealed record DirectTerrainAssessment(
    PostSpinFrameResolution FrameResolution,
    ParityAnalysis? Parity,
    TerrainQuality Quality)
{
    public bool IsKnown => Parity is not null && Quality != TerrainQuality.Unknown;
}

/// <summary>
/// Both the common transition result and the independent post-board recount.
/// <see cref="Quality"/> is always derived from <see cref="DirectParity"/>.
/// </summary>
public sealed record PostSpinParityAssessment(
    TerrainTransitionResult Transition,
    PostSpinFrameResolution FrameResolution,
    ParityAnalysis? DirectParity,
    TerrainQuality Quality,
    ParityEvaluationCertainty Certainty,
    string? Diagnostic)
{
    public bool IsQualityConfirmed =>
        Certainty is ParityEvaluationCertainty.QualityConfirmed or
            ParityEvaluationCertainty.ExactAffine;
}

/// <summary>
/// The fields of the sole CLEAR rank: certainty, holes, clears, terrain quality,
/// Full/Mini, then piece count. Presentation metadata and continuation counts
/// are intentionally absent.
/// </summary>
public readonly record struct ParityRank(
    bool IsQualityConfirmed,
    TerrainQuality Quality,
    int TotalPieceCount,
    int LineClearCount = 0,
    bool IsMini = false,
    int PostSpinHoleCount = 0,
    int TerrainRoughness = 0)
{
    public static ParityRank From(PostSpinParityAssessment assessment, int totalPieceCount, int lineClearCount = 0, bool isMini = false, int postSpinHoleCount = 0, int terrainRoughness = 0)
    {
        ArgumentNullException.ThrowIfNull(assessment);
        if (postSpinHoleCount < 0) throw new ArgumentOutOfRangeException(nameof(postSpinHoleCount));
        if (terrainRoughness < 0) throw new ArgumentOutOfRangeException(nameof(terrainRoughness));
        if (lineClearCount is < 0 or > 3)
            throw new ArgumentOutOfRangeException(nameof(lineClearCount));
        if (totalPieceCount is < 1 or > 7)
        {
            throw new ArgumentOutOfRangeException(nameof(totalPieceCount));
        }

        return new(
            assessment.IsQualityConfirmed,
            assessment.IsQualityConfirmed ? assessment.Quality : TerrainQuality.Unknown,
            totalPieceCount,
            lineClearCount,
            isMini,
            postSpinHoleCount,
            terrainRoughness);
    }
}

/// <summary>One terminal route before aggregation by current move.</summary>
public sealed class RankedTerminalPath
{
    public RankedTerminalPath(
        VerifiedOrderedConstruction construction,
        PostSpinParityAssessment parity,
        int? inputCost = null,
        CandidateProvenance? provenance = null)
    {
        Construction = construction ?? throw new ArgumentNullException(nameof(construction));
        Parity = parity ?? throw new ArgumentNullException(nameof(parity));
        if (inputCost is < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(inputCost));
        }

        InputCost = inputCost;
        Provenance = provenance ?? CandidateProvenance.GoalDirectedDfs;
        Rank = ParityRank.From(parity, construction.ActualTotalPieceCount, construction.ActualClearCount,
            construction.BestClassification == TetrioParity.Core.Gameplay.TSpinClassification.Mini,
            PostSpinHoleCounter.Count(construction.Simulation.AfterBoard
                ?? throw new ArgumentException("A ranked terminal must have a simulated after-board.", nameof(construction))),
            CalculateTerrainRoughness(construction.Simulation.AfterBoard
                ?? throw new ArgumentException("A ranked terminal must have a simulated after-board.", nameof(construction))));
        HoldUseCount = construction.Steps.Count(static step => step.UsesHold);
        PathMultiplicity = SaturatingMultiply(
            construction.EquivalentPathCount,
            construction.Routes.Count);
    }

    public VerifiedOrderedConstruction Construction { get; }

    public CandidateVerificationStatus VerificationStatus => CandidateVerificationStatus.FullyVerified;

    public CandidateProvenance Provenance { get; }

    public RankedTerminalPath WithProvenance(CandidateProvenance provenance) =>
        new(Construction, Parity, InputCost, provenance ?? throw new ArgumentNullException(nameof(provenance)));

    public FirstMoveKey FirstMove => Construction.FirstMove;

    public PostSpinParityAssessment Parity { get; }

    public ParityRank Rank { get; }

    public int HoldUseCount { get; }

    /// <summary>
    /// Optional display tie-break supplied by an input-path adapter. Null is
    /// unknown; the scalar reachability graph does not currently expose a path cost.
    /// </summary>
    public int? InputCost { get; }

    /// <summary>
    /// Number of represented ordered continuations. This is display-only and
    /// never participates in <see cref="Rank"/>.
    /// </summary>
    public long PathMultiplicity { get; }

    public string StableKey => Construction.StableKey;

    public string GameplayPathKey => Construction.GameplayPathKey;

    private static long SaturatingMultiply(long left, int right)
    {
        if (right <= 0)
        {
            return 0;
        }

        return left > long.MaxValue / right
            ? long.MaxValue
            : left * right;
    }

    private static int CalculateTerrainRoughness(TetrioParity.Core.Domain.BoardSnapshot board)
    {
        var roughness = 0;
        for (var x = 0; x < board.Width; x++)
        {
            var height = board.GetSurfaceHeight(x);
            if (x > 0)
            {
                roughness += Math.Abs(height - board.GetSurfaceHeight(x - 1));
            }

            if (x + 1 < board.Width)
            {
                roughness += Math.Abs(height - board.GetSurfaceHeight(x + 1));
            }
        }

        return roughness;
    }
}

/// <summary>All terminal continuations represented by one distinct current move.</summary>
public sealed class RankedFirstMove
{
    public RankedFirstMove(
        FirstMoveKey key,
        RankedTerminalPath bestPath,
        long totalPathCount,
        int terminalCandidateCount)
    {
        Key = key;
        BestPath = bestPath ?? throw new ArgumentNullException(nameof(bestPath));
        if (bestPath.FirstMove != key)
        {
            throw new ArgumentException("The representative path has a different first move.", nameof(bestPath));
        }

        if (totalPathCount <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(totalPathCount));
        }

        if (terminalCandidateCount <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(terminalCandidateCount));
        }

        TotalPathCount = totalPathCount;
        TerminalCandidateCount = terminalCandidateCount;
    }

    public FirstMoveKey Key { get; }

    public RankedTerminalPath BestPath { get; }

    public ParityRank Rank => BestPath.Rank;

    /// <summary>All represented paths, including paths below the representative quality.</summary>
    public long TotalPathCount { get; }

    public int TerminalCandidateCount { get; }
}

public sealed class FirstMoveAggregationResult
{
    private readonly IReadOnlyList<RankedFirstMove> _rankedFirstMoves;

    public FirstMoveAggregationResult(IEnumerable<RankedFirstMove> rankedFirstMoves)
    {
        ArgumentNullException.ThrowIfNull(rankedFirstMoves);
        var copy = rankedFirstMoves.ToArray();
        if (copy.Select(static item => item.Key).Distinct().Count() != copy.Length)
        {
            throw new ArgumentException(
                "An aggregation result must contain distinct first-move keys.",
                nameof(rankedFirstMoves));
        }

        _rankedFirstMoves = new ReadOnlyCollection<RankedFirstMove>(
            copy.OrderBy(
                    static item => item.BestPath,
                    TerminalPathPresentationComparer.Instance)
                .ToArray());
    }

    public IReadOnlyList<RankedFirstMove> RankedFirstMoves => _rankedFirstMoves;

    public int DistinctFirstMoveCount => _rankedFirstMoves.Count;

    public IReadOnlyList<RankedFirstMove> TakeTop(int count)
    {
        if (count <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(count));
        }

        return new ReadOnlyCollection<RankedFirstMove>(
            _rankedFirstMoves.Take(count).ToArray());
    }
}
