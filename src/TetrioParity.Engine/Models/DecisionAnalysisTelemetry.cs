using System.Collections.ObjectModel;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Models;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

namespace TetrioParity.Engine.Models;

public enum DecisionHoldKnowledge
{
    KnownEmpty,
    KnownPiece,
    Unknown,
}

public enum DecisionAnalysisState
{
    Searching,
    Completed,
    Unavailable,
    Failed,
}

/// <summary>
/// Fixed operational limits for live decision analysis. These are computation
/// ceilings, not a capture or presentation delay.
/// </summary>
public static class DecisionAnalysisExecutionProfiles
{
    public static SearchBudget RealtimeStructuralBudget { get; } = new(
        MaxVisitedStates: 1_500,
        MaxResults: 40,
        MaxMemoEntries: 100);

    public static TimeSpan RealtimeTimeLimit { get; } = TimeSpan.FromMilliseconds(100);
}

/// <summary>
/// Immutable, fail-closed input captured from one authoritative tracker state.
/// The NEXT prefix is copied and unknown CURRENT/HOLD values remain unknown.
/// </summary>
public sealed class DecisionAnalysisRequest
{
    private readonly IReadOnlyList<CellKind> _nextQueue;

    public DecisionAnalysisRequest(
        BoardSnapshot board,
        CellKind? currentPiece,
        IEnumerable<CellKind> nextQueue,
        DecisionHoldKnowledge holdKnowledge,
        CellKind? heldPiece,
        bool holdAvailable,
        int maxTotalPieces,
        long sourceBoardRevision,
        long sourceTimestampTicks,
        int observationInterpretationCount = 0,
        int? knownEventAxisColumn = null,
        MovementRuleProfile? movementRules = null,
        SpinRuleProfile? spinRules = null,
        TimeSpan? timeLimit = null,
        SearchBudget? structuralBudget = null,
        long? sourceNextTimestampTicks = null,
        PersistentSearchOptions? persistentSearchOptions = null,
        AuthoritativeSearchLock? authoritativeLock = null,
        long sourceSessionId = 0,
        int minimumLineClearCount = 0)
    {
        Board = board ?? throw new ArgumentNullException(nameof(board));
        ArgumentNullException.ThrowIfNull(nextQueue);
        var queue = nextQueue.ToArray();
        ValidatePiece(currentPiece, nameof(currentPiece));
        foreach (var piece in queue)
        {
            ValidatePiece(piece, nameof(nextQueue), allowNull: false);
        }

        switch (holdKnowledge)
        {
            case DecisionHoldKnowledge.KnownEmpty when heldPiece is not null:
                throw new ArgumentException("Known-empty HOLD cannot contain a piece.", nameof(heldPiece));
            case DecisionHoldKnowledge.KnownPiece when heldPiece is null:
                throw new ArgumentException("Known-piece HOLD requires a piece.", nameof(heldPiece));
            case DecisionHoldKnowledge.Unknown when heldPiece is not null:
                throw new ArgumentException("Unknown HOLD cannot invent a piece.", nameof(heldPiece));
        }

        ValidatePiece(heldPiece, nameof(heldPiece));
        if (maxTotalPieces is < TSpinSearchOptions.MinimumTotalPieces or
            > TSpinSearchOptions.MaximumTotalPieces)
        {
            throw new ArgumentOutOfRangeException(
                nameof(maxTotalPieces),
                maxTotalPieces,
                "T-spin total pieces must be in 1..7 and include the terminal T.");
        }

        if (sourceBoardRevision < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(sourceBoardRevision));
        }

        if (observationInterpretationCount < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(observationInterpretationCount));
        }

        if (minimumLineClearCount is < 0 or > 4)
        {
            throw new ArgumentOutOfRangeException(nameof(minimumLineClearCount));
        }

        if (knownEventAxisColumn is < 0 or >= BoardSnapshot.StandardWidth)
        {
            throw new ArgumentOutOfRangeException(nameof(knownEventAxisColumn));
        }

        if (timeLimit is { } limit && limit <= TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(nameof(timeLimit));
        }

        CurrentPiece = currentPiece;
        _nextQueue = new ReadOnlyCollection<CellKind>(queue);
        HoldKnowledge = holdKnowledge;
        HeldPiece = heldPiece;
        HoldAvailable = holdAvailable;
        MaxTotalPieces = maxTotalPieces;
        SourceBoardRevision = sourceBoardRevision;
        SourceTimestampTicks = sourceTimestampTicks;
        SourceNextTimestampTicks = sourceNextTimestampTicks;
        AuthoritativeLock = authoritativeLock;
        SourceSessionId = sourceSessionId;
        MinimumLineClearCount = minimumLineClearCount;
        ObservationInterpretationCount = observationInterpretationCount;
        KnownEventAxisColumn = knownEventAxisColumn;
        MovementRules = movementRules ?? MovementRuleProfile.TetrioSrsPlus;
        SpinRules = spinRules ?? SpinRuleProfile.TetrioAllMiniPlus;
        PersistentSearchOptions = (persistentSearchOptions ??
            TetrioParity.Search.Planning.PersistentSearchOptions.ForProfile(SearchExecutionProfile.LivePreview)).Validate();
        TimeLimit = timeLimit ?? PersistentSearchOptions.Slice.TimeQuantum;
        StructuralBudget = (structuralBudget ??
            DecisionAnalysisExecutionProfiles.RealtimeStructuralBudget).Validate();
    }

    public BoardSnapshot Board { get; }

    public CellKind? CurrentPiece { get; }

    public IReadOnlyList<CellKind> NextQueue => _nextQueue;

    public DecisionHoldKnowledge HoldKnowledge { get; }

    public CellKind? HeldPiece { get; }

    public bool HoldAvailable { get; }

    public int MaxTotalPieces { get; }

    public int MinimumLineClearCount { get; }

    public long SourceBoardRevision { get; }

    public long SourceTimestampTicks { get; }

    /// <summary>Last NEXT observation applied by the submitter, not a newer input/board timestamp.</summary>
    public long? SourceNextTimestampTicks { get; }

    public AuthoritativeSearchLock? AuthoritativeLock { get; }

    public long SourceSessionId { get; }

    public int ObservationInterpretationCount { get; }

    /// <summary>
    /// Independently known fixed-well axis for an event whose lower band alone
    /// cannot select one. Null stays unknown and is never replaced by a guess.
    /// </summary>
    public int? KnownEventAxisColumn { get; }

    public MovementRuleProfile MovementRules { get; }

    public SpinRuleProfile SpinRules { get; }

    public TimeSpan TimeLimit { get; }

    public SearchBudget StructuralBudget { get; }

    public PersistentSearchOptions PersistentSearchOptions { get; }

    private static void ValidatePiece(
        CellKind? piece,
        string parameterName,
        bool allowNull = true)
    {
        if (piece is null && allowNull)
        {
            return;
        }

        if (piece is CellKind.I or CellKind.J or CellKind.L or CellKind.O or
            CellKind.S or CellKind.T or CellKind.Z)
        {
            return;
        }

        throw new ArgumentException("Expected a playable tetromino or an explicit unknown.", parameterName);
    }
}

/// <summary>One latest-only search publication carried by AnalysisSnapshot.</summary>
public sealed record DecisionAnalysisTelemetry(
    long ContextId,
    DecisionAnalysisState State,
    int MaxTotalPieces,
    long SourceBoardRevision,
    long SourceTimestampTicks,
    int ObservationInterpretationCount,
    GoalDirectedTSpinSearchResult? Result,
    string? Reason,
    TimeSpan Elapsed,
    SearchSessionMetrics? SessionMetrics = null,
    PersistentSearchOptions? ExecutionOptions = null)
{
    public SearchRerootStatus RerootStatus { get; init; } = SearchRerootStatus.None;

    public bool HasRecommendation =>
        State is DecisionAnalysisState.Searching or DecisionAnalysisState.Completed &&
        Result?.RecommendationCandidates.Count > 0;

    public static DecisionAnalysisTelemetry Searching(
        long contextId,
        DecisionAnalysisRequest request) =>
        new(
            contextId,
            DecisionAnalysisState.Searching,
            request.MaxTotalPieces,
            request.SourceBoardRevision,
            request.SourceTimestampTicks,
            request.ObservationInterpretationCount,
            null,
            null,
            TimeSpan.Zero,
            ExecutionOptions: request.PersistentSearchOptions);

    public static DecisionAnalysisTelemetry Unavailable(
        long contextId,
        int maxTotalPieces,
        long sourceBoardRevision,
        long sourceTimestampTicks,
        string reason) =>
        new(
            contextId,
            DecisionAnalysisState.Unavailable,
            maxTotalPieces,
            sourceBoardRevision,
            sourceTimestampTicks,
            0,
            null,
            string.IsNullOrWhiteSpace(reason) ? "探索条件を確定できません。" : reason,
            TimeSpan.Zero);
}
