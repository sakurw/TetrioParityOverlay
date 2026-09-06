using TetrioParity.Core.Domain;

namespace TetrioParity.Search.PieceFlow;

public enum HoldKnowledge
{
    KnownEmpty,
    KnownPiece,
    Unknown,
}

public enum PieceFlowHoldAction
{
    None,
    SwapKnownPiece,
    StoreCurrentAndTakeNext,
}

/// <summary>An additional board proof required before the final known T lock.</summary>
public enum PieceFlowTerminalPrerequisite
{
    None,
    // No unknown piece is placed: a fresh unseen CURRENT must be able to
    // spawn, then one immediate HOLD retrieves an already known held T.
    UnknownFreshSpawnThenKnownHeldT,
}

public enum PieceFlowCompleteness
{
    Complete,
    UnknownCurrentPiece,
    UnknownHold,
    UnknownQueueSuffix,
}

public enum PieceFlowAnalysisStatus
{
    Complete,
    NoReachableTargetT,
    Incomplete,
}

/// <summary>Known CURRENT/NEXT/HOLD state at the start of a turn.</summary>
public sealed class PieceFlowInput
{
    private readonly IReadOnlyList<CellKind> _nextQueue;

    public PieceFlowInput(
        CellKind? currentPiece,
        IEnumerable<CellKind> nextQueue,
        HoldKnowledge holdKnowledge = HoldKnowledge.KnownEmpty,
        CellKind? heldPiece = null,
        bool holdAvailable = true)
    {
        ArgumentNullException.ThrowIfNull(nextQueue);
        if (currentPiece is { } current)
        {
            PieceFlowPieces.Validate(current, nameof(currentPiece));
        }

        var queue = nextQueue.ToArray();
        foreach (var piece in queue)
        {
            PieceFlowPieces.Validate(piece, nameof(nextQueue));
        }

        switch (holdKnowledge)
        {
            case HoldKnowledge.KnownEmpty when heldPiece is not null:
                throw new ArgumentException("Known-empty HOLD cannot contain a piece.", nameof(heldPiece));
            case HoldKnowledge.KnownPiece when heldPiece is null:
                throw new ArgumentException("Known-piece HOLD requires a piece.", nameof(heldPiece));
            case HoldKnowledge.Unknown when heldPiece is not null:
                throw new ArgumentException("Unknown HOLD must not invent a held piece.", nameof(heldPiece));
        }

        if (heldPiece is { } held)
        {
            PieceFlowPieces.Validate(held, nameof(heldPiece));
        }

        CurrentPiece = currentPiece;
        _nextQueue = Array.AsReadOnly(queue);
        HoldKnowledge = holdKnowledge;
        HeldPiece = heldPiece;
        HoldAvailable = holdAvailable;
    }

    public CellKind? CurrentPiece { get; }

    public IReadOnlyList<CellKind> NextQueue => _nextQueue;

    public HoldKnowledge HoldKnowledge { get; }

    public CellKind? HeldPiece { get; }

    public bool HoldAvailable { get; }
}

public readonly record struct PieceFlowState(
    CellKind Current,
    int NextIndex,
    CellKind? HeldPiece,
    HoldKnowledge HoldKnowledge,
    bool HoldAvailable,
    int LockedPieceCount);

public readonly record struct PieceTurn(
    int TurnIndex,
    CellKind Piece,
    PieceFlowHoldAction HoldAction)
{
    public bool UsesHold => HoldAction != PieceFlowHoldAction.None;
}

public sealed class PieceFlowPlan
{
    private readonly IReadOnlyList<PieceTurn> _turns;

    public PieceFlowPlan(IEnumerable<PieceTurn> turns, int terminalTurnIndex,
        PieceFlowTerminalPrerequisite terminalPrerequisite = PieceFlowTerminalPrerequisite.None)
    {
        ArgumentNullException.ThrowIfNull(turns);
        var copy = turns.ToArray();
        if (copy.Length == 0)
        {
            throw new ArgumentException("A piece-flow plan requires at least one turn.", nameof(turns));
        }

        if (terminalTurnIndex < 0 || terminalTurnIndex >= copy.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(terminalTurnIndex));
        }

        if (copy[terminalTurnIndex].Piece != CellKind.T)
        {
            throw new ArgumentException("The terminal turn must place T.", nameof(terminalTurnIndex));
        }

        if (!Enum.IsDefined(terminalPrerequisite))
            throw new ArgumentOutOfRangeException(nameof(terminalPrerequisite));
        if (terminalPrerequisite == PieceFlowTerminalPrerequisite.UnknownFreshSpawnThenKnownHeldT &&
            (terminalTurnIndex < 1 || terminalTurnIndex != copy.Length - 1 ||
             copy[terminalTurnIndex].HoldAction != PieceFlowHoldAction.SwapKnownPiece))
            throw new ArgumentException(
                "An unknown fresh spawn can only precede a final known-held T swap after a known setup lock.",
                nameof(terminalPrerequisite));

        _turns = Array.AsReadOnly(copy);
        TerminalTurnIndex = terminalTurnIndex;
        TerminalPrerequisite = terminalPrerequisite;
    }

    public IReadOnlyList<PieceTurn> Turns => _turns;

    /// <summary>Zero-based index into <see cref="Turns"/>.</summary>
    public int TerminalTurnIndex { get; }

    public int TotalPieceCount => _turns.Count;

    public int HoldUseCount => _turns.Count(static turn => turn.UsesHold);

    public PieceFlowTerminalPrerequisite TerminalPrerequisite { get; }

    // Every LOCKED kind remains known. Conditional fresh-spawn safety is a
    // separate prerequisite; whole-flow coverage belongs to PieceFlowAnalysis.
    public PieceFlowCompleteness Completeness => PieceFlowCompleteness.Complete;
}

public sealed class PieceFlowAnalysis
{
    private readonly IReadOnlyList<PieceFlowPlan> _plans;
    private readonly IReadOnlyList<PieceFlowCompleteness> _incompleteReasons;

    public PieceFlowAnalysis(
        IEnumerable<PieceFlowPlan> plans,
        PieceFlowAnalysisStatus status,
        IEnumerable<PieceFlowCompleteness>? incompleteReasons = null)
    {
        ArgumentNullException.ThrowIfNull(plans);
        var planCopy = plans.ToArray();
        var reasonCopy = (incompleteReasons ?? [])
            .Where(static reason => reason != PieceFlowCompleteness.Complete)
            .Distinct()
            .Order()
            .ToArray();

        if (status == PieceFlowAnalysisStatus.Incomplete && reasonCopy.Length == 0)
        {
            throw new ArgumentException("Incomplete analysis requires at least one reason.", nameof(incompleteReasons));
        }

        if (status != PieceFlowAnalysisStatus.Incomplete && reasonCopy.Length != 0)
        {
            throw new ArgumentException("Complete outcomes cannot contain incomplete reasons.", nameof(incompleteReasons));
        }

        if (status == PieceFlowAnalysisStatus.NoReachableTargetT && planCopy.Length != 0)
        {
            throw new ArgumentException("NoReachableTargetT cannot contain a terminal plan.", nameof(plans));
        }

        _plans = Array.AsReadOnly(planCopy);
        _incompleteReasons = Array.AsReadOnly(reasonCopy);
        Status = status;
    }

    public IReadOnlyList<PieceFlowPlan> Plans => _plans;

    public PieceFlowAnalysisStatus Status { get; }

    public IReadOnlyList<PieceFlowCompleteness> IncompleteReasons => _incompleteReasons;

    public bool HasReachableTargetT => _plans.Count != 0;
}

internal static class PieceFlowPieces
{
    public static void Validate(CellKind piece, string parameterName)
    {
        if (piece is CellKind.I or CellKind.J or CellKind.L or CellKind.O or
            CellKind.S or CellKind.T or CellKind.Z)
        {
            return;
        }

        throw new ArgumentException($"{piece} is not a playable tetromino.", parameterName);
    }
}
