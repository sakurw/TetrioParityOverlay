using System.Numerics;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Planning;

/// <summary>Positive admission counters, never a negative memo or a scope certificate.</summary>
public sealed record PositiveFrontierMetrics(long Admissions = 0, int CanonicalNodes = 0,
    int RetainedWitnesses = 0, long TranspositionHits = 0, long DuplicateWitnesses = 0,
    long Evictions = 0, long RejectedRecords = 0, long EstimatedResidentBytes = 0);

/// <summary>
/// Internal receipt minted only after the ordered cursor's Core lock enumeration.
/// Placements are an actual no-clear prefix, not arbitrary structural geometry.
/// This receipt does NOT assert that a terminal spin exists.
/// </summary>
internal sealed record CorePrefixFrontier(TSpinGoal Goal, SearchBoard Board, PieceFlowState Flow,
    IReadOnlyList<PlacedPieceTemplate> Placements, BigInteger SurvivingRotations, SearchSessionKey Context);

/// <summary>Root-independent goal conditions, plus the exact remaining turn trace.</summary>
internal readonly record struct PositiveFrontierGoalKey(SearchBitboard Terminal, int Rotation, int X, int Y,
    ulong Rows, SearchBitboard Line, SearchBitboard Occupied, SearchBitboard Empty,
    SearchBitboard Corners, SearchBitboard Core, AutoConstructionEnvelope Envelope,
    string? RotationAlternatives, string Plan, PieceFlowTerminalPrerequisite TerminalPrerequisite)
{
    internal static PositiveFrontierGoalKey Create(TSpinGoal goal) => new(
        goal.TerminalT.Cells.Aggregate(SearchBitboard.Empty, (mask, cell) => mask.WithCell(cell.X, cell.Y)),
        (int)goal.TerminalT.Rotation, goal.TerminalT.OriginX, goal.TerminalT.OriginY,
        goal.TargetClearRows.Aggregate(0UL, (rows, row) => rows | (1UL << row)),
        goal.Core.LineRequiredMask, goal.RequiredOccupied, goal.RequiredEmpty, goal.CornerMask, goal.CoreMask,
        goal.Envelope, goal.Core.FinalRotationAlternatives?.Key, Encode(goal.PieceFlowPlan.Turns), goal.PieceFlowPlan.TerminalPrerequisite);
    internal static string Encode(IEnumerable<PieceTurn> turns) => string.Join(';',
        turns.Select(turn => $"{(int)turn.Piece}:{(int)turn.HoldAction}"));
}

/// <summary>Detached positive prefix rebased after one proven authoritative lock.</summary>
internal sealed record PositiveFrontierSeed(SearchSessionKey Context, TSpinGoal Goal,
    SearchBoard Board, PieceFlowState Flow, IReadOnlyList<PlacedPieceTemplate> Placements,
    BigInteger SurvivingRotations)
{
    internal PositiveFrontierGoalKey GoalKey => PositiveFrontierGoalKey.Create(Goal);
    internal long EstimatedMemoryBytes => 2048L + Placements.Count * 512L +
        (Goal.Core.FinalRotationAlternatives?.EstimatedMemoryBytes ?? 0);
}

internal sealed record PositiveFrontierMatch(SearchRootMatchKind Kind, IReadOnlyList<PositiveFrontierSeed> Seeds);
