using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Goals;

/// <summary>Exact seven-kind multiset, independent of NEXT order and occurrence identities.</summary>
public readonly record struct PieceMultiset(ulong Packed)
{
    public int Count
    {
        get
        {
            var count = 0;
            for (var slot = 0; slot < 7; slot++) count += (int)((Packed >> (4 * slot)) & 15);
            return count;
        }
    }
    public int Get(CellKind piece) => (int)((Packed >> (4 * StructuralPlacementHelpers.PieceSlot(piece))) & 15);
    public static PieceMultiset From(IEnumerable<CellKind> pieces)
    {
        ulong packed = 0;
        var count = 0;
        foreach (var piece in pieces)
        {
            if (++count > 6) throw new ArgumentOutOfRangeException(nameof(pieces));
            packed += 1UL << (4 * StructuralPlacementHelpers.PieceSlot(piece));
        }
        return new(packed);
    }
    public static PieceMultiset FromPlan(PieceFlowPlan plan) =>
        From(plan.Turns.Take(plan.TotalPieceCount - 1).Select(turn => turn.Piece));
}

public sealed record TSpinGoalGeometry(TSpinGoalCore Core, AutoConstructionEnvelope Envelope,
    PieceMultiset SetupPieceMultiset, int MinLineFillPieces, int? LowerBandAxisColumn)
{
    public TSpinGoal Bind(PieceFlowPlan plan)
    {
        if (PieceMultiset.FromPlan(plan) != SetupPieceMultiset)
            throw new ArgumentException("A plan binding must preserve the complete setup multiset.", nameof(plan));
        return new(Core, Envelope, plan, MinLineFillPieces, LowerBandAxisColumn);
    }
}

public sealed record GoalPlanBinding(TSpinGoalGeometry Geometry, IReadOnlyList<PieceFlowPlan> CompatiblePlans);

public readonly record struct TerminalPoseKey(RotationState Rotation, int OriginX, int OriginY)
{
    public static TerminalPoseKey From(PlacementPoseEvidence pose) => new(pose.Rotation, pose.OriginX, pose.OriginY);
}

/// <summary>All structure-affecting values are compared, never just a hash or row count.</summary>
public readonly record struct StructuralProblemKey(SearchBoard InitialBoard, TerminalPoseKey TerminalT,
    ulong TargetRows, SearchBitboard LineRequired, SearchBitboard RequiredOccupied,
    SearchBitboard RequiredEmpty, SearchBitboard CornerMask, SearchBitboard CoreMask,
    PieceMultiset SetupPieces, AutoConstructionEnvelope Envelope, int MinLineFillPieces,
    int? LowerBandAxisColumn, ConstructionPolicy ConstructionPolicy)
{
    public static StructuralProblemKey Create(SearchBoard board, TSpinGoalGeometry geometry,
        ConstructionPolicy policy = ConstructionPolicy.StrictRelevant) => new(board,
        TerminalPoseKey.From(geometry.Core.TerminalT), Rows(geometry.Core.TargetClearRows),
        geometry.Core.LineRequiredMask, geometry.Core.RequiredOccupied, geometry.Core.RequiredEmpty,
        geometry.Core.CornerMask, geometry.Core.CoreMask, geometry.SetupPieceMultiset, geometry.Envelope,
        geometry.MinLineFillPieces, geometry.LowerBandAxisColumn, policy);
    internal static ulong Rows(IEnumerable<int> rows) => rows.Aggregate(0UL, (mask, row) => mask | (1UL << row));
}

public sealed record LineFillProblem(SearchBoard InitialBoard, PlacementPoseEvidence TerminalT,
    IReadOnlyList<int> TargetRows, SearchBitboard LineRequiredMask, SearchBitboard TerminalRequiredEmpty,
    PieceMultiset SetupPieces, AutoConstructionEnvelope Envelope);

public sealed record RoofAlternative(SearchBitboard CornerRequirement, SearchBitboard RequiredOccupied,
    SearchBitboard RequiredEmpty, SpinRuleProfile SpinRules);

internal readonly record struct LineFillProblemKey(SearchBoard Board, TerminalPoseKey Terminal,
    ulong TargetRows, SearchBitboard Required, SearchBitboard Empty, PieceMultiset Pieces,
    AutoConstructionEnvelope Envelope, int MinLineFill, int? LowerAxis)
{
    public static LineFillProblemKey Create(SearchBoard board, TSpinGoalGeometry geometry) => new(board,
        TerminalPoseKey.From(geometry.Core.TerminalT), StructuralProblemKey.Rows(geometry.Core.TargetClearRows),
        geometry.Core.LineRequiredMask, geometry.Core.RequiredEmpty, geometry.SetupPieceMultiset,
        geometry.Envelope, geometry.MinLineFillPieces, geometry.LowerBandAxisColumn);
}
