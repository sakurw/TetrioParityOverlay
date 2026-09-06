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

    public PieceMultiset Without(PieceMultiset subset)
    {
        for (var slot = 0; slot < 7; slot++)
            if (((Packed >> (4 * slot)) & 15) < ((subset.Packed >> (4 * slot)) & 15))
                throw new ArgumentException("Parking pieces must be a subset of the actual setup multiset.", nameof(subset));
        return new(Packed - subset.Packed);
    }

    public IEnumerable<PieceMultiset> Subsets(int count)
    {
        if (count is < 0 or > 2) throw new ArgumentOutOfRangeException(nameof(count));
        if (count == 0) { yield return default; yield break; }
        for (var first = 0; first < 7; first++)
        {
            if (((Packed >> (4 * first)) & 15) == 0) continue;
            var one = 1UL << (4 * first);
            if (count == 1) { yield return new(one); continue; }
            for (var second = first; second < 7; second++)
                if (((Packed >> (4 * second)) & 15) >= (first == second ? 2UL : 1UL))
                    yield return new(one + (1UL << (4 * second)));
        }
    }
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

public sealed record GoalPlanBinding(TSpinGoalGeometry Geometry, IReadOnlyList<PieceFlowPlan> CompatiblePlans,
    PieceMultiset ParkingPieces = default)
{
    public PieceFlowPlan StructuralPlan(PieceFlowPlan fullPlan)
    {
        if (PieceMultiset.FromPlan(fullPlan).Without(ParkingPieces) != Geometry.SetupPieceMultiset)
            throw new ArgumentException("Binding must preserve structural plus parking pieces.", nameof(fullPlan));
        return CreateStructuralPlan(fullPlan, ParkingPieces);
    }

    public TSpinGoal StructuralGoal(PieceFlowPlan fullPlan) => Geometry.Bind(StructuralPlan(fullPlan));

    public TSpinGoal FullGoal(PieceFlowPlan fullPlan)
    {
        _ = StructuralPlan(fullPlan);
        return new(Geometry.Core, Geometry.Envelope, fullPlan, Geometry.MinLineFillPieces, Geometry.LowerBandAxisColumn);
    }

    // This compressed plan is a geometry multiset carrier ONLY. Its hold actions
    // are not evidence of actual flow; ordered verification always uses fullPlan.
    public static PieceFlowPlan CreateStructuralPlan(PieceFlowPlan fullPlan, PieceMultiset parking)
    {
        _ = PieceMultiset.FromPlan(fullPlan).Without(parking);
        if (parking.Count == 0) return fullPlan;
        var remaining = parking;
        var turns = new List<PieceTurn>();
        foreach (var turn in fullPlan.Turns.Take(fullPlan.TotalPieceCount - 1))
        {
            if (remaining.Get(turn.Piece) > 0) remaining = remaining.Without(PieceMultiset.From([turn.Piece]));
            else turns.Add(new(turns.Count, turn.Piece, PieceFlowHoldAction.None));
        }
        turns.Add(new(turns.Count, CellKind.T, PieceFlowHoldAction.None));
        return new(turns, turns.Count - 1);
    }
}

public readonly record struct TerminalPoseKey(RotationState Rotation, int OriginX, int OriginY)
{
    public static TerminalPoseKey From(PlacementPoseEvidence pose) => new(pose.Rotation, pose.OriginX, pose.OriginY);
}

/// <summary>All structure-affecting values are compared, never just a hash or row count.</summary>
public readonly record struct StructuralProblemKey(SearchBoard InitialBoard, TerminalPoseKey TerminalT,
    ulong TargetRows, SearchBitboard LineRequired, SearchBitboard RequiredOccupied,
    SearchBitboard RequiredEmpty, SearchBitboard CornerMask, SearchBitboard CoreMask,
    PieceMultiset SetupPieces, AutoConstructionEnvelope Envelope, int MinLineFillPieces,
    int? LowerBandAxisColumn, ConstructionPolicy ConstructionPolicy, bool RequireConstructionRelevance = true,
    string? RotationAlternatives = null)
{
    public static StructuralProblemKey Create(SearchBoard board, TSpinGoalGeometry geometry,
        ConstructionPolicy policy = ConstructionPolicy.StrictRelevant, bool requireConstructionRelevance = true) => new(board,
        TerminalPoseKey.From(geometry.Core.TerminalT), Rows(geometry.Core.TargetClearRows),
        geometry.Core.LineRequiredMask, geometry.Core.RequiredOccupied, geometry.Core.RequiredEmpty,
        geometry.Core.CornerMask, geometry.Core.CoreMask, geometry.SetupPieceMultiset, geometry.Envelope,
        geometry.MinLineFillPieces, geometry.LowerBandAxisColumn, policy, requireConstructionRelevance,
        geometry.Core.FinalRotationAlternatives?.Key);
    internal static ulong Rows(IEnumerable<int> rows) => rows.Aggregate(0UL, (mask, row) => mask | (1UL << row));
}

public sealed record LineFillProblem(SearchBoard InitialBoard, PlacementPoseEvidence TerminalT,
    IReadOnlyList<int> TargetRows, SearchBitboard LineRequiredMask, SearchBitboard TerminalRequiredEmpty,
    PieceMultiset SetupPieces, AutoConstructionEnvelope Envelope);

public sealed record RoofAlternative(SearchBitboard CornerRequirement, SearchBitboard RequiredOccupied,
    SearchBitboard RequiredEmpty, SpinRuleProfile SpinRules);

internal readonly record struct LineFillProblemKey(SearchBoard Board, TerminalPoseKey Terminal,
    ulong TargetRows, SearchBitboard Required, SearchBitboard Empty, PieceMultiset Pieces,
    AutoConstructionEnvelope Envelope, int MinLineFill, int? LowerAxis, string? RotationAlternatives)
{
    public static LineFillProblemKey Create(SearchBoard board, TSpinGoalGeometry geometry) => new(board,
        TerminalPoseKey.From(geometry.Core.TerminalT), StructuralProblemKey.Rows(geometry.Core.TargetClearRows),
        geometry.Core.LineRequiredMask, geometry.Core.RequiredEmpty, geometry.SetupPieceMultiset,
        geometry.Envelope, geometry.MinLineFillPieces, geometry.LowerBandAxisColumn,
        geometry.Core.FinalRotationAlternatives?.Key);
}
