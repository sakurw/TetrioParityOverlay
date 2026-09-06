using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Patterns;

/// <summary>Shared pattern-to-goal boundary for finite production input and runtime embeddings.
/// Stored/source witnesses do not grant authority: ordered Core verification follows.</summary>
internal sealed class PatternGoalBuilder
{
    private readonly CachedPieceSpecificLineFillLowerBound _bounds = new();
    private readonly FinalRotationAlternativeCatalog _rotations = new();
    internal long EstimatedMemoryBytes => _bounds.EstimatedMemoryBytes + _rotations.EstimatedMemoryBytes;

    internal TSpinGoal? TryBuild(SearchBoard initial, PlacementPoseEvidence terminal,
        IReadOnlyList<int> clearRows, SearchBitboard requiredEmpty,
        IReadOnlyList<PlacedPieceTemplate> structural, PieceFlowPlan plan,
        MovementRuleProfile movement, bool requireRelevance, CancellationToken token, out string reason)
    {
        token.ThrowIfCancellationRequested();
        reason = "PatternMaskConflict";
        var footprint = SearchBitboard.Empty;
        foreach (var cell in terminal.Cells) footprint = footprint.WithCell(cell.X, cell.Y);
        requiredEmpty |= footprint;
        var structuralBoard = initial;
        foreach (var placement in structural)
        {
            if (structuralBoard.Occupancy.Intersects(placement.Mask | requiredEmpty)) return null;
            structuralBoard = new(structuralBoard.Occupancy | placement.Mask);
        }
        if (structuralBoard.Occupancy.Intersects(requiredEmpty)) return null;
        if (structuralBoard.HasFullRows) { reason = "IntermediateClear"; return null; }
        var rows = SearchBitboard.Empty;
        foreach (var row in clearRows)
            for (var x = 0; x < 10; x++) rows = rows.WithCell(x, row);
        var corners = SearchBitboard.Empty;
        foreach (var x in new[] { terminal.OriginX, terminal.OriginX + 2 })
        foreach (var y in new[] { terminal.OriginY, terminal.OriginY + 2 })
            if ((uint)x < 10 && (uint)y < 40) corners = corners.WithCell(x, y);
        var line = rows & ~footprint;
        if (!structuralBoard.Occupancy.ContainsAll(line)) { reason = "MissingClearCells"; return null; }
        var requiredCorners = corners & structuralBoard.Occupancy;
        var rotations = _rotations.Get(terminal, movement);
        if (rotations.SurvivingBits(structuralBoard.Occupancy, rotations.AllBits).IsZero)
        { reason = "DeadFinalRotations"; return null; }
        var core = new TSpinGoalCore(terminal, clearRows, line, line | requiredCorners,
            requiredEmpty, requiredCorners, rows | footprint | corners, rotations);
        var lower = new FixedWellLowerBandValidator().Validate(initial, clearRows[0]);
        if (!lower.IsValid) { reason = "OutsideLowerBandScope"; return null; }
        var bound = _bounds.CalculateBounded(initial, line, requiredEmpty,
            structural.Select(placement => placement.Piece).ToArray(), 4096, token);
        if (bound.Status == PieceSpecificLineFillLowerBoundStatus.ProvenImpossible)
        { reason = "LineSignatureImpossible"; return null; }
        var minimum = bound.MinimumPieces ?? ((line & ~initial.Occupancy).OccupiedCount + 3) / 4;
        if (minimum > structural.Count) { reason = "LineCapacityImpossible"; return null; }
        var envelope = new AutoConstructionEnvelopeBuilder().Build(initial, core, structural.Count);
        var goal = new TSpinGoal(core, envelope, plan, minimum, lower.AxisColumn);
        if (structural.Any(placement => placement.Cells.Any(cell => !envelope.Contains(cell.X, cell.Y))))
        { reason = "OutsideEnvelope"; return null; }
        var relevance = new ConstructionRelevanceValidator(requireRelevance).Validate(initial, goal, structural);
        if (!relevance.IsValid) { reason = relevance.Status.ToString(); return null; }
        reason = "GoalReadyForExactVerification";
        return goal;
    }
}
