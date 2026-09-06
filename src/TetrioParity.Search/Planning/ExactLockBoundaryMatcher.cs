using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;

namespace TetrioParity.Search.Planning;

/// <summary>
/// Physical and known-flow boundary shared by terminal and unfinished positive
/// witnesses. Session/revision lineage is checked by the authoritative caller.
/// No reachability or negative search conclusion is inferred by this matcher.
/// </summary>
internal static class ExactLockBoundaryMatcher
{
    private const double MinimumBoundaryConfidence = 0.70;

    internal static bool TryMatch(GoalDirectedSearchRequest previous,
        ConstructionPolicy previousPolicy, AuthoritativeSearchLock boundary,
        GoalDirectedSearchRequest next, ConstructionPolicy nextPolicy,
        out ExactLockTransition transition)
    {
        ArgumentNullException.ThrowIfNull(previous);
        ArgumentNullException.ThrowIfNull(boundary);
        ArgumentNullException.ThrowIfNull(next);
        transition = default;
        if (!IsTrustedBoundary(boundary) ||
            !Enum.IsDefined(previousPolicy) || !Enum.IsDefined(nextPolicy) ||
            previousPolicy != nextPolicy || previous.SearchOptions != next.SearchOptions ||
            previous.Objective != next.Objective ||
            SearchRuleKey.Create(previous.MovementRules, previous.SpinRules) !=
                SearchRuleKey.Create(next.MovementRules, next.SpinRules) ||
            previous.PieceFlow.CurrentPiece is not { } current ||
            next.PieceFlow.CurrentPiece is null ||
            previous.PieceFlow.HoldKnowledge is not (HoldKnowledge.KnownEmpty or HoldKnowledge.KnownPiece) ||
            next.PieceFlow.HoldKnowledge is not (HoldKnowledge.KnownEmpty or HoldKnowledge.KnownPiece) ||
            boundary.BeforeBoard != previous.InitialBoard ||
            boundary.AfterBoard != next.InitialBoard ||
            !TryValidatePhysicalTransition(boundary, out var pose) ||
            boundary.HoldAction is { } suppliedAction && !Enum.IsDefined(suppliedAction))
            return false;

        var state = new PieceFlowState(current, 0, previous.PieceFlow.HeldPiece,
            previous.PieceFlow.HoldKnowledge, previous.PieceFlow.HoldAvailable, 0);
        var found = false;
        var matched = default(ExactLockTransition);
        foreach (var action in PieceFlowTransitions.Expand(state, previous.PieceFlow.NextQueue).Actions)
        {
            if (boundary.HoldAction is { } explicitAction && action.HoldAction != explicitAction ||
                action.Piece != boundary.Piece ||
                !PieceFlowTransitions.TryAdvanceAfterLock(state, action, previous.PieceFlow.NextQueue, out var after) ||
                !MatchesNextFlow(after, previous.PieceFlow.NextQueue, next.PieceFlow))
                continue;
            // Equal CURRENT/HOLD pieces can leave two indistinguishable actions.
            // Only an explicit action or unique complete flow proves the boundary.
            if (found) return false;
            found = true;
            matched = new(action.HoldAction, after, new(boundary.Piece, action.HoldAction,
                boundary.PlacedCells, pose.Rotation, pose.OriginX, pose.OriginY));
        }
        if (found) transition = matched;
        return found;
    }

    private static bool IsTrustedBoundary(AuthoritativeSearchLock boundary) =>
        boundary.IsAuthoritative && boundary.HiddenCellsKnown &&
        boundary.ClearedRowCount == 0 && boundary.GarbageRowsAdded == 0 &&
        boundary.PlacementCount == 1 && TetrominoGeometry.IsTetromino(boundary.Piece) &&
        boundary.PlacedCells.OccupiedCount == 4 &&
        (boundary.Confidence is not { } confidence ||
         double.IsFinite(confidence) && confidence is >= MinimumBoundaryConfidence and <= 1);

    private static bool TryValidatePhysicalTransition(AuthoritativeSearchLock boundary,
        out PlacementPoseEvidence pose)
    {
        pose = null!;
        if (boundary.BeforeBoard.Occupancy.Intersects(boundary.PlacedCells)) return false;
        var expectedAfter = new SearchBoard(boundary.BeforeBoard.Occupancy | boundary.PlacedCells);
        if (expectedAfter != boundary.AfterBoard || expectedAfter.HasFullRows) return false;
        if (boundary.Pose is { } supplied)
        {
            if (supplied.Piece != boundary.Piece || !Enum.IsDefined(supplied.Rotation) ||
                !TryCreateMask(supplied, out var cells) || cells != boundary.PlacedCells ||
                !TetrominoGeometry.GetAbsoluteCells(supplied.Piece, supplied.Rotation,
                    supplied.OriginX, supplied.OriginY).ToHashSet().SetEquals(supplied.Cells))
                return false;
            pose = supplied;
            return true;
        }
        var points = boundary.PlacedCells.GetOccupiedCells()
            .Select(static cell => new GameplayGridPoint(cell.X, cell.Y)).ToArray();
        if (!TetrominoGeometry.TryResolvePose(boundary.Piece, points,
                EvidenceConfidence.GeometryDerived, out var resolved) || resolved is null) return false;
        pose = resolved;
        return true;
    }

    private static bool MatchesNextFlow(PieceFlowState expected,
        IReadOnlyList<CellKind> originalQueue, PieceFlowInput actual)
    {
        if (actual.CurrentPiece != expected.Current || actual.HeldPiece != expected.HeldPiece ||
            actual.HoldKnowledge != expected.HoldKnowledge || actual.HoldAvailable != expected.HoldAvailable ||
            expected.NextIndex < 0 || expected.NextIndex > originalQueue.Count)
            return false;
        var remainingKnown = originalQueue.Count - expected.NextIndex;
        if (actual.NextQueue.Count < remainingKnown) return false;
        for (var index = 0; index < remainingKnown; index++)
            if (actual.NextQueue[index] != originalQueue[expected.NextIndex + index]) return false;
        // Only a newly observed suffix after the COMPLETE old prefix is allowed.
        // KnownEventAxisColumn is not physical state; the new root re-ranks parity.
        return true;
    }

    internal static bool TryCreateMask(PlacementPoseEvidence pose, out SearchBitboard mask)
    {
        mask = SearchBitboard.Empty;
        if (pose.Cells.Count != 4 || pose.Cells.Distinct().Count() != 4) return false;
        foreach (var cell in pose.Cells)
        {
            if ((uint)cell.X >= SearchBitboard.Width || (uint)cell.Y >= SearchBitboard.Height)
            { mask = default; return false; }
            mask = mask.WithCell(cell.X, cell.Y);
        }
        return mask.OccupiedCount == 4;
    }
}

/// <summary>
/// AfterFlow uses the previous request's immutable NEXT index and consumes one
/// lock. Move retains supplied pose labels, or uses a geometry-derived label
/// when none was supplied; cell identity is always exact.
/// </summary>
internal readonly record struct ExactLockTransition(PieceFlowHoldAction HoldAction,
    PieceFlowState AfterFlow, VerifiedMoveKey Move);
