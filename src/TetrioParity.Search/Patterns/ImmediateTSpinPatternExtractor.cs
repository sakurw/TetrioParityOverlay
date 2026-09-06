using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;

namespace TetrioParity.Search.Patterns;

/// <summary>Physical proof on the source field; no guessed setup order or fabricated line filler.</summary>
public sealed record ImmediateTSpinProof(SearchBoard Board, VerifiedOrderedConstruction Construction);

public sealed record MinimizedTSpinPattern(TSpinConstructionTemplate Template, ImmediateTSpinProof Proof,
    int RemovedExistingCells, int OriginalOccupiedCells);

public static class ImmediateTSpinPatternExtractor
{
    private static readonly MovementRuleProfile Movement = MovementRuleProfile.TetrioSrsPlus;
    private static readonly SpinRuleProfile Spin = SpinRuleProfile.TetrioAllMiniPlus;
    private static readonly CandidatePose[] Poses = CreatePoses();

    public static IReadOnlyList<ImmediateTSpinProof> Find(SearchBoard board, CancellationToken token = default)
    {
        token.ThrowIfCancellationRequested();
        if (board.HasFullRows) throw new ArgumentException("The source board already contains full rows.");
        // Geometric prefilter only: the labelled spawn-to-lock graph remains authoritative.
        var possible = Poses.Where(item => !board.Occupancy.Intersects(item.Mask) &&
            item.RowMasks.Any(row => (board.GetRowMask(row.Y) | row.Mask) == 1023)).ToArray();
        if (possible.Length == 0) return [];
        var snapshot = board.ToBoardSnapshot();
        var evaluator = new TSpinRuleEvaluator();
        var plausible = possible.Where(item => evaluator.Evaluate(snapshot, item.Pose, true, Spin).IsSpin)
            .Select(item => Key(item.Pose)).ToHashSet();
        if (plausible.Count == 0) return [];
        var result = new List<ImmediateTSpinProof>();
        foreach (var locked in new ReachableLockEnumerator().Enumerate(snapshot, CellKind.T, Movement, token).Locks)
        {
            if (!plausible.Contains(Key(locked.Pose)) || !locked.CanEndWithRotation) continue;
            var simulation = Simulate(snapshot, locked.Pose);
            if (!simulation.IsValid || simulation.ClearedRows.Count is < 1 or > 3) continue;
            var routes = locked.RotationEndEdges.Select(edge => new OrderedTSpinRoute(edge,
                evaluator.Evaluate(snapshot, locked.Pose, true, Spin, edge.KickEvidence)))
                .Where(route => route.SpinRuleResult.IsSpin);
            foreach (var group in routes.GroupBy(route => route.SpinRuleResult.Classification))
                result.Add(BuildProof(board, locked.Pose, group.ToArray(), simulation));
        }
        return result;
    }

    public static MinimizedTSpinPattern Minimize(ImmediateTSpinProof source, CancellationToken token = default)
    {
        var current = source;
        var pose = source.Construction.TerminalPose;
        var clearRows = source.Construction.Simulation.ClearedRows.ToHashSet();
        // Remove distant obstructions together first; retain every real clear-row filler
        // while proving the physical spin. Out-of-mechanism line filler is omitted only
        // by the template normalizer; runtime proves the complete lines again.
        var local = source.Board;
        foreach (var cell in source.Board.GetOccupiedCells())
            if (!clearRows.Contains(cell.Y) && (cell.X < pose.OriginX - 2 || cell.X > pose.OriginX + 4 ||
                cell.Y < pose.OriginY - 2 || cell.Y > pose.OriginY + 4))
                local = local.WithCell(cell.X, cell.Y, false);
        if (local != current.Board && ProveSame(local, source, token) is { } reduced) current = reduced;

        // Deterministic deletion to a fixed point. Each retained non-clear-row cell
        // has been individually tested; this is deletion-minimal, not a claim of a
        // globally smallest topology among every possible multi-cell rewrite.
        bool changed;
        do
        {
            changed = false;
            foreach (var cell in current.Board.GetOccupiedCells()
                .Where(cell => !clearRows.Contains(cell.Y))
                .OrderByDescending(cell => Math.Abs(cell.X - pose.Pivot.X) + Math.Abs(cell.Y - pose.Pivot.Y))
                .ThenByDescending(cell => cell.Y).ThenBy(cell => cell.X).ToArray())
            {
                token.ThrowIfCancellationRequested();
                if (ProveSame(current.Board.WithCell(cell.X, cell.Y, false), source, token) is not { } proof) continue;
                current = proof; changed = true;
            }
        } while (changed);

        // A single fully proved final rotation suffices. Keeping every alternative
        // predecessor would inflate the required local window with unused rows/columns.
        var templates = current.Construction.Routes.Select(route =>
        {
            var proof = BuildProof(current.Board, pose, [route], current.Construction.Simulation);
            return PatternNormalizer.FromVerified(current.Board, proof.Construction, Movement, Spin,
                ConstructionPolicy.StrictRelevant, NonClearSupport(current));
        }).OrderBy(template => template.WindowWidth * template.WindowHeight)
            .ThenBy(template => template.RequiredExistingSupport.OccupiedCount)
            .ThenBy(template => template.WindowHeight).ThenBy(template => template.WindowWidth)
            .ThenBy(template => template.PatternId, StringComparer.Ordinal).ToArray();
        return new(templates[0], current, source.Board.OccupiedCount - current.Board.OccupiedCount,
            source.Board.OccupiedCount);
    }

    public static TSpinConstructionTemplate Normalize(ImmediateTSpinProof proof) =>
        PatternNormalizer.FromVerified(proof.Board, proof.Construction, Movement, Spin, ConstructionPolicy.StrictRelevant,
            NonClearSupport(proof));

    // Retain every deletion-essential non-clear cell, including immobility and
    // kick-test blockers beyond the terminal corners/direct support. It also makes
    // the source-cache identity complete: two sources cannot alias merely because
    // their extra, potentially necessary blockers lay outside the old window.
    private static SearchBitboard NonClearSupport(ImmediateTSpinProof proof)
    {
        var result = SearchBitboard.Empty;
        foreach (var cell in proof.Board.GetOccupiedCells())
            if (!proof.Construction.Simulation.ClearedRows.Contains(cell.Y)) result = result.WithCell(cell.X, cell.Y);
        return result;
    }

    /// <summary>Minimize a ready-T template for comparison with old, non-minimized packs.</summary>
    public static TSpinConstructionTemplate? MinimizeExisting(TSpinConstructionTemplate template, CancellationToken token = default)
    {
        if (template.Placements.Count != 0 || !template.Rules.Equals(PatternRuleSignature.From(Movement, Spin))) return null;
        var anchorY = template.SourceWindowTouchesFloor ? 0 : 1;
        // The old DB stores local conditions, not its original full source board.
        // Reconstruct ONLY for old-template equivalence testing. TFDB source proof
        // never uses fabricated fillers. Try wall and interior placements because
        // a saved pattern may rely on the field boundary for a corner.
        for (var anchorX = 0; anchorX <= 10 - template.WindowWidth; anchorX++)
        {
            token.ThrowIfCancellationRequested();
            if (!PatternNormalizer.TryTransform(template, anchorX, anchorY, false, out var embedding) || embedding is null) continue;
            var board = new SearchBoard(embedding.RequiredExistingSupport);
            foreach (var row in embedding.TargetClearRows)
            for (var x = 0; x < 10; x++)
                if (!embedding.Terminal.Mask.IsOccupied(x, row)) board = board.WithCell(x, row);
            var proof = Find(board, token).FirstOrDefault(candidate =>
                candidate.Construction.TerminalPose.Rotation == embedding.Terminal.Rotation &&
                candidate.Construction.TerminalPose.OriginX == embedding.Terminal.OriginX &&
                candidate.Construction.TerminalPose.OriginY == embedding.Terminal.OriginY &&
                candidate.Construction.BestClassification == template.Classification &&
                candidate.Construction.Simulation.ClearedRows.SequenceEqual(embedding.TargetClearRows));
            if (proof is not null) return Minimize(proof, token).Template;
        }
        return null;
    }

    /// <summary>Shape identity ignores alternative witness lists and their padded window, but not rules, floor, or clear kind.</summary>
    public static string ShapeKey(TSpinConstructionTemplate template)
    {
        var direct = Describe(template);
        var reflected = Describe(PatternNormalizer.ReflectTemplate(template));
        return string.CompareOrdinal(direct, reflected) <= 0 ? direct : reflected;
    }

    private static string Describe(TSpinConstructionTemplate template)
    {
        var x = template.Terminal.OriginX; var y = template.Terminal.OriginY;
        string Cells(SearchBitboard mask) => string.Join(';', mask.GetOccupiedCells()
            .OrderBy(cell => cell.Y).ThenBy(cell => cell.X).Select(cell => $"{cell.X - x},{cell.Y - y}"));
        var placements = string.Join('|', template.Placements.Select(placement =>
            $"{placement.Piece},{placement.Rotation},{placement.OriginX - x},{placement.OriginY - y},{placement.IsParking}")
            .Order(StringComparer.Ordinal));
        return $"{template.Rules.RuleKey}|{template.Policy}|{template.Classification}|{template.Terminal.Rotation}|" +
            $"{template.SourceWindowTouchesFloor}|{string.Join(',', template.ActualClearRows.Select(row => row - y))}|" +
            $"{Cells(template.Terminal.Mask)}|{Cells(template.RequiredExistingSupport)}|{Cells(template.RequiredEmpty)}|" +
            $"{placements}";
    }

    private static ImmediateTSpinProof? ProveSame(SearchBoard board, ImmediateTSpinProof expected, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        var pose = expected.Construction.TerminalPose;
        var snapshot = board.ToBoardSnapshot();
        var evaluator = new TSpinRuleEvaluator();
        if (!evaluator.Evaluate(snapshot, pose, true, Spin).IsSpin) return null;
        var simulation = Simulate(snapshot, pose);
        if (!simulation.IsValid || !simulation.ClearedRows.SequenceEqual(expected.Construction.Simulation.ClearedRows)) return null;
        var locked = new ReachableLockEnumerator().Enumerate(snapshot, CellKind.T, Movement, token).Locks
            .FirstOrDefault(item => Key(item.Pose) == Key(pose));
        if (locked is null) return null;
        var routes = locked.RotationEndEdges.Select(edge => new OrderedTSpinRoute(edge,
            evaluator.Evaluate(snapshot, pose, true, Spin, edge.KickEvidence)))
            .Where(route => route.SpinRuleResult.Classification == expected.Construction.BestClassification).ToArray();
        return routes.Length == 0 ? null : BuildProof(board, pose, routes, simulation);
    }

    private static ImmediateTSpinProof BuildProof(SearchBoard board, PlacementPoseEvidence pose,
        IReadOnlyList<OrderedTSpinRoute> routes, LockedPlacementSimulationResult simulation)
    {
        var terminal = PoseMask(pose);
        var rows = SearchBitboard.Empty;
        foreach (var row in simulation.ClearedRows)
            for (var x = 0; x < 10; x++) rows = rows.WithCell(x, row);
        var corners = SearchBitboard.Empty;
        foreach (var x in new[] { pose.OriginX, pose.OriginX + 2 })
        foreach (var y in new[] { pose.OriginY, pose.OriginY + 2 })
            if (x is >= 0 and < 10 && y is >= 0 and < 40) corners = corners.WithCell(x, y);
        var line = rows & ~terminal;
        var requiredCorners = corners & board.Occupancy;
        var core = new TSpinGoalCore(pose, simulation.ClearedRows, line, line | requiredCorners,
            terminal, requiredCorners, rows | terminal | corners);
        var plan = new PieceFlowPlan([new PieceTurn(0, CellKind.T, PieceFlowHoldAction.None)], 0);
        var goal = new TSpinGoal(core, new AutoConstructionEnvelopeBuilder().Build(board, core, 0), plan, 0, null);
        return new(board, new(OrderedTerminalKind.PlannedGoal, goal,
            [new OrderedPlacementStep(0, PieceFlowHoldAction.None, pose, null)], board, routes, simulation));
    }

    private static LockedPlacementSimulationResult Simulate(BoardSnapshot board, PlacementPoseEvidence pose) =>
        new LockedPlacementSimulator().Simulate(board, CellKind.T,
            pose.Cells.Select(cell => new GridPoint(cell.X, cell.Y)).ToArray());

    private static (RotationState Rotation, int X, int Y) Key(PlacementPoseEvidence pose) =>
        (pose.Rotation, pose.OriginX, pose.OriginY);

    private static SearchBitboard PoseMask(PlacementPoseEvidence pose) => pose.Cells.Aggregate(SearchBitboard.Empty,
        (mask, cell) => mask.WithCell(cell.X, cell.Y));

    private static CandidatePose[] CreatePoses()
    {
        var poses = new List<CandidatePose>();
        foreach (var rotation in Enum.GetValues<RotationState>())
        for (var y = -2; y < 40; y++)
        for (var x = -2; x < 10; x++)
        {
            var cells = TetrominoGeometry.GetAbsoluteCells(CellKind.T, rotation, x, y);
            if (cells.Any(cell => cell.X is < 0 or >= 10 || cell.Y is < 0 or >= 40)) continue;
            var pose = TetrominoGeometry.CreatePose(CellKind.T, rotation, x, y);
            var mask = PoseMask(pose);
            poses.Add(new(pose, mask, cells.Select(cell => cell.Y).Distinct().Order()
                .Select(row => (row, mask.GetRowMask(row))).ToArray()));
        }
        return poses.ToArray();
    }

    private sealed record CandidatePose(PlacementPoseEvidence Pose, SearchBitboard Mask, (int Y, ushort Mask)[] RowMasks);
}
