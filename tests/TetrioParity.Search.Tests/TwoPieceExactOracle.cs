using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Structural;

/// <summary>
/// Independent finite oracle. It never calls TwoPieceExactLayer, SameCurrent,
/// structural/goal search, or the Search reachability adapter/cache.
/// Core movement, spin and lock/collapse rules remain the common authority.
/// </summary>
internal static class TwoPieceExactOracle
{
    internal static IReadOnlyDictionary<string, RankedTerminalPath> Enumerate(
        GoalDirectedSearchRequest request, CancellationToken cancellationToken = default)
    {
        var result = new Dictionary<string, RankedTerminalPath>(StringComparer.Ordinal);
        var graph = new CoreGraph(request);
        var initial = request.InitialBoard.ToBoardSnapshot();
        var simulator = new LockedPlacementSimulator();
        var spin = new TSpinRuleEvaluator();
        var parity = new OrderedParityEvaluator();
        var plans = new PieceFlowAnalyzer().Analyze(request.PieceFlow,
            Math.Min(2, request.SearchOptions.MaxTotalPieces)).Plans.Where(plan => plan.TotalPieceCount == 2);
        foreach (var plan in plans)
        foreach (var setup in graph.Get(initial, plan.Turns[0].Piece, cancellationToken).Locks)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var first = PlaceSetupWithoutClear(initial, setup.Pose);
            if (first is null) continue;
            if (plan.TerminalPrerequisite != PieceFlowTerminalPrerequisite.None &&
                Enum.GetValues<CellKind>().Where(TetrominoGeometry.IsTetromino).Any(kind =>
                    graph.Get(first, kind, cancellationToken).Locks.Count == 0)) continue;
            foreach (var terminal in graph.Get(first, CellKind.T, cancellationToken).Locks)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (terminal.RotationEndEdges.Count == 0) continue;
                var last = simulator.Simulate(first, CellKind.T, GridCells(terminal.Pose));
                if (!last.IsValid || last.AfterBoard is null || last.ClearedRows.Count is < 1 or > 3) continue;
                var routes = new List<OrderedTSpinRoute>();
                foreach (var edge in terminal.RotationEndEdges)
                {
                    var evaluated = spin.Evaluate(new TSpinEvaluationRequest(first, terminal.Pose,
                        true, request.SpinRules, edge.KickEvidence));
                    if (evaluated.IsSpin) routes.Add(new OrderedTSpinRoute(edge, evaluated));
                }
                if (routes.Count == 0) continue;
                var beforeTerminal = SearchBoard.FromBoardSnapshot(first);
                var target = SearchBitboard.Empty;
                foreach (var row in last.ClearedRows)
                for (var column = 0; column < 10; column++) target = target.WithCell(column, row);
                var footprint = Mask(terminal.Pose);
                var needed = target & beforeTerminal.Occupancy;
                var core = new TSpinGoalCore(terminal.Pose, last.ClearedRows, needed, needed,
                    footprint, SearchBitboard.Empty, target | footprint);
                var goal = new TSpinGoal(core, new AutoConstructionEnvelope(0, 10, 0, 40), plan, 0, null);
                var template = new PlacedPieceTemplate(new PieceOccurrence(0, setup.Pose.Piece),
                    setup.Pose.Rotation, setup.Pose.OriginX, setup.Pose.OriginY);
                var construction = new VerifiedOrderedConstruction(OrderedTerminalKind.PlannedGoal, goal,
                    [new OrderedPlacementStep(0, plan.Turns[0].HoldAction, setup.Pose, template),
                     new OrderedPlacementStep(1, plan.Turns[1].HoldAction, terminal.Pose, null)],
                    beforeTerminal, routes.OrderByDescending(route => route.SpinRuleResult.Classification), last);
                var ranked = parity.Evaluate(construction, request.KnownEventAxisColumn);
                if (result.TryGetValue(ranked.GameplayPathKey, out var existing))
                    Require(existing.Rank == ranked.Rank, "Core oracle produced inconsistent duplicate ranks.");
                else result.Add(ranked.GameplayPathKey, ranked);
            }
        }
        return result;
    }

    internal static void VerifyAll(GoalDirectedSearchRequest request, IEnumerable<RankedTerminalPath> paths, int expectedTotalPieces = 2)
    {
        var graph = new CoreGraph(request);
        var simulator = new LockedPlacementSimulator();
        var evaluator = new TSpinRuleEvaluator();
        var direct = new CheckerboardParityAnalyzer();
        var quality = new TerrainQualityClassifier();
        foreach (var path in paths)
        {
            var construction = path.Construction;
            Require(construction.Steps.Count == expectedTotalPieces && path.Rank.TotalPieceCount == expectedTotalPieces,
                "A verified candidate did not contain its exact expected number of locks.");
            var unknownFreshSpawn = VerifyFlow(request.PieceFlow, construction.Steps,
                construction.PlannedGoal.PieceFlowPlan.TerminalPrerequisite);
            var board = request.InitialBoard.ToBoardSnapshot();
            for (var index = 0; index < construction.Steps.Count; index++)
            {
                var step = construction.Steps[index];
                var reachable = graph.Get(board, step.Pose.Piece, CancellationToken.None).Locks
                    .SingleOrDefault(item => SamePose(item.Pose, step.Pose));
                Require(reachable is not null, "A candidate step is not in the independent Core BFS.");
                if (index < construction.Steps.Count - 1)
                {
                    var afterSetup = PlaceSetupWithoutClear(board, step.Pose);
                    Require(afterSetup is not null, "A candidate crossed an intermediate clear.");
                    Require(step.Template is { } template && template.Mask == Mask(step.Pose),
                        "The setup template did not preserve its actual reachable cells.");
                    board = afterSetup!;
                }
                else
                {
                    if (unknownFreshSpawn)
                        foreach (var possible in Enum.GetValues<CellKind>().Where(TetrominoGeometry.IsTetromino))
                            Require(graph.Get(board, possible, CancellationToken.None).Locks.Count > 0,
                                "A possible unknown fresh CURRENT cannot spawn before the terminal HOLD.");
                    var simulated = simulator.Simulate(board, step.Pose.Piece, GridCells(step.Pose));
                    Require(simulated.IsValid && simulated.AfterBoard is not null, "A candidate lock did not simulate.");
                    Require(step.Pose.Piece == CellKind.T && simulated.ClearedRows.Count is >= 1 and <= 3,
                        "The final lock is not an actually clearing T.");
                    Require(construction.BeforeTerminalBoard == SearchBoard.FromBoardSnapshot(board) &&
                        SearchBoard.FromBoardSnapshot(simulated.AfterBoard!) ==
                        SearchBoard.FromBoardSnapshot(construction.Simulation.AfterBoard!) &&
                        simulated.ClearedRows.SequenceEqual(construction.Simulation.ClearedRows),
                        "A candidate changed before/after terrain or its actual clear rows.");
                    var acceptedEdges = reachable!.RotationEndEdges.Where(edge => evaluator.Evaluate(
                        new TSpinEvaluationRequest(board, step.Pose, true, request.SpinRules, edge.KickEvidence)).IsSpin).ToArray();
                    Require(acceptedEdges.Length != 0 && construction.Routes.Count == acceptedEdges.Length &&
                        construction.Routes.All(route => acceptedEdges.Contains(route.FinalRotationEdge)),
                        "A candidate lost or invented final-rotation proofs.");
                    foreach (var route in construction.Routes)
                    {
                        var expected = evaluator.Evaluate(new TSpinEvaluationRequest(board, step.Pose,
                            true, request.SpinRules, route.FinalRotationEdge.KickEvidence));
                        Require(expected.IsSpin && expected.Classification == route.SpinRuleResult.Classification,
                            "A candidate spin classification disagreed with Core.");
                    }
                    if (path.Parity.FrameResolution.Frame is { } frame)
                    {
                        var recounted = direct.Analyze(simulated.AfterBoard!, frame);
                        Require(path.Parity.DirectParity is { } stored &&
                            recounted.Left.Difference == stored.Left.Difference &&
                            recounted.Right.Difference == stored.Right.Difference &&
                            recounted.AxisColumn == stored.AxisColumn && recounted.ReferenceRow == stored.ReferenceRow,
                            "Post-spin parity did not equal an independent direct recount.");
                        if (path.Parity.IsQualityConfirmed)
                            Require(quality.Classify(recounted) == path.Parity.Quality,
                                "Confirmed quality did not derive from recounted post-spin parity.");
                    }
                    board = simulated.AfterBoard!;
                }
            }
        }
    }

    private static bool VerifyFlow(PieceFlowInput flow, IReadOnlyList<OrderedPlacementStep> steps,
        PieceFlowTerminalPrerequisite prerequisite)
    {
        var current = flow.CurrentPiece;
        var held = flow.HeldPiece;
        var knowledge = flow.HoldKnowledge;
        var available = flow.HoldAvailable;
        var next = 0;
        var unknownFreshSpawn = false;
        for (var index = 0; index < steps.Count; index++)
        {
            var step = steps[index];
            if (step.HoldAction == PieceFlowHoldAction.SwapKnownPiece)
            {
                Require(available && knowledge == HoldKnowledge.KnownPiece && held is not null,
                    "A candidate used an unavailable or unknown held piece.");
                (current, held) = (held, current);
            }
            else if (step.HoldAction == PieceFlowHoldAction.StoreCurrentAndTakeNext)
            {
                Require(available && knowledge == HoldKnowledge.KnownEmpty && next < flow.NextQueue.Count,
                    "A candidate invented an empty-HOLD queue suffix.");
                held = current;
                knowledge = HoldKnowledge.KnownPiece;
                current = flow.NextQueue[next++];
            }
            else Require(step.HoldAction == PieceFlowHoldAction.None, "Unknown HOLD action.");
            Require(step.TurnIndex == index && current == step.Pose.Piece, "A candidate reordered the queue.");
            available = true;
            if (index + 1 < steps.Count)
            {
                if (next < flow.NextQueue.Count) current = flow.NextQueue[next++];
                else
                {
                    Require(index == steps.Count - 2 && prerequisite == PieceFlowTerminalPrerequisite.UnknownFreshSpawnThenKnownHeldT &&
                        knowledge == HoldKnowledge.KnownPiece && held == CellKind.T &&
                        steps[^1].HoldAction == PieceFlowHoldAction.SwapKnownPiece && steps[^1].Pose.Piece == CellKind.T,
                        "A candidate invented the next CURRENT.");
                    current = null;
                    unknownFreshSpawn = true;
                }
            }
        }
        return unknownFreshSpawn;
    }

    internal static SearchBitboard Mask(PlacementPoseEvidence pose)
    {
        var mask = SearchBitboard.Empty;
        foreach (var cell in pose.Cells) mask = mask.WithCell(cell.X, cell.Y);
        return mask;
    }

    private static GridPoint[] GridCells(PlacementPoseEvidence pose) =>
        pose.Cells.Select(cell => new GridPoint(cell.X, cell.Y)).ToArray();

    private static BoardSnapshot? PlaceSetupWithoutClear(BoardSnapshot board, PlacementPoseEvidence pose)
    {
        // Core BFS has proved a complete tetromino pose. Inspect all ten cells
        // of every row directly, independently of SearchBoard.HasFullRows.
        foreach (var cell in pose.Cells)
        {
            if (board.IsOccupied(cell.X, cell.Y)) return null;
            board = board.WithCell(cell.X, cell.Y, pose.Piece);
        }
        for (var row = 0; row < board.Height; row++)
        {
            var count = 0;
            for (var column = 0; column < board.Width; column++)
                if (board.IsOccupied(column, row)) count++;
            if (count == board.Width) return null;
        }
        return board;
    }

    private static bool SamePose(PlacementPoseEvidence left, PlacementPoseEvidence right) =>
        left.Piece == right.Piece && left.Rotation == right.Rotation &&
        left.OriginX == right.OriginX && left.OriginY == right.OriginY && Mask(left) == Mask(right);

    private sealed class CoreGraph(GoalDirectedSearchRequest request)
    {
        private readonly ReachableLockEnumerator _enumerator = new();
        private readonly Dictionary<(SearchBoard Board, CellKind Piece), ReachabilityEnumeration> _cache = [];
        internal ReachabilityEnumeration Get(BoardSnapshot board, CellKind piece, CancellationToken token)
        {
            var key = (SearchBoard.FromBoardSnapshot(board), piece);
            if (_cache.TryGetValue(key, out var result)) return result;
            result = _enumerator.Enumerate(board, piece, request.MovementRules, token);
            _cache.Add(key, result);
            return result;
        }
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}
