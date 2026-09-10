using System.Numerics;
using TetrioParity.Core.Domain;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Planning;

/// <summary>
/// Bounded positive DAG index for Core-confirmed unfinished ordered prefixes.
/// Full endpoint board/flow/remaining goal/rotation state shares one canonical
/// node; different ordered witnesses remain edges into that node. FIFO eviction
/// forgets only positive work. A successor starts from retained positive seeds,
/// never imports old root negatives, exhausted branches, or beam exclusions.
/// Root queue/rules/scope/policy are invariant for the lifetime of this index.
/// </summary>
internal sealed class PositiveFrontierDag : IDisposable
{
    private readonly GoalDirectedSearchRequest _request;
    private readonly ConstructionPolicy _policy;
    private readonly int _capacity;
    private readonly SearchSessionKey _receiptContext;
    private readonly Dictionary<StateKey, Dictionary<string, CorePrefixFrontier>> _nodes = [];
    private readonly Queue<(StateKey State, string Witness)> _admission = [];
    private long _admissions, _hits, _duplicates, _evictions, _rejects;
    private bool _disposed;

    internal PositiveFrontierDag(GoalDirectedSearchRequest request, ConstructionPolicy policy, int capacity)
    {
        if (capacity is < 0 or > 65_536) throw new ArgumentOutOfRangeException(nameof(capacity));
        _request = request;
        _policy = policy;
        _capacity = capacity;
        _receiptContext = SearchSessionKey.Create(request);
    }
    internal long EstimatedMemoryBytes => _disposed ? 0 : 2048L + _nodes.Sum(node => 2048L +
        (node.Key.Goal.RotationAlternatives?.Length ?? 0) * 2L + node.Value.Sum(pair =>
            2048L + pair.Key.Length * 2L + pair.Value.Placements.Count * 512L +
            (pair.Value.Goal.Core.FinalRotationAlternatives?.EstimatedMemoryBytes ?? 0))) + _admission.Count * 512L;
    internal PositiveFrontierMetrics Metrics => new(_admissions, _nodes.Count, _admission.Count,
        _hits, _duplicates, _evictions, _rejects, EstimatedMemoryBytes);

    internal void Record(CorePrefixFrontier frontier)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_capacity == 0) return;
        // A one-lock prefix would save no future work after the real first lock.
        if (frontier.Placements.Count < 2) return;
        if (frontier.Context != _receiptContext || _request.PieceFlow.CurrentPiece is null ||
            (_request.PieceFlow.HoldAvailable && _request.PieceFlow.HoldKnowledge == HoldKnowledge.Unknown) ||
            !TryValidateTrace(_request, frontier.Goal, frontier.Placements, out var board, out var flow) ||
            board != frontier.Board || flow != frontier.Flow || frontier.SurvivingRotations.Sign <= 0)
        { _rejects++; return; }
        var alternatives = frontier.Goal.Core.FinalRotationAlternatives;
        if (alternatives is null || alternatives.SurvivingBits(board.Occupancy, alternatives.AllBits,
            finalBoard: frontier.Placements.Count == frontier.Goal.SetupPieceCount) != frontier.SurvivingRotations)
        { _rejects++; return; }
        var remainingPlan = PositiveFrontierGoalKey.Encode(frontier.Goal.PieceFlowPlan.Turns.Skip(frontier.Placements.Count));
        // Consumed HOLD/order belongs to the incoming witness, not the future
        // state. Equal full endpoint flow and remaining turn trace may share
        // one node even when different equal-piece HOLD histories reached it.
        var goal = PositiveFrontierGoalKey.Create(frontier.Goal) with { Plan = remainingPlan };
        var key = new StateKey(board, flow, frontier.Goal.PieceFlowPlan.TotalPieceCount - frontier.Placements.Count,
            goal, remainingPlan,
            frontier.SurvivingRotations);
        var witness = string.Join(';', frontier.Placements.Select((piece, index) =>
            $"{(int)piece.Piece}:{(int)piece.Rotation}:{piece.OriginX}:{piece.OriginY}:" +
            $"{(int)frontier.Goal.PieceFlowPlan.Turns[index].HoldAction}"));
        if (_nodes.TryGetValue(key, out var known))
        {
            if (known.ContainsKey(witness)) { _duplicates++; return; }
            _hits++;
        }
        while (_admission.Count >= _capacity)
        {
            var oldest = _admission.Dequeue();
            var retained = _nodes[oldest.State];
            retained.Remove(oldest.Witness);
            if (retained.Count == 0) _nodes.Remove(oldest.State);
            _evictions++;
        }
        if (!_nodes.TryGetValue(key, out known)) _nodes.Add(key, known = new(StringComparer.Ordinal));
        var copy = frontier with { Placements = Array.AsReadOnly(frontier.Placements.ToArray()) };
        known.Add(witness, copy);
        _admission.Enqueue((key, witness));
        _admissions++;
    }

    internal PositiveFrontierMatch? TryMatch(AuthoritativeSearchLock boundary, GoalDirectedSearchRequest next,
        ConstructionPolicy nextPolicy)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!ExactLockBoundaryMatcher.TryMatch(_request, _policy, boundary, next, nextPolicy, out var transition)) return null;
        var context = SearchSessionKey.Create(next, nextPolicy);
        var seeds = new List<PositiveFrontierSeed>();
        var goals = new Dictionary<PositiveFrontierGoalKey, TSpinGoal>();
        var nextPlans = new PieceFlowAnalyzer().Analyze(next.PieceFlow, next.SearchOptions.MaxTotalPieces).Plans;
        var hasDirectPose = false;
        foreach (var entry in _admission)
        {
            var receipt = _nodes[entry.State][entry.Witness];
            var first = receipt.Placements[0];
            if (first.Piece != boundary.Piece || first.Mask != boundary.PlacedCells ||
                receipt.Goal.PieceFlowPlan.Turns[0].HoldAction != transition.HoldAction) continue;
            var originalGoalKey = PositiveFrontierGoalKey.Create(receipt.Goal);
            if (!goals.TryGetValue(originalGoalKey, out var rebound))
            {
                var turns = receipt.Goal.PieceFlowPlan.Turns.Skip(1)
                    .Select((turn, index) => new PieceTurn(index, turn.Piece, turn.HoldAction)).ToArray();
                var plan = nextPlans.FirstOrDefault(candidate => candidate.Turns.SequenceEqual(turns));
                if (plan is null) continue;
                var lower = new FixedWellLowerBandValidator().Validate(next.InitialBoard, receipt.Goal.TargetClearRows[0]);
                rebound = new(receipt.Goal.Core, receipt.Goal.Envelope, plan, 0, lower.IsValid ? lower.AxisColumn : null);
                goals.Add(originalGoalKey, rebound);
            }
            var placements = receipt.Placements.Skip(1).Select((piece, index) => new PlacedPieceTemplate(
                new(index, piece.Piece), piece.Rotation, piece.OriginX, piece.OriginY)).ToArray();
            if (!TryValidateTrace(next, rebound, placements, out var board, out var flow) || board != receipt.Board) continue;
            var seed = new PositiveFrontierSeed(context, rebound, board, flow,
                Array.AsReadOnly(placements), receipt.SurvivingRotations);
            seeds.Add(seed);
            hasDirectPose |= boundary.Pose is not { } pose || first.Rotation == pose.Rotation &&
                first.OriginX == pose.OriginX && first.OriginY == pose.OriginY;
        }
        return seeds.Count == 0 ? null : new(hasDirectPose ? SearchRootMatchKind.ExactChild : SearchRootMatchKind.ExactTransposition,
            seeds.AsReadOnly());
    }

    /// <summary>
    /// Checks immutable receipt integrity and shared flow transitions. Reachability
    /// authority comes from the Core cursor, not this cheap geometry check. Its
    /// actual lock boards remain identical after the matched first lock is removed.
    /// The final construction is always re-proved by the successor's verifier.
    /// </summary>
    internal static bool TryValidateTrace(GoalDirectedSearchRequest request, TSpinGoal goal,
        IReadOnlyList<PlacedPieceTemplate> placements, out SearchBoard board, out PieceFlowState flow)
    {
        board = request.InitialBoard;
        flow = default;
        if (!TerminalPrerequisiteRules.ValidatePlan(request.PieceFlow, goal.PieceFlowPlan) ||
            request.PieceFlow.CurrentPiece is not { } current || placements.Count < 1 ||
            placements.Count > goal.SetupPieceCount || goal.PieceFlowPlan.TotalPieceCount > request.SearchOptions.MaxTotalPieces ||
            board.HasFullRows || board.Occupancy.Intersects(goal.RequiredEmpty)) return false;
        flow = new(current, 0, request.PieceFlow.HeldPiece, request.PieceFlow.HoldKnowledge,
            request.PieceFlow.HoldAvailable, 0);
        for (var index = 0; index < placements.Count; index++)
        {
            var placement = placements[index];
            var turn = goal.PieceFlowPlan.Turns[index];
            if (placement.Occurrence.Index != index || placement.Piece != turn.Piece ||
                placement.Mask.Intersects(board.Occupancy | goal.RequiredEmpty) ||
                placement.Cells.Any(cell => !goal.Envelope.Contains(cell.X, cell.Y))) return false;
            var actions = PieceFlowTransitions.Expand(flow, request.PieceFlow.NextQueue).Actions
                .Where(action => action.Piece == turn.Piece && action.HoldAction == turn.HoldAction).ToArray();
            if (actions.Length != 1 || !PieceFlowTransitions.TryAdvanceAfterLock(flow, actions[0], request.PieceFlow.NextQueue, out flow))
                return false;
            board = new(board.Occupancy | placement.Mask);
            if (board.HasFullRows) return false;
        }
        return true;
    }

    public void Dispose()
    { _disposed = true; _nodes.Clear(); _admission.Clear(); }
    private readonly record struct StateKey(SearchBoard Board, PieceFlowState Flow, int RemainingDepth,
        PositiveFrontierGoalKey Goal, string RemainingPlan, BigInteger SurvivingRotations);
}
