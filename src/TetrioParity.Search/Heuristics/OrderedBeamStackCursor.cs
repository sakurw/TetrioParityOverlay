using System.Numerics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Heuristics;

/// <summary>
/// Ordered Core-lock beam stack for one exact goal/flow trace. Each first move
/// owns layered sorted windows. Children of the active band are explored first;
/// exhaustion pops that layer and advances its parent's deferred boundary.
/// No width-dropped node is discarded. Every returned leaf still needs the
/// full-root OrderedConstructionVerifier (including relevance and terminal SRS).
/// </summary>
internal sealed class OrderedBeamStackCursor : IDisposable
{
    private readonly GoalDirectedSearchRequest _request;
    private readonly TSpinGoal _goal;
    private readonly SearchReachabilityCache _cache;
    private readonly SearchBoardReachableLockEnumerator _reachability = new();
    private readonly PieceFlowTransitions.PlacementAction[] _actions;
    private readonly PieceFlowState?[] _flows;
    private readonly Action<CorePrefixFrontier>? _recordPrefix;
    private readonly SearchSessionKey _receiptContext;
    private readonly FinalRotationAlternativeSet _rotations;
    private readonly int _width;
    private readonly Node _root;
    private readonly SearchBitboard _terminalMask;
    private readonly List<Partition> _partitions = [];
    private ReachabilityEnumeration? _rootLocks;
    private int _rootIndex, _next;
    private bool _rootsReady, _disposed, _flowRejected;

    internal OrderedBeamStackCursor(GoalDirectedSearchRequest request, TSpinGoal goal,
        SearchReachabilityCache cache, int width, Action<CorePrefixFrontier>? recordPrefix = null,
        IReadOnlyList<PositiveFrontierSeed>? positiveSeeds = null)
    {
        _request = request;
        _goal = goal;
        _cache = cache;
        _recordPrefix = recordPrefix;
        _receiptContext = SearchSessionKey.Create(request);
        if (width < 1 || goal.SetupPieceCount > 6 || goal.SetupPieceCount < (positiveSeeds is null ? 3 : 1))
            throw new ArgumentOutOfRangeException(nameof(width));
        _width = width;
        _terminalMask = goal.TerminalT.Cells.Aggregate(SearchBitboard.Empty, (mask, cell) => mask.WithCell(cell.X, cell.Y));
        _rotations = goal.Core.FinalRotationAlternatives ?? FinalRotationAlternativeSet.Create(goal.TerminalT, request.MovementRules);
        _root = new(request.InitialBoard, [], _rotations.AllBits, 0, 0);
        _actions = new PieceFlowTransitions.PlacementAction[goal.SetupPieceCount];
        _flows = new PieceFlowState?[goal.SetupPieceCount + 1];
        var plan = goal.PieceFlowPlan;
        if (plan.TotalPieceCount > request.SearchOptions.MaxTotalPieces || plan.TerminalTurnIndex != plan.TotalPieceCount - 1 ||
            plan.Turns.Where((turn, index) => turn.TurnIndex != index).Any())
            throw new ArgumentException("Beam stack requires a bounded contiguous terminal-T plan.", nameof(goal));
        if (!TerminalPrerequisiteRules.ValidatePlan(request.PieceFlow, plan) ||
            request.PieceFlow.CurrentPiece is not { } current)
        { RejectFlow(); return; }
        var flow = new PieceFlowState(current, 0, request.PieceFlow.HeldPiece,
            request.PieceFlow.HoldKnowledge, request.PieceFlow.HoldAvailable, 0);
        _flows[0] = flow;
        for (var depth = 0; depth < goal.SetupPieceCount; depth++)
        {
            var turn = plan.Turns[depth];
            var matching = PieceFlowTransitions.Expand(flow, request.PieceFlow.NextQueue).Actions
                .Where(action => action.Piece == turn.Piece && action.HoldAction == turn.HoldAction).ToArray();
            if (matching.Length != 1) { RejectFlow(); return; }
            _actions[depth] = matching[0];
            if (!PieceFlowTransitions.TryAdvanceAfterLock(flow, matching[0], request.PieceFlow.NextQueue, out var nextFlow))
            {
                if (TerminalPrerequisiteRules.AllowsQueueEndTransition(plan, depth, flow, matching[0], request.PieceFlow.NextQueue))
                    break; // No invented unknown CURRENT, and no positive endpoint receipt here.
                RejectFlow(); return;
            }
            flow = nextFlow;
            _flows[depth + 1] = flow;
        }
        if (request.InitialBoard.HasFullRows) { IntermediateClearRejects++; _rootsReady = true; }
        else if (request.InitialBoard.Occupancy.Intersects(goal.RequiredEmpty | _terminalMask))
        { EmptyRejects++; _rootsReady = true; }
        if (positiveSeeds is not null && !_rootsReady) ImportSeeds(positiveSeeds);
    }

    internal bool IsComplete => _flowRejected || (_rootsReady && _partitions.All(partition => partition.Stack.Count == 0));
    internal long States { get; private set; }
    internal long ExpandedNodes { get; private set; }
    internal long DeferredNodes { get; private set; }
    internal long Backtracks { get; private set; }
    internal long EmptyRejects { get; private set; }
    internal long CoverageRejects { get; private set; }
    internal long RotationRejects { get; private set; }
    internal long IntermediateClearRejects { get; private set; }
    internal long PieceFlowRejects { get; private set; }
    internal int ImportedFrontiers { get; private set; }
    internal long ImportedPrefixLocks { get; private set; }
    internal IReadOnlyList<BeamStackPartitionMetrics> PartitionMetrics => _partitions.Select(partition =>
        new BeamStackPartitionMetrics(partition.Key, partition.States, partition.Deferred,
            partition.Backtracks, partition.Results, partition.Stack.Count == 0)).ToArray();
    internal long EstimatedMemoryBytes => _disposed ? 0 : 4096L + _rotations.EstimatedMemoryBytes + Estimate(_rootLocks) +
        _partitions.Sum(partition => 1024L + partition.Stack.Sum(layer => 1024L +
            layer.Window.Items.Sum(node => node.EstimatedBytes) + layer.Children.Sum(node => node.EstimatedBytes) +
            Estimate(layer.Locks) + layer.Seen.Count * 256L));

    /// <summary>One atomic BFS, lock visit, beam boundary or verified-leaf offer.</summary>
    internal IReadOnlyList<PlacedPieceTemplate>? Step(CancellationToken token)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        token.ThrowIfCancellationRequested();
        if (IsComplete) return null;
        if (!_rootsReady) { EnumerateFirstMoves(token); return null; }
        for (var offset = 0; offset < _partitions.Count; offset++)
        {
            var index = (_next + offset) % _partitions.Count;
            var partition = _partitions[index];
            if (partition.Stack.Count == 0) continue;
            // Cancellation leaves both the partition choice and its frame intact.
            var before = States;
            var result = StepPartition(partition, token);
            partition.States += States - before;
            _next = (index + 1) % _partitions.Count;
            return result;
        }
        return null;
    }

    private void EnumerateFirstMoves(CancellationToken token)
    {
        if (_rootLocks is null)
        {
            var locks = _cache.GetOrEnumerate(_root.Board, _actions[0].Piece,
                _request.MovementRules, _reachability, token, out var hit);
            token.ThrowIfCancellationRequested();
            _rootLocks = locks;
            States += 1L + (hit ? 0 : locks.ReachableStateCount);
            return;
        }
        if (_rootIndex == _rootLocks.Locks.Count)
        { _rootsReady = true; _rootLocks = null; States++; return; }
        var actual = _rootLocks.Locks[_rootIndex].Pose;
        var child = TryChild(_root, actual, _rootIndex);
        _rootIndex++;
        States++;
        if (child is null) return;
        var key = new BeamStackPartitionKey(_goal.PieceFlowPlan.TotalPieceCount, _goal.TargetClearRows.Count,
            new(_actions[0].HoldAction != PieceFlowHoldAction.None, actual.Piece, actual.Rotation, actual.OriginX, actual.OriginY),
            _goal.TerminalT.Rotation, _goal.TerminalT.OriginY / 4);
        _partitions.Add(new(key, new Layer([child], _width)));
    }

    private IReadOnlyList<PlacedPieceTemplate>? StepPartition(Partition partition, CancellationToken token)
    {
        var layer = partition.Stack[^1];
        if (layer.Window.Items[0].Placements.Length == _goal.SetupPieceCount)
        {
            States++;
            if (layer.ParentIndex < layer.Window.End)
            {
                partition.Results++;
                return Array.AsReadOnly(layer.Window.Items[layer.ParentIndex++].Placements);
            }
            Backtrack(partition, layer);
            return null;
        }
        if (layer.Phase == LayerPhase.AwaitingChildren)
        { States++; Backtrack(partition, layer); return null; }
        if (layer.ParentIndex >= layer.Window.End)
        {
            States++;
            layer.Phase = LayerPhase.AwaitingChildren;
            if (layer.Children.Count == 0) return null;
            // Heuristic comparisons affect ONLY the order of retained bands.
            var ordered = layer.Children.OrderBy(node => node.Missing)
                .ThenByDescending(node => BigInteger.PopCount(node.Rotations))
                .ThenBy(node => node.Admission).ToArray();
            var next = new Layer(ordered, _width);
            DeferredNodes += next.Window.DeferredCount;
            partition.Deferred += next.Window.DeferredCount;
            layer.Children.Clear(); layer.Seen.Clear();
            partition.Stack.Add(next);
            return null;
        }
        var parent = layer.Window.Items[layer.ParentIndex];
        if (layer.Locks is null)
        {
            var locks = _cache.GetOrEnumerate(parent.Board, _actions[parent.Placements.Length].Piece,
                _request.MovementRules, _reachability, token, out var hit);
            token.ThrowIfCancellationRequested();
            layer.Locks = locks;
            States += 1L + (hit ? 0 : locks.ReachableStateCount);
            ExpandedNodes++;
            return null;
        }
        States++;
        if (layer.LockIndex >= layer.Locks.Locks.Count)
        { layer.ParentIndex++; layer.LockIndex = 0; layer.Locks = null; layer.Seen.Clear(); return null; }
        var actual = layer.Locks.Locks[layer.LockIndex++].Pose;
        var placement = new PlacedPieceTemplate(new(parent.Placements.Length, actual.Piece),
            actual.Rotation, actual.OriginX, actual.OriginY);
        // The cache may return equivalent non-T pose labels. Within this exact
        // ordered parent, equal piece masks have identical future occupancy.
        if (!layer.Seen.Add(placement.Mask)) return null;
        var child = TryChild(parent, actual, layer.Children.Count);
        if (child is not null) layer.Children.Add(child);
        return null;
    }

    private Node? TryChild(Node parent, PlacementPoseEvidence pose, long admission)
    {
        var depth = parent.Placements.Length;
        var placement = new PlacedPieceTemplate(new(depth, pose.Piece), pose.Rotation, pose.OriginX, pose.OriginY);
        if (pose.Piece != _actions[depth].Piece) { PieceFlowRejects++; return null; }
        // This auxiliary lane declares the strict goal envelope. It does not
        // erase parking coverage from the separate exact/heuristic lanes.
        if (placement.Mask.Intersects(_goal.RequiredEmpty | _terminalMask) ||
            pose.Cells.Any(cell => !_goal.Envelope.Contains(cell.X, cell.Y)))
        { EmptyRejects++; return null; }
        var board = new SearchBoard(parent.Board.Occupancy | placement.Mask);
        if (board.HasFullRows) { IntermediateClearRejects++; return null; }
        var remaining = _goal.SetupPieceCount - depth - 1;
        var missing = (_goal.RequiredOccupied & ~board.Occupancy).OccupiedCount;
        if (missing > 4 * remaining) { CoverageRejects++; return null; }
        var rotations = _rotations.SurvivingBits(board.Occupancy, parent.Rotations, finalBoard: remaining == 0);
        if (rotations.IsZero) { RotationRejects++; return null; }
        var placements = new PlacedPieceTemplate[depth + 1];
        parent.Placements.CopyTo(placements, 0);
        placements[^1] = placement;
        var child = new Node(board, placements, rotations, missing, admission);
        if (_flows[placements.Length] is { } knownFlow)
            _recordPrefix?.Invoke(new(_goal, board, knownFlow, Array.AsReadOnly(placements), rotations, _receiptContext));
        return child;
    }

    private void ImportSeeds(IReadOnlyList<PositiveFrontierSeed> seeds)
    {
        var grouped = new Dictionary<(BeamStackPartitionKey Key, int Depth), List<Node>>();
        foreach (var seed in seeds.OrderByDescending(seed => seed.Placements.Count))
        {
            if (seed.Context != SearchSessionKey.Create(_request, seed.Context.ConstructionPolicy) ||
                seed.GoalKey != PositiveFrontierGoalKey.Create(_goal) ||
                !PositiveFrontierDag.TryValidateTrace(_request, _goal, seed.Placements, out var board, out var flow) ||
                board != seed.Board || flow != seed.Flow || seed.SurvivingRotations.IsZero ||
                _rotations.SurvivingBits(board.Occupancy, _rotations.AllBits,
                    finalBoard: seed.Placements.Count == _goal.SetupPieceCount) != seed.SurvivingRotations)
                throw new ArgumentException("A positive seed does not match this exact root/goal/flow.", nameof(seeds));
            var first = seed.Placements[0];
            var key = new BeamStackPartitionKey(_goal.PieceFlowPlan.TotalPieceCount, _goal.TargetClearRows.Count,
                new(_actions[0].HoldAction != PieceFlowHoldAction.None, first.Piece, first.Rotation, first.OriginX, first.OriginY),
                _goal.TerminalT.Rotation, _goal.TerminalT.OriginY / 4);
            var group = (key, seed.Placements.Count);
            if (!grouped.TryGetValue(group, out var nodes)) grouped.Add(group, nodes = []);
            nodes.Add(new(board, seed.Placements.ToArray(), seed.SurvivingRotations,
                (_goal.RequiredOccupied & ~board.Occupancy).OccupiedCount, nodes.Count));
            ImportedFrontiers++;
            ImportedPrefixLocks += seed.Placements.Count;
            States++;
        }
        foreach (var pair in grouped)
        {
            var layer = new Layer(pair.Value, _width);
            var partition = new Partition(pair.Key.Key, layer) { Deferred = layer.Window.DeferredCount };
            _partitions.Add(partition);
            DeferredNodes += layer.Window.DeferredCount;
        }
        // Do not carry parent negative memos or old consumed beam boundaries.
        // These finite positive roots supplement, not replace, fresh exact work.
        _rootsReady = true;
    }

    private void Backtrack(Partition partition, Layer layer)
    {
        if (layer.Window.AdvanceBand())
        {
            Backtracks++; partition.Backtracks++;
            layer.ParentIndex = layer.Window.Start;
            layer.Phase = LayerPhase.Expanding;
            layer.LockIndex = 0; layer.Locks = null;
            layer.Children.Clear(); layer.Seen.Clear();
        }
        else partition.Stack.RemoveAt(partition.Stack.Count - 1);
    }
    private void RejectFlow() { _flowRejected = true; PieceFlowRejects++; }
    private static long Estimate(ReachabilityEnumeration? value) => value is null ? 0 :
        768L + value.Locks.Sum(item => 256L + item.RotationEndEdges.Count * 384L);
    public void Dispose()
    { _disposed = true; _rootsReady = true; _rootLocks = null; _partitions.Clear(); }

    private sealed record Node(SearchBoard Board, PlacedPieceTemplate[] Placements,
        BigInteger Rotations, int Missing, long Admission)
    { internal long EstimatedBytes => 1024L + Placements.Length * 512L + Rotations.GetByteCount(); }
    private enum LayerPhase { Expanding, AwaitingChildren }
    private sealed class Layer(IReadOnlyList<Node> nodes, int width)
    {
        internal BeamStackWindow<Node> Window { get; } = new(nodes, width);
        internal List<Node> Children { get; } = [];
        internal HashSet<SearchBitboard> Seen { get; } = [];
        internal LayerPhase Phase;
        internal int ParentIndex, LockIndex;
        internal ReachabilityEnumeration? Locks;
    }
    private sealed class Partition(BeamStackPartitionKey key, Layer first)
    {
        internal BeamStackPartitionKey Key => key;
        internal List<Layer> Stack { get; } = [first];
        internal long States, Deferred, Backtracks, Results;
    }
}
