using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Planning;

internal sealed record PrefixWitness(SearchBoard Board, PieceFlowState Flow,
    IReadOnlyList<PlacedPieceTemplate> Placements);

/// <summary>
/// Lazy, finite Core lock DFS for an explicitly supplied two/three-turn prefix.
/// Canonical board/flow sharing never discards a different ordered construction
/// witness. Positive FIFO eviction only permits repeated work, never a no-good.
/// The returned placements are in actual input order, not a structural sort.
/// </summary>
internal sealed class OrderedPrefixCursor : IDisposable
{
    private readonly GoalDirectedSearchRequest _request;
    private readonly SearchReachabilityCache _cache;
    private readonly SearchBoardReachableLockEnumerator _reachability = new();
    private readonly int _prefixDepth, _transpositionCapacity;
    private readonly PieceFlowState[] _flow;
    private readonly PieceFlowTransitions.PlacementAction[] _actions;
    private readonly List<Frame> _stack = [];
    private readonly Dictionary<CanonicalKey, HashSet<WitnessKey>> _canonical = [];
    private readonly Queue<(CanonicalKey State, WitnessKey Witness)> _admission = [];
    private bool _complete, _disposed;

    internal OrderedPrefixCursor(GoalDirectedSearchRequest request, PieceFlowPlan plan, int prefixDepth,
        SearchReachabilityCache cache, int transpositionCapacity = 4096)
    {
        _request = request ?? throw new ArgumentNullException(nameof(request));
        ArgumentNullException.ThrowIfNull(plan);
        _cache = cache ?? throw new ArgumentNullException(nameof(cache));
        if (prefixDepth is not (2 or 3) || prefixDepth >= plan.TotalPieceCount)
            throw new ArgumentOutOfRangeException(nameof(prefixDepth));
        if (transpositionCapacity < 0) throw new ArgumentOutOfRangeException(nameof(transpositionCapacity));
        if (plan.TotalPieceCount > request.SearchOptions.MaxTotalPieces || plan.TotalPieceCount > 7 ||
            plan.TerminalTurnIndex != plan.TotalPieceCount - 1 ||
            plan.Turns.Where((turn, index) => turn.TurnIndex != index ||
                !TetrominoGeometry.IsTetromino(turn.Piece) || !Enum.IsDefined(turn.HoldAction)).Any())
            throw new ArgumentException("An ordered prefix requires a bounded, contiguous terminal-T plan.", nameof(plan));
        _prefixDepth = prefixDepth;
        _transpositionCapacity = transpositionCapacity;
        _flow = new PieceFlowState[prefixDepth + 1];
        _actions = new PieceFlowTransitions.PlacementAction[prefixDepth];
        // Flow is board-independent. Resolve this at-most-three-action trace
        // once using the shared exact transitions; never invent a missing piece.
        if (request.PieceFlow.CurrentPiece is not { } current)
        { _complete = true; PieceFlowRejects = 1; return; }
        _flow[0] = new(current, 0, request.PieceFlow.HeldPiece,
            request.PieceFlow.HoldKnowledge, request.PieceFlow.HoldAvailable, 0);
        for (var depth = 0; depth < prefixDepth; depth++)
        {
            var turn = plan.Turns[depth];
            var actions = PieceFlowTransitions.Expand(_flow[depth], request.PieceFlow.NextQueue).Actions
                .Where(action => action.Piece == turn.Piece && action.HoldAction == turn.HoldAction).ToArray();
            if (actions.Length != 1 || !PieceFlowTransitions.TryAdvanceAfterLock(_flow[depth], actions[0],
                    request.PieceFlow.NextQueue, out _flow[depth + 1]))
            { _complete = true; PieceFlowRejects = 1; return; }
            _actions[depth] = actions[0];
        }
        if (request.InitialBoard.HasFullRows)
        { _complete = true; IntermediateClearRejects = 1; return; }
        _stack.Add(new(request.InitialBoard, [], default));
    }

    internal bool IsComplete => _complete;
    /// <summary>Committed operations plus actual scalar states on successful cache-miss BFS queries.</summary>
    internal long States { get; private set; }
    internal long PrefixStates { get; private set; }
    /// <summary>New canonical admissions while absent from the bounded positive table; evictions may allow recounting.</summary>
    internal long CanonicalStates { get; private set; }
    internal long TranspositionHits { get; private set; }
    internal long DuplicateWitnesses { get; private set; }
    internal long IntermediateClearRejects { get; private set; }
    internal long PieceFlowRejects { get; private set; }
    /// <summary>Conservative live cursor estimate; stack enumerations remain charged even after shared-cache eviction.</summary>
    internal long EstimatedMemoryBytes => _disposed ? 0 : 2048L + _flow.Length * 64L + _actions.Length * 64L +
        _canonical.Count * 1024L + _admission.Count * 1024L +
        _stack.Sum(frame => 1024L + frame.Placements.Length * 512L + Estimate(frame.Enumeration));

    /// <summary>
    /// Performs one BFS query, one lock visit, or one DFS backtrack. Null means
    /// work without a leaf; only IsComplete means exhaustion. Cancellable work
    /// is finished before committing the frame, counters, or returned witness.
    /// A caller must retain a returned witness before a later cancellation check.
    /// </summary>
    internal PrefixWitness? Step(CancellationToken token)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        token.ThrowIfCancellationRequested();
        if (_complete) return null;
        var frame = _stack[^1];
        var depth = frame.Placements.Length;
        if (frame.Enumeration is null)
        {
            var result = _cache.GetOrEnumerate(frame.Board, _actions[depth].Piece,
                _request.MovementRules, _reachability, token, out var cacheHit);
            token.ThrowIfCancellationRequested();
            frame.Enumeration = result;
            States += 1L + (cacheHit ? 0 : result.ReachableStateCount);
            return null;
        }
        if (frame.LockIndex >= frame.Enumeration.Locks.Count)
        {
            token.ThrowIfCancellationRequested();
            _stack.RemoveAt(_stack.Count - 1);
            _complete = _stack.Count == 0;
            States++;
            return null;
        }
        var actual = frame.Enumeration.Locks[frame.LockIndex].Pose;
        var placement = new PlacedPieceTemplate(new(depth, actual.Piece), actual.Rotation, actual.OriginX, actual.OriginY);
        var nextBoard = new SearchBoard(frame.Board.Occupancy | placement.Mask);
        var signature = frame.Signature.Append(new(actual.Piece, _actions[depth].HoldAction, placement.Mask), depth);
        var key = new CanonicalKey(nextBoard, _flow[depth + 1]);
        var placements = new PlacedPieceTemplate[depth + 1];
        frame.Placements.CopyTo(placements, 0);
        placements[^1] = placement;
        token.ThrowIfCancellationRequested();
        // No cancellable call follows this commit boundary. An interrupted BFS
        // therefore leaves this same frame pending for a subsequent Step.
        frame.LockIndex++;
        States++;
        if (actual.Piece != _actions[depth].Piece || frame.Board.Occupancy.Intersects(placement.Mask))
        { PieceFlowRejects++; return null; }
        if (nextBoard.HasFullRows)
        { IntermediateClearRejects++; return null; }
        if (IsDuplicateAndRemember(key, signature)) return null;
        PrefixStates++;
        if (depth + 1 == _prefixDepth)
            return new(nextBoard, _flow[depth + 1], Array.AsReadOnly(placements));
        _stack.Add(new(nextBoard, placements, signature));
        return null;
    }

    private bool IsDuplicateAndRemember(CanonicalKey key, WitnessKey witness)
    {
        var known = _canonical.TryGetValue(key, out var witnesses);
        if (known)
        {
            TranspositionHits++;
            if (witnesses!.Contains(witness)) { DuplicateWitnesses++; return true; }
        }
        else CanonicalStates++;
        if (_transpositionCapacity == 0) return false;
        while (_admission.Count >= _transpositionCapacity)
        {
            var evicted = _admission.Dequeue();
            var retained = _canonical[evicted.State];
            retained.Remove(evicted.Witness);
            if (retained.Count == 0) _canonical.Remove(evicted.State);
        }
        // Eviction may have removed this very canonical state; re-read it.
        if (!_canonical.TryGetValue(key, out witnesses)) _canonical.Add(key, witnesses = []);
        witnesses.Add(witness);
        _admission.Enqueue((key, witness));
        return false;
    }

    private static long Estimate(ReachabilityEnumeration? enumeration) => enumeration is null ? 0 :
        768L + enumeration.Locks.Sum(item => 256L + item.RotationEndEdges.Count * 384L);
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _complete = true;
        _stack.Clear(); _canonical.Clear(); _admission.Clear();
    }
    private readonly record struct CanonicalKey(SearchBoard Board, PieceFlowState Flow);
    private readonly record struct LockKey(CellKind Piece, PieceFlowHoldAction HoldAction, SearchBitboard Mask);
    private readonly record struct WitnessKey(LockKey First, LockKey Second, LockKey Third)
    {
        internal WitnessKey Append(LockKey placement, int depth) => depth switch
        {
            0 => this with { First = placement }, 1 => this with { Second = placement },
            2 => this with { Third = placement }, _ => throw new ArgumentOutOfRangeException(nameof(depth)),
        };
    }
    private sealed class Frame(SearchBoard board, PlacedPieceTemplate[] placements, WitnessKey signature)
    {
        internal SearchBoard Board { get; } = board;
        internal PlacedPieceTemplate[] Placements { get; } = placements;
        internal WitnessKey Signature { get; } = signature;
        internal ReachabilityEnumeration? Enumeration { get; set; }
        internal int LockIndex { get; set; }
    }
}
