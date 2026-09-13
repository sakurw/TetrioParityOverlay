using System.Collections.ObjectModel;
using TetrioParity.Core.Domain;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Evaluation;

/// <summary>
/// Exact evidence for one additional T-spin search from a verified terminal board.
/// The score is deliberately lexicographic; no opaque weighted sum is used.
/// </summary>
public sealed record TSpinContinuationEvaluation(
    bool HasVerifiedContinuation,
    int MinimumLocksToNextTSpin,
    int VerifiedFirstMoveCount,
    ParityRank? BestNextRank,
    SearchCompleteness Completeness,
    SearchCoverageStatus CoverageStatus,
    bool IsBestCertified)
{
    public int MinimumSetupPieces => HasVerifiedContinuation
        ? Math.Max(0, MinimumLocksToNextTSpin - 1)
        : int.MaxValue;
}

/// <summary>
/// Bounded memo for depth-1 continuation results. Full semantic search state is
/// part of the key; equal board hashes with different piece flow never alias.
/// </summary>
public sealed class ContinuationPatternCache
{
    private readonly object _gate = new();
    private readonly Dictionary<ContinuationPatternKey, TSpinContinuationEvaluation> _entries = [];

    public ContinuationPatternCache(int capacity = 4_096)
    {
        if (capacity <= 0) throw new ArgumentOutOfRangeException(nameof(capacity));
        Capacity = capacity;
    }

    public int Capacity { get; }
    public int Entries { get { lock (_gate) return _entries.Count; } }
    public long Hits { get; private set; }
    public long Misses { get; private set; }
    public long Stores { get; private set; }
    public long SkippedStores { get; private set; }
    public long Lookups => Hits + Misses;
    public double HitRate => Lookups == 0 ? 0d : (double)Hits / Lookups;

    internal bool TryGet(ContinuationPatternKey key, out TSpinContinuationEvaluation evaluation)
    {
        lock (_gate)
        {
            if (_entries.TryGetValue(key, out evaluation!))
            {
                Hits++;
                return true;
            }

            Misses++;
            evaluation = null!;
            return false;
        }
    }

    internal void Store(ContinuationPatternKey key, TSpinContinuationEvaluation evaluation)
    {
        ArgumentNullException.ThrowIfNull(evaluation);
        lock (_gate)
        {
            if (_entries.ContainsKey(key)) return;
            if (_entries.Count >= Capacity)
            {
                SkippedStores++;
                return;
            }

            _entries.Add(key, evaluation);
            Stores++;
        }
    }
}

internal sealed record ContinuationPatternKey(
    SearchSessionKey SearchContext,
    TopKSearchOptions TopKOptions,
    SearchBudget StructuralBudget,
    long? TimeLimitTicks)
{
    internal static ContinuationPatternKey Create(GoalDirectedSearchRequest request) => new(
        SearchSessionKey.Create(request),
        request.TopKOptions,
        request.StructuralBudget,
        request.TimeLimit?.Ticks);
}

/// <summary>
/// Runs exactly one future T-spin search from a verified candidate. The nested
/// search uses the existing movement, spin, piece-flow and goal machinery and
/// never evaluates another continuation recursively.
/// </summary>
public sealed class TSpinContinuationEvaluator
{
    private readonly IGoalDirectedTSpinSearch _search;

    public TSpinContinuationEvaluator(IGoalDirectedTSpinSearch? search = null) =>
        _search = search ?? new GoalDirectedTSpinSearch();

    public TSpinContinuationEvaluation Evaluate(
        GoalDirectedSearchRequest parentRequest,
        RankedTerminalPath path,
        ContinuationPatternCache? cache = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(parentRequest);
        ArgumentNullException.ThrowIfNull(path);
        var request = CreateContinuationRequest(parentRequest, path);
        var key = ContinuationPatternKey.Create(request);
        if (cache is not null && cache.TryGet(key, out var cached)) return cached;

        var result = _search.Search(request, cancellationToken);
        var continuation = Project(result);
        if (cache is not null && IsCacheable(continuation)) cache.Store(key, continuation);
        return continuation;
    }

    internal static GoalDirectedSearchRequest CreateContinuationRequest(
        GoalDirectedSearchRequest parentRequest,
        RankedTerminalPath path)
    {
        var afterBoard = path.Construction.Simulation.AfterBoard ??
            throw new ArgumentException("A verified terminal path requires an after-board.", nameof(path));
        var flow = ContinuationPieceFlowProjector.Project(parentRequest.PieceFlow, path.Construction);
        return new GoalDirectedSearchRequest(
            SearchBoard.FromBoardSnapshot(afterBoard),
            flow,
            parentRequest.MovementRules,
            parentRequest.SpinRules,
            parentRequest.SearchOptions,
            new TopKSearchOptions(),
            parentRequest.StructuralBudget,
            knownEventAxisColumn: null,
            // Continuation memoization must be deterministic. The parent wall-clock
            // slice is a scheduling concern and can stop the same semantic request
            // at different points, so depth-1 is bounded only by the structural
            // search budget that is already part of ContinuationPatternKey.
            timeLimit: null,
            SearchObjective.CertifiedBest);
    }

    private static TSpinContinuationEvaluation Project(GoalDirectedTSpinSearchResult result)
    {
        var paths = result.VerifiedTerminalPaths.Count != 0
            ? result.VerifiedTerminalPaths
            : result.AllFirstMoves.Select(static candidate => candidate.BestPath).ToArray();
        if (paths.Count == 0)
        {
            return new(false, int.MaxValue, 0, null, result.Completeness,
                result.CoverageStatus, result.IsBestCertified);
        }

        var minimumLocks = paths.Min(static path => path.Rank.TotalPieceCount);
        var best = paths
            .Where(path => path.Rank.TotalPieceCount == minimumLocks)
            .Select(static path => path.Rank)
            .OrderBy(static rank => rank, LineClearFirstParityRankComparer.Instance)
            .First();
        return new(true,
            minimumLocks,
            result.AllFirstMoves.Count,
            best,
            result.Completeness,
            result.CoverageStatus,
            result.IsBestCertified);
    }

    private static bool IsCacheable(TSpinContinuationEvaluation evaluation) => evaluation.Completeness is not
        (SearchCompleteness.TimeLimitReached or
            SearchCompleteness.MemoryLimitReached or
            SearchCompleteness.CancelledByNewerContext);
}

/// <summary>One parent terminal candidate decorated with its depth-1 continuation evidence.</summary>
public sealed record TSpinContinuationPathScore(
    RankedTerminalPath Path,
    TSpinContinuationEvaluation Continuation);

/// <summary>Continuation-first representative for one distinct current move.</summary>
public sealed record TSpinContinuationFirstMove(
    FirstMoveKey Key,
    RankedTerminalPath BestPath,
    TSpinContinuationEvaluation Continuation,
    long TotalPathCount,
    int TerminalCandidateCount);

public sealed class TSpinContinuationRankingResult
{
    public TSpinContinuationRankingResult(
        IEnumerable<TSpinContinuationFirstMove> rankedFirstMoves,
        IEnumerable<TSpinContinuationPathScore> pathScores)
    {
        ArgumentNullException.ThrowIfNull(rankedFirstMoves);
        ArgumentNullException.ThrowIfNull(pathScores);
        RankedFirstMoves = new ReadOnlyCollection<TSpinContinuationFirstMove>(rankedFirstMoves.ToArray());
        PathScores = new ReadOnlyCollection<TSpinContinuationPathScore>(pathScores.ToArray());
    }

    public IReadOnlyList<TSpinContinuationFirstMove> RankedFirstMoves { get; }
    public IReadOnlyList<TSpinContinuationPathScore> PathScores { get; }
}

/// <summary>
/// Alternate post-search ranking. A verified continuation is the primary axis,
/// so if any retained candidate can T-spin again, rank 1 also can. The original
/// CLEAR rank remains untouched and is used as the fallback axis.
/// </summary>
public interface ITSpinContinuationRanker
{
    TSpinContinuationRankingResult Rank(
        GoalDirectedSearchRequest request,
        IEnumerable<RankedTerminalPath> paths,
        ContinuationPatternCache? cache = null,
        CancellationToken cancellationToken = default);
}

public sealed class TSpinContinuationRanker : ITSpinContinuationRanker
{
    private readonly TSpinContinuationEvaluator _evaluator;

    public TSpinContinuationRanker(TSpinContinuationEvaluator? evaluator = null) =>
        _evaluator = evaluator ?? new TSpinContinuationEvaluator();

    public TSpinContinuationRankingResult Rank(
        GoalDirectedSearchRequest request,
        IEnumerable<RankedTerminalPath> paths,
        ContinuationPatternCache? cache = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(paths);
        var scored = paths
            .OrderBy(static path => path.GameplayPathKey, StringComparer.Ordinal)
            .Select(path => new TSpinContinuationPathScore(
                path,
                _evaluator.Evaluate(request, path, cache, cancellationToken)))
            .ToArray();
        return Rank(scored);
    }

    public static TSpinContinuationRankingResult Rank(
        IEnumerable<TSpinContinuationPathScore> pathScores)
    {
        ArgumentNullException.ThrowIfNull(pathScores);
        var scored = pathScores.ToArray();
        var ranked = scored
            .GroupBy(static score => score.Path.FirstMove)
            .Select(group =>
            {
                var candidates = group.OrderBy(static score => score, ContinuationPathScoreComparer.Instance).ToArray();
                var best = candidates[0];
                return new TSpinContinuationFirstMove(group.Key, best.Path, best.Continuation,
                    SaturatingSum(candidates.Select(static item => item.Path.PathMultiplicity)), candidates.Length);
            })
            .OrderBy(static item => item, ContinuationFirstMoveComparer.Instance)
            .ToArray();
        return new(ranked, scored);
    }

    private static long SaturatingSum(IEnumerable<long> values)
    {
        var sum = 0L;
        foreach (var value in values)
            sum = sum > long.MaxValue - value ? long.MaxValue : sum + value;
        return sum;
    }

    private sealed class ContinuationFirstMoveComparer : IComparer<TSpinContinuationFirstMove>
    {
        internal static ContinuationFirstMoveComparer Instance { get; } = new();
        public int Compare(TSpinContinuationFirstMove? left, TSpinContinuationFirstMove? right)
        {
            if (ReferenceEquals(left, right)) return 0;
            if (left is null) return 1;
            if (right is null) return -1;
            return ContinuationPathScoreComparer.Instance.Compare(
                new(left.BestPath, left.Continuation), new(right.BestPath, right.Continuation));
        }
    }

    private sealed class ContinuationPathScoreComparer : IComparer<TSpinContinuationPathScore>
    {
        internal static ContinuationPathScoreComparer Instance { get; } = new();

        public int Compare(TSpinContinuationPathScore? left, TSpinContinuationPathScore? right)
        {
            if (ReferenceEquals(left, right)) return 0;
            if (left is null) return 1;
            if (right is null) return -1;

            var exists = right.Continuation.HasVerifiedContinuation.CompareTo(
                left.Continuation.HasVerifiedContinuation);
            if (exists != 0) return exists;

            if (left.Continuation.HasVerifiedContinuation)
            {
                var locks = left.Continuation.MinimumLocksToNextTSpin.CompareTo(
                    right.Continuation.MinimumLocksToNextTSpin);
                if (locks != 0) return locks;

                if (left.Continuation.BestNextRank is { } leftNext &&
                    right.Continuation.BestNextRank is { } rightNext)
                {
                    var next = LineClearFirstParityRankComparer.Instance.Compare(leftNext, rightNext);
                    if (next != 0) return next;
                }

                var alternatives = right.Continuation.VerifiedFirstMoveCount.CompareTo(
                    left.Continuation.VerifiedFirstMoveCount);
                if (alternatives != 0) return alternatives;
            }

            return TerminalPathPresentationComparer.Instance.Compare(left.Path, right.Path);
        }
    }
}

internal static class ContinuationPieceFlowProjector
{
    internal static PieceFlowInput Project(PieceFlowInput input, VerifiedOrderedConstruction construction)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(construction);
        var steps = construction.Steps;
        var queue = input.NextQueue;
        if (steps.Count == 0) throw new ArgumentException("Continuation requires a terminal path.", nameof(construction));

        if (input.CurrentPiece is null)
            return ProjectUnknownCurrentImmediate(input, construction);

        var state = new PieceFlowState(input.CurrentPiece.Value, 0, input.HeldPiece,
            input.HoldKnowledge, input.HoldAvailable, 0);
        var plan = construction.PlannedGoal.PieceFlowPlan;
        for (var index = 0; index < steps.Count; index++)
        {
            var step = steps[index];
            var matches = PieceFlowTransitions.Expand(state, queue).Actions
                .Where(action => action.HoldAction == step.HoldAction && action.Piece == step.Pose.Piece)
                .ToArray();
            if (matches.Length != 1)
                throw new ArgumentException("The verified terminal path cannot be replayed against its root flow.", nameof(construction));
            var action = matches[0];

            if (index == steps.Count - 1)
                return RebaseAfterLock(queue, action.NextIndexAfterHold,
                    action.HeldPieceAfter, action.HoldKnowledgeAfter);

            if (PieceFlowTransitions.TryAdvanceAfterLock(state, action, queue, out var nextState))
            {
                state = nextState;
                continue;
            }

            if (index == steps.Count - 2 &&
                plan.TerminalPrerequisite == PieceFlowTerminalPrerequisite.UnknownFreshSpawnThenKnownHeldT &&
                steps[^1].HoldAction == PieceFlowHoldAction.SwapKnownPiece &&
                steps[^1].Pose.Piece == CellKind.T)
            {
                // The fresh unseen CURRENT is swapped into HOLD before the terminal T.
                // Its identity and the following CURRENT are both unknown after that lock.
                return new PieceFlowInput(null, [], HoldKnowledge.Unknown, null, holdAvailable: true);
            }

            throw new ArgumentException("The verified terminal path exhausts known NEXT before its terminal lock.", nameof(construction));
        }

        throw new InvalidOperationException("Continuation flow projection did not reach the terminal lock.");
    }

    private static PieceFlowInput ProjectUnknownCurrentImmediate(
        PieceFlowInput input,
        VerifiedOrderedConstruction construction)
    {
        if (construction.Steps.Count != 1)
            throw new ArgumentException("Unknown CURRENT may only project an immediate verified terminal.", nameof(construction));
        var step = construction.TerminalStep;
        var nextIndex = step.HoldAction switch
        {
            PieceFlowHoldAction.SwapKnownPiece when input.HoldAvailable &&
                input.HoldKnowledge == HoldKnowledge.KnownPiece && input.HeldPiece == CellKind.T => 0,
            PieceFlowHoldAction.StoreCurrentAndTakeNext when input.HoldAvailable &&
                input.HoldKnowledge == HoldKnowledge.KnownEmpty && input.NextQueue.FirstOrDefault() == CellKind.T => 1,
            _ => throw new ArgumentException("Unknown CURRENT terminal does not match authoritative HOLD/NEXT evidence.", nameof(construction)),
        };
        return RebaseAfterLock(input.NextQueue, nextIndex, null, HoldKnowledge.Unknown);
    }

    private static PieceFlowInput RebaseAfterLock(
        IReadOnlyList<CellKind> queue,
        int nextIndex,
        CellKind? heldPiece,
        HoldKnowledge holdKnowledge)
    {
        if (nextIndex < 0 || nextIndex > queue.Count) throw new ArgumentOutOfRangeException(nameof(nextIndex));
        var current = nextIndex < queue.Count ? queue[nextIndex] : (CellKind?)null;
        var remaining = nextIndex < queue.Count ? queue.Skip(nextIndex + 1) : [];
        return new PieceFlowInput(current, remaining, holdKnowledge, heldPiece, holdAvailable: true);
    }
}
