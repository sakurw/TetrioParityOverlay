using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Planning;

namespace TetrioParity.Search.Structural;

public interface IMeetInTheMiddleStructuralSolver
{
    IStructuralSearchCursor CreateCursor(StructuralSearchRequest request);
}

internal sealed record HalfConstruction(
    StructuralPieceCounts UsedPieces,
    SearchBitboard AddedOccupancy,
    SearchBitboard RequiredCoverage,
    SearchBitboard ExpandedTouchMask,
    SearchBitboard StaticSupportDemand,
    CompactPlacementSet Placements,
    CanonicalPlacement[] PlacementItems);

/// <summary>
/// Explicit-stack enumeration of one fixed, canonical piece-multiset half.
/// Kinds are sorted before splitting; equal-kind placements are strictly key
/// ordered inside a half. The only equal kind that can cross the split is
/// normalized again by the join.
/// </summary>
internal sealed class HalfConstructionEnumerator
{
    private const long FrameEstimatedBytes = 2_048;
    private const long SeenEstimatedBytes = 2_048;

    private readonly SearchBoard _board;
    private readonly PieceOccurrence[] _occurrences;
    private readonly CanonicalPlacementCatalog _catalog;
    private readonly StructuralSearchContext _context;
    private readonly SearchBitboard _requiredToCover;
    private readonly TSpinGoal _goal;
    private readonly Stack<Frame> _stack = [];
    private readonly HashSet<CompactPlacementSet> _seen = [];
    private readonly Dictionary<CellKind, IReadOnlyList<CanonicalPlacement>> _candidates = [];

    public HalfConstructionEnumerator(
        SearchBoard board,
        TSpinGoal goal,
        PieceOccurrence[] occurrences,
        CanonicalPlacementCatalog catalog,
        StructuralSearchContext context,
        bool enabled)
    {
        _board = board;
        ArgumentNullException.ThrowIfNull(goal);
        _goal = goal;
        _occurrences = occurrences ?? throw new ArgumentNullException(nameof(occurrences));
        _catalog = catalog ?? throw new ArgumentNullException(nameof(catalog));
        _context = context ?? throw new ArgumentNullException(nameof(context));
        _requiredToCover = goal.RequiredOccupied & ~board.Occupancy;
        if (enabled)
        {
            _stack.Push(new Frame(depth: 0, SearchBitboard.Empty, []));
        }
    }

    public bool IsComplete => _stack.Count == 0;

    public long EstimatedMemoryBytes
    {
        get
        {
            var stackBytes = _stack.Sum(frame =>
                FrameEstimatedBytes +
                (frame.Selected.Length * 256L) +
                ((frame.Candidates?.Count ?? 0) * 64L));
            var candidateBytes = _candidates.Values.Sum(static candidates =>
                256L + (candidates.Count * 64L));
            return 1_024 + stackBytes + candidateBytes +
                (_seen.Count * SeenEstimatedBytes);
        }
    }

    /// <summary>Consumes one frame-entry, candidate, leaf, or frame-exit step.</summary>
    public HalfConstruction? Step()
    {
        if (_stack.Count == 0)
        {
            return null;
        }

        var frame = _stack.Peek();
        if (!frame.RotationChecked)
        {
            frame.RotationChecked = true;
            if (StructuralFeasibilityPruning.SurvivingRotations(_goal, _board.Occupancy | frame.Added,
                StructuralFeasibilityPruning.InitialRotations(_goal), _context).IsZero)
            { _stack.Pop(); return null; }
        }
        if (frame.Depth == _occurrences.Length)
        {
            _stack.Pop();
            var compact = CompactPlacementSet.Create(frame.Selected);
            if (!_seen.Add(compact))
            {
                return null;
            }

            var supportDemand = CalculateStaticSupportDemand(frame.Selected, frame.Added);
            return new HalfConstruction(
                StructuralPieceCounts.From(_occurrences),
                frame.Added,
                frame.Added & _requiredToCover,
                ConstructionRelevanceValidator.ExpandOrthogonally(frame.Added),
                supportDemand,
                compact,
                frame.Selected);
        }

        if (frame.Candidates is null)
        {
            var piece = _occurrences[frame.Depth].Piece;
            if (!_candidates.TryGetValue(piece, out var candidates))
            {
                candidates = Array.AsReadOnly(_catalog.Get(piece)
                    .OrderBy(static placement => placement.Key, StringComparer.Ordinal)
                    .ToArray());
                _candidates.Add(piece, candidates);
            }

            frame.Candidates = candidates;
            return null;
        }

        if (frame.NextCandidate >= frame.Candidates.Count)
        {
            _stack.Pop();
            return null;
        }

        var placement = frame.Candidates[frame.NextCandidate++];
        if (placement.Mask.Intersects(frame.Added))
        {
            return null;
        }

        if (frame.Depth > 0 &&
            _occurrences[frame.Depth - 1].Piece == placement.Piece &&
            StringComparer.Ordinal.Compare(
                frame.Selected[^1].Key,
                placement.Key) >= 0)
        {
            return null;
        }

        var nextAdded = frame.Added | placement.Mask;
        if (new SearchBoard(_board.Occupancy | nextAdded).HasFullRows)
        {
            _context.RecordFullRowPrune();
            return null;
        }

        var nextSelected = new CanonicalPlacement[frame.Selected.Length + 1];
        frame.Selected.CopyTo(nextSelected, 0);
        nextSelected[^1] = placement;
        _stack.Push(new Frame(frame.Depth + 1, nextAdded, nextSelected));
        return null;
    }

    private SearchBitboard CalculateStaticSupportDemand(
        IReadOnlyList<CanonicalPlacement> placements,
        SearchBitboard added)
    {
        var demand = SearchBitboard.Empty;
        foreach (var placement in placements)
        {
            foreach (var cell in placement.Mask.GetOccupiedCells())
            {
                if (cell.Y > 0 && !placement.Mask.IsOccupied(cell.X, cell.Y - 1))
                {
                    demand = demand.WithCell(cell.X, cell.Y - 1);
                }
            }
        }

        return demand & ~_board.Occupancy & ~added;
    }

    private sealed class Frame(
        int depth,
        SearchBitboard added,
        CanonicalPlacement[] selected)
    {
        public int Depth { get; } = depth;

        public SearchBitboard Added { get; } = added;

        public CanonicalPlacement[] Selected { get; } = selected;

        public IReadOnlyList<CanonicalPlacement>? Candidates { get; set; }

        public int NextCandidate { get; set; }
        public bool RotationChecked { get; set; }
    }
}

public sealed record MitmMetrics(
    long LeftHalfCount,
    long RightHalfCount,
    long JoinAttempts,
    long AcceptedJoins,
    int ResidentLeftHalfCount,
    int ResidentRightHalfCount,
    long EstimatedHalfBytes);

public interface IMeetInTheMiddleStructuralCursor : IStructuralSearchCursor
{
    MitmMetrics MitmMetrics { get; }
}

public sealed class MeetInTheMiddleStructuralSolver : IMeetInTheMiddleStructuralSolver
{
    public IStructuralSearchCursor CreateCursor(StructuralSearchRequest request) =>
        new MeetInTheMiddleStructuralCursor(request);
}

/// <summary>
/// Exact, resumable structural meet-in-the-middle search.  The two sides are
/// materialized before an indexed join.  Every mutable index identifies the
/// next unprocessed item, so a state or cancellation yield never certifies
/// unfinished work as complete.
/// </summary>
public sealed class MeetInTheMiddleStructuralCursor : IMeetInTheMiddleStructuralCursor
{
    private const long HalfEstimatedBytes = 4_096;
    private const long PublishedEstimatedBytes = 2_048;
    private const long OutboxEstimatedBytes = 4_096;

    private readonly StructuralSearchRequest _request;
    private readonly StructuralSearchContext _context;
    private readonly ConstructionRelevanceValidator _relevance;
    private readonly CanonicalPlacementCatalog _catalog;
    private readonly PieceOccurrence[] _pieces;
    private readonly HalfConstructionEnumerator _leftEnumerator;
    private readonly HalfConstructionEnumerator _rightEnumerator;
    private readonly List<HalfConstruction> _left = [];
    private readonly List<HalfConstruction> _right = [];
    private readonly List<int> _allRightIndices = [];
    private readonly Dictionary<int, List<int>> _rightByRequiredCell = [];
    private readonly HashSet<CompactPlacementSet> _published = [];
    private readonly Queue<StructuralConstruction> _outbox = [];
    private readonly SearchBitboard _requiredToCover;

    private CursorPhase _phase;
    private int _rightIndexBuild;
    private int _joinLeftIndex;
    private int _joinCandidateIndex;
    private IReadOnlyList<int>? _joinCandidates;
    private IReadOnlyDictionary<CellKind, IReadOnlyList<CanonicalPlacement>>? _lineCandidates;
    private long _leftHalfCount;
    private long _rightHalfCount;
    private long _joinAttempts;
    private long _acceptedJoins;

    public MeetInTheMiddleStructuralCursor(StructuralSearchRequest request)
        : this(request, new ConstructionRelevanceValidator())
    {
    }

    internal MeetInTheMiddleStructuralCursor(
        StructuralSearchRequest request,
        ConstructionRelevanceValidator relevance)
    {
        _request = request ?? throw new ArgumentNullException(nameof(request));
        ArgumentNullException.ThrowIfNull(relevance);
        _relevance = request.RequireConstructionRelevance ? relevance : new(requireMinimality: false);
        _context = new StructuralSearchContext(request.Budget with
        {
            MaxVisitedStates = long.MaxValue,
            MaxResults = int.MaxValue,
        }, CancellationToken.None);
        _pieces = request.Goal.PieceFlowPlan.Turns
            .Take(request.Goal.SetupPieceCount)
            .Select((turn, index) => new PieceOccurrence(index, turn.Piece))
            .ToArray();
        _catalog = new CanonicalPlacementCatalog(
            request.Board,
            request.Goal.Envelope,
            request.Goal.RequiredEmpty,
            _context,
            request.CatalogCache);
        _requiredToCover = request.Goal.RequiredOccupied & ~request.Board.Occupancy;

        var sorted = _pieces
            .OrderBy(static occurrence => occurrence.Piece)
            .ThenBy(static occurrence => occurrence.Index)
            .ToArray();
        var leftCount = GetLeftCount(sorted.Length);
        var usableRoot = !request.Board.HasFullRows &&
            !request.Goal.RequiredEmpty.Intersects(request.Board.Occupancy) &&
            StructuralFeasibilityPruning.HasCapacity(request.Goal.RequiredOccupied, request.Board.Occupancy,
                StructuralPieceCounts.From(_pieces), _catalog, _context);
        _leftEnumerator = new HalfConstructionEnumerator(
            request.Board,
            request.Goal,
            sorted.Take(leftCount).ToArray(),
            _catalog,
            _context,
            usableRoot);
        _rightEnumerator = new HalfConstructionEnumerator(
            request.Board,
            request.Goal,
            sorted.Skip(leftCount).ToArray(),
            _catalog,
            _context,
            usableRoot);
        _phase = usableRoot ? CursorPhase.EnumerateLeft : CursorPhase.Complete;
    }

    public bool IsComplete => _phase == CursorPhase.Complete && _outbox.Count == 0;

    public StructuralSearchDiagnostics Diagnostics => _context.CreateDiagnostics();

    public MitmMetrics MitmMetrics => new(
        _leftHalfCount,
        _rightHalfCount,
        _joinAttempts,
        _acceptedJoins,
        _left.Count,
        _right.Count,
        MultiplySaturated(_left.Count + (long)_right.Count, HalfEstimatedBytes));

    /// <summary>
    /// Conservative retained-object accounting.  Cached catalog ownership is
    /// deliberately charged here even when another cursor also owns the cache.
    /// </summary>
    public long EstimatedMemoryBytes
    {
        get
        {
            var result = AddSaturated(8_192, _catalog.EstimatedMemoryBytes);
            result = AddSaturated(result, MitmMetrics.EstimatedHalfBytes);
            result = AddSaturated(result, _leftEnumerator.EstimatedMemoryBytes);
            result = AddSaturated(result, _rightEnumerator.EstimatedMemoryBytes);
            result = AddSaturated(result,
                MultiplySaturated(_allRightIndices.Count, 64));
            result = AddSaturated(result,
                MultiplySaturated(_rightByRequiredCell.Count, 256));
            result = AddSaturated(result,
                MultiplySaturated(_rightByRequiredCell.Values.Sum(static values => (long)values.Count), 64));
            result = AddSaturated(result,
                MultiplySaturated(_published.Count, PublishedEstimatedBytes));
            result = AddSaturated(result,
                MultiplySaturated(_outbox.Count, OutboxEstimatedBytes));
            return result;
        }
    }

    internal Action? StepCompleted { get; set; }

    public StructuralSliceResult Advance(
        SearchSliceBudget budget,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(budget);
        budget.Validate();
        cancellationToken.ThrowIfCancellationRequested();
        var started = Stopwatch.GetTimestamp();
        var startStates = TotalStates;
        var reason = StructuralYieldReason.Complete;

        while (_phase != CursorPhase.Complete)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (TotalStates - startStates >= budget.StructuralStateQuantum)
            {
                reason = StructuralYieldReason.StateQuantum;
                break;
            }

            if (_outbox.Count >= budget.StructuralResultQuantum)
            {
                reason = StructuralYieldReason.ResultQuantum;
                break;
            }

            if (Stopwatch.GetElapsedTime(started) >= budget.TimeQuantum)
            {
                reason = StructuralYieldReason.TimeQuantum;
                break;
            }

            PerformStep();
            StepCompleted?.Invoke();
        }

        // A join accepted before cancellation remains in the cursor-owned
        // outbox. Delivery is committed only after this final barrier.
        cancellationToken.ThrowIfCancellationRequested();
        var results = new List<StructuralConstruction>();
        while (_outbox.Count > 0 && results.Count < budget.StructuralResultQuantum)
        {
            results.Add(_outbox.Dequeue());
        }

        if (IsComplete)
        {
            reason = StructuralYieldReason.Complete;
        }
        else if (_phase == CursorPhase.Complete)
        {
            reason = StructuralYieldReason.ResultQuantum;
        }

        return new StructuralSliceResult(
            Array.AsReadOnly(results.ToArray()),
            Diagnostics,
            reason,
            TotalStates - startStates,
            Stopwatch.GetElapsedTime(started));
    }

    private long TotalStates => _context.LineFillStates + _context.ScaffoldStates;

    private void PerformStep()
    {
        switch (_phase)
        {
            case CursorPhase.EnumerateLeft:
                EnumerateHalfStep(_leftEnumerator, _left, isLeft: true);
                break;
            case CursorPhase.EnumerateRight:
                EnumerateHalfStep(_rightEnumerator, _right, isLeft: false);
                break;
            case CursorPhase.BuildRightIndex:
                BuildRightIndexStep();
                break;
            case CursorPhase.Join:
                JoinStep();
                break;
            case CursorPhase.Complete:
                break;
            default:
                throw new InvalidOperationException("Unknown MITM cursor phase.");
        }
    }

    private void EnumerateHalfStep(
        HalfConstructionEnumerator enumerator,
        List<HalfConstruction> destination,
        bool isLeft)
    {
        _context.VisitLineFill();
        var half = enumerator.Step();
        if (half is not null)
        {
            destination.Add(half);
            if (isLeft)
            {
                _leftHalfCount++;
            }
            else
            {
                _rightHalfCount++;
            }
        }

        if (!enumerator.IsComplete)
        {
            return;
        }

        _phase = isLeft
            ? CursorPhase.EnumerateRight
            : CursorPhase.BuildRightIndex;
    }

    private void BuildRightIndexStep()
    {
        _context.VisitLineFill();
        if (_rightIndexBuild >= _right.Count)
        {
            _phase = CursorPhase.Join;
            return;
        }

        var index = _rightIndexBuild++;
        var half = _right[index];
        _allRightIndices.Add(index);
        foreach (var cell in half.RequiredCoverage.GetOccupiedCells())
        {
            var cellIndex = (cell.Y * SearchBitboard.Width) + cell.X;
            if (!_rightByRequiredCell.TryGetValue(cellIndex, out var bucket))
            {
                bucket = [];
                _rightByRequiredCell.Add(cellIndex, bucket);
            }

            bucket.Add(index);
        }
    }

    private void JoinStep()
    {
        _context.VisitScaffold();
        if (_joinLeftIndex >= _left.Count)
        {
            _phase = CursorPhase.Complete;
            return;
        }

        if (_joinCandidates is null)
        {
            _joinCandidates = SelectRightCandidates(_left[_joinLeftIndex]);
            _joinCandidateIndex = 0;
            return;
        }

        if (_joinCandidateIndex >= _joinCandidates.Count)
        {
            _joinLeftIndex++;
            _joinCandidates = null;
            _joinCandidateIndex = 0;
            return;
        }

        var rightIndex = _joinCandidates[_joinCandidateIndex++];
        EvaluateJoin(_left[_joinLeftIndex], _right[rightIndex]);
    }

    private IReadOnlyList<int> SelectRightCandidates(HalfConstruction left)
    {
        var missing = _requiredToCover & ~left.RequiredCoverage;
        if (missing.OccupiedCount == 0)
        {
            return _allRightIndices;
        }

        List<int>? best = null;
        foreach (var cell in missing.GetOccupiedCells())
        {
            var key = (cell.Y * SearchBitboard.Width) + cell.X;
            if (!_rightByRequiredCell.TryGetValue(key, out var bucket))
            {
                return Array.Empty<int>();
            }

            if (best is null || bucket.Count < best.Count)
            {
                best = bucket;
            }
        }

        return best is null ? Array.Empty<int>() : best;
    }

    private void EvaluateJoin(HalfConstruction left, HalfConstruction right)
    {
        _joinAttempts++;
        if (left.AddedOccupancy.Intersects(right.AddedOccupancy) ||
            !CanonicalSplitIsOrdered(left.PlacementItems, right.PlacementItems))
        {
            return;
        }

        var added = left.AddedOccupancy | right.AddedOccupancy;
        if (added.Intersects(_request.Board.Occupancy) ||
            added.Intersects(_request.Goal.RequiredEmpty) ||
            !(_request.Board.Occupancy | added).ContainsAll(_request.Goal.RequiredOccupied))
        {
            return;
        }

        var setupBoard = new SearchBoard(_request.Board.Occupancy | added);
        if (StructuralFeasibilityPruning.SurvivingRotations(_request.Goal, setupBoard.Occupancy,
            StructuralFeasibilityPruning.InitialRotations(_request.Goal), _context).IsZero)
            return;
        if (setupBoard.HasFullRows)
        {
            _context.RecordFullRowPrune();
            return;
        }

        var placements = left.PlacementItems
            .Concat(right.PlacementItems)
            .OrderBy(static placement => placement.Piece)
            .ThenBy(static placement => placement.Key, StringComparer.Ordinal)
            .ToArray();
        if (placements.Length != _pieces.Length ||
            !HasExactLineFillWitness(placements))
        {
            return;
        }

        var relevance = _relevance.ValidateCore(_request.Board, _request.Goal, placements);
        if (!relevance.IsValid)
        {
            _context.RecordRelevancePrune(relevance.Status);
            return;
        }

        var placementSet = CompactPlacementSet.Create(placements);
        if (!_published.Add(placementSet))
        {
            return;
        }

        var assigned = StructuralPlacementHelpers.AssignOccurrences(placements, _pieces);
        _outbox.Enqueue(new StructuralConstruction(assigned, setupBoard));
        _acceptedJoins++;
        _context.RecordStructuralCandidate();
    }

    /// <summary>
    /// Replays the legacy line-fill MRV decisions while restricting selected
    /// children to the joined final set. A general set-cover witness is not
    /// equivalent because legacy search emits as soon as coverage reaches zero.
    /// </summary>
    private bool HasExactLineFillWitness(CanonicalPlacement[] finalPlacements)
    {
        var initialRequired = _request.Goal.Core.LineRequiredMask &
            ~_request.Board.Occupancy;
        if (initialRequired.OccupiedCount == 0)
        {
            return _request.Goal.MinLineFillPieces == 0 &&
                finalPlacements.Length <= _request.Goal.MaxRoofPieces;
        }

        _lineCandidates ??= _pieces
            .Select(static occurrence => occurrence.Piece)
            .Distinct()
            .Order()
            .ToDictionary(
                static piece => piece,
                piece => (IReadOnlyList<CanonicalPlacement>)_catalog.Get(piece)
                    .Where(placement => placement.Mask.Intersects(initialRequired))
                    .ToArray());
        var memo = new Dictionary<LineWitnessState, bool>();
        return SearchLineWitness(
            finalPlacements,
            initialRequired,
            SearchBitboard.Empty,
            StructuralPieceCounts.From(_pieces),
            used: 0,
            memo);
    }

    private bool SearchLineWitness(
        CanonicalPlacement[] finalPlacements,
        SearchBitboard remainingRequired,
        SearchBitboard added,
        StructuralPieceCounts remainingCounts,
        byte used,
        Dictionary<LineWitnessState, bool> memo)
    {
        var selectedCount = System.Numerics.BitOperations.PopCount((uint)used);
        if (remainingRequired.OccupiedCount == 0)
        {
            return selectedCount >= _request.Goal.MinLineFillPieces &&
                finalPlacements.Length - selectedCount <= _request.Goal.MaxRoofPieces;
        }

        if (selectedCount == finalPlacements.Length || remainingCounts.Total == 0)
        {
            return false;
        }

        var state = new LineWitnessState(
            remainingRequired,
            added,
            remainingCounts.Packed,
            used);
        if (memo.TryGetValue(state, out var cached))
        {
            return cached;
        }

        var mrvChoices = LineFillExactCoverSolver.SelectMrvChoices(
            _request.Board,
            _lineCandidates!,
            remainingRequired,
            added,
            remainingCounts,
            _context);
        for (var index = 0; index < finalPlacements.Length; index++)
        {
            var bit = (byte)(1 << index);
            if ((used & bit) != 0)
            {
                continue;
            }

            var placement = finalPlacements[index];
            if (!mrvChoices.Any(choice =>
                    choice.Piece == placement.Piece &&
                    choice.Placement.Mask == placement.Mask))
            {
                continue;
            }

            if (SearchLineWitness(
                    finalPlacements,
                    remainingRequired & ~placement.Mask,
                    added | placement.Mask,
                    remainingCounts.Remove(placement.Piece),
                    (byte)(used | bit),
                    memo))
            {
                memo[state] = true;
                return true;
            }
        }

        memo[state] = false;
        return false;
    }

    private static bool CanonicalSplitIsOrdered(
        IReadOnlyList<CanonicalPlacement> left,
        IReadOnlyList<CanonicalPlacement> right)
    {
        // The halves contain at most three placements. Direct comparison avoids
        // per-join LINQ arrays on the hottest path.
        for (var leftIndex = 0; leftIndex < left.Count; leftIndex++)
        {
            for (var rightIndex = 0; rightIndex < right.Count; rightIndex++)
            {
                if (left[leftIndex].Piece == right[rightIndex].Piece &&
                    StringComparer.Ordinal.Compare(
                        left[leftIndex].Key,
                        right[rightIndex].Key) >= 0)
                {
                    return false;
                }
            }
        }

        return true;
    }

    private static int GetLeftCount(int setupPieceCount) => setupPieceCount switch
    {
        0 => 0,
        1 => 0,
        2 => 1,
        3 => 1,
        4 => 2,
        5 => 2,
        6 => 3,
        _ => throw new ArgumentOutOfRangeException(nameof(setupPieceCount)),
    };

    private enum CursorPhase
    {
        EnumerateLeft,
        EnumerateRight,
        BuildRightIndex,
        Join,
        Complete,
    }

    private readonly record struct LineWitnessState(
        SearchBitboard RemainingRequired,
        SearchBitboard Added,
        ulong RemainingCounts,
        byte Used);

    private static long AddSaturated(long left, long right) =>
        left > long.MaxValue - right ? long.MaxValue : left + right;

    private static long MultiplySaturated(long left, long right) =>
        left == 0 || right == 0
            ? 0
            : left > long.MaxValue / right
                ? long.MaxValue
                : left * right;
}
