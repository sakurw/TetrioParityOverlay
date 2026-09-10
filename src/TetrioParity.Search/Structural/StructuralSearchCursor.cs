using System.Diagnostics;
using System.Numerics;
using TetrioParity.Core.Domain;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Planning;

namespace TetrioParity.Search.Structural;

public enum StructuralYieldReason { Complete, TimeQuantum, StateQuantum, ResultQuantum }

public sealed record StructuralSliceResult(
    IReadOnlyList<StructuralConstruction> Constructions,
    StructuralSearchDiagnostics Diagnostics,
    StructuralYieldReason YieldReason,
    long VisitedStates,
    TimeSpan Elapsed)
{
    public bool IsComplete => YieldReason == StructuralYieldReason.Complete;
    internal IReadOnlyList<BoundStructuralConstruction> BoundConstructions { get; init; } = [];
}

public interface IStructuralSearchCursor
{
    bool IsComplete { get; }
    long EstimatedMemoryBytes { get; }
    StructuralSearchDiagnostics Diagnostics { get; }
    StructuralSliceResult Advance(SearchSliceBudget budget, CancellationToken cancellationToken = default);
}

/// <summary>
/// Explicit line-fill and roof stacks. A quantum never unwinds a live branch, advances
/// past an unvisited child, or records a partially searched frame as dead. Cancellation
/// is checked at atomic step boundaries so the same cursor can safely resume later.
/// </summary>
public sealed class ExactStructuralSearchCursor : IStructuralSearchCursor
{
    private readonly StructuralSearchRequest _request;
    private readonly StructuralSearchContext _context;
    private readonly CanonicalPlacementCatalog _catalog;
    private readonly PieceOccurrence[] _pieces;
    private readonly LineFillSearchCursor _lineFill;
    private readonly ConstructionRelevanceValidator _relevance;
    private readonly HashSet<CompactPlacementSet> _published = [];
    private readonly Queue<StructuralConstruction> _outbox = [];
    private ScaffoldRoofSearchCursor? _roof;

    public ExactStructuralSearchCursor(StructuralSearchRequest request)
        : this(request, new ConstructionRelevanceValidator()) { }

    internal ExactStructuralSearchCursor(StructuralSearchRequest request, ConstructionRelevanceValidator relevance)
    {
        _request = request ?? throw new ArgumentNullException(nameof(request));
        _relevance = request.RequireConstructionRelevance ? relevance : new(requireMinimality: false);
        // Request state/result limits belong to the caller's cumulative ledger.
        // Memo admission remains bounded and may saturate without losing exactness.
        _context = new StructuralSearchContext(request.Budget with
        {
            MaxVisitedStates = long.MaxValue,
            MaxResults = int.MaxValue,
        }, CancellationToken.None);
        _pieces = request.Goal.PieceFlowPlan.Turns.Take(request.Goal.SetupPieceCount)
            .Select((turn, index) => new PieceOccurrence(index, turn.Piece)).ToArray();
        _catalog = new CanonicalPlacementCatalog(request.Board, request.Goal.Envelope,
            request.Goal.RequiredEmpty, _context, request.CatalogCache);
        _lineFill = new LineFillSearchCursor(request.Board, request.Goal, _pieces, _catalog, _context);
    }

    private bool WorkComplete => _lineFill.IsComplete && _roof is null;
    public bool IsComplete => WorkComplete && _outbox.Count == 0;
    internal Action? StepCompleted { get; set; }
    public StructuralSearchDiagnostics Diagnostics => _context.CreateDiagnostics();
    // Conservative retained-object accounting, not a process working-set measurement.
    public long EstimatedMemoryBytes => 4096 + _context.CanonicalPlacements * 512 +
        _context.MemoEntries * 2048 + _published.Count * 2048L +
        _lineFill.EstimatedMemoryBytes + (_roof?.EstimatedMemoryBytes ?? 0) + _outbox.Count * 4096L;

    public StructuralSliceResult Advance(SearchSliceBudget budget, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(budget);
        budget.Validate();
        cancellationToken.ThrowIfCancellationRequested();
        var started = Stopwatch.GetTimestamp();
        var startStates = _context.LineFillStates + _context.ScaffoldStates;
        var reason = StructuralYieldReason.Complete;
        while (!WorkComplete)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (_context.LineFillStates + _context.ScaffoldStates - startStates >= budget.StructuralStateQuantum)
            { reason = StructuralYieldReason.StateQuantum; break; }
            if (_outbox.Count >= budget.StructuralResultQuantum)
            { reason = StructuralYieldReason.ResultQuantum; break; }
            if (Stopwatch.GetElapsedTime(started) >= budget.TimeQuantum)
            { reason = StructuralYieldReason.TimeQuantum; break; }

            if (_roof is not null)
            {
                var construction = _roof.Step();
                if (construction is not null && _published.Add(CompactPlacementSet.Create(construction)))
                {
                    _outbox.Enqueue(construction);
                    _context.RecordStructuralCandidate();
                }
                if (_roof.IsComplete) _roof = null;
                StepCompleted?.Invoke();
                continue;
            }
            var partial = _lineFill.Step();
            if (partial is not null)
                _roof = new ScaffoldRoofSearchCursor(_request.Board, _request.Goal, partial,
                    _pieces, _catalog, _context, _relevance);
            StepCompleted?.Invoke();
        }
        // Cancellation after a leaf has been consumed cannot lose its result:
        // delivery is committed only after this final cancellation barrier.
        cancellationToken.ThrowIfCancellationRequested();
        var results = new List<StructuralConstruction>();
        while (_outbox.Count > 0 && results.Count < budget.StructuralResultQuantum)
            results.Add(_outbox.Dequeue());
        if (IsComplete) reason = StructuralYieldReason.Complete;
        else if (WorkComplete) reason = StructuralYieldReason.ResultQuantum;
        return new(Array.AsReadOnly(results.ToArray()), Diagnostics, reason,
            _context.LineFillStates + _context.ScaffoldStates - startStates,
            Stopwatch.GetElapsedTime(started));
    }
}

internal interface ILineFillSearchCursor
{
    bool IsComplete { get; }
    long EstimatedMemoryBytes { get; }
    PartialConstruction? Step();
}

internal sealed class LineFillSearchCursor : ILineFillSearchCursor
{
    private readonly bool _useIndexedMrv;
    private readonly SearchBoard _board;
    private readonly TSpinGoal _goal;
    private readonly IReadOnlyList<PieceOccurrence> _pieces;
    private readonly CanonicalPlacementCatalog _catalog;
    private readonly StructuralSearchContext _context;
    private readonly Stack<Frame> _stack = [];
    private readonly HashSet<StateKey> _dead = [];
    private readonly HashSet<CompactPlacementSet> _emitted = [];
    private IReadOnlyDictionary<CellKind, IReadOnlyList<CanonicalPlacement>>? _candidates;

    public LineFillSearchCursor(SearchBoard board, TSpinGoal goal, IReadOnlyList<PieceOccurrence> pieces,
        CanonicalPlacementCatalog catalog, StructuralSearchContext context, bool useIndexedMrv = false)
    {
        _board = board; _goal = goal; _pieces = pieces; _catalog = catalog; _context = context;
        _useIndexedMrv = useIndexedMrv;
        if (!board.HasFullRows && !goal.RequiredEmpty.Intersects(board.Occupancy))
            _stack.Push(new Frame(goal.Core.LineRequiredMask & ~board.Occupancy,
                SearchBitboard.Empty, StructuralPieceCounts.From(pieces), [], StructuralFeasibilityPruning.InitialRotations(goal)));
    }

    public bool IsComplete => _stack.Count == 0;
    public long EstimatedMemoryBytes => _stack.Sum(frame => 512L + frame.Selected.Length * 256L +
        (frame.Choices?.Count ?? 0) * 192L) + _emitted.Count * 2048L;

    public PartialConstruction? Step()
    {
        if (IsComplete) return null;
        var frame = _stack.Peek();
        if (!frame.Entered)
        {
            _context.VisitLineFill();
            frame.Entered = true;
            frame.RotationBits = StructuralFeasibilityPruning.SurvivingRotations(_goal,
                _board.Occupancy | frame.Added, frame.RotationBits, _context);
            if (frame.RotationBits.IsZero) { CompleteFrame(false); return null; }
            if (frame.Required.OccupiedCount == 0)
            {
                var key = CompactPlacementSet.Create(frame.Selected);
                PartialConstruction? partial = null;
                if (_emitted.Add(key))
                {
                    var assigned = StructuralPlacementHelpers.AssignOccurrences(frame.Selected, _pieces);
                    partial = new PartialConstruction(assigned, new SearchBoard(_board.Occupancy | frame.Added),
                        StructuralPlacementHelpers.RemainingOccurrences(_pieces, assigned));
                    _context.RecordLineFillPartial();
                }
                CompleteFrame(found: true);
                return partial;
            }
            if (_context.IsMemoized(_dead, frame.Key)) { CompleteFrame(false); return null; }
            if (frame.Remaining.Total == 0) { CompleteFrame(false); return null; }
            if (!StructuralFeasibilityPruning.HasCapacity(frame.Required, _board.Occupancy | frame.Added,
                frame.Remaining, _catalog, _context)) { CompleteFrame(false); return null; }
            if (_useIndexedMrv)
            {
                frame.Choices = IndexedStructuralMrv.LineFill(_board, _catalog, frame.Required, frame.Added,
                    frame.Remaining, _context);
                return null;
            }
            _candidates ??= _pieces.Select(piece => piece.Piece).Distinct().Order().ToDictionary(
                piece => piece, piece => (IReadOnlyList<CanonicalPlacement>)_catalog.Get(piece)
                    .Where(placement => placement.Mask.Intersects(_goal.Core.LineRequiredMask & ~_board.Occupancy)).ToArray());
            frame.Choices = LineFillExactCoverSolver.SelectMrvChoices(_board, _candidates,
                frame.Required, frame.Added, frame.Remaining, _context);
            return null;
        }
        if (frame.Choices is null || frame.NextChoice >= frame.Choices.Count)
        { CompleteFrame(frame.Found); return null; }
        var choice = frame.Choices[frame.NextChoice++];
        if (choice.Placement.Mask.Intersects(frame.Added)) return null;
        var added = frame.Added | choice.Placement.Mask;
        if (new SearchBoard(_board.Occupancy | added).HasFullRows)
        { _context.RecordFullRowPrune(); return null; }
        _stack.Push(new Frame(frame.Required & ~choice.Placement.Mask, added,
            frame.Remaining.Remove(choice.Piece), frame.Selected.Append(choice.Placement).ToArray(), frame.RotationBits));
        return null;
    }

    private void CompleteFrame(bool found)
    {
        var frame = _stack.Pop();
        // A live frame is never inserted here. Budget/cancel leaves the stack intact.
        if (!found) _context.TryRemember(_dead, frame.Key);
        if (found && _stack.TryPeek(out var parent)) parent.Found = true;
    }

    private readonly record struct StateKey(SearchBitboard Required, ulong Counts, SearchBitboard Added, BigInteger RotationBits);
    private sealed class Frame(SearchBitboard required, SearchBitboard added,
        StructuralPieceCounts remaining, CanonicalPlacement[] selected, BigInteger rotationBits)
    {
        public SearchBitboard Required { get; } = required;
        public SearchBitboard Added { get; } = added;
        public StructuralPieceCounts Remaining { get; } = remaining;
        public CanonicalPlacement[] Selected { get; } = selected;
        public BigInteger RotationBits { get; set; } = rotationBits;
        public StateKey Key => new(Required, Remaining.Packed, Added, RotationBits);
        public IReadOnlyList<LineFillExactCoverSolver.LineFillChoice>? Choices { get; set; }
        public int NextChoice { get; set; }
        public bool Entered { get; set; }
        public bool Found { get; set; }
    }
}

internal sealed class ScaffoldRoofSearchCursor
{
    private readonly bool _useIndexedMrv;
    private readonly SearchBoard _board;
    private readonly TSpinGoal _goal;
    private readonly IReadOnlyList<PieceOccurrence> _pieces;
    private readonly CanonicalPlacementCatalog _catalog;
    private readonly StructuralSearchContext _context;
    private readonly ConstructionRelevanceValidator _relevance;
    private readonly SearchBitboard _baseAnchor;
    private readonly Stack<Frame> _stack = [];
    private readonly HashSet<StateKey> _completed = [];
    private IReadOnlyDictionary<CellKind, IReadOnlyList<CanonicalPlacement>>? _candidates;

    public ScaffoldRoofSearchCursor(SearchBoard board, TSpinGoal goal, PartialConstruction partial,
        IReadOnlyList<PieceOccurrence> pieces, CanonicalPlacementCatalog catalog,
        StructuralSearchContext context, ConstructionRelevanceValidator relevance, bool useIndexedMrv = false)
    {
        _board = board; _goal = goal; _pieces = pieces; _catalog = catalog; _context = context; _relevance = relevance;
        _useIndexedMrv = useIndexedMrv;
        _baseAnchor = ConstructionRelevanceValidator.DependencyAnchor(goal);
        if (partial.Placements.Count >= goal.MinLineFillPieces && partial.RemainingOccurrences.Count <= goal.MaxRoofPieces)
        {
            var selected = partial.Placements.Select(StructuralPlacementHelpers.ToCanonical).ToArray();
            _stack.Push(new Frame(StructuralPlacementHelpers.Union(selected),
                StructuralPieceCounts.From(partial.RemainingOccurrences), selected, StructuralFeasibilityPruning.InitialRotations(goal)));
        }
    }

    public bool IsComplete => _stack.Count == 0;
    public long EstimatedMemoryBytes => _stack.Sum(frame => 1024L + frame.Selected.Length * 256L +
        (frame.Choices?.Count ?? 0) * 192L);

    public StructuralConstruction? Step()
    {
        if (IsComplete) return null;
        var frame = _stack.Peek();
        if (!frame.Entered)
        {
            _context.VisitScaffold();
            frame.Entered = true;
            var currentBoard = new SearchBoard(_board.Occupancy | frame.Added);
            frame.RotationBits = StructuralFeasibilityPruning.SurvivingRotations(_goal,
                currentBoard.Occupancy, frame.RotationBits, _context);
            if (frame.RotationBits.IsZero) { CompleteFrame(); return null; }
            if (frame.Remaining.Total == 0)
            {
                StructuralConstruction? result = null;
                if (currentBoard.Occupancy.ContainsAll(_goal.RequiredOccupied))
                {
                    var relevance = _relevance.ValidateCore(_board, _goal, frame.Selected);
                    if (relevance.IsValid)
                        result = new StructuralConstruction(StructuralPlacementHelpers.AssignOccurrences(frame.Selected, _pieces), currentBoard);
                    else _context.RecordRelevancePrune(relevance.Status);
                }
                CompleteFrame();
                return result;
            }
            if (_context.IsMemoized(_completed, frame.Key)) { CompleteFrame(); return null; }
            if (!StructuralFeasibilityPruning.HasCapacity(_goal.RequiredOccupied, currentBoard.Occupancy,
                frame.Remaining, _catalog, _context)) { CompleteFrame(); return null; }
            if (_useIndexedMrv)
            {
                frame.Choices = IndexedStructuralMrv.Roof(_board, _catalog,
                    _goal.RequiredOccupied & ~currentBoard.Occupancy, frame.Added, frame.Remaining, _baseAnchor, _context);
                return null;
            }
            _candidates ??= _pieces.Select(piece => piece.Piece).Distinct().Order()
                .ToDictionary(piece => piece, piece => _catalog.Get(piece));
            var missing = _goal.RequiredOccupied & ~currentBoard.Occupancy;
            if (missing.OccupiedCount > 4 * frame.Remaining.Total ||
                !ScaffoldAndRoofSolver.CanCoverEveryMissingCell(_board, _candidates, missing,
                    frame.Added, frame.Remaining, _context))
            { CompleteFrame(); return null; }
            var anchor = _baseAnchor | frame.Added;
            var choices = new List<CanonicalPlacement>();
            foreach (var piece in StructuralPlacementHelpers.PlayablePieces)
            {
                if (frame.Remaining.Get(piece) == 0) continue;
                foreach (var placement in _candidates[piece])
                {
                    if (placement.Mask.Intersects(frame.Added) ||
                        (frame.Remaining.Total == 1 && !placement.Mask.ContainsAll(missing)) ||
                        !ConstructionRelevanceValidator.MasksTouch(placement.Mask, anchor)) continue;
                    if (new SearchBoard(currentBoard.Occupancy | placement.Mask).HasFullRows)
                    { _context.RecordFullRowPrune(); continue; }
                    choices.Add(placement);
                }
            }
            frame.Choices = choices;
            return null;
        }
        if (frame.Choices is null || frame.NextChoice >= frame.Choices.Count)
        { CompleteFrame(); return null; }
        var choice = frame.Choices[frame.NextChoice++];
        var selected = frame.Selected.Append(choice).ToArray();
        if (frame.Remaining.Total == 1 && !ConstructionRelevanceValidator.HasStaticSupportOrder(_board, selected)) return null;
        _stack.Push(new Frame(frame.Added | choice.Mask, frame.Remaining.Remove(choice.Piece), selected, frame.RotationBits));
        return null;
    }

    private void CompleteFrame()
    {
        var frame = _stack.Pop();
        // Completed-success memo is also safe: every emitted result is retained by the
        // owning structural cursor. No visited-but-unfinished state is cached.
        if (frame.Remaining.Total > 0) _context.TryRemember(_completed, frame.Key);
    }

    private readonly record struct StateKey(ulong Counts, SearchBitboard Added, CompactPlacementSet Placements, BigInteger RotationBits);
    private sealed class Frame(SearchBitboard added, StructuralPieceCounts remaining, CanonicalPlacement[] selected, BigInteger rotationBits)
    {
        public SearchBitboard Added { get; } = added;
        public StructuralPieceCounts Remaining { get; } = remaining;
        public CanonicalPlacement[] Selected { get; } = selected;
        public BigInteger RotationBits { get; set; } = rotationBits;
        public StateKey Key => new(Remaining.Packed, Added, CompactPlacementSet.Create(Selected), RotationBits);
        public IReadOnlyList<CanonicalPlacement>? Choices { get; set; }
        public int NextChoice { get; set; }
        public bool Entered { get; set; }
    }
}
