using System.Diagnostics;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Planning;

namespace TetrioParity.Search.Structural;

internal sealed record BoundStructuralConstruction(GoalPlanBinding Binding, StructuralConstruction Construction,
    CandidateProvenance? Provenance = null);

/// <summary>One line-fill frontier feeds each exact roof alternative, then each ordered plan.</summary>
public sealed class GoalFamilySearchCursor : IStructuralSearchCursor
{
    private readonly SearchBoard _board;
    private readonly GoalPlanBinding[] _bindings;
    private readonly TSpinGoal[] _goals;
    private readonly PieceOccurrence[] _pieces;
    private readonly StructuralSearchContext _context;
    private readonly CanonicalPlacementCatalog _catalog;
    private readonly ILineFillSearchCursor _lineFill;
    private readonly ConstructionRelevanceValidator _relevance;
    private readonly HashSet<(int Alternative, CompactPlacementSet Placements)> _published = [];
    private readonly Queue<BoundStructuralConstruction> _outbox = [];
    private PartialConstruction? _partial;
    private ScaffoldRoofSearchCursor? _roof;
    private int _alternative;

    public GoalFamilySearchCursor(SearchBoard board, IReadOnlyList<GoalPlanBinding> bindings,
        SearchBudget? budget = null, bool requireConstructionRelevance = true)
        : this(board, bindings, budget ?? new(), null, requireConstructionRelevance) { }

    internal GoalFamilySearchCursor(SearchBoard board, IReadOnlyList<GoalPlanBinding> bindings,
        SearchBudget budget, PlacementCatalogCache? catalogCache, bool requireConstructionRelevance = true,
        SearchResearchMethod researchMethod = SearchResearchMethod.None, SearchResearchCounters? researchCounters = null)
    {
        if (bindings.Count == 0 || bindings.Any(binding => binding.CompatiblePlans.Count == 0))
            throw new ArgumentException("A goal family requires nonempty plan bindings.", nameof(bindings));
        _board = board;
        _relevance = new(requireConstructionRelevance);
        _bindings = bindings.Select(binding => binding with
            { CompatiblePlans = Array.AsReadOnly(binding.CompatiblePlans.ToArray()) }).ToArray();
        var key = LineFillProblemKey.Create(board, _bindings[0].Geometry);
        if (_bindings.Any(binding => LineFillProblemKey.Create(board, binding.Geometry) != key))
            throw new ArgumentException("Only exactly equal line-fill problems may share a frontier.", nameof(bindings));
        foreach (var binding in _bindings)
            foreach (var plan in binding.CompatiblePlans) _ = binding.StructuralGoal(plan);
        _goals = _bindings.Select(binding => binding.StructuralGoal(binding.CompatiblePlans[0])).ToArray();
        _pieces = _goals[0].PieceFlowPlan.Turns.Take(_goals[0].SetupPieceCount)
            .Select((turn, index) => new PieceOccurrence(index, turn.Piece)).ToArray();
        _context = new(budget with { MaxVisitedStates = long.MaxValue, MaxResults = int.MaxValue }, CancellationToken.None);
        _catalog = new(board, _goals[0].Envelope, _goals[0].RequiredEmpty, _context, catalogCache);
        _lineFill = researchMethod is SearchResearchMethod.Bfws or SearchResearchMethod.AlternationNovelty
            ? new NoveltyLineFillCursor(board, _goals[0], _pieces, _catalog, _context,
                researchMethod == SearchResearchMethod.AlternationNovelty, researchCounters ?? new())
            : new LineFillSearchCursor(board, _goals[0], _pieces, _catalog, _context, useIndexedMrv: true);
    }

    private bool WorkComplete => _lineFill.IsComplete && _partial is null && _roof is null;
    public bool IsComplete => WorkComplete && _outbox.Count == 0;
    public long LineFillReuses { get; private set; }
    public long PlanBindingsReused => _bindings.Sum(binding => Math.Max(0, binding.CompatiblePlans.Count - 1));
    public StructuralSearchDiagnostics Diagnostics => _context.CreateDiagnostics();
    public long EstimatedMemoryBytes => 8192 + _bindings.Sum(binding => 1024L + binding.CompatiblePlans.Count * 512L) +
        _catalog.EstimatedMemoryBytes + _lineFill.EstimatedMemoryBytes + (_roof?.EstimatedMemoryBytes ?? 0) +
        _published.Count * 160L + _outbox.Count * 8192L + _context.MemoEntries * 1024L;

    public StructuralSliceResult Advance(SearchSliceBudget budget, CancellationToken cancellationToken = default)
    {
        budget.Validate();
        cancellationToken.ThrowIfCancellationRequested();
        var started = Stopwatch.GetTimestamp();
        var startStates = Diagnostics.LineFillStates + Diagnostics.ScaffoldStates;
        var reason = StructuralYieldReason.Complete;
        while (!WorkComplete)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (Diagnostics.LineFillStates + Diagnostics.ScaffoldStates - startStates >= budget.StructuralStateQuantum)
            { reason = StructuralYieldReason.StateQuantum; break; }
            if (_outbox.Count >= budget.StructuralResultQuantum)
            { reason = StructuralYieldReason.ResultQuantum; break; }
            if (Stopwatch.GetElapsedTime(started) >= budget.TimeQuantum)
            { reason = StructuralYieldReason.TimeQuantum; break; }
            if (_roof is not null)
            {
                var construction = _roof.Step();
                if (construction is not null && _published.Add((_alternative, CompactPlacementSet.Create(construction))))
                {
                    _outbox.Enqueue(new(_bindings[_alternative], construction));
                    _context.RecordStructuralCandidate();
                }
                if (_roof.IsComplete) { _roof = null; _alternative++; }
                continue;
            }
            if (_partial is not null)
            {
                if (_alternative >= _goals.Length) { _partial = null; continue; }
                if (_alternative > 0) LineFillReuses++;
                _roof = new(_board, _goals[_alternative], _partial, _pieces, _catalog, _context,
                    _relevance, useIndexedMrv: true);
                continue;
            }
            _partial = _lineFill.Step();
            _alternative = 0;
        }
        cancellationToken.ThrowIfCancellationRequested();
        var results = new List<BoundStructuralConstruction>();
        while (_outbox.Count > 0 && results.Count < budget.StructuralResultQuantum) results.Add(_outbox.Dequeue());
        if (IsComplete) reason = StructuralYieldReason.Complete;
        else if (WorkComplete) reason = StructuralYieldReason.ResultQuantum;
        return new(Array.AsReadOnly(results.Select(result => result.Construction).ToArray()), Diagnostics, reason,
            Diagnostics.LineFillStates + Diagnostics.ScaffoldStates - startStates, Stopwatch.GetElapsedTime(started))
        { BoundConstructions = Array.AsReadOnly(results.ToArray()) };
    }
}
