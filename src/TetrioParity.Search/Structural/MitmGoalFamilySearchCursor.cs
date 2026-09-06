using System.Diagnostics;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Planning;

namespace TetrioParity.Search.Structural;

/// <summary>Ordered-plan binding adapter; each MITM geometry retains its own exact frontier.</summary>
internal sealed class MitmGoalFamilySearchCursor : IStructuralSearchCursor
{
    private readonly SearchBoard _board;
    private readonly GoalPlanBinding[] _bindings;
    private readonly SearchBudget _budget;
    private readonly PlacementCatalogCache? _catalog;
    private readonly bool _requireConstructionRelevance;
    private readonly Queue<BoundStructuralConstruction> _outbox = [];
    private IMeetInTheMiddleStructuralCursor? _cursor;
    private int _index;
    private StructuralSearchDiagnostics _completed = new(0, 0, 0, 0, 0, 0, 0, 0, 0);
    private MitmMetrics _completedMitm = new(0, 0, 0, 0, 0, 0, 0);

    public MitmGoalFamilySearchCursor(SearchBoard board, IReadOnlyList<GoalPlanBinding> bindings,
        SearchBudget budget, PlacementCatalogCache? catalog = null, bool requireConstructionRelevance = true)
    {
        if (bindings.Count == 0 || bindings.Any(binding => binding.CompatiblePlans.Count == 0))
            throw new ArgumentException("Nonempty bindings are required.", nameof(bindings));
        _board = board;
        _bindings = bindings.Select(binding => binding with
        { CompatiblePlans = Array.AsReadOnly(binding.CompatiblePlans.ToArray()) }).ToArray();
        _budget = budget;
        _catalog = catalog;
        _requireConstructionRelevance = requireConstructionRelevance;
    }
    private bool WorkComplete => _index >= _bindings.Length;
    public bool IsComplete => WorkComplete && _outbox.Count == 0;
    public StructuralSearchDiagnostics Diagnostics => Sum(_completed, _cursor?.Diagnostics);
    public MitmMetrics MitmMetrics => Add(_completedMitm, _cursor?.MitmMetrics);
    public long EstimatedMemoryBytes => 8192 + _bindings.Sum(binding => 1024L + binding.CompatiblePlans.Count * 512L) +
        (_cursor?.EstimatedMemoryBytes ?? 0) + _outbox.Count * 8192L;

    public StructuralSliceResult Advance(SearchSliceBudget budget, CancellationToken cancellationToken = default)
    {
        budget.Validate();
        cancellationToken.ThrowIfCancellationRequested();
        var started = Stopwatch.GetTimestamp();
        var before = Diagnostics.LineFillStates + Diagnostics.ScaffoldStates;
        var reason = StructuralYieldReason.Complete;
        while (!WorkComplete)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var states = budget.StructuralStateQuantum - (Diagnostics.LineFillStates + Diagnostics.ScaffoldStates - before);
            var time = budget.TimeQuantum - Stopwatch.GetElapsedTime(started);
            if (states <= 0) { reason = StructuralYieldReason.StateQuantum; break; }
            if (_outbox.Count >= budget.StructuralResultQuantum) { reason = StructuralYieldReason.ResultQuantum; break; }
            if (time <= TimeSpan.Zero) { reason = StructuralYieldReason.TimeQuantum; break; }
            _cursor ??= new MeetInTheMiddleStructuralCursor(new(_board,
                _bindings[_index].StructuralGoal(_bindings[_index].CompatiblePlans[0]), _budget)
                { CatalogCache = _catalog, RequireConstructionRelevance = _requireConstructionRelevance });
            var slice = _cursor.Advance(new(time, states, budget.StructuralResultQuantum - _outbox.Count,
                budget.OrderedVerificationQuantum), cancellationToken);
            foreach (var result in slice.Constructions)
                _outbox.Enqueue(new(_bindings[_index], result, new(CandidateGeneratorKind.GoalDirectedMitm)));
            if (_cursor.IsComplete)
            {
                _completed = Sum(_completed, _cursor.Diagnostics);
                _completedMitm = Add(_completedMitm, _cursor.MitmMetrics) with
                { ResidentLeftHalfCount = 0, ResidentRightHalfCount = 0, EstimatedHalfBytes = 0 };
                _cursor = null;
                _index++;
            }
        }
        cancellationToken.ThrowIfCancellationRequested();
        var results = new List<BoundStructuralConstruction>();
        while (_outbox.Count > 0 && results.Count < budget.StructuralResultQuantum) results.Add(_outbox.Dequeue());
        if (IsComplete) reason = StructuralYieldReason.Complete;
        else if (WorkComplete) reason = StructuralYieldReason.ResultQuantum;
        return new(Array.AsReadOnly(results.Select(result => result.Construction).ToArray()), Diagnostics, reason,
            Diagnostics.LineFillStates + Diagnostics.ScaffoldStates - before, Stopwatch.GetElapsedTime(started))
        { BoundConstructions = Array.AsReadOnly(results.ToArray()) };
    }

    private static StructuralSearchDiagnostics Sum(StructuralSearchDiagnostics a, StructuralSearchDiagnostics? b) => b is null ? a :
        new(a.LineFillStates + b.LineFillStates, a.ScaffoldStates + b.ScaffoldStates,
            a.TranspositionHits + b.TranspositionHits, a.MemoEntries + b.MemoEntries,
            a.CanonicalPlacements + b.CanonicalPlacements, a.LineFillPartials + b.LineFillPartials,
            a.StructuralCandidates + b.StructuralCandidates, a.FullRowPrunes + b.FullRowPrunes, a.RelevancePrunes + b.RelevancePrunes)
        { Pruning = a.Pruning + b.Pruning };
    private static MitmMetrics Add(MitmMetrics a, MitmMetrics? b) => b is null ? a : new(
        a.LeftHalfCount + b.LeftHalfCount, a.RightHalfCount + b.RightHalfCount,
        a.JoinAttempts + b.JoinAttempts, a.AcceptedJoins + b.AcceptedJoins,
        a.ResidentLeftHalfCount + b.ResidentLeftHalfCount, a.ResidentRightHalfCount + b.ResidentRightHalfCount,
        a.EstimatedHalfBytes + b.EstimatedHalfBytes);
}
