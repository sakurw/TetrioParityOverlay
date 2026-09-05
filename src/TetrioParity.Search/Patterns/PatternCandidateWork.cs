using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Patterns;

public sealed record PatternRuntimeMetrics(string Status = "Disabled", string? Diagnostic = null,
    int DatabaseTemplates = 0, bool PatternScopeComplete = false, long EmbeddingsChecked = 0,
    long MatchedEmbeddings = 0, long OrderedCalls = 0, long VerifiedConstructions = 0,
    long NewVerifiedPaths = 0, long EstimatedResidentBytes = 0, TimeSpan LoadElapsed = default);

/// <summary>
/// Optional candidate lane only. No stored witness or DB-complete flag bypasses
/// current-board ordered verification or certifies the runtime search scope.
/// </summary>
internal sealed class PatternCandidateWork : IDisposable
{
    private readonly GoalDirectedSearchRequest _request;
    private readonly PatternDatabaseLoadResult _load;
    private readonly SearchReachabilityCache _reachability;
    private readonly IEnumerator<Attempt> _attempts;
    private readonly Queue<(Attempt Attempt, PatternEmbedding Embedding, TSpinGoal Goal, PieceFlowPlan Plan)> _pending = [];
    private readonly OrderedConstructionVerifier _verifier = new();
    private readonly OrderedParityEvaluator _parity = new();
    private readonly Dictionary<(int Depth, int Clear), Counters> _counters = [];
    private bool _exhausted;
    private long _states, _matched, _ordered, _verified, _newPaths;

    internal PatternCandidateWork(GoalDirectedSearchRequest request, PieceFlowAnalysis flow,
        ConstructionPolicy policy, PatternDatabaseLoadResult load, SearchReachabilityCache reachability)
    {
        _request = request;
        _load = load;
        _reachability = reachability;
        _attempts = Enumerate(flow, policy).GetEnumerator();
        _exhausted = load.Index is null;
    }

    public bool IsComplete => _exhausted && _pending.Count == 0;
    public long States => _states;
    public long MatchedEmbeddings => _matched;
    public long OrderedCalls => _ordered;
    public long EstimatedMemoryBytes => (_load.Index?.EstimatedMemoryBytes ?? 0) + 4096 + _pending.Count * 8192L;
    public PatternRuntimeMetrics Metrics => new(_load.Status, _load.Diagnostic, _load.Index?.Database.Patterns.Count ?? 0,
        _load.Index?.Database.PatternScopeComplete ?? false, _states, _matched, _ordered, _verified, _newPaths,
        EstimatedMemoryBytes, _load.Elapsed);
    public IReadOnlyList<GeneratorExecutionMetrics> GeneratorMetrics => _counters.OrderBy(pair => pair.Key.Depth)
        .ThenByDescending(pair => pair.Key.Clear).Select(pair => new GeneratorExecutionMetrics(pair.Key.Depth, pair.Key.Clear,
            CandidateGeneratorKind.PatternDatabase, pair.Value.Advances, pair.Value.States, pair.Value.Matched,
            pair.Value.Ordered, pair.Value.NewPaths)).ToArray();

    public void Advance(SearchSliceBudget budget, CandidatePool pool, ISet<string> evaluated,
        Action<RankedTerminalPath> pathVerified, CancellationToken token)
    {
        budget.Validate();
        var started = Stopwatch.GetTimestamp();
        var startStates = _states;
        var startOrdered = _ordered;
        var startMatches = _matched;
        while (!IsComplete && Stopwatch.GetElapsedTime(started) < budget.TimeQuantum &&
            _ordered - startOrdered < budget.OrderedVerificationQuantum)
        {
            token.ThrowIfCancellationRequested();
            if (_pending.TryPeek(out var pending))
            {
                var templates = pending.Embedding.Placements.Select(placement => new PlacedPieceTemplate(
                    new PieceOccurrence(placement.OccurrenceIndex, placement.Piece), placement.Rotation,
                    placement.OriginX, placement.OriginY)).ToArray();
                var parking = pending.Embedding.Placements.Where(placement => placement.IsParking)
                    .Select(placement => placement.OccurrenceIndex).ToArray();
                var counters = Counter(pending.Attempt);
                _ordered++;
                counters.Ordered++;
                var result = _verifier.VerifyWithOptions(_request.InitialBoard, pending.Goal, templates, pending.Plan,
                    _request.MovementRules, _request.SpinRules,
                    new(_request.SearchOptions.RequireConstructionRelevance, parking), _reachability, token);
                _pending.Dequeue();
                var provenance = new CandidateProvenance(CandidateGeneratorKind.PatternDatabase,
                    pending.Embedding.Policy, PatternId: pending.Attempt.Variant.Template.PatternId);
                foreach (var construction in result.Constructions)
                {
                    _verified++;
                    if (!evaluated.Add(construction.GameplayPathKey))
                    { pool.AddProvenance(construction.GameplayPathKey, provenance); continue; }
                    var path = _parity.Evaluate(construction, _request.KnownEventAxisColumn).WithProvenance(provenance);
                    pool.Add(path);
                    pathVerified(path);
                    _newPaths++;
                    counters.NewPaths++;
                }
                continue;
            }
            if (_states - startStates >= budget.StructuralStateQuantum ||
                _matched - startMatches >= budget.StructuralResultQuantum) break;
            if (!_attempts.MoveNext()) { _exhausted = true; continue; }
            var attempt = _attempts.Current;
            var counter = Counter(attempt);
            _states++;
            counter.States++;
            counter.Advances++;
            var embedding = PatternNormalizer.Transform(attempt.Variant.PreparedTemplate, attempt.X, attempt.Y, reflect: false);
            if (!MatchesBoard(_request.InitialBoard, embedding)) continue;
            var goal = BuildGoal(embedding, attempt.Plans[0], token);
            if (goal is null) continue;
            _matched++;
            counter.Matched++;
            foreach (var plan in attempt.Plans)
                _pending.Enqueue((attempt, embedding, new TSpinGoal(goal.Core, goal.Envelope, plan,
                    goal.MinLineFillPieces, goal.LowerBandAxisColumn), plan));
        }
    }

    internal static bool MatchesBoard(SearchBoard board, PatternEmbedding embedding) =>
        board.Occupancy.ContainsAll(embedding.RequiredExistingSupport) &&
        !board.Occupancy.Intersects(embedding.AddedCells | embedding.RequiredEmpty);

    private IEnumerable<Attempt> Enumerate(PieceFlowAnalysis flow, ConstructionPolicy policy)
    {
        if (_load.Index is not { } index) yield break;
        PatternRuleSignature rules;
        try { rules = PatternRuleSignature.From(_request.MovementRules, _request.SpinRules); }
        catch (NotSupportedException) { yield break; }
        var candidates = flow.Plans.GroupBy(PieceMultiset.FromPlan).SelectMany(group =>
            index.Find(group.Key, rules, policy).Select(variant => (Variant: variant, Plans: (IReadOnlyList<PieceFlowPlan>)group.ToArray())))
            .OrderByDescending(item => item.Variant.Template.ClearCount)
            .ThenBy(item => item.Variant.SetupPieces.Count)
            .ThenBy(item => item.Variant.Template.PatternId, StringComparer.Ordinal);
        foreach (var candidate in candidates)
        {
            var template = candidate.Variant.Template;
            var minimumY = template.SourceWindowTouchesFloor ? 0 : 1;
            var maximumY = template.SourceWindowTouchesFloor ? 0 : SearchBitboard.Height - template.WindowHeight;
            for (var y = minimumY; y <= maximumY; y++)
            for (var x = 0; x <= SearchBitboard.Width - template.WindowWidth; x++)
                yield return new(candidate.Variant, candidate.Plans, x, y);
        }
    }

    private TSpinGoal? BuildGoal(PatternEmbedding embedding, PieceFlowPlan plan, CancellationToken token)
    {
        var terminal = TetrominoGeometry.CreatePose(CellKind.T, embedding.Terminal.Rotation,
            embedding.Terminal.OriginX, embedding.Terminal.OriginY, EvidenceConfidence.GeometryDerived);
        var rowsMask = SearchBitboard.Empty;
        foreach (var row in embedding.TargetClearRows)
            for (var x = 0; x < SearchBitboard.Width; x++) rowsMask = rowsMask.WithCell(x, row);
        var corners = SearchBitboard.Empty;
        foreach (var x in new[] { terminal.OriginX, terminal.OriginX + 2 })
        foreach (var y in new[] { terminal.OriginY, terminal.OriginY + 2 })
            if ((uint)x < SearchBitboard.Width && (uint)y < SearchBitboard.Height) corners = corners.WithCell(x, y);
        var structural = embedding.Placements.Where(placement => !placement.IsParking)
            .Select(placement => new PlacedPieceTemplate(new PieceOccurrence(placement.OccurrenceIndex, placement.Piece),
                placement.Rotation, placement.OriginX, placement.OriginY)).ToArray();
        var structuralBoard = new SearchBoard(_request.InitialBoard.Occupancy |
            structural.Aggregate(SearchBitboard.Empty, (mask, placement) => mask | placement.Mask));
        var line = rowsMask & ~embedding.Terminal.Mask;
        var requiredCorners = corners & structuralBoard.Occupancy;
        var core = new TSpinGoalCore(terminal, embedding.TargetClearRows, line, line | requiredCorners,
            embedding.RequiredEmpty, requiredCorners, rowsMask | embedding.Terminal.Mask | corners);
        var lower = new FixedWellLowerBandValidator().Validate(_request.InitialBoard, embedding.TargetClearRows[0]);
        if (!lower.IsValid || structuralBoard.HasFullRows) return null;
        var bound = new PieceSpecificLineFillLowerBound().CalculateBounded(_request.InitialBoard, line,
            embedding.RequiredEmpty, structural.Select(placement => placement.Piece).ToArray(), 4096, token);
        if (bound.Status == PieceSpecificLineFillLowerBoundStatus.ProvenImpossible) return null;
        var minimum = bound.MinimumPieces ?? ((line & ~_request.InitialBoard.Occupancy).OccupiedCount + 3) / 4;
        if (minimum > structural.Length) return null;
        var envelope = new AutoConstructionEnvelopeBuilder().Build(_request.InitialBoard, core, structural.Length);
        var goal = new TSpinGoal(core, envelope, plan, minimum, lower.AxisColumn);
        if (structural.Any(placement => placement.Cells.Any(cell => !envelope.Contains(cell.X, cell.Y))) ||
            !new ConstructionRelevanceValidator(_request.SearchOptions.RequireConstructionRelevance)
                .Validate(_request.InitialBoard, goal, structural).IsValid) return null;
        return goal;
    }

    private Counters Counter(Attempt attempt)
    {
        var key = (attempt.Variant.SetupPieces.Count + 1, attempt.Variant.Template.ClearCount);
        if (!_counters.TryGetValue(key, out var counters)) _counters.Add(key, counters = new());
        return counters;
    }
    public void Dispose() => _attempts.Dispose();
    private sealed record Attempt(PatternVariant Variant, IReadOnlyList<PieceFlowPlan> Plans, int X, int Y);
    private sealed class Counters { public long States, Matched, Ordered, NewPaths, Advances; }
}
