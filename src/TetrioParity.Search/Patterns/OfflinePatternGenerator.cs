using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Patterns;

public sealed record PatternSeedBoard(string Id, SearchBoard Board);

public sealed record OfflinePatternGenerationOptions(
    int MaxTotalPieces = 2,
    int WindowWidth = 10,
    int WindowHeight = 8,
    ConstructionPolicy Policy = ConstructionPolicy.StrictRelevant,
    long MaxStates = 2_000_000,
    long MaxOrderedCalls = 100_000,
    int MaxPatterns = 10_000,
    long MaxEstimatedResidentBytes = 256L * 1024 * 1024,
    TimeSpan? TimeLimit = null,
    IReadOnlyList<int>? ClearCounts = null,
    IReadOnlyList<RotationState>? TerminalOrientations = null)
{
    internal OfflinePatternGenerationOptions Snapshot() => this with
    {
        ClearCounts = ClearCounts is null ? null : Array.AsReadOnly(ClearCounts.ToArray()),
        TerminalOrientations = TerminalOrientations is null ? null : Array.AsReadOnly(TerminalOrientations.ToArray()),
    };

    public OfflinePatternGenerationOptions Validate()
    {
        if (MaxTotalPieces is < 1 or > 7 || WindowWidth is < 1 or > 10 || WindowHeight is < 1 or > 40 ||
            !Enum.IsDefined(Policy) || MaxStates <= 0 || MaxOrderedCalls <= 0 || MaxPatterns <= 0 ||
            MaxEstimatedResidentBytes <= 0 || TimeLimit is { } time && time <= TimeSpan.Zero ||
            ClearCounts is { } clears && (clears.Count == 0 || clears.Any(count => count is < 1 or > 3)) ||
            TerminalOrientations is { } rotations && (rotations.Count == 0 || rotations.Any(rotation => !Enum.IsDefined(rotation))))
            throw new ArgumentOutOfRangeException(nameof(MaxTotalPieces));
        return this;
    }
}

public sealed record OfflinePatternGenerationResult(IReadOnlyList<TSpinConstructionTemplate> Templates,
    bool PatternScopeComplete, string StopReason, long States, long OrderedCalls,
    long VerifiedConstructions, long Goals, long PeakEstimatedResidentBytes, TimeSpan Elapsed)
{
    public IReadOnlyList<PatternSourceReceipt> Sources { get; init; } = [];
    public IReadOnlyDictionary<string, long> Rejections { get; init; } = new Dictionary<string, long>();
    public long ExaminedConstructions { get; init; }
}

/// <summary>
/// Offline finite grammar: explicit seed boards x every setup multiset x every
/// distinct no-HOLD ordering x selected terminal goals. Runtime flow is re-proved.
/// Time/state/memory stops preserve partial patterns but never certify the grammar.
/// </summary>
public sealed partial class OfflinePatternGenerator
{
    private static readonly CellKind[] Kinds = [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.T, CellKind.Z];

    public OfflinePatternGenerationResult Generate(IEnumerable<PatternSeedBoard> seeds,
        OfflinePatternGenerationOptions options, MovementRuleProfile movement, SpinRuleProfile spin,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(seeds);
        options = options.Snapshot().Validate();
        _ = PatternRuleSignature.From(movement, spin);
        var seedCopy = seeds.Take(10_001).OrderBy(seed => seed.Id, StringComparer.Ordinal).ToArray();
        if (seedCopy.Length > 10_000)
            throw new ArgumentException("At most 10,000 explicit seed boards are supported.", nameof(seeds));
        if (seedCopy.Length == 0 || seedCopy.Any(seed => string.IsNullOrWhiteSpace(seed.Id) || seed.Board.HasFullRows) ||
            seedCopy.Select(seed => seed.Id).Distinct(StringComparer.Ordinal).Count() != seedCopy.Length)
            throw new ArgumentException("Unique nonempty seed identities and boards without full rows are required.", nameof(seeds));
        var run = new GenerationRun(options, movement, spin, cancellationToken);
        return run.Execute(seedCopy);
    }

    private sealed class GenerationRun(OfflinePatternGenerationOptions options,
        MovementRuleProfile movement, SpinRuleProfile spin, CancellationToken token)
    {
        private readonly long _started = Stopwatch.GetTimestamp();
        private readonly Dictionary<string, TSpinConstructionTemplate> _patterns = new(StringComparer.Ordinal);
        private readonly SearchReachabilityCache _reachability = new(8L * 1024 * 1024);
        private readonly PlacementCatalogCache _catalog = new(8L * 1024 * 1024);
        private readonly TerminalTGoalGenerator _goals = new();
        private readonly OrderedConstructionVerifier _ordered = new();
        private readonly ParkingConstructionVerifier _parking = new();
        private long _states, _orderedCalls, _verified, _goalCount, _patternBytes, _peakMemory;
        private long _seedBytes, _planBytes, _structuralFrontierBytes;
        private string? _stop;

        public OfflinePatternGenerationResult Execute(IReadOnlyList<PatternSeedBoard> seeds)
        {
            _seedBytes = seeds.Sum(seed => 1024L + seed.Id.Length * 2L);
            foreach (var seed in seeds)
            {
                if (Stop()) break;
                for (var setup = 0; setup < options.MaxTotalPieces && !Stop(); setup++)
                foreach (var fullKinds in Multisets(setup, 0, []))
                {
                    if (Stop()) break;
                    var fullPlans = Orders(fullKinds).Select(Plan).ToArray();
                    _planBytes = fullPlans.Length * 4096L;
                    var maxParking = options.Policy switch { ConstructionPolicy.ExactOneParking => 1,
                        ConstructionPolicy.HeuristicTwoParking => 2, _ => 0 };
                    for (var parkingCount = 0; parkingCount <= Math.Min(maxParking, setup) && !Stop(); parkingCount++)
                    foreach (var removed in PieceMultiset.From(fullKinds).Subsets(parkingCount))
                    {
                        if (Stop()) break;
                        var carrier = GoalPlanBinding.CreateStructuralPlan(fullPlans[0], removed);
                        foreach (var clear in (options.ClearCounts ?? [3, 2, 1]).Distinct().OrderDescending())
                        {
                            if (Stop()) break;
                            foreach (var step in _goals.GenerateProgressively(seed.Board, carrier, movement, spin, clear, token))
                            {
                                if (Stop()) break;
                                if (step is null || options.TerminalOrientations is { } rotations &&
                                    !rotations.Contains(step.TerminalT.Rotation)) continue;
                                _goalCount++;
                                var binding = new GoalPlanBinding(step.Geometry, fullPlans, removed);
                                var cursor = new GoalFamilySearchCursor(seed.Board, [binding],
                                    new SearchBudget(MaxMemoEntries: 10_000), _catalog);
                                while (!cursor.IsComplete && !Stop(cursor.EstimatedMemoryBytes))
                                {
                                    var slice = cursor.Advance(Budget(), token);
                                    _states += slice.VisitedStates;
                                    _structuralFrontierBytes = cursor.EstimatedMemoryBytes;
                                    foreach (var structural in slice.Constructions)
                                    foreach (var fullPlan in fullPlans)
                                    {
                                        if (Stop()) break;
                                        Bind(seed.Board, binding, structural, fullPlan, parkingCount);
                                    }
                                    _structuralFrontierBytes = 0;
                                }
                            }
                        }
                    }
                }
            }
            var complete = _stop is null && options.Policy != ConstructionPolicy.HeuristicTwoParking;
            return new(Array.AsReadOnly(_patterns.Values.OrderBy(pattern => pattern.PatternId, StringComparer.Ordinal).ToArray()),
                complete, _stop ?? (complete ? "FiniteSeedGrammarExhausted" : "HeuristicParkingScope"),
                _states, _orderedCalls, _verified, _goalCount, _peakMemory, Stopwatch.GetElapsedTime(_started));
        }

        private void Bind(SearchBoard board, GoalPlanBinding binding, StructuralConstruction structural,
            PieceFlowPlan fullPlan, int parkingCount)
        {
            var carrier = binding.StructuralPlan(fullPlan);
            var occurrences = carrier.Turns.Take(carrier.TotalPieceCount - 1)
                .Select((turn, index) => new PieceOccurrence(index, turn.Piece)).ToArray();
            var templates = StructuralPlacementHelpers.AssignOccurrences(
                structural.Placements.Select(StructuralPlacementHelpers.ToCanonical), occurrences);
            var goal = binding.FullGoal(fullPlan);
            var policy = parkingCount switch { 1 => ConstructionPolicy.ExactOneParking,
                2 => ConstructionPolicy.HeuristicTwoParking, _ => ConstructionPolicy.StrictRelevant };
            if (parkingCount == 0)
            {
                _orderedCalls++;
                var result = _ordered.Verify(board, goal, templates, fullPlan, movement, spin, _reachability, token);
                foreach (var candidate in result.Constructions) Emit(board, candidate, policy);
            }
            else
            {
                var cursor = _parking.CreateCursor(board, goal, templates, fullPlan, movement, spin, policy, true, null, _reachability);
                while (!cursor.IsComplete && !Stop(cursor.EstimatedMemoryBytes))
                {
                    var before = cursor.Metrics;
                    ParkingVerificationSlice slice;
                    try { slice = cursor.Advance(Budget(), token); }
                    finally
                    {
                        _states += cursor.Metrics.VisitedStates - before.VisitedStates;
                        _orderedCalls += cursor.Metrics.ExactVerifierCalls - before.ExactVerifierCalls;
                    }
                    foreach (var candidate in slice.VerifiedConstructions) Emit(board, candidate, policy);
                }
            }
        }

        private void Emit(SearchBoard board, VerifiedOrderedConstruction construction, ConstructionPolicy policy)
        {
            if (Stop()) return;
            _verified++;
            if (construction.TerminalKind != OrderedTerminalKind.PlannedGoal ||
                !(options.ClearCounts ?? [1, 2, 3]).Contains(construction.ActualClearCount) ||
                options.TerminalOrientations is { } rotations && !rotations.Contains(construction.TerminalPose.Rotation)) return;
            var template = PatternNormalizer.FromVerified(board, construction, movement, spin, policy);
            if (template.WindowWidth > options.WindowWidth || template.WindowHeight > options.WindowHeight) return;
            if (_patterns.TryAdd(template.PatternId, template))
                _patternBytes += 8192 + template.Placements.Count * 2048L +
                    template.Terminal.FinalRotationWitnesses.Count * 512L;
        }

        private SearchSliceBudget Budget() => new(TimeSpan.FromMilliseconds(50),
            Math.Max(1, Math.Min(512, options.MaxStates - _states)), 8,
            Math.Max(1, Math.Min(8, options.MaxOrderedCalls - _orderedCalls)));

        private bool Stop(long frontierBytes = 0)
        {
            token.ThrowIfCancellationRequested();
            var memory = _seedBytes + _planBytes + _patternBytes + _structuralFrontierBytes + frontierBytes +
                _reachability.EstimatedRetainedBytes + _catalog.EstimatedRetainedBytes + _goals.GoalCacheEstimatedBytes;
            _peakMemory = Math.Max(_peakMemory, memory);
            _stop ??= _states >= options.MaxStates ? "StateLimit" : _orderedCalls >= options.MaxOrderedCalls ? "OrderedLimit" :
                _patterns.Count >= options.MaxPatterns ? "PatternLimit" : memory >= options.MaxEstimatedResidentBytes ? "MemoryLimit" :
                options.TimeLimit is { } limit && Stopwatch.GetElapsedTime(_started) >= limit ? "TimeLimit" : null;
            return _stop is not null;
        }
    }

    private static IEnumerable<CellKind[]> Multisets(int remaining, int minimum, CellKind[] prefix)
    {
        if (remaining == 0) { yield return prefix; yield break; }
        for (var index = minimum; index < Kinds.Length; index++)
            foreach (var suffix in Multisets(remaining - 1, index, [.. prefix, Kinds[index]])) yield return suffix;
    }

    private static IEnumerable<CellKind[]> Orders(CellKind[] pieces)
    {
        if (pieces.Length == 0) { yield return []; yield break; }
        foreach (var piece in pieces.Distinct())
        {
            var index = Array.IndexOf(pieces, piece);
            foreach (var rest in Orders(pieces.Where((_, position) => position != index).ToArray()))
                yield return [piece, .. rest];
        }
    }

    private static PieceFlowPlan Plan(CellKind[] pieces) => new(pieces.Append(CellKind.T)
        .Select((piece, index) => new PieceTurn(index, piece, PieceFlowHoldAction.None)), pieces.Length);
}
