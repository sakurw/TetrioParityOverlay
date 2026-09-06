using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Patterns;

public sealed partial class OfflinePatternGenerator
{
    /// <summary>Exhausts a declared finite construction grammar, not arbitrary boards/orders.
    /// Each supplied order is checked through Core before the same ordered verifier.
    /// A deterministic round robin gives every (depth, clear, policy) a work item.
    /// Wall-clock stops are forbidden in this reproducible production entry point.</summary>
    public OfflinePatternGenerationResult GenerateConstructions(IEnumerable<PatternConstructionSeed> seeds,
        OfflinePatternGenerationOptions options, MovementRuleProfile movement, SpinRuleProfile spin,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(seeds);
        cancellationToken.ThrowIfCancellationRequested();
        options = options.Snapshot().Validate();
        if (options.TimeLimit is not null)
            throw new ArgumentException("Production construction generation requires deterministic work limits, not a time limit.", nameof(options));
        _ = PatternRuleSignature.From(movement, spin);
        var copy = CopySeeds(seeds);
        return new ConstructionGenerationRun(options, movement, spin, cancellationToken).Execute(copy);
    }

    public static string ConstructionSeedChecksum(IEnumerable<PatternConstructionSeed> seeds)
    {
        var copy = CopySeeds(seeds);
        var text = new StringBuilder("finite-construction-input-v1\n");
        foreach (var seed in copy.OrderBy(seed => seed.Id, StringComparer.Ordinal))
        {
            text.Append(seed.Id.Length).Append(':').Append(seed.Id).Append('|');
            for (var y = 0; y < 40; y++) text.Append(seed.Board.GetRowMask(y).ToString("X3", CultureInfo.InvariantCulture));
            foreach (var placement in seed.Placements)
                text.Append(CultureInfo.InvariantCulture, $"|{placement.OccurrenceIndex},{(byte)placement.Piece},{(byte)placement.Rotation},{placement.OriginX},{placement.OriginY},{placement.IsParking}");
            text.Append(CultureInfo.InvariantCulture, $"|T,{(byte)seed.Terminal.Rotation},{seed.Terminal.OriginX},{seed.Terminal.OriginY}|{string.Join(',', seed.ClearRows)}\n");
        }
        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text.ToString())));
    }

    private static PatternConstructionSeed[] CopySeeds(IEnumerable<PatternConstructionSeed> seeds)
    {
        var copy = seeds.Take(20_001).Select(seed => seed with
        { Placements = Array.AsReadOnly(seed.Placements.ToArray()), ClearRows = Array.AsReadOnly(seed.ClearRows.ToArray()) }).ToArray();
        if (copy.Length is 0 or > 20_000 || copy.Any(seed => string.IsNullOrWhiteSpace(seed.Id) || seed.Id.Length > 256 ||
            seed.Board.HasFullRows || seed.TotalPieceCount is < 1 or > 7 || seed.Terminal.Piece != CellKind.T ||
            seed.Placements.Where((placement, index) => placement.OccurrenceIndex != index).Any() ||
            seed.ClearRows.Count is < 1 or > 3 || seed.ClearRows.Any(row => row is < 0 or >= 40) ||
            !seed.ClearRows.SequenceEqual(seed.ClearRows.Distinct().Order()) || (int)seed.Policy > 2) ||
            copy.Select(seed => seed.Id).Distinct(StringComparer.Ordinal).Count() != copy.Length)
            throw new ArgumentException("A construction grammar requires 1..20000 unique bounded inputs with exact ordered occurrence indexes.", nameof(seeds));
        return copy;
    }

    private sealed class ConstructionGenerationRun(OfflinePatternGenerationOptions options,
        MovementRuleProfile movement, SpinRuleProfile spin, CancellationToken token)
    {
        private readonly long _started = Stopwatch.GetTimestamp();
        private readonly Dictionary<string, TSpinConstructionTemplate> _patterns = new(StringComparer.Ordinal);
        private readonly Dictionary<string, long> _rejections = new(StringComparer.Ordinal);
        private readonly List<PatternSourceReceipt> _sources = [];
        private readonly SearchReachabilityCache _cache = new(16L * 1024 * 1024);
        private readonly PatternGoalBuilder _goals = new();
        private readonly ConstructionReachability _movement = new();
        private long _examined, _ordered, _verified, _peak, _seedBytes, _patternBytes;
        private string? _stop;

        internal OfflinePatternGenerationResult Execute(IReadOnlyList<PatternConstructionSeed> seeds)
        {
            _seedBytes = seeds.Sum(seed => 1024L + seed.Id.Length * 2L + seed.Placements.Count * 256L);
            var queues = seeds.GroupBy(seed => (seed.TotalPieceCount, Clear: seed.ClearRows.Count, seed.Policy))
                .OrderByDescending(group => group.Key.Clear).ThenBy(group => group.Key.TotalPieceCount).ThenBy(group => group.Key.Policy)
                .Select(group => new Queue<PatternConstructionSeed>(group.OrderBy(seed => seed.Id, StringComparer.Ordinal))).ToArray();
            while (queues.Any(queue => queue.Count > 0))
            {
                foreach (var queue in queues)
                {
                    if (Stop()) return Result();
                    if (!queue.TryDequeue(out var seed)) continue;
                    _examined++;
                    Compile(seed);
                    // A Core BFS / complete ordered proof is atomic and may
                    // exceed the requested work boundary. Charge its real work
                    // and peak even for the last seed; never hide that stop.
                    if (Stop()) return Result();
                }
            }
            return Result();
        }

        private void Compile(PatternConstructionSeed seed)
        {
            if (seed.TotalPieceCount > options.MaxTotalPieces || (int)seed.Policy > (int)options.Policy ||
                !(options.ClearCounts ?? [1, 2, 3]).Contains(seed.ClearRows.Count) ||
                options.TerminalOrientations is { } orientations && !orientations.Contains(seed.Terminal.Rotation))
            { Reject("OutsideDeclaredOptions"); return; }
            var plan = new PieceFlowPlan(seed.Placements.Select((placement, index) =>
                new PieceTurn(index, placement.Piece, PieceFlowHoldAction.None)).Append(
                    new(seed.Placements.Count, CellKind.T, PieceFlowHoldAction.None)), seed.Placements.Count);
            var templates = seed.Placements.Select(placement => new PlacedPieceTemplate(new(placement.OccurrenceIndex, placement.Piece),
                placement.Rotation, placement.OriginX, placement.OriginY)).ToArray();
            var structural = templates.Where(template => !seed.Placements[template.Occurrence.Index].IsParking).ToArray();
            var goal = _goals.TryBuild(seed.Board, seed.Terminal, seed.ClearRows, SearchBitboard.Empty,
                structural, plan, movement, true, token, out var reason);
            if (goal is null) { Reject(reason); return; }
            var board = seed.Board;
            var exactSteps = new List<OrderedPlacementStep>();
            foreach (var template in templates)
            {
                if (Stop()) return;
                if (board.Occupancy.Intersects(template.Mask)) { Reject("SetupOverlap"); return; }
                var reachable = _cache.GetOrEnumerate(board, template.Piece, movement, _movement, token, out _);
                var actual = reachable.Locks.FirstOrDefault(item => item.Pose.Rotation == template.Rotation &&
                    item.Pose.OriginX == template.OriginX && item.Pose.OriginY == template.OriginY);
                if (actual is null) { Reject("SourceOrderUnreachable"); return; }
                exactSteps.Add(new(template.Occurrence.Index, PieceFlowHoldAction.None, actual.Pose, template)
                { IsParking = seed.Placements[template.Occurrence.Index].IsParking });
                board = new(board.Occupancy | template.Mask);
                if (board.HasFullRows) { Reject("IntermediateClear"); return; }
            }
            if (Stop()) return;
            if (goal.Core.FinalRotationAlternatives is { } rotations &&
                rotations.SurvivingBits(board.Occupancy, rotations.AllBits, finalBoard: true).IsZero)
            { Reject("DeadFinalRotations"); return; }
            var parking = seed.Placements.Where(placement => placement.IsParking).Select(placement => placement.OccurrenceIndex).ToArray();
            _ordered++;
            var result = new OrderedConstructionVerifier(_movement).VerifyWithOptions(seed.Board, goal, templates, plan,
                movement, spin, new(ParkingOccurrenceIds: parking), _cache, token);
            var proof = result.Constructions.FirstOrDefault(candidate => candidate.TerminalKind == OrderedTerminalKind.PlannedGoal &&
                candidate.BeforeTerminalBoard == board && candidate.ActualTotalPieceCount == seed.TotalPieceCount &&
                candidate.Simulation.ClearedRows.SequenceEqual(seed.ClearRows));
            if (proof is null) { Reject("OrderedCoreProofRejected"); return; }
            _verified++;
            exactSteps.Add(new(seed.Placements.Count, PieceFlowHoldAction.None, proof.TerminalPose, null));
            var exact = new VerifiedOrderedConstruction(OrderedTerminalKind.PlannedGoal, goal,
                exactSteps, board, proof.Routes, proof.Simulation);
            var templateResult = PatternNormalizer.FromVerified(seed.Board, exact, movement, spin, seed.Policy);
            if (templateResult.WindowWidth > options.WindowWidth || templateResult.WindowHeight > options.WindowHeight)
            { Reject("OutsideWindow"); return; }
            if (_patterns.TryAdd(templateResult.PatternId, templateResult))
            {
                _sources.Add(new(templateResult.PatternId, seed.Id, seed.TotalPieceCount, seed.ClearRows.Count, seed.Policy));
                _patternBytes += 8192L + templateResult.Placements.Count * 2048L + templateResult.Terminal.FinalRotationWitnesses.Count * 512L;
            }
            else Reject("DuplicateNormalizedPattern");
        }

        private void Reject(string reason) => _rejections[reason] = _rejections.GetValueOrDefault(reason) + 1;
        private bool Stop()
        {
            token.ThrowIfCancellationRequested();
            var memory = _seedBytes + _patternBytes + _cache.EstimatedRetainedBytes + _goals.EstimatedMemoryBytes;
            _peak = Math.Max(_peak, memory);
            _stop ??= _movement.States >= options.MaxStates ? "StateLimit" : _ordered >= options.MaxOrderedCalls ? "OrderedLimit" :
                _patterns.Count >= options.MaxPatterns ? "PatternLimit" : memory >= options.MaxEstimatedResidentBytes ? "MemoryLimit" : null;
            return _stop is not null;
        }
        private OfflinePatternGenerationResult Result()
        {
            var complete = _stop is null && options.Policy != ConstructionPolicy.HeuristicTwoParking;
            return new(Array.AsReadOnly(_patterns.Values.OrderBy(template => template.PatternId, StringComparer.Ordinal).ToArray()),
                complete, _stop ?? (complete ? "FiniteConstructionGrammarExhausted" : "ProvisionalTwoParkingGrammar"),
                _movement.States, _ordered, _verified, _examined, _peak, Stopwatch.GetElapsedTime(_started))
            {
                ExaminedConstructions = _examined,
                Sources = Array.AsReadOnly(_sources.OrderBy(source => source.PatternId, StringComparer.Ordinal).ToArray()),
                Rejections = new SortedDictionary<string, long>(_rejections, StringComparer.Ordinal),
            };
        }
    }

    private sealed class ConstructionReachability : ISearchReachableLockEnumerator
    {
        private readonly SearchBoardReachableLockEnumerator _source = new();
        internal long States { get; private set; }
        public ReachabilityEnumeration Enumerate(SearchBoard board, CellKind piece, MovementRuleProfile movementRules,
            CancellationToken cancellationToken = default)
        {
            var result = _source.Enumerate(board, piece, movementRules, cancellationToken);
            States += result.ReachableStateCount;
            return result;
        }
    }
}
