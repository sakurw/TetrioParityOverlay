using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Ordering;

/// <summary>Operational bounds for the provisional two-parking lane.</summary>
public sealed record ParkingSearchOptions(
    int BeamWidth = 24,
    int PerFirstMoveBeamQuota = 4,
    ulong DeterministicSeed = 0x5041524B494E47UL)
{
    public ParkingSearchOptions Validate()
    {
        if (BeamWidth <= 0)
            throw new ArgumentOutOfRangeException(nameof(BeamWidth));
        if (PerFirstMoveBeamQuota <= 0 || PerFirstMoveBeamQuota > BeamWidth)
            throw new ArgumentOutOfRangeException(nameof(PerFirstMoveBeamQuota));
        return this;
    }

    public static ParkingSearchOptions Default { get; } = new();
}

public sealed record ParkingMetrics(
    long AttemptedParkingLocks,
    long AcceptedParkingLocks,
    long VisitedStates,
    long BeamPrunes,
    long ExactVerifierCalls,
    long GeneratedVerifiedCandidates,
    bool IsProvisional);

public sealed record ParkingVerificationSlice(
    IReadOnlyList<VerifiedOrderedConstruction> VerifiedConstructions,
    long VisitedStates,
    long OrderedCalls,
    bool IsComplete,
    TimeSpan Elapsed);

public interface IParkingConstructionCursor
{
    bool IsComplete { get; }
    long EstimatedMemoryBytes { get; }
    ParkingMetrics Metrics { get; }
    ParkingMetrics ParkingMetrics { get; }
    ParkingVerificationSlice Advance(
        SearchSliceBudget budget,
        CancellationToken cancellationToken = default);
}

/// <summary>
/// Binds a reduced structural set to the original complete piece-flow plan by
/// choosing structural locks or concrete parking locks at each actual turn.
/// </summary>
public sealed class ParkingConstructionVerifier
{
    private const long DefaultReachabilityCacheBytes = 16L * 1024 * 1024;
    private readonly ISearchReachableLockEnumerator _reachability;
    private readonly OrderedConstructionVerifier _exactVerifier;

    public ParkingConstructionVerifier(
        ISearchReachableLockEnumerator? reachability = null,
        OrderedConstructionVerifier? exactVerifier = null)
    {
        _reachability = reachability ?? new SearchBoardReachableLockEnumerator();
        _exactVerifier = exactVerifier ?? new OrderedConstructionVerifier(_reachability);
    }

    public IParkingConstructionCursor CreateCursor(
        SearchBoard board,
        TSpinGoal fullGoal,
        IReadOnlyList<PlacedPieceTemplate> structuralTemplates,
        PieceFlowPlan fullPlan,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        ConstructionPolicy policy,
        bool requireConstructionRelevance = true,
        ParkingSearchOptions? options = null) =>
        new ParkingConstructionCursor(
            board, fullGoal, structuralTemplates, fullPlan, movementRules,
            spinRules, policy, requireConstructionRelevance,
            (options ?? ParkingSearchOptions.Default).Validate(),
            _reachability, _exactVerifier,
            new SearchReachabilityCache(DefaultReachabilityCacheBytes),
            ownsReachabilityCache: true);

    internal IParkingConstructionCursor CreateCursor(
        SearchBoard board,
        TSpinGoal fullGoal,
        IReadOnlyList<PlacedPieceTemplate> structuralTemplates,
        PieceFlowPlan fullPlan,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        ConstructionPolicy policy,
        bool requireConstructionRelevance,
        ParkingSearchOptions? options,
        SearchReachabilityCache sharedReachabilityCache)
    {
        ArgumentNullException.ThrowIfNull(sharedReachabilityCache);
        return new ParkingConstructionCursor(
            board, fullGoal, structuralTemplates, fullPlan, movementRules,
            spinRules, policy, requireConstructionRelevance,
            (options ?? ParkingSearchOptions.Default).Validate(),
            _reachability, _exactVerifier, sharedReachabilityCache,
            ownsReachabilityCache: false);
    }
}

/// <summary>
/// Resumable parking search. Mutable indices always name the next unconsumed
/// item. Leaf completion occurs only after the atomic ordered proof returns.
/// </summary>
public sealed class ParkingConstructionCursor : IParkingConstructionCursor
{
    private const long FrameEstimatedBytes = 4_096;
    private const long ChoiceEstimatedBytes = 512;
    private const long VerifiedSetEstimatedBytes = 2_048;
    private const long VerifiedPathEstimatedBytes = 65_536;

    private readonly SearchBoard _initialBoard;
    private readonly TSpinGoal _fullGoal;
    private readonly PlacedPieceTemplate[] _structuralTemplates;
    private readonly PieceFlowPlan _fullPlan;
    private readonly MovementRuleProfile _movementRules;
    private readonly SpinRuleProfile _spinRules;
    private readonly ConstructionPolicy _policy;
    private readonly bool _requireConstructionRelevance;
    private readonly ParkingSearchOptions _options;
    private readonly ISearchReachableLockEnumerator _reachability;
    private readonly OrderedConstructionVerifier _exactVerifier;
    private readonly SearchReachabilityCache _reachabilityCache;
    private readonly bool _ownsReachabilityCache;
    private readonly StructuralPieceCounts _initialMissingPieces;
    private readonly int _parkingCount;
    private readonly ulong _allStructuralPlaced;
    private readonly Stack<Frame> _stack = [];
    private readonly HashSet<CompactPlacementSet> _verifiedSets = [];
    private readonly HashSet<string> _publishedGameplayKeys = new(StringComparer.Ordinal);
    private readonly Queue<VerifiedOrderedConstruction> _outbox = [];

    private long _attemptedParkingLocks;
    private long _acceptedParkingLocks;
    private long _visitedStates;
    private long _beamPrunes;
    private long _exactVerifierCalls;
    private long _generatedVerifiedCandidates;

    internal ParkingConstructionCursor(
        SearchBoard board,
        TSpinGoal fullGoal,
        IReadOnlyList<PlacedPieceTemplate> structuralTemplates,
        PieceFlowPlan fullPlan,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        ConstructionPolicy policy,
        bool requireConstructionRelevance,
        ParkingSearchOptions options,
        ISearchReachableLockEnumerator reachability,
        OrderedConstructionVerifier exactVerifier,
        SearchReachabilityCache reachabilityCache,
        bool ownsReachabilityCache)
    {
        _initialBoard = board;
        _fullGoal = fullGoal ?? throw new ArgumentNullException(nameof(fullGoal));
        ArgumentNullException.ThrowIfNull(structuralTemplates);
        _fullPlan = fullPlan ?? throw new ArgumentNullException(nameof(fullPlan));
        _movementRules = movementRules ?? throw new ArgumentNullException(nameof(movementRules));
        _spinRules = spinRules ?? throw new ArgumentNullException(nameof(spinRules));
        _options = (options ?? throw new ArgumentNullException(nameof(options))).Validate();
        _reachability = reachability ?? throw new ArgumentNullException(nameof(reachability));
        _exactVerifier = exactVerifier ?? throw new ArgumentNullException(nameof(exactVerifier));
        _reachabilityCache = reachabilityCache ?? throw new ArgumentNullException(nameof(reachabilityCache));
        _ownsReachabilityCache = ownsReachabilityCache;
        _policy = policy;
        _requireConstructionRelevance = requireConstructionRelevance;
        _parkingCount = policy switch
        {
            ConstructionPolicy.ExactOneParking => 1,
            ConstructionPolicy.HeuristicTwoParking => 2,
            _ => throw new ArgumentOutOfRangeException(
                nameof(policy), policy, "A parking policy is required."),
        };

        ValidatePlan();
        _structuralTemplates = structuralTemplates
            .OrderBy(static placement => placement.Occurrence.Index).ToArray();
        if (_structuralTemplates.Length != _fullGoal.SetupPieceCount - _parkingCount)
            throw new ArgumentException(
                "The reduced structural set must omit exactly the policy's parking count.",
                nameof(structuralTemplates));
        for (var index = 0; index < _structuralTemplates.Length; index++)
        {
            if (_structuralTemplates[index].Occurrence.Index != index)
                throw new ArgumentException(
                    "Reduced structural occurrence identities must be contiguous from zero.",
                    nameof(structuralTemplates));
        }

        _initialMissingPieces = InferMissingPieces(_structuralTemplates);
        if (_initialMissingPieces.Total != _parkingCount)
            throw new ArgumentException(
                "The reduced structural multiset does not match the full setup plan.",
                nameof(structuralTemplates));
        _allStructuralPlaced = _structuralTemplates.Length == 0
            ? 0 : (1UL << _structuralTemplates.Length) - 1;

        if (HasUsableRoot(board))
            _stack.Push(new Frame(
                0, board, 0, _initialMissingPieces, [], firstMove: null));
    }

    private bool WorkComplete => _stack.Count == 0;
    public bool IsComplete => WorkComplete && _outbox.Count == 0;

    public ParkingMetrics Metrics => new(
        _attemptedParkingLocks, _acceptedParkingLocks, _visitedStates,
        _beamPrunes, _exactVerifierCalls, _generatedVerifiedCandidates,
        _policy == ConstructionPolicy.HeuristicTwoParking);
    public ParkingMetrics ParkingMetrics => Metrics;

    public long EstimatedMemoryBytes
    {
        get
        {
            var result = AddSaturated(
                8_192,
                _ownsReachabilityCache
                    ? _reachabilityCache.EstimatedRetainedBytes
                    : 0);
            result = AddSaturated(result,
                MultiplySaturated(_structuralTemplates.Length, 1_024));
            foreach (var frame in _stack)
            {
                result = AddSaturated(result, FrameEstimatedBytes);
                result = AddSaturated(result,
                    MultiplySaturated(frame.ReachableLocks?.Count ?? 0, ChoiceEstimatedBytes));
                result = AddSaturated(result,
                    MultiplySaturated(frame.StructuralChoices.Count, ChoiceEstimatedBytes));
                result = AddSaturated(result,
                    MultiplySaturated(frame.ParkingCandidates.Count, ChoiceEstimatedBytes));
                result = AddSaturated(result,
                    MultiplySaturated(frame.Choices?.Count ?? 0, ChoiceEstimatedBytes));
            }
            result = AddSaturated(result,
                MultiplySaturated(_verifiedSets.Count, VerifiedSetEstimatedBytes));
            result = AddSaturated(result,
                MultiplySaturated(_outbox.Count, VerifiedPathEstimatedBytes));
            foreach (var key in _publishedGameplayKeys)
                result = AddSaturated(
                    result,
                    AddSaturated(80, MultiplySaturated(key.Length, 2)));
            return result;
        }
    }

    internal Action? StepCompleted { get; set; }

    public ParkingVerificationSlice Advance(
        SearchSliceBudget budget,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(budget);
        budget.Validate();
        cancellationToken.ThrowIfCancellationRequested();
        var started = Stopwatch.GetTimestamp();
        var startStates = _visitedStates;
        var startOrdered = _exactVerifierCalls;

        while (!WorkComplete)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (_visitedStates - startStates >= budget.StructuralStateQuantum ||
                _exactVerifierCalls - startOrdered >= budget.OrderedVerificationQuantum ||
                _outbox.Count >= budget.StructuralResultQuantum ||
                Stopwatch.GetElapsedTime(started) >= budget.TimeQuantum)
                break;
            PerformStep(cancellationToken);
            StepCompleted?.Invoke();
        }

        cancellationToken.ThrowIfCancellationRequested();
        var results = new List<VerifiedOrderedConstruction>();
        while (_outbox.Count > 0 && results.Count < budget.StructuralResultQuantum)
            results.Add(_outbox.Dequeue());
        return new ParkingVerificationSlice(
            Array.AsReadOnly(results.ToArray()), _visitedStates - startStates,
            _exactVerifierCalls - startOrdered, IsComplete,
            Stopwatch.GetElapsedTime(started));
    }

    private void PerformStep(CancellationToken cancellationToken)
    {
        var frame = _stack.Peek();
        if (frame.TurnIndex == _fullPlan.TerminalTurnIndex)
        {
            Visit();
            VerifyLeaf(frame, cancellationToken);
            return;
        }

        if (frame.ReachableLocks is null)
        {
            var turn = _fullPlan.Turns[frame.TurnIndex];
            var enumeration = _reachabilityCache.GetOrEnumerate(
                frame.Board, turn.Piece, _movementRules, _reachability,
                cancellationToken, out _);
            frame.ReachableLocks = enumeration.Locks
                .OrderBy(static item => PracticalRotationOrder.Priority(item.Pose.Rotation))
                .ThenBy(static item => item.Pose.OriginY)
                .ThenBy(static item => item.Pose.OriginX)
                .ToArray();
            Visit(Math.Max(1, enumeration.ReachableStateCount));
            return;
        }

        if (frame.NextReachable < frame.ReachableLocks.Count)
        {
            var reachableLock = frame.ReachableLocks[frame.NextReachable++];
            AccumulateReachableChoice(frame, reachableLock);
            Visit();
            return;
        }

        if (frame.Choices is null)
        {
            frame.Choices = FinalizeChoices(frame);
            Visit();
            return;
        }

        if (frame.NextChoice >= frame.Choices.Count)
        {
            _stack.Pop();
            Visit();
            return;
        }

        var choice = frame.Choices[frame.NextChoice++];
        var nextBoard = new SearchBoard(frame.Board.Occupancy | choice.Mask);
        if (nextBoard.HasFullRows)
        {
            Visit();
            return;
        }

        var actualTurn = _fullPlan.Turns[frame.TurnIndex];
        var firstMove = frame.FirstMove ?? new FirstMoveKey(
            actualTurn.UsesHold,
            actualTurn.Piece,
            choice.Rotation,
            choice.OriginX,
            choice.OriginY);
        if (choice.StructuralIndex is { } structuralIndex)
        {
            _stack.Push(new Frame(
                frame.TurnIndex + 1, nextBoard,
                frame.UsedStructural | (1UL << structuralIndex),
                frame.RemainingParking, frame.Parked, firstMove));
        }
        else
        {
            var parking = choice.Parking!.Value;
            var parked = new ParkingPose[frame.Parked.Length + 1];
            frame.Parked.CopyTo(parked, 0);
            parked[^1] = parking;
            _stack.Push(new Frame(
                frame.TurnIndex + 1, nextBoard, frame.UsedStructural,
                frame.RemainingParking.Remove(parking.Piece), parked,
                firstMove));
        }

        Visit();
    }

    private void AccumulateReachableChoice(
        Frame frame,
        ReachableLockPose reachableLock)
    {
        var turn = _fullPlan.Turns[frame.TurnIndex];
        var mask = PoseMask(reachableLock.Pose);
        if (mask.OccupiedCount != 4 || frame.Board.Occupancy.Intersects(mask))
            return;

        for (var index = 0; index < _structuralTemplates.Length; index++)
        {
            if ((frame.UsedStructural & (1UL << index)) != 0 ||
                _structuralTemplates[index].Piece != turn.Piece ||
                _structuralTemplates[index].Mask != mask)
                continue;
            if (!frame.StructuralChoices.TryGetValue(index, out var existingPose) ||
                ComparePose(reachableLock.Pose, existingPose) < 0)
                frame.StructuralChoices[index] = reachableLock.Pose;
        }

        if (frame.RemainingParking.Get(turn.Piece) == 0)
            return;

        _attemptedParkingLocks = IncrementSaturated(_attemptedParkingLocks);
        if (mask.Intersects(_fullGoal.RequiredEmpty) ||
            IntersectsRemainingStructural(mask, frame.UsedStructural))
            return;

        var nextBoard = new SearchBoard(frame.Board.Occupancy | mask);
        if (nextBoard.HasFullRows)
            return;

        var candidate = new ParkingPose(
            turn.Piece, reachableLock.Pose.Rotation,
            reachableLock.Pose.OriginX, reachableLock.Pose.OriginY, mask);
        if (frame.ParkingCandidates.TryGetValue(mask, out var existing))
        {
            if (ComparePose(candidate, existing) < 0)
                frame.ParkingCandidates[mask] = candidate;
            return;
        }

        frame.ParkingCandidates.Add(mask, candidate);
        _acceptedParkingLocks = IncrementSaturated(_acceptedParkingLocks);
    }

    private IReadOnlyList<Choice> FinalizeChoices(Frame frame)
    {
        var structural = frame.StructuralChoices
            .OrderBy(pair => _structuralTemplates[pair.Key].PlacementKey, StringComparer.Ordinal)
            .ThenBy(static pair => pair.Key)
            .Select(pair => Choice.Structural(
                pair.Key, _structuralTemplates[pair.Key].Mask, pair.Value));
        var parking = frame.ParkingCandidates.Values
            .OrderBy(candidate => Score(frame.Board, candidate))
            .ThenBy(static candidate => PracticalRotationOrder.Priority(candidate.Rotation))
            .ThenBy(static candidate => candidate.OriginY)
            .ThenBy(static candidate => candidate.OriginX)
            .ThenBy(static candidate => candidate.Mask.StableHash64)
            .ToArray();
        if (_policy == ConstructionPolicy.HeuristicTwoParking && parking.Length > 0)
            parking = SelectBeam(parking, frame);
        return structural
            .Concat(parking.Select(static candidate => Choice.Park(candidate)))
            .ToArray();
    }

    private ParkingPose[] SelectBeam(
        IReadOnlyList<ParkingPose> candidates,
        Frame frame)
    {
        var turn = _fullPlan.Turns[frame.TurnIndex];
        var groups = candidates
            .GroupBy(candidate => frame.FirstMove ?? new FirstMoveKey(
                turn.UsesHold, turn.Piece, candidate.Rotation,
                candidate.OriginX, candidate.OriginY))
            .Select(group => group
                .OrderBy(candidate => Score(frame.Board, candidate))
                .ThenBy(static candidate => candidate.Mask.StableHash64)
                .Take(_options.PerFirstMoveBeamQuota)
                .ToArray())
            .Where(static group => group.Length != 0)
            .OrderBy(group => Score(frame.Board, group[0]))
            .ThenBy(static group => group[0].OriginX)
            .ThenBy(static group =>
                PracticalRotationOrder.Priority(group[0].Rotation))
            .ThenBy(static group => group[0].OriginY)
            .ToArray();

        var selected = new List<ParkingPose>(
            Math.Min(_options.BeamWidth, candidates.Count));
        for (var rank = 0;
             selected.Count < _options.BeamWidth &&
             groups.Any(group => rank < group.Length);
             rank++)
        {
            foreach (var group in groups)
            {
                if (rank >= group.Length)
                    continue;
                selected.Add(group[rank]);
                if (selected.Count == _options.BeamWidth)
                    break;
            }
        }

        _beamPrunes = AddSaturated(_beamPrunes, candidates.Count - selected.Count);
        return selected.ToArray();
    }

    private ParkingScore Score(SearchBoard before, ParkingPose candidate)
    {
        var after = new SearchBoard(before.Occupancy | candidate.Mask);
        var maxHeight = 0;
        var bumpiness = 0;
        var holes = 0;
        var beforeHoles = 0;
        var previous = after.GetSurfaceHeight(0);
        for (var x = 0; x < SearchBitboard.Width; x++)
        {
            var height = after.GetSurfaceHeight(x);
            maxHeight = Math.Max(maxHeight, height);
            if (x > 0)
                bumpiness += Math.Abs(height - previous);
            previous = height;
            holes += CountHoles(after, x);
            beforeHoles += CountHoles(before, x);
        }

        var interference = (
            candidate.Mask &
            ConstructionRelevanceValidator.ExpandOrthogonally(
                _fullGoal.RequiredEmpty)).OccupiedCount;
        return new ParkingScore(
            Math.Max(0, holes - beforeHoles), interference, maxHeight,
            bumpiness,
            Mix(candidate.Mask.StableHash64 ^ _options.DeterministicSeed));
    }

    private void VerifyLeaf(Frame frame, CancellationToken cancellationToken)
    {
        if (frame.UsedStructural != _allStructuralPlaced ||
            frame.RemainingParking.Total != 0 ||
            frame.Parked.Length != _parkingCount ||
            !frame.Board.Occupancy.ContainsAll(_fullGoal.RequiredOccupied))
        {
            _stack.Pop();
            return;
        }

        var selected = CreateFullTemplateSet(frame.Parked, out var parkingIds);
        var compact = CompactPlacementSet.Create(
            selected.Select(StructuralPlacementHelpers.ToCanonical).ToArray());
        if (_verifiedSets.Contains(compact))
        {
            _stack.Pop();
            return;
        }

        _exactVerifierCalls = IncrementSaturated(_exactVerifierCalls);
        var result = _exactVerifier.VerifyWithOptions(
            _initialBoard, _fullGoal, selected, _fullPlan,
            _movementRules, _spinRules,
            new OrderedVerificationOptions(
                _requireConstructionRelevance, parkingIds),
            _reachabilityCache, cancellationToken);

        // Cancellation from the atomic verifier leaves the frame live.
        _verifiedSets.Add(compact);
        _stack.Pop();
        foreach (var candidate in result.Constructions.Where(candidate =>
                     candidate.TerminalKind == OrderedTerminalKind.PlannedGoal &&
                     candidate.ActualTotalPieceCount == _fullPlan.TotalPieceCount &&
                     candidate.Steps.Count(step => step.IsParking) == _parkingCount))
        {
            if (!_publishedGameplayKeys.Add(candidate.GameplayPathKey))
                continue;
            _outbox.Enqueue(candidate);
            _generatedVerifiedCandidates =
                IncrementSaturated(_generatedVerifiedCandidates);
        }
    }

    private IReadOnlyList<PlacedPieceTemplate> CreateFullTemplateSet(
        IReadOnlyList<ParkingPose> parked,
        out IReadOnlyCollection<int> parkingIds)
    {
        var orderedParking = parked
            .OrderBy(static item => item.Piece)
            .ThenBy(static item => item.Mask.StableHash64)
            .ThenBy(static item =>
                PracticalRotationOrder.Priority(item.Rotation))
            .ThenBy(static item => item.OriginY)
            .ThenBy(static item => item.OriginX)
            .ToArray();
        var result = new List<PlacedPieceTemplate>(_fullGoal.SetupPieceCount);
        result.AddRange(_structuralTemplates);
        var ids = new int[orderedParking.Length];
        for (var index = 0; index < orderedParking.Length; index++)
        {
            var parking = orderedParking[index];
            var occurrenceIndex = _structuralTemplates.Length + index;
            var template = new PlacedPieceTemplate(
                new PieceOccurrence(occurrenceIndex, parking.Piece),
                parking.Rotation, parking.OriginX, parking.OriginY);
            if (template.Mask != parking.Mask)
                throw new InvalidOperationException(
                    "A concrete parking pose changed while creating its template.");
            result.Add(template);
            ids[index] = occurrenceIndex;
        }

        parkingIds = ids;
        return result;
    }

    private StructuralPieceCounts InferMissingPieces(
        IReadOnlyList<PlacedPieceTemplate> structuralTemplates)
    {
        Span<int> remaining = stackalloc int[7];
        foreach (var turn in _fullPlan.Turns.Take(_fullPlan.TerminalTurnIndex))
            remaining[StructuralPlacementHelpers.PieceSlot(turn.Piece)]++;
        foreach (var template in structuralTemplates)
        {
            var slot = StructuralPlacementHelpers.PieceSlot(template.Piece);
            if (--remaining[slot] < 0)
                throw new ArgumentException(
                    "The reduced structural multiset is not a subset of the full setup plan.",
                    nameof(structuralTemplates));
        }

        return new StructuralPieceCounts(
            (byte)remaining[0], (byte)remaining[1], (byte)remaining[2],
            (byte)remaining[3], (byte)remaining[4], (byte)remaining[5],
            (byte)remaining[6]);
    }

    private void ValidatePlan()
    {
        if (_fullPlan.TerminalTurnIndex != _fullPlan.TotalPieceCount - 1 ||
            _fullPlan.Turns[^1].Piece != CellKind.T ||
            _fullGoal.SetupPieceCount is < 1 or > 6)
            throw new ArgumentException(
                "Parking search requires one through six setup turns and a terminal T.",
                nameof(_fullPlan));
        if (_fullGoal.PieceFlowPlan.TerminalTurnIndex !=
                _fullPlan.TerminalTurnIndex ||
            _fullGoal.PieceFlowPlan.TerminalPrerequisite != _fullPlan.TerminalPrerequisite ||
            !_fullGoal.PieceFlowPlan.Turns.SequenceEqual(_fullPlan.Turns))
            throw new ArgumentException(
                "The supplied full plan must exactly match the full goal.",
                nameof(_fullPlan));
        for (var index = 0; index < _fullPlan.Turns.Count; index++)
        {
            var turn = _fullPlan.Turns[index];
            if (turn.TurnIndex != index ||
                !TetrominoGeometry.IsTetromino(turn.Piece) ||
                !Enum.IsDefined(turn.HoldAction))
                throw new ArgumentException(
                    "The full piece-flow plan contains a malformed turn.",
                    nameof(_fullPlan));
        }
    }

    private bool HasUsableRoot(SearchBoard board)
    {
        if (board.HasFullRows ||
            board.Occupancy.Intersects(_fullGoal.RequiredEmpty))
            return false;
        var union = SearchBitboard.Empty;
        foreach (var template in _structuralTemplates)
        {
            if (board.Occupancy.Intersects(template.Mask) ||
                _fullGoal.RequiredEmpty.Intersects(template.Mask) ||
                union.Intersects(template.Mask))
                return false;
            union |= template.Mask;
        }

        return new SearchBoard(board.Occupancy | union).Occupancy
            .ContainsAll(_fullGoal.RequiredOccupied);
    }

    private bool IntersectsRemainingStructural(
        SearchBitboard candidate,
        ulong usedStructural)
    {
        for (var index = 0; index < _structuralTemplates.Length; index++)
        {
            if ((usedStructural & (1UL << index)) == 0 &&
                candidate.Intersects(_structuralTemplates[index].Mask))
                return true;
        }
        return false;
    }

    private static int CountHoles(SearchBoard board, int column)
    {
        var result = 0;
        for (var y = 0; y < board.GetSurfaceHeight(column); y++)
        {
            if (!board.IsOccupied(column, y))
                result++;
        }
        return result;
    }

    private static SearchBitboard PoseMask(PlacementPoseEvidence pose)
    {
        var result = SearchBitboard.Empty;
        foreach (var cell in pose.Cells)
        {
            if ((uint)cell.X >= SearchBitboard.Width ||
                (uint)cell.Y >= SearchBitboard.Height)
                return SearchBitboard.Empty;
            result = result.WithCell(cell.X, cell.Y);
        }
        return result;
    }

    private static int ComparePose(ParkingPose left, ParkingPose right)
    {
        var rotation = PracticalRotationOrder.Priority(left.Rotation)
            .CompareTo(PracticalRotationOrder.Priority(right.Rotation));
        if (rotation != 0) return rotation;
        var row = left.OriginY.CompareTo(right.OriginY);
        return row != 0 ? row : left.OriginX.CompareTo(right.OriginX);
    }

    private static int ComparePose(
        PlacementPoseEvidence left,
        PlacementPoseEvidence right)
    {
        var rotation = PracticalRotationOrder.Priority(left.Rotation)
            .CompareTo(PracticalRotationOrder.Priority(right.Rotation));
        if (rotation != 0) return rotation;
        var row = left.OriginY.CompareTo(right.OriginY);
        return row != 0 ? row : left.OriginX.CompareTo(right.OriginX);
    }

    private void Visit(long amount = 1) =>
        _visitedStates = AddSaturated(_visitedStates, Math.Max(1, amount));
    private static long IncrementSaturated(long value) =>
        value == long.MaxValue ? value : value + 1;
    private static long AddSaturated(long left, long right) =>
        right > long.MaxValue - left ? long.MaxValue : left + right;
    private static long MultiplySaturated(long left, long right) =>
        left == 0 || right == 0 ? 0 :
        left > long.MaxValue / right ? long.MaxValue : left * right;

    private static ulong Mix(ulong value)
    {
        value ^= value >> 30;
        value *= 0xBF58476D1CE4E5B9UL;
        value ^= value >> 27;
        value *= 0x94D049BB133111EBUL;
        return value ^ (value >> 31);
    }

    private readonly record struct ParkingPose(
        CellKind Piece,
        RotationState Rotation,
        int OriginX,
        int OriginY,
        SearchBitboard Mask);

    private readonly record struct ParkingScore(
        int NewHoles,
        int GoalInterference,
        int MaximumHeight,
        int Bumpiness,
        ulong SeededTieBreak) : IComparable<ParkingScore>
    {
        public int CompareTo(ParkingScore other)
        {
            var value = NewHoles.CompareTo(other.NewHoles);
            if (value != 0) return value;
            value = GoalInterference.CompareTo(other.GoalInterference);
            if (value != 0) return value;
            value = MaximumHeight.CompareTo(other.MaximumHeight);
            if (value != 0) return value;
            value = Bumpiness.CompareTo(other.Bumpiness);
            return value != 0
                ? value
                : SeededTieBreak.CompareTo(other.SeededTieBreak);
        }
    }

    private readonly record struct Choice(
        int? StructuralIndex,
        ParkingPose? Parking,
        SearchBitboard Mask,
        RotationState Rotation,
        int OriginX,
        int OriginY)
    {
        public static Choice Structural(
            int index,
            SearchBitboard mask,
            PlacementPoseEvidence pose) =>
            new(index, null, mask, pose.Rotation, pose.OriginX, pose.OriginY);
        public static Choice Park(ParkingPose parking) =>
            new(null, parking, parking.Mask, parking.Rotation,
                parking.OriginX, parking.OriginY);
    }

    private sealed class Frame(
        int turnIndex,
        SearchBoard board,
        ulong usedStructural,
        StructuralPieceCounts remainingParking,
        ParkingPose[] parked,
        FirstMoveKey? firstMove)
    {
        public int TurnIndex { get; } = turnIndex;
        public SearchBoard Board { get; } = board;
        public ulong UsedStructural { get; } = usedStructural;
        public StructuralPieceCounts RemainingParking { get; } = remainingParking;
        public ParkingPose[] Parked { get; } = parked;
        public FirstMoveKey? FirstMove { get; } = firstMove;
        public IReadOnlyList<ReachableLockPose>? ReachableLocks { get; set; }
        public int NextReachable { get; set; }
        public Dictionary<int, PlacementPoseEvidence> StructuralChoices { get; } = [];
        public Dictionary<SearchBitboard, ParkingPose> ParkingCandidates { get; } = [];
        public IReadOnlyList<Choice>? Choices { get; set; }
        public int NextChoice { get; set; }
    }
}
