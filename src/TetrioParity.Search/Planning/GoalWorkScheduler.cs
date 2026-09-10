using System.Collections.ObjectModel;
using TetrioParity.Search.Models;

namespace TetrioParity.Search.Planning;

public readonly record struct SearchBucketKey(
    int TotalPieceCount,
    int TargetClearCount,
    ulong SetupPieceMultiset = 0,
    int OrientationClass = -1,
    int PivotBand = 0,
    CandidateGeneratorKind GeneratorKind = CandidateGeneratorKind.GoalDirectedDfs,
    ConstructionPolicy ConstructionPolicy = ConstructionPolicy.StrictRelevant);

/// <summary>
/// Immutable diagnostic view of one scheduler bucket. Counts are cumulative,
/// while the last-result fields describe the most recently reported quantum.
/// </summary>
public sealed record GoalWorkBucketMetrics(
    SearchBucketKey Key,
    long Quanta,
    long Reports,
    long States,
    long NewPaths,
    long NewFirstMoves,
    int LastNewPaths,
    int LastNewFirstMoves,
    bool Completed,
    bool NearComplete,
    long Deficit,
    int EffectiveWeight);

/// <summary>
/// Deterministic, starvation-free scheduler for resumable structural work.
/// The initial pass reaches every available depth before weighted scheduling;
/// subsequent work uses smooth weighted deficit round robin.
/// </summary>
public sealed class GoalWorkScheduler
{
    public const int InitialStateQuantum = 128;
    public const int ProductiveStateQuantum = 512;
    public const int NearCompleteStateQuantum = 2_048;

    private const int WeightScale = 100;
    private const int MaximumAdaptiveBonus = WeightScale - 1;

    private readonly Dictionary<SearchBucketKey, BucketState> _states;
    private readonly BucketState[] _orderedStates;
    private readonly BucketState[] _coverageOrder;
    private readonly bool _multiQueues;
    private readonly GoalWorkSchedulingMode _schedulingMode;
    private readonly SearchResearchOptions? _research;
    private int _activeDepth = 7, _researchClear;
    private readonly GoalWorkQueueCounters _queueCounters = new();
    private readonly long[] _clearDeficits = new long[4];
    private readonly int[] _nextQueue = new int[4];
    private readonly bool[] _anchorTurn = [false, true, true, true];
    private int _coverageIndex;
    private long _researchSelections;
    private int _researchHeuristicIndex;
    private IReadOnlyDictionary<int, int> _clearClassCounts =
        new ReadOnlyDictionary<int, int>(new Dictionary<int, int>());

    public GoalWorkScheduler(IEnumerable<SearchBucketKey> buckets, bool enableMultiQueues = true,
        SearchResearchOptions? research = null, int initialActiveDepth = 7,
        GoalWorkSchedulingMode schedulingMode = GoalWorkSchedulingMode.LegacyMultiQueue)
    {
        ArgumentNullException.ThrowIfNull(buckets);
        if (initialActiveDepth is < 1 or > 7) throw new ArgumentOutOfRangeException(nameof(initialActiveDepth));
        if (!Enum.IsDefined(schedulingMode)) throw new ArgumentOutOfRangeException(nameof(schedulingMode));
        _multiQueues = enableMultiQueues;
        _schedulingMode = schedulingMode;
        _research = research?.Validate() is { } settings
            ? settings with { Schedule = settings.Schedule?.ToArray() } : null;
        _activeDepth = _research?.Method == SearchResearchMethod.IncrementalDepthReuse
            ? _research.InitialDepth : initialActiveDepth;

        var keys = buckets.ToArray();
        foreach (var key in keys)
        {
            Validate(key);
        }

        _orderedStates = keys
            .Distinct()
            .OrderBy(static key => key.TotalPieceCount)
            .ThenByDescending(static key => key.TargetClearCount)
            .ThenBy(static key => key.SetupPieceMultiset)
            .ThenBy(static key => key.OrientationClass)
            .ThenBy(static key => key.PivotBand)
            .ThenBy(static key => key.GeneratorKind)
            .ThenBy(static key => key.ConstructionPolicy)
            .Select(static key => new BucketState(key))
            .ToArray();
        _states = _orderedStates.ToDictionary(static state => state.Key);
        _coverageOrder = BuildCoverageOrder(_orderedStates);
    }

    public int ResearchDepthActivations { get; private set; }
    public int ActiveDepth => _activeDepth;
    public bool HasEligibleWork => _orderedStates.Any(Eligible);

    public bool ActivateDepth(int depth)
    {
        if (depth is < 1 or > 7) throw new ArgumentOutOfRangeException(nameof(depth));
        if (depth <= _activeDepth) return false;
        _activeDepth = depth;
        _coverageIndex = 0;
        return true;
    }

    /// <summary>
    /// Opens existing suspended lanes without recreating their cursors, pool or caches.
    /// This is incremental scope scheduling inspired by LPA*, not its g/rhs algorithm.
    /// The request/proof scope always remains the final scope, including inactive lanes.
    /// </summary>
    public void SetResearchElapsed(TimeSpan elapsed)
    {
        if (_research?.Method == SearchResearchMethod.IncrementalDepthReuse && _activeDepth < 7 &&
            (elapsed.TotalMilliseconds >= _research.ActivateAfterMilliseconds ||
             !_orderedStates.Any(s => !s.Completed && s.Key.TotalPieceCount <= _activeDepth)))
        {
            if (ActivateDepth(7)) ResearchDepthActivations++;
        }
        if (_research?.Method != SearchResearchMethod.PortfolioSchedule) return;
        var remaining = elapsed.TotalMilliseconds;
        var selected = 0;
        foreach (var segment in _research.Schedule!)
        {
            if (remaining < segment.Milliseconds) { selected = segment.ClearCount; break; }
            remaining -= segment.Milliseconds;
        }
        if (!_orderedStates.Any(s => !s.Completed && s.Key.TargetClearCount == selected)) selected = 0;
        if (selected == _researchClear) return;
        _researchClear = selected;
        _coverageIndex = 0;
    }

    private bool Eligible(BucketState state) => !state.Completed &&
        state.Key.TotalPieceCount <= _activeDepth &&
        (_researchClear == 0 || state.Key.TargetClearCount == _researchClear);

    public IReadOnlyList<GoalWorkQueueMetrics> QueueMetrics => _queueCounters.Snapshot;
    public long EstimatedMemoryBytes => 2048L + _states.Count * 512L;

    public void UpdateHints(SearchBucketKey key, GoalWorkHints hints)
    {
        ArgumentNullException.ThrowIfNull(hints);
        hints.Validate();
        if (!_states.TryGetValue(key, out var state)) throw new KeyNotFoundException($"Unknown search bucket: {key}.");
        state.Hints = hints;
    }

    /// <summary>
    /// Returns a detached, canonical-order snapshot. Mutating scheduler state
    /// later does not change an already obtained snapshot.
    /// </summary>
    public IReadOnlyList<GoalWorkBucketMetrics> BucketMetrics
    {
        get
        {
            var snapshot = new GoalWorkBucketMetrics[_orderedStates.Length];
            for (var index = 0; index < _orderedStates.Length; index++)
            {
                var state = _orderedStates[index];
                snapshot[index] = new GoalWorkBucketMetrics(
                    state.Key,
                    state.Quanta,
                    state.Reports,
                    state.States,
                    state.NewPaths,
                    state.NewFirstMoves,
                    state.LastNewPaths,
                    state.LastNewFirstMoves,
                    state.Completed,
                    state.NearComplete,
                    state.Deficit,
                    GetEffectiveWeight(state));
            }

            return Array.AsReadOnly(snapshot);
        }
    }

    public bool TryNext(out SearchBucketKey key) => TryNext(out key, out _);

    public bool TryNext(out SearchBucketKey key, out GoalWorkQueue queue)
    {
        queue = GoalWorkQueue.AnchorExact;
        while (_coverageIndex < _coverageOrder.Length)
        {
            var state = _coverageOrder[_coverageIndex++];
            if (!Eligible(state) || state.Quanta != 0)
            {
                continue;
            }

            Select(state, out key);
            _queueCounters.Select(queue);
            return true;
        }

        if (_research?.Method is SearchResearchMethod.RectangleSearch or
            SearchResearchMethod.ExplicitEstimation or
            SearchResearchMethod.MemoryBoundedBestFirstBeam or
            SearchResearchMethod.AnytimeMultiHeuristic or
            SearchResearchMethod.CompleteAnytimeBeam)
            return TryResearchNext(out key, out queue);

        if (_schedulingMode == GoalWorkSchedulingMode.AnytimeMultiHeuristic)
            return TryAnytimeMultiHeuristic(eligible: _orderedStates.Where(Eligible).ToArray(), out key, out queue);

        if (_multiQueues) return TryNextQueue(out key, out queue);

        BucketState? selected = null;
        long totalWeight = 0;
        foreach (var state in _orderedStates)
        {
            if (!Eligible(state))
            {
                continue;
            }

            var weight = GetEffectiveWeight(state);
            state.Deficit = SaturatingAdd(state.Deficit, weight);
            totalWeight = SaturatingAdd(totalWeight, weight);
            if (selected is null || state.Deficit > selected.Deficit)
            {
                selected = state;
            }
        }

        if (selected is null)
        {
            key = default;
            return false;
        }

        selected.Deficit = SaturatingSubtract(selected.Deficit, totalWeight);
        Select(selected, out key);
        _queueCounters.Select(queue);
        return true;
    }

    /// <summary>
    /// Ordering-only adaptations of anytime-search ideas. They share the exact
    /// resumable buckets and never mark work complete, discard a bucket, or
    /// change legality. The names describe the scheduling idea being tested;
    /// formal guarantees from the source algorithms do not transfer to CLEAR.
    /// </summary>
    private bool TryResearchNext(out SearchBucketKey key, out GoalWorkQueue queue)
    {
        var eligible = _orderedStates.Where(Eligible).ToArray();
        if (eligible.Length == 0) { key = default; queue = GoalWorkQueue.AnchorExact; return false; }

        return _research!.Method switch
        {
            SearchResearchMethod.RectangleSearch => TryRectangleSearch(eligible, out key, out queue),
            SearchResearchMethod.ExplicitEstimation => TryExplicitEstimation(eligible, out key, out queue),
            SearchResearchMethod.MemoryBoundedBestFirstBeam => TryMemoryBoundedBestFirst(eligible, out key, out queue),
            SearchResearchMethod.AnytimeMultiHeuristic => TryAnytimeMultiHeuristic(eligible, out key, out queue),
            SearchResearchMethod.CompleteAnytimeBeam => TryCompleteAnytimeBeam(eligible, out key, out queue),
            _ => throw new InvalidOperationException($"Unsupported research scheduler: {_research.Method}."),
        };
    }

    private bool TryRectangleSearch(BucketState[] eligible, out SearchBucketKey key, out GoalWorkQueue queue)
    {
        // A rectangle is a depth cap x service-width cap. Both axes grow in
        // steps, so deferred deeper/wider work is revisited instead of dropped.
        var stage = (int)Math.Min(12, _researchSelections / 32);
        var depthCap = Math.Min(_activeDepth, 4 + stage / 2);
        var widthCap = 1L << Math.Min(6, stage / 2);
        var inside = eligible.Where(state => state.Key.TotalPieceCount <= depthCap && state.Quanta <= widthCap).ToArray();
        if (inside.Length == 0) inside = eligible;
        var chosen = inside.OrderBy(state => state.Quanta)
            .ThenByDescending(state => state.Key.TargetClearCount)
            .ThenByDescending(state => state.Key.TotalPieceCount)
            .ThenBy(state => state.Key.SetupPieceMultiset)
            .First();
        return SelectResearch(chosen, GoalWorkQueue.AnchorExact, out key, out queue);
    }

    private bool TryExplicitEstimation(BucketState[] eligible, out SearchBucketKey key, out GoalWorkQueue queue)
    {
        // Periodic least-served anchor prevents a noisy yield estimate from
        // starving exact work. Between anchors, estimate expected CLEAR gain
        // separately from observed effort and maximize gain / effort.
        BucketState chosen;
        if (_researchSelections % 12 == 11)
            chosen = LeastServed(eligible);
        else
            chosen = eligible.OrderByDescending(ExplicitEstimationScore)
                .ThenBy(state => state.Quanta)
                .ThenByDescending(state => state.Key.TargetClearCount)
                .ThenByDescending(state => state.Key.TotalPieceCount)
                .First();
        return SelectResearch(chosen, GoalWorkQueue.AnchorExact, out key, out queue);
    }

    private static double ExplicitEstimationScore(BucketState state)
    {
        var observedGain = state.LastNewFirstMoves * 12.0 + state.LastNewPaths * 3.0;
        var qualityPrior = state.Key.TargetClearCount * 1.5 + state.Key.TotalPieceCount * 0.08;
        var averageEffort = state.States / (double)Math.Max(1L, state.Reports);
        return (qualityPrior + observedGain + 0.25) / (64.0 + averageEffort);
    }

    private bool TryMemoryBoundedBestFirst(BucketState[] eligible, out SearchBucketKey key, out GoalWorkQueue queue)
    {
        // The exact frontier does not expose node bytes per bucket, so retained
        // structural states are the deterministic memory-pressure proxy. Service
        // is balanced across depth layers, with a periodic least-served anchor.
        BucketState chosen;
        if (_researchSelections % 16 == 15)
        {
            chosen = LeastServed(eligible);
        }
        else
        {
            var depth = eligible.GroupBy(state => state.Key.TotalPieceCount)
                .OrderBy(group => group.Sum(state => state.States + state.Quanta * InitialStateQuantum) /
                                  (double)Math.Max(1, group.Count()))
                .ThenByDescending(group => group.Key)
                .First().Key;
            chosen = eligible.Where(state => state.Key.TotalPieceCount == depth)
                .OrderBy(state => state.States + state.Quanta * InitialStateQuantum)
                .ThenByDescending(state => state.Key.TargetClearCount)
                .ThenBy(state => state.Quanta)
                .First();
        }
        return SelectResearch(chosen, GoalWorkQueue.AnchorExact, out key, out queue);
    }

    private bool TryAnytimeMultiHeuristic(BucketState[] eligible, out SearchBucketKey key, out GoalWorkQueue queue)
    {
        if (eligible.Length == 0)
        {
            key = default;
            queue = GoalWorkQueue.AnchorExact;
            return false;
        }

        // One shared exact state set is serviced by an anchor plus independent
        // heuristic queues. The anchor receives every fourth post-coverage turn.
        if (_researchSelections % 4 == 3)
        {
            var anchor = SelectWeightedAnchor(eligible);
            return SelectResearch(anchor, GoalWorkQueue.AnchorExact, out key, out queue);
        }

        var policies = Enum.GetValues<GoalWorkQueue>().Where(candidate => candidate != GoalWorkQueue.AnchorExact).ToArray();
        for (var attempt = 0; attempt < policies.Length; attempt++)
        {
            var policy = policies[_researchHeuristicIndex++ % policies.Length];
            var candidates = eligible.Where(state =>
                policy != GoalWorkQueue.TstScarcity || state.Key.TargetClearCount == 3)
                .Where(state => policy != GoalWorkQueue.TsdScarcity || state.Key.TargetClearCount == 2)
                .ToArray();
            if (candidates.Length == 0) continue;
            var chosen = candidates[0];
            foreach (var state in candidates.Skip(1))
            {
                var compare = GoalWorkQueueOrdering.Compare(policy, state.Hints, chosen.Hints,
                    state.Key.TargetClearCount, chosen.Key.TargetClearCount);
                if (compare < 0 || compare == 0 && state.Quanta < chosen.Quanta) chosen = state;
            }
            return SelectResearch(chosen, policy, out key, out queue);
        }

        return SelectResearch(LeastServed(eligible), GoalWorkQueue.AnchorExact, out key, out queue);
    }

    private bool TryCompleteAnytimeBeam(BucketState[] eligible, out SearchBucketKey key, out GoalWorkQueue queue)
    {
        // CABS-style complete widening: every live bucket is serviced to widths
        // 2,4,8,... before the next width. Work outside the current width remains
        // resumable and is never discarded.
        var minimum = eligible.Min(state => state.Quanta);
        long width = 2;
        while (width <= minimum && width < 1024) width <<= 1;
        var band = eligible.Where(state => state.Quanta < width).ToArray();
        if (band.Length == 0) band = eligible;
        var chosen = band.OrderBy(state => state.Quanta)
            .ThenByDescending(state => state.Key.TargetClearCount)
            .ThenByDescending(state => state.Key.TotalPieceCount)
            .First();
        return SelectResearch(chosen, GoalWorkQueue.AnchorExact, out key, out queue);
    }

    private BucketState SelectWeightedAnchor(BucketState[] eligible)
    {
        if (eligible.Length == 0)
        {
            throw new InvalidOperationException("Cannot select an AMHA anchor without eligible buckets.");
        }

        BucketState? chosen = null;
        long total = 0;
        foreach (var state in eligible)
        {
            var weight = GetEffectiveWeight(state);
            state.Deficit = SaturatingAdd(state.Deficit, weight);
            total = SaturatingAdd(total, weight);
            if (chosen is null || state.Deficit > chosen.Deficit) chosen = state;
        }
        chosen!.Deficit = SaturatingSubtract(chosen.Deficit, total);
        return chosen;
    }

    private static BucketState LeastServed(BucketState[] eligible) => eligible
        .OrderBy(state => state.Quanta)
        .ThenByDescending(state => state.Key.TargetClearCount)
        .ThenByDescending(state => state.Key.TotalPieceCount)
        .First();

    private bool SelectResearch(BucketState state, GoalWorkQueue selectedQueue,
        out SearchBucketKey key, out GoalWorkQueue queue)
    {
        queue = selectedQueue;
        _researchSelections++;
        Select(state, out key);
        _queueCounters.Select(queue);
        return true;
    }

    private bool TryNextQueue(out SearchBucketKey key, out GoalWorkQueue queue)
    {
        // Clear reservations precede heuristic preference: a good hole/parity
        // estimate never steals the TST/TSD minimum service share.
        var selectedClear = 0;
        long total = 0;
        for (var clear = 3; clear >= 1; clear--)
        {
            if (!_orderedStates.Any(state => Eligible(state) && state.Key.TargetClearCount == clear)) continue;
            var weight = (clear == 3 ? 5 : clear == 2 ? 3 : 1) * WeightScale + GetScarcityBonus(clear);
            _clearDeficits[clear] = SaturatingAdd(_clearDeficits[clear], weight);
            total = SaturatingAdd(total, weight);
            if (selectedClear == 0 || _clearDeficits[clear] > _clearDeficits[selectedClear]) selectedClear = clear;
        }
        queue = GoalWorkQueue.AnchorExact;
        if (selectedClear == 0) { key = default; return false; }
        _clearDeficits[selectedClear] = SaturatingSubtract(_clearDeficits[selectedClear], total);
        var eligible = _orderedStates.Where(state => Eligible(state) && state.Key.TargetClearCount == selectedClear).ToArray();
        if (!_anchorTurn[selectedClear])
        {
            var policies = Enum.GetValues<GoalWorkQueue>().Where(candidate => candidate != GoalWorkQueue.AnchorExact &&
                (candidate != GoalWorkQueue.TstScarcity || selectedClear == 3) &&
                (candidate != GoalWorkQueue.TsdScarcity || selectedClear == 2)).ToArray();
            queue = policies[_nextQueue[selectedClear]++ % policies.Length];
        }
        _anchorTurn[selectedClear] = !_anchorTurn[selectedClear];
        BucketState? chosen = null;
        if (queue == GoalWorkQueue.AnchorExact)
        {
            long anchorTotal = 0;
            foreach (var state in eligible)
            {
                var weight = GetEffectiveWeight(state);
                state.Deficit = SaturatingAdd(state.Deficit, weight);
                anchorTotal = SaturatingAdd(anchorTotal, weight);
                if (chosen is null || state.Deficit > chosen.Deficit) chosen = state;
            }
            chosen!.Deficit = SaturatingSubtract(chosen.Deficit, anchorTotal);
        }
        else
        {
            foreach (var state in eligible)
            {
                var compare = chosen is null ? -1 : GoalWorkQueueOrdering.Compare(queue, state.Hints, chosen.Hints,
                    state.Key.TargetClearCount, chosen.Key.TargetClearCount);
                if (chosen is null || compare < 0 || compare == 0 && state.Quanta < chosen.Quanta) chosen = state;
            }
        }
        Select(chosen!, out key);
        _queueCounters.Select(queue);
        return true;
    }

    /// <summary>Origin accounting is independent of a quantum that later drains a pending proof.</summary>
    public void ReportQueueWork(GoalWorkQueue queue, long states = 0, long results = 0,
        long ordered = 0, long exactVerified = 0, long newPaths = 0, long newFirstMoves = 0) =>
        _queueCounters.Add(queue, states, results, ordered, exactVerified, newPaths, newFirstMoves);

    public void ReportWork(SearchBucketKey key, GoalWorkQueue queue, long states, long results,
        long ordered, long exactVerified, int newPaths, int newFirstMoves, bool completed, bool nearComplete = false)
    {
        if (results < 0 || ordered < 0 || exactVerified < 0 || !Enum.IsDefined(queue))
            throw new ArgumentOutOfRangeException(nameof(results));
        ReportWork(key, states, newPaths, newFirstMoves, completed, nearComplete);
        ReportQueueWork(queue, states, results, ordered, exactVerified, newPaths, newFirstMoves);
    }

    public void ReportWork(
        SearchBucketKey key,
        long states,
        int newPaths,
        int newFirstMoves,
        bool completed,
        bool nearComplete = false)
    {
        if (states < 0) throw new ArgumentOutOfRangeException(nameof(states));
        if (newPaths < 0) throw new ArgumentOutOfRangeException(nameof(newPaths));
        if (newFirstMoves < 0) throw new ArgumentOutOfRangeException(nameof(newFirstMoves));
        if (!_states.TryGetValue(key, out var state))
        {
            throw new KeyNotFoundException($"Unknown search bucket: {key}.");
        }

        state.Reports = SaturatingAdd(state.Reports, 1);
        state.States = SaturatingAdd(state.States, states);
        state.NewPaths = SaturatingAdd(state.NewPaths, newPaths);
        state.NewFirstMoves = SaturatingAdd(state.NewFirstMoves, newFirstMoves);
        state.LastNewPaths = newPaths;
        state.LastNewFirstMoves = newFirstMoves;
        state.Hints = state.Hints with { FirstMoveNovelty = newFirstMoves };

        // Completion is caller-owned evidence and is intentionally sticky.
        // Resource use, an empty quantum, or a large estimated cost never
        // completes a bucket implicitly.
        state.Completed |= completed;
        state.NearComplete = !state.Completed && nearComplete;
    }

    public int GetStateQuantum(SearchBucketKey key)
    {
        if (!_states.TryGetValue(key, out var state))
        {
            throw new KeyNotFoundException($"Unknown search bucket: {key}.");
        }

        if (state.Reports == 0)
        {
            return InitialStateQuantum;
        }

        if (state.NearComplete)
        {
            return NearCompleteStateQuantum;
        }

        if (_research?.Method == SearchResearchMethod.CompleteAnytimeBeam)
        {
            var width = InitialStateQuantum;
            var reports = Math.Max(1L, state.Reports);
            while (reports >= 2 && width < NearCompleteStateQuantum)
            {
                reports >>= 1;
                width <<= 1;
            }
            return Math.Min(width, NearCompleteStateQuantum);
        }

        return state.LastNewPaths > 0 || state.LastNewFirstMoves > 0
            ? ProductiveStateQuantum
            : InitialStateQuantum;
    }

    public void SetClearClassCounts(IReadOnlyDictionary<int, int> counts)
    {
        ArgumentNullException.ThrowIfNull(counts);
        var copy = new Dictionary<int, int>(counts.Count);
        foreach (var pair in counts)
        {
            if (pair.Value < 0)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(counts),
                    pair.Value,
                    "Clear-class counts cannot be negative.");
            }

            copy[pair.Key] = pair.Value;
        }

        _clearClassCounts = new ReadOnlyDictionary<int, int>(copy);
    }

    private static BucketState[] BuildCoverageOrder(BucketState[] orderedStates)
    {
        var depthGroups = orderedStates
            .GroupBy(static state => state.Key.TotalPieceCount)
            .OrderBy(static group => group.Key)
            .Select(static group => group.ToArray())
            .ToArray();
        var maximumBucketsAtOneDepth = depthGroups.Length == 0
            ? 0
            : depthGroups.Max(static group => group.Length);
        var coverage = new List<BucketState>(orderedStates.Length);

        // Round-robin the ordinal bucket within each depth. Position zero is
        // the highest clear class, so all reachable depths receive one small
        // quantum before any depth receives its second initial quantum.
        for (var position = 0; position < maximumBucketsAtOneDepth; position++)
        {
            foreach (var depthGroup in depthGroups)
            {
                if (position < depthGroup.Length)
                {
                    coverage.Add(depthGroup[position]);
                }
            }
        }

        return coverage.ToArray();
    }

    private static void Validate(SearchBucketKey key)
    {
        if (key.TotalPieceCount is < 1 or > 7)
        {
            throw new ArgumentOutOfRangeException(
                nameof(key),
                key.TotalPieceCount,
                "Total piece count must be in the automatic-search range 1..7.");
        }

        if (key.TargetClearCount is < 1 or > 3)
        {
            throw new ArgumentOutOfRangeException(
                nameof(key),
                key.TargetClearCount,
                "Target clear count must be 1, 2, or 3.");
        }

        if (!Enum.IsDefined(key.GeneratorKind))
        {
            throw new ArgumentOutOfRangeException(nameof(key), key.GeneratorKind, "Unknown generator kind.");
        }

        if (!Enum.IsDefined(key.ConstructionPolicy))
        {
            throw new ArgumentOutOfRangeException(nameof(key), key.ConstructionPolicy, "Unknown construction policy.");
        }
    }

    private void Select(BucketState state, out SearchBucketKey key)
    {
        state.Quanta = SaturatingAdd(state.Quanta, 1);
        key = state.Key;
    }

    private int GetEffectiveWeight(BucketState state)
    {
        var baseWeight = state.Key.TargetClearCount switch
        {
            3 => 5,
            2 => 3,
            _ => 1,
        };

        var adaptive = GetScarcityBonus(state.Key.TargetClearCount)
            + GetNoveltyBonus(state)
            + GetResumeBonus(state)
            - GetEstimatedCostPenalty(state);

        // Each clear class retains its 5:3:1 minimum share. Keeping the
        // adaptation below one weight unit also preserves TST > TSD > single
        // while still ordering buckets within those guaranteed shares.
        adaptive = Math.Clamp(adaptive, 0, MaximumAdaptiveBonus);
        return checked(baseWeight * WeightScale + adaptive);
    }

    private int GetScarcityBonus(int targetClearCount)
    {
        var currentCount = _clearClassCounts.TryGetValue(targetClearCount, out var count)
            ? count
            : 0;
        return targetClearCount switch
        {
            3 when currentCount == 0 => 40,
            3 when currentCount < 3 => 20,
            2 when currentCount == 0 => 30,
            2 when currentCount < 2 => 15,
            1 when currentCount == 0 => 10,
            1 when currentCount < 5 => 5,
            _ => 0,
        };
    }

    private static int GetNoveltyBonus(BucketState state) =>
        state.LastNewFirstMoves > 0
            ? 24
            : state.LastNewPaths > 0
                ? 12
                : 0;

    private static int GetResumeBonus(BucketState state) =>
        state.NearComplete
            ? 24
            : state.Reports > 0
                ? 8
                : 0;

    private static int GetEstimatedCostPenalty(BucketState state)
    {
        if (state.States == 0)
        {
            return 0;
        }

        var discoveries = SaturatingAdd(state.NewPaths, state.NewFirstMoves);
        if (discoveries == 0)
        {
            return 24;
        }

        var statesPerDiscovery = state.States / discoveries;
        return statesPerDiscovery switch
        {
            > 2_048 => 16,
            > 512 => 8,
            _ => 0,
        };
    }

    private static long SaturatingAdd(long left, long right)
    {
        if (right > 0 && left > long.MaxValue - right) return long.MaxValue;
        if (right < 0 && left < long.MinValue - right) return long.MinValue;
        return left + right;
    }

    private static long SaturatingSubtract(long left, long right) =>
        right > 0 && left < long.MinValue + right
            ? long.MinValue
            : left - right;

    private sealed class BucketState(SearchBucketKey key)
    {
        public SearchBucketKey Key { get; } = key;
        public GoalWorkHints Hints { get; set; } = new();

        public long Quanta { get; set; }

        public long Reports { get; set; }

        public long States { get; set; }

        public long NewPaths { get; set; }

        public long NewFirstMoves { get; set; }

        public int LastNewPaths { get; set; }

        public int LastNewFirstMoves { get; set; }

        public bool Completed { get; set; }

        public bool NearComplete { get; set; }

        public long Deficit { get; set; }
    }
}
