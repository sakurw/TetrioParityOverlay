using System.Diagnostics;
using System.Numerics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Planning;

/// <summary>
/// Forward legal 2/3-lock prefixes meet a remaining template kernel. In particular,
/// prefix cells may supply support absent at the root. This is neither the static
/// MITM solver nor a pattern witness replay. Only full-root ordered proofs escape.
/// Each depth/clear/prefix bucket keeps its frontier and receives one atomic turn.
/// </summary>
internal sealed class OrderedPrefixKernelSearch : IDisposable
{
    private readonly GoalDirectedSearchRequest _request;
    private readonly ConstructionPolicy _policy;
    private readonly OrderedPrefixKernelOptions _options;
    private readonly PatternDatabaseLoadResult _load;
    private readonly SearchReachabilityCache _reachability;
    private readonly bool _ownsIndexMemory;
    private readonly Bucket[] _buckets;
    private readonly PatternGoalBuilder _goals = new();
    private readonly FinalRotationAlternativeCatalog _rotations = new();
    private readonly OrderedConstructionVerifier _verifier = new();
    private readonly OrderedParityEvaluator _parity = new();
    private readonly HashSet<FirstMoveKey> _firstMoves = [];
    private int _next;
    private bool _disposed;
    private string? _stop;
    private long _states, _prefixStates, _canonical, _transpositions, _duplicatePrefixes;
    private long _embeddings, _matches, _checks, _joins, _empty, _coverage, _support, _flow;
    private long _rotation, _midClear, _goalRejects, _ordered, _verified, _duplicates, _newPaths, _newFirst, _peak;

    internal OrderedPrefixKernelSearch(GoalDirectedSearchRequest request, PieceFlowAnalysis flow,
        ConstructionPolicy policy, PatternDatabaseLoadResult load, SearchReachabilityCache reachability,
        OrderedPrefixKernelOptions? options = null, bool ownsIndexMemory = true)
    {
        _request = request;
        _policy = policy;
        _options = (options ?? new()).Validate();
        _load = load;
        _reachability = reachability;
        _ownsIndexMemory = ownsIndexMemory;
        _buckets = flow.Plans.Where(plan => plan.TotalPieceCount >= 3)
            .GroupBy(plan => plan.TotalPieceCount).OrderBy(group => group.Key)
            .SelectMany(group => new[] { 3, 2 }
                .Where(clear => clear >= request.SearchOptions.MinimumLineClearCount)
                .SelectMany(clear =>
                Enumerable.Range(2, Math.Min(_options.MaximumPrefixDepth, group.Key - 1) - 1)
                    .Select(prefix => new Bucket(group.Key, clear, prefix, new Queue<PieceFlowPlan>(group.Where(plan =>
                        plan.TerminalPrerequisite == PieceFlowTerminalPrerequisite.None || prefix < plan.TotalPieceCount - 1))))))
            .ToArray();
        if (load.Index is null) _stop = "KernelSourceRejected";
        else if (request.PieceFlow.CurrentPiece is null) _stop = "UnknownCurrent";
    }

    internal bool IsExhausted => _stop is not null || _buckets.All(bucket => bucket.Complete);
    internal long States => _states;
    internal long StructuralResults => _joins;
    internal long OrderedCalls => _ordered;
    private long FrontierBytes => 4096 + _goals.EstimatedMemoryBytes + _rotations.EstimatedMemoryBytes +
        _buckets.Sum(bucket => 1024L + bucket.Plans.Count * 256L + (bucket.Job?.EstimatedBytes ?? 0)) + _firstMoves.Count * 128L;
    internal long EstimatedMemoryBytes => FrontierBytes + (_ownsIndexMemory ? _load.Index?.EstimatedMemoryBytes ?? 0 : 0);
    internal OrderedPrefixKernelMetrics Metrics => new(_stop ?? (IsExhausted ? "FiniteAuxiliaryWorkExhausted" : "Running"),
        _load.Diagnostic, _prefixStates, _canonical, _transpositions, _duplicatePrefixes,
        _embeddings, _matches, _checks, _joins, _empty, _coverage, _support, _flow,
        _rotation, _midClear, _goalRejects, _ordered, _verified, _duplicates, _newPaths, _newFirst,
        _states, EstimatedMemoryBytes, _peak, IsExhausted);
    internal IReadOnlyList<GeneratorExecutionMetrics> GeneratorMetrics => _buckets
        .GroupBy(bucket => (bucket.Depth, bucket.Clear)).Select(group => new GeneratorExecutionMetrics(
            group.Key.Depth, group.Key.Clear, CandidateGeneratorKind.OrderedPrefixKernel,
            group.Sum(bucket => bucket.Advances), group.Sum(bucket => bucket.States),
            group.Sum(bucket => bucket.Joins), group.Sum(bucket => bucket.Ordered), group.Sum(bucket => bucket.NewPaths))).ToArray();

    internal void Advance(SearchSliceBudget budget, CandidatePool pool, ISet<string> evaluated,
        Action<RankedTerminalPath> pathVerified, CancellationToken token)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        budget.Validate();
        token.ThrowIfCancellationRequested();
        var started = Stopwatch.GetTimestamp();
        var startStates = _states;
        var startJoins = _joins;
        var startOrdered = _ordered;
        while (!IsExhausted && Stopwatch.GetElapsedTime(started) < budget.TimeQuantum &&
            _states - startStates < budget.StructuralStateQuantum &&
            _joins - startJoins < budget.StructuralResultQuantum &&
            _ordered - startOrdered < budget.OrderedVerificationQuantum)
        {
            token.ThrowIfCancellationRequested();
            CheckLimits();
            if (IsExhausted) break;
            var bucket = NextBucket();
            if (bucket is null) break;
            bucket.Advances++;
            var previous = _states;
            Step(bucket, pool, evaluated, pathVerified, token);
            bucket.States += _states - previous;
            CheckLimits();
        }
    }

    private Bucket? NextBucket()
    {
        for (var offset = 0; offset < _buckets.Length; offset++)
        {
            var index = (_next + offset) % _buckets.Length;
            if (_buckets[index].Complete) continue;
            _next = (index + 1) % _buckets.Length;
            return _buckets[index];
        }
        return null;
    }

    private void Step(Bucket bucket, CandidatePool pool, ISet<string> evaluated,
        Action<RankedTerminalPath> pathVerified, CancellationToken token)
    {
        if (bucket.Job is null)
        {
            _states++;
            if (!bucket.Plans.TryDequeue(out var plan)) return;
            bucket.Job = new Job(plan, bucket.Prefix,
                EnumerateKernels(plan, bucket.Prefix, bucket.Clear).GetEnumerator());
            return;
        }
        var job = bucket.Job;
        if (job.Verified.TryPeek(out var proof))
        {
            _states++;
            var provenance = new CandidateProvenance(CandidateGeneratorKind.OrderedPrefixKernel,
                job.VerifiedPolicy, PatternId: job.VerifiedPatternId);
            if (proof.ActualClearCount < _request.SearchOptions.MinimumLineClearCount)
            {
                job.Verified.Dequeue();
                _verified++;
                return;
            }
            var path = evaluated.Contains(proof.GameplayPathKey) ? null :
                _parity.Evaluate(proof, _request.KnownEventAxisColumn).WithProvenance(provenance);
            job.Verified.Dequeue();
            _verified++;
            if (path is null) { _duplicates++; pool.AddProvenance(proof.GameplayPathKey, provenance); return; }
            evaluated.Add(path.GameplayPathKey);
            pool.Add(path);
            _newPaths++;
            bucket.NewPaths++;
            if (_firstMoves.Add(path.FirstMove)) _newFirst++;
            pathVerified(path);
            return;
        }
        if (job.Offer is not null)
        {
            _states++;
            VerifyOffer(job, bucket, token);
            return;
        }
        if (!job.KernelsReady)
        {
            _states++;
            if (job.KernelSource.MoveNext())
            {
                _embeddings++;
                var kernel = job.KernelSource.Current;
                if (_request.InitialBoard.Occupancy.Intersects(kernel.AddedCells | kernel.RequiredEmpty)) { _empty++; return; }
                var missing = (kernel.RequiredExistingSupport | RequiredClearCells(kernel)) &
                    ~(_request.InitialBoard.Occupancy | kernel.AddedCells);
                if (missing.OccupiedCount > job.PrefixDepth * 4) { _coverage++; return; }
                job.Kernels.Add(kernel);
                return;
            }
            job.KernelsReady = true;
            job.KernelSource.Dispose();
            if (job.Kernels.Count == 0) { CompleteJob(bucket); return; }
            job.Prefix = new(_request, job.Plan, job.PrefixDepth, _reachability, _options.PrefixTranspositionCapacity);
            _flow += job.Prefix.PieceFlowRejects;
            _midClear += job.Prefix.IntermediateClearRejects;
            if (job.Prefix.IsComplete) CompleteJob(bucket);
            return;
        }
        if (job.Witness is not null)
        {
            _states++;
            if (job.NextKernel >= job.Kernels.Count) { job.Witness = null; job.NextKernel = 0; return; }
            var kernel = job.Kernels[job.NextKernel];
            var offer = TryJoin(job, kernel, token);
            job.NextKernel++;
            if (offer is null) return;
            _joins++;
            bucket.Joins++;
            job.Offer = offer;
            return;
        }
        var cursor = job.Prefix!;
        var before = (cursor.States, cursor.PrefixStates, cursor.CanonicalStates, cursor.TranspositionHits,
            cursor.DuplicateWitnesses, cursor.IntermediateClearRejects, cursor.PieceFlowRejects);
        job.Witness = cursor.Step(token);
        _states += cursor.States - before.States;
        _prefixStates += cursor.PrefixStates - before.PrefixStates;
        _canonical += cursor.CanonicalStates - before.CanonicalStates;
        _transpositions += cursor.TranspositionHits - before.TranspositionHits;
        _duplicatePrefixes += cursor.DuplicateWitnesses - before.DuplicateWitnesses;
        _midClear += cursor.IntermediateClearRejects - before.IntermediateClearRejects;
        _flow += cursor.PieceFlowRejects - before.PieceFlowRejects;
        if (cursor.IsComplete && job.Witness is null) CompleteJob(bucket);
    }

    private JoinOffer? TryJoin(Job job, PatternEmbedding kernel, CancellationToken token)
    {
        _checks++;
        var prefix = job.Witness!;
        if (prefix.Board.Occupancy.Intersects(kernel.AddedCells | kernel.RequiredEmpty)) { _empty++; return null; }
        if (!prefix.Board.Occupancy.ContainsAll(kernel.RequiredExistingSupport) ||
            !(prefix.Board.Occupancy | kernel.AddedCells).ContainsAll(RequiredClearCells(kernel)))
        { _coverage++; return null; }
        _matches++;
        var suffix = kernel.Placements.Select(placement => new PlacedPieceTemplate(
            new(placement.OccurrenceIndex, placement.Piece), placement.Rotation, placement.OriginX, placement.OriginY)).ToArray();
        // Stored contact edges are proof-specific, not universal requirements:
        // new prefix cells may supply an alternative support. Recompute the
        // necessary order DP against this actual prefix board and exact plan.
        if (SetupOrderFeasibility.CheckPlanSupport(prefix.Board, suffix, job.SuffixPlan, token).CanPrune)
        { _support++; return null; }
        var input = new PieceFlowInput(prefix.Flow.Current, _request.PieceFlow.NextQueue.Skip(prefix.Flow.NextIndex),
            prefix.Flow.HoldKnowledge, prefix.Flow.HeldPiece, prefix.Flow.HoldAvailable);
        if (SetupOrderFeasibility.CheckPieceFlow(prefix.Board, suffix, input, job.SuffixPlan, token).CanPrune)
        { _flow++; return null; }
        var finalBoard = new SearchBoard(prefix.Board.Occupancy | kernel.AddedCells);
        if (finalBoard.HasFullRows) { _midClear++; return null; }
        var terminal = TetrominoGeometry.CreatePose(CellKind.T, kernel.Terminal.Rotation,
            kernel.Terminal.OriginX, kernel.Terminal.OriginY, EvidenceConfidence.GeometryDerived);
        var rotations = _rotations.Get(terminal, _request.MovementRules);
        if (rotations.SurvivingBits(finalBoard.Occupancy, rotations.AllBits, finalBoard: true).IsZero)
        { _rotation++; return null; }
        var all = prefix.Placements.Concat(suffix.Select(placement => new PlacedPieceTemplate(
            new(placement.Occurrence.Index + job.PrefixDepth, placement.Piece), placement.Rotation,
            placement.OriginX, placement.OriginY))).ToArray();
        var fixedParking = kernel.Placements.Where(placement => placement.IsParking)
            .Select(placement => placement.OccurrenceIndex + job.PrefixDepth).ToArray();
        var allowance = (int)_policy - fixedParking.Length;
        var variants = Enumerable.Range(0, 1 << job.PrefixDepth)
            .Where(bits => BitOperations.PopCount((uint)bits) <= allowance)
            .OrderBy(bits => BitOperations.PopCount((uint)bits)).ThenBy(bits => bits)
            .Select(bits => fixedParking.Concat(Enumerable.Range(0, job.PrefixDepth)
                .Where(index => (bits & (1 << index)) != 0)).Order().ToArray()).ToArray();
        return variants.Length == 0 ? null : new(kernel, terminal, all, variants);
    }

    private void VerifyOffer(Job job, Bucket bucket, CancellationToken token)
    {
        var offer = job.Offer!;
        if (offer.NextParking >= offer.ParkingVariants.Count) { job.Offer = null; return; }
        var parking = offer.ParkingVariants[offer.NextParking];
        var structural = offer.Placements.Where(placement => !parking.Contains(placement.Occurrence.Index)).ToArray();
        var goal = _goals.TryBuild(_request.InitialBoard, offer.Terminal, offer.Kernel.TargetClearRows,
            offer.Kernel.RequiredEmpty, structural, job.Plan, _request.MovementRules,
            _request.SearchOptions.RequireConstructionRelevance, token, out _);
        if (goal is null) { _goalRejects++; offer.NextParking++; return; }
        // The verifier can exchange equal-kind placements across the join.
        // Return its actual full-root path, never hand-concatenate a prefix
        // with an unchecked suffix or relabel the stored witness as verified.
        _ordered++;
        bucket.Ordered++;
        var result = _verifier.VerifyWithOptions(_request.InitialBoard, goal, offer.Placements, job.Plan,
            _request.MovementRules, _request.SpinRules,
            new(_request.SearchOptions.RequireConstructionRelevance, parking), _reachability, token);
        offer.NextParking++;
        job.VerifiedPatternId = offer.Kernel.PatternId;
        job.VerifiedPolicy = (ConstructionPolicy)parking.Length;
        foreach (var construction in result.Constructions.Where(construction =>
            construction.TerminalKind == OrderedTerminalKind.PlannedGoal &&
            construction.ActualTotalPieceCount == job.Plan.TotalPieceCount &&
            construction.Simulation.ClearedRows.Count == bucket.Clear)) job.Verified.Enqueue(construction);
    }

    private IEnumerable<PatternEmbedding> EnumerateKernels(PieceFlowPlan plan, int prefix, int clear)
    {
        var multiset = PieceMultiset.From(plan.Turns.Skip(prefix).SkipLast(1).Select(turn => turn.Piece));
        PatternRuleSignature rules;
        try { rules = PatternRuleSignature.From(_request.MovementRules, _request.SpinRules); }
        catch (NotSupportedException) { yield break; }
        foreach (var variant in _load.Index!.Find(multiset, rules, _policy).Where(variant => variant.Template.ClearCount == clear))
        {
            var template = variant.PreparedTemplate;
            var minimumY = template.SourceWindowTouchesFloor ? 0 : 1;
            var maximumY = template.SourceWindowTouchesFloor ? 0 : 40 - template.WindowHeight;
            for (var y = minimumY; y <= maximumY; y++)
            for (var x = 0; x <= 10 - template.WindowWidth; x++)
                yield return PatternNormalizer.Transform(template, x, y, reflect: false);
        }
    }

    private static SearchBitboard RequiredClearCells(PatternEmbedding kernel)
    {
        var cells = SearchBitboard.Empty;
        foreach (var y in kernel.TargetClearRows)
        for (var x = 0; x < 10; x++) cells = cells.WithCell(x, y);
        return cells & ~kernel.Terminal.Mask;
    }

    private void CheckLimits()
    {
        _peak = Math.Max(_peak, FrontierBytes);
        _stop ??= _states >= _options.MaxWorkStates ? "WorkLimit" : _checks >= _options.MaxJoinChecks ? "JoinLimit" :
            FrontierBytes >= _options.MaxEstimatedFrontierBytes ? "FrontierMemoryLimit" : null;
    }
    private void CompleteJob(Bucket bucket)
    { _peak = Math.Max(_peak, FrontierBytes); bucket.Job?.Dispose(); bucket.Job = null; }
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var bucket in _buckets) { bucket.Job?.Dispose(); bucket.Job = null; bucket.Plans.Clear(); }
        _firstMoves.Clear();
    }

    private sealed class Bucket(int depth, int clear, int prefix, Queue<PieceFlowPlan> plans)
    {
        internal int Depth => depth;
        internal int Clear => clear;
        internal int Prefix => prefix;
        internal Queue<PieceFlowPlan> Plans => plans;
        internal Job? Job;
        internal bool Complete => Job is null && Plans.Count == 0;
        internal long Advances, States, Joins, Ordered, NewPaths;
    }
    private sealed class Job(PieceFlowPlan plan, int prefixDepth, IEnumerator<PatternEmbedding> kernelSource) : IDisposable
    {
        internal PieceFlowPlan Plan => plan;
        internal int PrefixDepth => prefixDepth;
        internal PieceFlowPlan SuffixPlan { get; } = new(plan.Turns.Skip(prefixDepth)
            .Select((turn, index) => new PieceTurn(index, turn.Piece, turn.HoldAction)),
            plan.TotalPieceCount - prefixDepth - 1, plan.TerminalPrerequisite);
        internal IEnumerator<PatternEmbedding> KernelSource => kernelSource;
        internal List<PatternEmbedding> Kernels { get; } = [];
        internal bool KernelsReady;
        internal OrderedPrefixCursor? Prefix;
        internal PrefixWitness? Witness;
        internal int NextKernel;
        internal JoinOffer? Offer;
        internal Queue<VerifiedOrderedConstruction> Verified { get; } = [];
        internal string? VerifiedPatternId;
        internal ConstructionPolicy VerifiedPolicy;
        internal long EstimatedBytes => 2048 + Kernels.Sum(kernel => 4096L + kernel.Placements.Count * 512L) +
            (Prefix?.EstimatedMemoryBytes ?? 0) + Verified.Count * 65_536L + (Offer is null ? 0 : 8192) +
            (Witness is null ? 0 : 4096);
        public void Dispose() { kernelSource.Dispose(); Prefix?.Dispose(); Kernels.Clear(); Verified.Clear(); Witness = null; Offer = null; }
    }
    private sealed class JoinOffer(PatternEmbedding kernel, PlacementPoseEvidence terminal,
        IReadOnlyList<PlacedPieceTemplate> placements, IReadOnlyList<int[]> parkingVariants)
    {
        internal PatternEmbedding Kernel => kernel;
        internal PlacementPoseEvidence Terminal => terminal;
        internal IReadOnlyList<PlacedPieceTemplate> Placements => placements;
        internal IReadOnlyList<int[]> ParkingVariants => parkingVariants;
        internal int NextParking;
    }
}
