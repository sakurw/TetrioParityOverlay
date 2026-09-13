using System.Diagnostics;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Planning;

public sealed partial class PersistentTSpinSearchSession
{
    private readonly Queue<VerifiedTerminalSuffix> _pendingSuffixes = new();
    private SearchReuseMetrics _reuse = new();
    private long _suffixOrderedVerifications;
    private SearchReuseMetrics ProjectReuseMetrics() => _reuse with
    {
        FrontierOrderedVerifications = _reuse.FrontierOrderedVerifications + (_beamStack?.Metrics.ImportedOrderedCalls ?? 0),
        FrontierVerifiedPaths = _reuse.FrontierVerifiedPaths + (_beamStack?.Metrics.ImportedVerifiedPaths ?? 0),
        FrontierExactVerifiedCandidates = _reuse.FrontierExactVerifiedCandidates + (_beamStack?.Metrics.ImportedExactVerifiedCandidates ?? 0),
    };
    private long TotalOrderedVerifications => (_work?.OrderedVerifications ?? 0) + _suffixOrderedVerifications +
        (_patterns?.OrderedCalls ?? 0) + (_heuristics?.OrderedCalls ?? 0) + (_twoPiece?.OrderedVerifications ?? 0) +
        (_prefixKernel?.OrderedCalls ?? 0) + (_beamStack?.OrderedCalls ?? 0);

    /// <summary>
    /// Creates a new-root session. Only a fully matched authoritative child/state may
    /// transfer suffix geometry. Old root-dependent frontier and negative memos never transfer.
    /// </summary>
    public PersistentTSpinSearchSession CreateSuccessor(GoalDirectedSearchRequest nextRequest,
        PersistentSearchOptions options, AuthoritativeSearchLock? boundary, string? lineageRejection = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var match = lineageRejection is null && boundary is not null
            ? VerifiedPlans.TryMatch(boundary, nextRequest, options.ConstructionPolicy) : null;
        var positive = lineageRejection is null && boundary is not null && options.EnableBeamStack && options.PositiveFrontierCapacity > 0
            ? _positiveFrontiers.TryMatch(boundary, nextRequest, options.ConstructionPolicy) : null;
        var kind = match?.Kind ?? positive?.Kind;
        var previousReuse = ProjectReuseMetrics();
        var successor = new PersistentTSpinSearchSession(nextRequest, options,
            options.ReachabilityCacheBytes == _reachability.CapacityBytes ? _reachability : null,
            options.ReachabilityCacheBytes == _catalogCache.CapacityBytes ? _catalogCache : null,
            _continuationCache);
        successor._reuse = previousReuse with
        {
            ExactRerootAttempts = previousReuse.ExactRerootAttempts + 1,
            ExactRerootSuccesses = previousReuse.ExactRerootSuccesses + (kind == SearchRootMatchKind.ExactChild ? 1 : 0),
            TranspositionRerootSuccesses = previousReuse.TranspositionRerootSuccesses + (kind == SearchRootMatchKind.ExactTransposition ? 1 : 0),
            Status = kind switch
            {
                SearchRootMatchKind.ExactChild => SearchRerootStatus.ExactChild,
                SearchRootMatchKind.ExactTransposition => SearchRerootStatus.ExactTransposition,
                _ => SearchRerootStatus.Rejected,
            },
            Reason = kind is not null ? "Full authoritative state matched; positive continuations await new-root verification." :
                lineageRejection ?? (boundary is null ? "No authoritative lock boundary." : "Lock/flow/rules did not match an indexed exact state."),
        };
        if (match is not null)
            foreach (var suffix in match.Suffixes.DistinctBy(suffix => (suffix.Path.GameplayPathKey, suffix.ConsumedPlacements)))
                successor._pendingSuffixes.Enqueue(suffix);
        if (positive is not null) successor._pendingFrontiers = positive.Seeds;
        return successor;
    }

    private void AdvanceReusedSuffixes(SearchSliceBudget budget, long started, long startOrdered, CancellationToken token)
    {
        while (_pendingSuffixes.TryPeek(out var suffix) && Stopwatch.GetElapsedTime(started) < budget.TimeQuantum &&
               TotalOrderedVerifications - startOrdered < budget.OrderedVerificationQuantum &&
               (Options.HasUnlimitedCumulativeWork || TotalOrderedVerifications < Options.CumulativeOrderedLimit))
        {
            token.ThrowIfCancellationRequested();
            var original = suffix.Path.Construction;
            var steps = original.Steps.Skip(suffix.ConsumedPlacements).ToArray();
            if (steps.Length == 0 || steps.Length > Request.SearchOptions.MaxTotalPieces)
            { _pendingSuffixes.Dequeue(); continue; }
            var turns = steps.Select((step, index) => new PieceTurn(index, step.Pose.Piece, step.HoldAction)).ToArray();
            // Use the new analyzer's entire plan, including any fresh-spawn
            // prerequisite. Newly observed NEXT may legitimately remove it.
            var plan = _flow?.Plans.FirstOrDefault(known => known.Turns.SequenceEqual(turns));
            if (plan is null)
            { _pendingSuffixes.Dequeue(); continue; }
            var templates = steps.Take(steps.Length - 1).Select((step, index) => new PlacedPieceTemplate(
                new PieceOccurrence(index, step.Pose.Piece), step.Pose.Rotation, step.Pose.OriginX, step.Pose.OriginY)).ToArray();
            var parkingIds = steps.Take(steps.Length - 1).Select((step, index) => (step, index))
                .Where(pair => pair.step.IsParking).Select(pair => pair.index).ToArray();
            var structural = templates.Where(template => !parkingIds.Contains(template.Occurrence.Index)).ToArray();
            var goal = RebindGoal(original, plan, structural.Length);
            // Only the structural subset is envelope/core constrained. Remaining
            // parking geometry is re-proved on the new full board by the verifier.
            if (goal is null || structural.Any(template => template.Cells.Any(cell => !goal.Envelope.Contains(cell.X, cell.Y))) ||
                !new ConstructionRelevanceValidator(Request.SearchOptions.RequireConstructionRelevance)
                    .Validate(Request.InitialBoard, goal, structural).IsValid)
            { _pendingSuffixes.Dequeue(); continue; }
            _suffixOrderedVerifications++;
            var verified = new OrderedConstructionVerifier().VerifyWithOptions(Request.InitialBoard, goal, templates, plan,
                Request.MovementRules, Request.SpinRules,
                new(Request.SearchOptions.RequireConstructionRelevance, parkingIds), _reachability, token);
            _pendingSuffixes.Dequeue();
            var reused = false;
            foreach (var construction in verified.Constructions)
            {
                token.ThrowIfCancellationRequested();
                var isSameTerminal = construction.BeforeTerminalBoard == original.BeforeTerminalBoard &&
                    SearchBoard.FromBoardSnapshot(construction.Simulation.AfterBoard!) ==
                    SearchBoard.FromBoardSnapshot(original.Simulation.AfterBoard!) &&
                    construction.Simulation.ClearedRows.SequenceEqual(original.Simulation.ClearedRows);
                if (!isSameTerminal) continue;
                reused = true;
                var path = new OrderedParityEvaluator().Evaluate(construction, Request.KnownEventAxisColumn)
                    .WithProvenance(suffix.Path.Provenance);
                if (!MeetsMinimumLineClearCount(path)) continue;
                if (_evaluated.Add(path.GameplayPathKey))
                {
                    CandidatePool.Add(path);
                    VerifiedPlans.Add(path);
                }
            }
            _reuse = _reuse with
            {
                ReusedTerminalSuffixes = _reuse.ReusedTerminalSuffixes + (reused ? 1 : 0),
                SuffixOrderedVerifications = _reuse.SuffixOrderedVerifications + 1,
            };
        }
    }

    private TSpinGoal? RebindGoal(VerifiedOrderedConstruction original, PieceFlowPlan plan, int structuralCount)
    {
        var terminal = original.TerminalPose;
        var terminalMask = SearchBitboard.Empty;
        foreach (var cell in terminal.Cells) terminalMask = terminalMask.WithCell(cell.X, cell.Y);
        var rows = original.Simulation.ClearedRows;
        var rowsMask = SearchBitboard.Empty;
        foreach (var row in rows)
            for (var x = 0; x < SearchBitboard.Width; x++) rowsMask = rowsMask.WithCell(x, row);
        var corners = SearchBitboard.Empty;
        foreach (var x in new[] { terminal.OriginX, terminal.OriginX + 2 })
        foreach (var y in new[] { terminal.OriginY, terminal.OriginY + 2 })
            if ((uint)x < SearchBitboard.Width && (uint)y < SearchBitboard.Height) corners = corners.WithCell(x, y);
        var line = rowsMask & ~terminalMask;
        var core = new TSpinGoalCore(terminal, rows, line,
            line | (corners & original.BeforeTerminalBoard.Occupancy), terminalMask, corners, rowsMask | terminalMask | corners);
        // Preserve the original corner alternative: parked blocks must not be
        // retroactively declared mandatory structure merely because they touch it.
        if (original.TerminalKind == OrderedTerminalKind.PlannedGoal) core = original.PlannedGoal.Core;
        var lowerBand = new FixedWellLowerBandValidator().Validate(Request.InitialBoard, rows[0]);
        // The old fixed-well condition is a discovery envelope, not a legality
        // condition on this already proved terminal. In particular full N2
        // permits high kicked TSTs whose lower rows are not nine-filled. Retain
        // no axis claim when that independent evidence is unavailable; the
        // new-root SRS/spin/clear/removal/parity proof remains mandatory.
        return new TSpinGoal(core, new AutoConstructionEnvelopeBuilder().Build(Request.InitialBoard, core, structuralCount),
            plan, minLineFillPieces: 0, lowerBand.IsValid ? lowerBand.AxisColumn : null);
    }
}
