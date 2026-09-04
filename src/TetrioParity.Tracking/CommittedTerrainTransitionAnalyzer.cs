using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Engine.Models;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;
using GameplayRotationState = TetrioParity.Core.Gameplay.RotationState;
using GameplayRotationTransition = TetrioParity.Core.Gameplay.RotationTransition;
using SharedTetrominoGeometry = TetrioParity.Core.Gameplay.TetrominoGeometry;

namespace TetrioParity.Tracking;

/// <summary>
/// Separately reports candidate-specific spin recognition and fixed-well
/// terrain evaluation for an authoritative board commit.
/// </summary>
public interface ICommittedTerrainTransitionAnalyzer
{
    /// <summary>
    /// Compatibility view used by the existing presentation. It is populated
    /// only when at least one retained T candidate remains spin-plausible and
    /// actually clears one through three rows.
    /// </summary>
    TerrainTransitionTelemetry? Analyze(BoardCommitResult commit);

    /// <summary>Returns non-null staged diagnostics for every commit.</summary>
    CommittedPlacementAnalysis AnalyzeDetailed(
        BoardCommitResult commit,
        int? expectedAxisColumn = null);
}

/// <summary>
/// Candidate-specific T recognition. Board synchronization candidates are not
/// discarded merely because they lack input or reachability proof.
/// </summary>
public sealed class CommittedTerrainTransitionAnalyzer : ICommittedTerrainTransitionAnalyzer
{
    private static readonly IReadOnlyList<ParityFrame> NoTargetFrames =
        Array.Empty<ParityFrame>();

    private readonly IUnifiedTerrainTransitionEngine _engine;
    private readonly IPlacementCandidateConsensusReducer _consensusReducer;
    private readonly ITSpinRuleEvaluator _spinEvaluator;
    private readonly IFinalRotationEdgeResolver _edgeResolver;
    private readonly IReachableLockEnumerator _reachableLockEnumerator;
    private readonly MovementRuleProfile _movementRules;
    private readonly SpinRuleProfile _spinRules;

    public CommittedTerrainTransitionAnalyzer(
        IUnifiedTerrainTransitionEngine? engine = null,
        IPlacementCandidateConsensusReducer? consensusReducer = null,
        ITSpinRuleEvaluator? spinEvaluator = null,
        IFinalRotationEdgeResolver? edgeResolver = null,
        IReachableLockEnumerator? reachableLockEnumerator = null,
        MovementRuleProfile? movementRules = null,
        SpinRuleProfile? spinRules = null)
    {
        _engine = engine ?? new UnifiedTerrainTransitionEngine();
        _consensusReducer = consensusReducer ?? new PlacementCandidateConsensusReducer();
        _spinEvaluator = spinEvaluator ?? new TSpinRuleEvaluator();
        _edgeResolver = edgeResolver ?? new FinalRotationEdgeResolver();
        _reachableLockEnumerator = reachableLockEnumerator ?? new ReachableLockEnumerator();
        _movementRules = movementRules ?? MovementRuleProfile.TetrioSrsPlus;
        // Current TETR.IO default semantics are explicit in telemetry so a
        // future room-profile observer can replace this assumption safely.
        _spinRules = spinRules ?? SpinRuleProfile.TetrioAllMiniPlus;
    }

    public TerrainTransitionTelemetry? Analyze(BoardCommitResult commit) =>
        AnalyzeDetailed(commit).TerrainTransition;

    public CommittedPlacementAnalysis AnalyzeDetailed(
        BoardCommitResult commit,
        int? expectedAxisColumn = null)
    {
        ArgumentNullException.ThrowIfNull(commit);
        var reasons = new HashSet<SpinRecognitionFailureReason>();
        var placements = commit.PlacementTransitions;

        if (!IsAnalyzableBoundary(commit))
        {
            reasons.Add(commit.Outcome == BoardCommitOutcome.HistoryLost
                ? SpinRecognitionFailureReason.HistoryLost
                : SpinRecognitionFailureReason.NoPlacementProvenance);
            return Result(
                [],
                SpinRecognitionConsensus.Ambiguous,
                SpinRecognitionStage.LockBoundaryObserved,
                reasons,
                "The commit is not an authoritative single-boundary placement.",
                null,
                commit.Generation);
        }

        if (placements.Count == 0)
        {
            reasons.Add(SpinRecognitionFailureReason.NoPlacementProvenance);
            if (commit.Detail.Contains("garbage", StringComparison.OrdinalIgnoreCase))
            {
                reasons.Add(SpinRecognitionFailureReason.GarbageCombinedWithLock);
            }

            return Result(
                [],
                SpinRecognitionConsensus.Ambiguous,
                SpinRecognitionStage.LockBoundaryObserved,
                reasons,
                "No candidate-specific placement provenance was retained.",
                null,
                commit.Generation);
        }

        if (placements.Select(static placement => placement.Piece).Distinct().Count() > 1)
        {
            reasons.Add(SpinRecognitionFailureReason.MixedCandidateKinds);
        }

        var boundaryDiagnostic = ValidateCommitBoundary(commit, placements);
        var candidates = new List<CandidateSpinRecognition>(placements.Count);
        foreach (var placement in placements)
        {
            candidates.Add(EvaluateCandidate(
                placement,
                expectedAxisColumn,
                reasons,
                boundaryDiagnostic));
        }

        var consensus = AggregateSpinConsensus(candidates, reasons);
        var terrain = BuildTerrainTelemetry(
            candidates,
            consensus,
            boundaryDiagnostic,
            reasons);
        var diagnostic = boundaryDiagnostic ?? DescribeConsensus(consensus);
        return Result(
            candidates,
            consensus,
            SpinRecognitionStage.TerrainTransitionEvaluated,
            reasons,
            diagnostic,
            terrain,
            commit.Generation);
    }

    private CandidateSpinRecognition EvaluateCandidate(
        LockedPlacementTransition placement,
        int? expectedAxisColumn,
        ISet<SpinRecognitionFailureReason> reasons,
        string? boundaryDiagnostic)
    {
        if (placement.Piece != CellKind.T)
        {
            return new CandidateSpinRecognition(
                placement,
                SpinRecognitionStatus.NotSpin,
                SpinEvidenceSource.Missing,
                null,
                IsReachable: false,
                null,
                ProbeTerrain(placement, expectedAxisColumn),
                "The candidate is not a T placement.");
        }

        var pose = ResolvePose(placement, reasons);
        if (pose is null)
        {
            reasons.Add(SpinRecognitionFailureReason.PoseEvidenceMismatch);
            return new CandidateSpinRecognition(
                placement,
                SpinRecognitionStatus.Ambiguous,
                SpinEvidenceSource.Missing,
                null,
                IsReachable: false,
                null,
                ProbeTerrain(placement, expectedAxisColumn),
                "The final four cells do not resolve to a T pose.");
        }

        var incomingEdges = _edgeResolver.FindIncomingEdges(
            placement.BeforeBoard,
            pose,
            _movementRules);
        var reachable = _reachableLockEnumerator.Enumerate(
            placement.BeforeBoard,
            CellKind.T,
            _movementRules);
        var reachablePose = reachable.Locks.FirstOrDefault(lockPose =>
            lockPose.Pose.Rotation == pose.Rotation &&
            lockPose.Pose.OriginX == pose.OriginX &&
            lockPose.Pose.OriginY == pose.OriginY);
        var hasReachablePose = reachablePose is not null;
        var hasRotationEnd = reachablePose?.CanEndWithRotation == true;
        if (!hasReachablePose || !hasRotationEnd)
        {
            reasons.Add(SpinRecognitionFailureReason.StaticPlacementUnreachable);
        }

        var reconciliation = ReconcileInput(pose, placement.SpinEvidence, incomingEdges);
        if (reconciliation.IsMissing)
        {
            reasons.Add(SpinRecognitionFailureReason.MissingRotationEvidence);
        }
        else if (!reconciliation.IsPoseMatch)
        {
            reasons.Add(SpinRecognitionFailureReason.PoseEvidenceMismatch);
        }

        var inputExplicitlySaysNotRotation =
            placement.SpinEvidence is { LastSuccessfulActionWasRotation: false };
        var canUseInputRotation = reconciliation.IsPoseMatch &&
            placement.SpinEvidence?.LastSuccessfulActionWasRotation == true;
        var ruleKick = canUseInputRotation
            ? reconciliation.KickEvidence
            : reachablePose?.RotationEndEdges.FirstOrDefault()?.KickEvidence;
        var ruleResult = _spinEvaluator.Evaluate(new TSpinEvaluationRequest(
            placement.BeforeBoard,
            pose,
            canUseInputRotation || !inputExplicitlySaysNotRotation,
            _spinRules,
            ruleKick));

        var status = ruleResult.Classification switch
        {
            TSpinClassification.NotSpin => SpinRecognitionStatus.NotSpin,
            _ when canUseInputRotation => ruleResult.Classification == TSpinClassification.Full
                ? SpinRecognitionStatus.ConfirmedFull
                : SpinRecognitionStatus.ConfirmedMini,
            _ when inputExplicitlySaysNotRotation => SpinRecognitionStatus.NotSpin,
            _ when hasRotationEnd => SpinRecognitionStatus.RotationEndReachable,
            _ => SpinRecognitionStatus.GeometryOnly,
        };

        var source = canUseInputRotation
            ? SpinEvidenceSource.InputReconciled
            : hasRotationEnd
                ? SpinEvidenceSource.GeometryAndReachability
                : SpinEvidenceSource.GeometryOnly;
        var parity = boundaryDiagnostic is null
            ? EvaluateTerrain(placement, expectedAxisColumn)
            : ProbeTerrain(placement, expectedAxisColumn);
        AddParityReason(parity, reasons);
        return new CandidateSpinRecognition(
            placement,
            status,
            source,
            pose,
            hasReachablePose,
            ruleResult,
            parity,
            ruleResult.Diagnostic);
    }

    private PlacementPoseEvidence? ResolvePose(
        LockedPlacementTransition placement,
        ISet<SpinRecognitionFailureReason> reasons)
    {
        if (placement.PoseEvidence is { } supplied &&
            supplied.Piece == placement.Piece &&
            supplied.Cells.Select(static point =>
                new CoreGridPoint(point.X, point.Y)).ToHashSet()
                .SetEquals(placement.PlacedCells))
        {
            return supplied;
        }

        if (placement.PoseEvidence is not null)
        {
            reasons.Add(SpinRecognitionFailureReason.PoseEvidenceMismatch);
        }

        return SharedTetrominoGeometry.TryResolvePose(
            placement.Piece,
            placement.PlacedCells,
            EvidenceConfidence.GeometryDerived,
            out var derived)
            ? derived
            : null;
    }

    private InputReconciliation ReconcileInput(
        PlacementPoseEvidence pose,
        SpinEvidence? input,
        IReadOnlyList<FinalRotationEdge> incomingEdges)
    {
        if (input is null)
        {
            return new InputReconciliation(true, false, null);
        }

        var rotationMatches = input.FinalRotationQuarterTurns is { } rotation &&
            NormalizeRotation(rotation) == pose.Rotation;
        var origin = input.RotationEndOrigin ?? input.FinalOrigin;
        var originMatches = origin is null ||
            (origin.Value.X == pose.OriginX && origin.Value.Y == pose.OriginY);
        if (!rotationMatches || !originMatches)
        {
            return new InputReconciliation(false, false, null);
        }

        var qualified = input.FinalRotationKick;
        if (qualified is not null)
        {
            var matchesEdge = qualified.To == pose.Rotation &&
                string.Equals(
                    qualified.MovementProfileId,
                    _movementRules.Id,
                    StringComparison.Ordinal) &&
                incomingEdges.Any(edge => edge.KickEvidence == qualified);
            return new InputReconciliation(false, matchesEdge, matchesEdge ? qualified : null);
        }

        if (input.FromRotationQuarterTurns is { } fromValue &&
            input.KickIndex is { } kickIndex)
        {
            var from = NormalizeRotation(fromValue);
            var matching = incomingEdges.FirstOrDefault(edge =>
                edge.KickEvidence.From == from &&
                edge.KickEvidence.OverallAttemptIndex == kickIndex &&
                (input.RotationKickOffset is null ||
                 edge.KickEvidence.Offset == input.RotationKickOffset.Value));
            return new InputReconciliation(false, matching is not null, matching?.KickEvidence);
        }

        // Compatibility for the pre-Phase-1 tracker: final rotation was stored
        // but no source orientation/origin was. Use an exact incoming edge with
        // the advertised overall kick index when available.
        if (input.KickIndex is { } legacyKick)
        {
            var matching = incomingEdges.FirstOrDefault(edge =>
                edge.KickEvidence.OverallAttemptIndex == legacyKick);
            if (matching is not null)
            {
                return new InputReconciliation(false, true, matching.KickEvidence);
            }

            var from = (GameplayRotationState)(((int)pose.Rotation + 3) & 3);
            var attempts = _movementRules.KickProvider.GetKickAttempts(
                CellKind.T,
                from,
                pose.Rotation);
            if ((uint)legacyKick < (uint)attempts.Count)
            {
                return new InputReconciliation(
                    false,
                    true,
                    new RotationKickEvidence(
                        _movementRules.Id,
                        new GameplayRotationTransition(from, pose.Rotation),
                        attempts[legacyKick]));
            }
        }

        return new InputReconciliation(false, true, null);
    }

    private TerrainTransitionResult ProbeTerrain(
        LockedPlacementTransition placement,
        int? expectedAxisColumn) =>
        _engine.Analyze(new TerrainTransitionRequest(
            placement,
            NoTargetFrames,
            expectedAxisColumn));

    private TerrainTransitionResult EvaluateTerrain(
        LockedPlacementTransition placement,
        int? expectedAxisColumn)
    {
        var probe = ProbeTerrain(placement, expectedAxisColumn);
        return probe.EventFrame is { } frame &&
               probe.ScopeStatus == TransitionScopeStatus.ExactAffine
            ? _engine.Analyze(new TerrainTransitionRequest(
                placement,
                [frame],
                expectedAxisColumn))
            : probe;
    }

    private TerrainTransitionTelemetry? BuildTerrainTelemetry(
        IReadOnlyList<CandidateSpinRecognition> candidates,
        SpinRecognitionConsensus spinConsensus,
        string? boundaryDiagnostic,
        ISet<SpinRecognitionFailureReason> reasons)
    {
        var eligible = candidates
            .Where(static candidate =>
                candidate.Placement.Piece == CellKind.T &&
                candidate.ParityTransition is { ActualClearCount: >= 1 and <= 3 } &&
                candidate.Status is not (
                    SpinRecognitionStatus.NotSpin or
                    SpinRecognitionStatus.UnsupportedRule))
            .ToArray();
        if (eligible.Length == 0)
        {
            return null;
        }

        var placements = eligible.Select(static candidate => candidate.Placement).ToArray();
        var results = eligible.Select(static candidate => candidate.ParityTransition!).ToArray();
        if (boundaryDiagnostic is not null)
        {
            return UnknownTerrain(placements, results, boundaryDiagnostic);
        }

        var frames = results.Select(static result => result.EventFrame).Distinct().ToArray();
        if (results.Any(static result => result.ScopeStatus != TransitionScopeStatus.ExactAffine))
        {
            return UnknownTerrain(
                placements,
                results,
                "At least one spin-plausible candidate is outside exact fixed-well parity scope.");
        }

        if (frames is not [{ } canonicalFrame])
        {
            reasons.Add(SpinRecognitionFailureReason.ParityFrameAmbiguous);
            return new TerrainTransitionTelemetry(
                placements,
                results,
                new TransitionConsensus(
                    TransitionConsensusStatus.Conditional,
                    null,
                    null,
                    null,
                    "Spin candidates use different valid event frames; each result is retained."),
                null);
        }

        var consensus = _consensusReducer.Reduce(results);
        return new TerrainTransitionTelemetry(placements, results, consensus, canonicalFrame);
    }

    private static SpinRecognitionConsensus AggregateSpinConsensus(
        IReadOnlyList<CandidateSpinRecognition> candidates,
        ISet<SpinRecognitionFailureReason> reasons)
    {
        if (candidates.Count == 0)
        {
            return SpinRecognitionConsensus.Ambiguous;
        }

        var statuses = candidates.Select(static candidate => candidate.Status).Distinct().ToArray();
        if (statuses.Length == 1)
        {
            return statuses[0] switch
            {
                SpinRecognitionStatus.ConfirmedFull => SpinRecognitionConsensus.ConfirmedFull,
                SpinRecognitionStatus.ConfirmedMini => SpinRecognitionConsensus.ConfirmedMini,
                SpinRecognitionStatus.RotationEndReachable => SpinRecognitionConsensus.RotationEndReachable,
                SpinRecognitionStatus.GeometryOnly => SpinRecognitionConsensus.GeometryOnly,
                SpinRecognitionStatus.NotSpin => SpinRecognitionConsensus.NotSpin,
                SpinRecognitionStatus.UnsupportedRule => SpinRecognitionConsensus.UnsupportedRule,
                _ => SpinRecognitionConsensus.Ambiguous,
            };
        }

        if (statuses.All(static status => status is
                SpinRecognitionStatus.ConfirmedFull or
                SpinRecognitionStatus.ConfirmedMini))
        {
            reasons.Add(SpinRecognitionFailureReason.MixedCandidateSpinStatus);
            return SpinRecognitionConsensus.SpinConfirmedClassificationConditional;
        }

        reasons.Add(SpinRecognitionFailureReason.MixedCandidateSpinStatus);
        return SpinRecognitionConsensus.Conditional;
    }

    private static void AddParityReason(
        TerrainTransitionResult result,
        ISet<SpinRecognitionFailureReason> reasons)
    {
        if (result.ScopeStatus == TransitionScopeStatus.OutOfScope)
        {
            reasons.Add(SpinRecognitionFailureReason.ParityFixedWellOutOfScope);
        }
        else if (result.ScopeStatus == TransitionScopeStatus.Ambiguous)
        {
            reasons.Add(SpinRecognitionFailureReason.ParityFrameAmbiguous);
        }
        else if (result.ScopeStatus == TransitionScopeStatus.Invalid)
        {
            reasons.Add(SpinRecognitionFailureReason.EventRecountMismatch);
        }
    }

    private CommittedPlacementAnalysis Result(
        IReadOnlyList<CandidateSpinRecognition> candidates,
        SpinRecognitionConsensus consensus,
        SpinRecognitionStage stage,
        IReadOnlyCollection<SpinRecognitionFailureReason> reasons,
        string? diagnostic,
        TerrainTransitionTelemetry? terrain,
        long generation)
    {
        var normalizedReasons = reasons.Count == 0
            ? [SpinRecognitionFailureReason.None]
            : reasons.Where(static reason => reason != SpinRecognitionFailureReason.None).ToArray();
        return new CommittedPlacementAnalysis(
            new TSpinRecognitionTelemetry(
                generation > 0 ? generation : null,
                candidates,
                consensus,
                stage,
                normalizedReasons,
                diagnostic,
                _movementRules.Id,
                _spinRules.Id),
            terrain);
    }

    private static TerrainTransitionTelemetry UnknownTerrain(
        IReadOnlyList<LockedPlacementTransition> placements,
        IReadOnlyList<TerrainTransitionResult> results,
        string diagnostic) =>
        new(
            placements,
            results,
            new TransitionConsensus(
                TransitionConsensusStatus.Unknown,
                null,
                null,
                null,
                diagnostic),
            null);

    private static bool IsAnalyzableBoundary(BoardCommitResult commit) =>
        commit.IsCommitted &&
        commit.Board is not null &&
        commit.Outcome is BoardCommitOutcome.ConfirmedPrediction or
            BoardCommitOutcome.AcceptedLegalRecovery;

    private static string? ValidateCommitBoundary(
        BoardCommitResult commit,
        IReadOnlyList<LockedPlacementTransition> placements)
    {
        var committedBoard = commit.Board!;
        if (placements.Any(placement =>
                !OccupancyEquals(placement.AfterBoard, committedBoard)))
        {
            return "A placement post-board does not match the committed board occupancy.";
        }

        var committedClears = NormalizeRows(commit.ClearedRowsBeforeCollapse);
        if (placements.Any(placement =>
                !NormalizeRows(placement.ClearedRows).SequenceEqual(committedClears)))
        {
            return "A placement clear-row set does not match the committed clear rows.";
        }

        var firstBefore = placements[0].BeforeBoard;
        return placements.Skip(1).Any(placement =>
                !OccupancyEquals(placement.BeforeBoard, firstBefore))
            ? "Placement interpretations do not share one before-board occupancy."
            : null;
    }

    private static GameplayRotationState NormalizeRotation(int quarterTurns) =>
        (GameplayRotationState)(((quarterTurns % 4) + 4) % 4);

    private static string? DescribeConsensus(SpinRecognitionConsensus consensus) => consensus switch
    {
        SpinRecognitionConsensus.ConfirmedFull => null,
        SpinRecognitionConsensus.ConfirmedMini => null,
        SpinRecognitionConsensus.RotationEndReachable =>
            "A legal final rotation edge exists, but the observed input action is unavailable.",
        SpinRecognitionConsensus.GeometryOnly =>
            "The T geometry is spin-shaped, but no legal final rotation edge was proven.",
        SpinRecognitionConsensus.NotSpin => "The committed T placement is not a T-spin.",
        SpinRecognitionConsensus.Conditional =>
            "Retained placement candidates have different spin interpretations.",
        SpinRecognitionConsensus.SpinConfirmedClassificationConditional =>
            "Every candidate is a spin, but Full/Mini classification differs.",
        _ => "T-spin recognition is inconclusive.",
    };

    private static int[] NormalizeRows(IReadOnlyList<int> rows) => rows.Order().ToArray();

    private static bool OccupancyEquals(BoardSnapshot left, BoardSnapshot right)
    {
        if (left.Width != right.Width || left.Height != right.Height)
        {
            return false;
        }

        for (var y = 0; y < left.Height; y++)
        {
            for (var x = 0; x < left.Width; x++)
            {
                if (left.IsOccupied(x, y) != right.IsOccupied(x, y))
                {
                    return false;
                }
            }
        }

        return true;
    }

    private readonly record struct InputReconciliation(
        bool IsMissing,
        bool IsPoseMatch,
        RotationKickEvidence? KickEvidence);
}
