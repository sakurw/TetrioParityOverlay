using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Engine.Models;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;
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
            if (commit.PlacementCount > 1)
            {
                reasons.Add(SpinRecognitionFailureReason.MultiPlacementBatch);
            }

            if (commit.PlacementCount > 0 && commit.GarbageRowsAdded > 0)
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
        var reachabilityCache = new List<(BoardSnapshot Board, ReachabilityEnumeration Result)>();
        foreach (var placement in placements)
        {
            ReachabilityEnumeration? reachability = null;
            if (placement.Piece == CellKind.T &&
                _movementRules.IsSupportedTetrioRecognitionProfile)
            {
                var cached = reachabilityCache.FirstOrDefault(entry =>
                    OccupancyEquals(entry.Board, placement.BeforeBoard));
                if (cached.Result is null)
                {
                    cached = (
                        placement.BeforeBoard,
                        _reachableLockEnumerator.Enumerate(
                            placement.BeforeBoard,
                            CellKind.T,
                            _movementRules));
                    reachabilityCache.Add(cached);
                }

                reachability = cached.Result;
            }

            candidates.Add(EvaluateCandidate(
                placement,
                expectedAxisColumn,
                reasons,
                boundaryDiagnostic,
                reachability));
        }

        var consensus = AggregateSpinConsensus(candidates, reasons);
        var terrain = BuildTerrainTelemetry(
            candidates,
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
        string? boundaryDiagnostic,
        ReachabilityEnumeration? reachability)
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

        AddRejectedEvidenceReasons(placement.RejectedSpinEvidence, reasons);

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

        if (!_movementRules.IsSupportedTetrioRecognitionProfile)
        {
            reasons.Add(SpinRecognitionFailureReason.UnsupportedMovementProfile);
            if (!_spinRules.IsSupported)
            {
                reasons.Add(SpinRecognitionFailureReason.UnsupportedSpinRuleProfile);
            }

            return new CandidateSpinRecognition(
                placement,
                SpinRecognitionStatus.UnsupportedRule,
                SpinEvidenceSource.Missing,
                pose,
                IsReachable: false,
                null,
                ProbeTerrain(placement, expectedAxisColumn),
                $"Movement profile '{_movementRules.Id}' is not supported for TETR.IO recognition.");
        }

        if (!_spinRules.IsSupported)
        {
            reasons.Add(SpinRecognitionFailureReason.UnsupportedSpinRuleProfile);
            return new CandidateSpinRecognition(
                placement,
                SpinRecognitionStatus.UnsupportedRule,
                SpinEvidenceSource.Missing,
                pose,
                IsReachable: false,
                null,
                ProbeTerrain(placement, expectedAxisColumn),
                $"Spin-rule profile '{_spinRules.Id}' contains unsupported values.");
        }

        var incomingEdges = _edgeResolver.FindIncomingEdges(
            placement.BeforeBoard,
            pose,
            _movementRules);
        var reachablePose = reachability?.Locks.FirstOrDefault(lockPose =>
            lockPose.Pose.Rotation == pose.Rotation &&
            lockPose.Pose.OriginX == pose.OriginX &&
            lockPose.Pose.OriginY == pose.OriginY);
        var hasReachablePose = reachablePose is not null;
        var hasRotationEnd = reachablePose?.CanEndWithRotation == true;
        if (!hasReachablePose || !hasRotationEnd)
        {
            reasons.Add(SpinRecognitionFailureReason.StaticPlacementUnreachable);
        }

        var reconciliation = CandidateSpinEvidenceReconciler.Reconcile(
            pose,
            placement.SpinEvidence,
            _movementRules,
            incomingEdges);
        if (reconciliation.IsMissing)
        {
            reasons.Add(SpinRecognitionFailureReason.MissingRotationEvidence);
        }

        if (reconciliation.Status == CandidateRotationEvidenceStatus.Mismatch)
        {
            reasons.Add(SpinRecognitionFailureReason.PoseEvidenceMismatch);
        }
        else if (reconciliation.Status ==
                 CandidateRotationEvidenceStatus.UnsupportedMovementProfile)
        {
            reasons.Add(SpinRecognitionFailureReason.UnsupportedMovementProfile);
        }

        var reachableRotationEdges = reachablePose?.RotationEndEdges ?? [];
        var reconciledEdgeIsReachable = reconciliation.KickEvidence is { } reconciledKick &&
            reachableRotationEdges.Any(edge => edge.KickEvidence == reconciledKick);
        var inputEdgeRejectedByReachability =
            reconciliation.IsRotationReconciled && !reconciledEdgeIsReachable;
        if (inputEdgeRejectedByReachability)
        {
            // Local collision checks alone do not prove that the advertised
            // predecessor is reachable from spawn. Keep the board candidate,
            // but downgrade the maneuver claim to missing evidence.
            reasons.Add(SpinRecognitionFailureReason.MissingRotationEvidence);
            reasons.Add(SpinRecognitionFailureReason.StaticPlacementUnreachable);
        }

        var inputExplicitlySaysNotRotation = reconciliation.IsNonRotationReconciled;
        var canUseInputRotation = reconciliation.IsRotationReconciled &&
            hasReachablePose &&
            hasRotationEnd &&
            reconciledEdgeIsReachable;
        var ruleKick = canUseInputRotation
            ? reconciliation.KickEvidence
            : reachableRotationEdges.FirstOrDefault()?.KickEvidence;
        var ruleResult = _spinEvaluator.Evaluate(new TSpinEvaluationRequest(
            placement.BeforeBoard,
            pose,
            canUseInputRotation || !inputExplicitlySaysNotRotation,
            _spinRules,
            ruleKick));

        if (ruleResult.EvaluationStatus == TSpinRuleEvaluationStatus.UnsupportedRule)
        {
            reasons.Add(SpinRecognitionFailureReason.UnsupportedSpinRuleProfile);
            var unsupportedParity = boundaryDiagnostic is null
                ? EvaluateTerrain(placement, expectedAxisColumn)
                : ProbeTerrain(placement, expectedAxisColumn);
            AddParityReason(unsupportedParity, reasons);
            return new CandidateSpinRecognition(
                placement,
                SpinRecognitionStatus.UnsupportedRule,
                SpinEvidenceSource.Missing,
                pose,
                hasReachablePose,
                ruleResult,
                unsupportedParity,
                ruleResult.Diagnostic ?? "The spin evaluator rejected the configured rule profile.");
        }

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

        var source = canUseInputRotation || inputExplicitlySaysNotRotation
            ? ResolveEvidenceSource(placement.SpinEvidence)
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
            DescribeCandidateRecognition(
                reconciliation,
                ruleResult,
                placement.SpinEvidence?.IsMini,
                inputEdgeRejectedByReachability,
                placement.RejectedSpinEvidence));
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
        var allResults = candidates
            .Select(static candidate => candidate.ParityTransition)
            .Where(static result => result is not null)
            .Cast<TerrainTransitionResult>()
            .ToArray();
        var excludedCandidates = eligible.Length != candidates.Count;
        if (boundaryDiagnostic is not null)
        {
            return UnknownTerrain(placements, results, boundaryDiagnostic);
        }

        var frames = results.Select(static result => result.EventFrame).Distinct().ToArray();
        if (results.Any(static result => result.ScopeStatus == TransitionScopeStatus.Invalid))
        {
            return UnknownTerrain(
                placements,
                results,
                "At least one spin-plausible candidate has inconsistent placement or recount evidence.");
        }

        if (frames is not [{ } canonicalFrame] ||
            results.Any(static result => result.ScopeStatus != TransitionScopeStatus.ExactAffine))
        {
            if (frames is not [{ }])
            {
                reasons.Add(SpinRecognitionFailureReason.ParityFrameAmbiguous);
            }

            var quality = ReduceCandidateQuality(results);
            return new TerrainTransitionTelemetry(
                placements,
                results,
                ApplyRetainedCandidateConstraint(
                    quality,
                    allResults,
                    excludedCandidates),
                frames is [{ } sharedFrame] ? sharedFrame : null);
        }

        var consensus = ApplyRetainedCandidateConstraint(
            _consensusReducer.Reduce(results),
            allResults,
            excludedCandidates);
        return new TerrainTransitionTelemetry(placements, results, consensus, canonicalFrame);
    }

    private static TransitionConsensus ApplyRetainedCandidateConstraint(
        TransitionConsensus rawConsensus,
        IReadOnlyList<TerrainTransitionResult> allResults,
        bool excludedCandidates)
    {
        var quality = ReduceCandidateQuality(allResults);
        if (!excludedCandidates)
        {
            return rawConsensus with
            {
                QualityStatus = quality.QualityStatus,
                ConfirmedQuality = quality.ConfirmedQuality,
            };
        }

        return rawConsensus with
        {
            Status = TransitionConsensusStatus.Conditional,
            ConfirmedRawState = null,
            ConfirmedProjectedState = null,
            ConfirmedGroup = null,
            Diagnostic =
                "At least one retained board candidate is not spin-eligible; " +
                "raw and quality conclusions remain conditional.",
            QualityStatus = TransitionQualityConsensusStatus.Conditional,
            ConfirmedQuality = TransitionTerrainQuality.Unknown,
        };
    }

    private static TransitionConsensus ReduceCandidateQuality(
        IReadOnlyList<TerrainTransitionResult> results)
    {
        var qualities = results
            .Select(static result => ClassifyQuality(result.CanonicalPostParity))
            .ToArray();
        if (qualities.Any(static quality => quality == TransitionTerrainQuality.Unknown))
        {
            return new TransitionConsensus(
                TransitionConsensusStatus.Unknown,
                null,
                null,
                null,
                "Candidate-specific post-spin quality could not be recounted for every candidate.");
        }

        if (qualities.All(quality => quality == qualities[0]))
        {
            return new TransitionConsensus(
                TransitionConsensusStatus.Conditional,
                null,
                null,
                null,
                "Raw states are not comparable across candidate frames, but post-spin quality agrees.",
                TransitionQualityConsensusStatus.QualityConfirmed,
                qualities[0]);
        }

        return new TransitionConsensus(
            TransitionConsensusStatus.Conditional,
            null,
            null,
            null,
            "Candidate-specific post-spin quality differs; retain every condition.",
            TransitionQualityConsensusStatus.Conditional);
    }

    private static TransitionTerrainQuality ClassifyQuality(ParityAnalysis? parity)
    {
        if (parity is null)
        {
            return TransitionTerrainQuality.Unknown;
        }

        var evenAccepted = parity.EvenWidthSide.Residue is 0 or 1 or 3;
        var oddAccepted = parity.OddWidthSide.Residue is 0 or 1;
        return (evenAccepted, oddAccepted) switch
        {
            (true, true) => TransitionTerrainQuality.Balanced,
            (true, false) or (false, true) => TransitionTerrainQuality.OneSideDisturbed,
            _ => TransitionTerrainQuality.BothSidesDisturbed,
        };
    }

    private static SpinEvidenceSource ResolveEvidenceSource(SpinEvidence? evidence) =>
        evidence?.Provenance switch
        {
            SpinEvidenceProvenance.ReplayMetadata => SpinEvidenceSource.ReplayMetadata,
            SpinEvidenceProvenance.VisualTrajectory => SpinEvidenceSource.VisualTrajectory,
            _ => SpinEvidenceSource.InputReconciled,
        };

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

    private static string? DescribeCandidateRecognition(
        CandidateRotationEvidenceReconciliation reconciliation,
        TSpinRuleResult ruleResult,
        bool? advertisedMini,
        bool inputEdgeRejectedByReachability,
        IReadOnlyList<RejectedSpinEvidence> rejectedEvidence)
    {
        var ruleDiagnostic = ruleResult.Diagnostic;
        var evidenceDiagnostic = reconciliation.Status switch
        {
            CandidateRotationEvidenceStatus.Mismatch =>
                "Input rotation evidence belongs to another visual pose; geometry and reachability were evaluated without it.",
            CandidateRotationEvidenceStatus.UnsupportedMovementProfile =>
                "Input rotation evidence uses a different movement profile; geometry and reachability were evaluated without it.",
            CandidateRotationEvidenceStatus.Missing =>
                "No complete, profile-qualified input rotation edge was available for this visual pose.",
            _ => null,
        };
        if (inputEdgeRejectedByReachability)
        {
            const string reachabilityDiagnostic =
                "The profile-qualified input edge was locally legal but not spawn-reachable.";
            evidenceDiagnostic = evidenceDiagnostic is null
                ? reachabilityDiagnostic
                : $"{evidenceDiagnostic} {reachabilityDiagnostic}";
        }

        if (rejectedEvidence.Count > 0)
        {
            var rejectedDiagnostic =
                $"Rejected candidate evidence: {string.Join(',', rejectedEvidence.Select(static item => item.Reason))}.";
            evidenceDiagnostic = evidenceDiagnostic is null
                ? rejectedDiagnostic
                : $"{evidenceDiagnostic} {rejectedDiagnostic}";
        }

        var miniDiagnostic = advertisedMini is { } mini && ruleResult.IsSpin &&
            mini != (ruleResult.Classification == TSpinClassification.Mini)
                ? $"External IsMini={mini} differs from the profile-qualified " +
                  $"classification {ruleResult.Classification}."
                : null;
        var combined = evidenceDiagnostic is null
            ? ruleDiagnostic
            : ruleDiagnostic is null
                ? evidenceDiagnostic
                : $"{evidenceDiagnostic} {ruleDiagnostic}";
        return miniDiagnostic is null
            ? combined
            : combined is null
                ? miniDiagnostic
                : $"{combined} {miniDiagnostic}";
    }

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

    private static void AddRejectedEvidenceReasons(
        IReadOnlyList<RejectedSpinEvidence> rejected,
        ISet<SpinRecognitionFailureReason> reasons)
    {
        foreach (var evidence in rejected)
        {
            reasons.Add(SpinRecognitionFailureReason.MissingRotationEvidence);
            reasons.Add(evidence.Reason switch
            {
                SpinEvidenceRejectionReason.PoseOrKickMismatch =>
                    SpinRecognitionFailureReason.PoseEvidenceMismatch,
                SpinEvidenceRejectionReason.UnsupportedMovementProfile =>
                    SpinRecognitionFailureReason.UnsupportedMovementProfile,
                SpinEvidenceRejectionReason.ContextMismatch =>
                    SpinRecognitionFailureReason.EvidenceContextMismatch,
                _ => SpinRecognitionFailureReason.MissingRotationEvidence,
            });
        }
    }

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

}
