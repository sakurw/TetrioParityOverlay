using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;
using static AuthoritativeCommitFixtures;

internal static class AuthoritativeCommitVisualEvidenceTests
{
    internal static void VisualTssCandidateFlowsThroughUnifiedEngine()
    {
        var fixture = AuthoritativeCommitFixtures.CreateTssFixture();
        var gate = AuthoritativeCommitFixtures.SeedVisualGate(fixture.Before);
        var placedCells = fixture.PlacedCells.ToList();
        var clearedRows = fixture.ClearedRows.ToList();
        var candidate = new BoardPlacementCandidate(
            fixture.Before,
            fixture.After,
            CellKind.T,
            placedCells,
            clearedRows);
        var sourceCandidates = new List<BoardPlacementCandidate> { candidate };
        var observation = AuthoritativeCommitFixtures.Observed(
            fixture.After,
            20,
            clearedRows: fixture.ClearedRows,
            evidence: BoardEvidenceKind.LegalPlacement,
            queueEpoch: 2,
            parentBoardRevision: 1,
            boardRevision: 2,
            placementCandidates: sourceCandidates);

        // Both public boundaries must own immutable snapshots of their source lists.
        placedCells[0] = new CoreGridPoint(0, 39);
        clearedRows[0] = 39;
        sourceCandidates.Clear();

        var committed = gate.Observe(observation, allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.AcceptedLegalRecovery, committed.Outcome);
        AuthoritativeCommitFixtures.True(committed.IsCommitted);
        AuthoritativeCommitFixtures.Equal(1, committed.PlacementTransitions.Count);
        var transition = committed.PlacementTransitions.Single();
        AuthoritativeCommitFixtures.True(ReferenceEquals(transition, committed.PlacementTransition));
        AuthoritativeCommitFixtures.Same(fixture.Before, transition.BeforeBoard);
        AuthoritativeCommitFixtures.Same(fixture.After, transition.AfterBoard);
        AuthoritativeCommitFixtures.Equal(CellKind.T, transition.Piece);
        AuthoritativeCommitFixtures.SetEqual(fixture.PlacedCells, transition.PlacedCells);
        AuthoritativeCommitFixtures.SequenceEqual(fixture.ClearedRows, transition.ClearedRows);

        var analysis = new UnifiedTerrainTransitionEngine().Analyze(
            new TerrainTransitionRequest(
                transition,
                [new ParityFrame(fixture.Axis, fixture.ReferenceRow)]));
        AuthoritativeCommitFixtures.Equal(TransitionScopeStatus.ExactAffine, analysis.ScopeStatus);
        AuthoritativeCommitFixtures.Equal(1, analysis.ActualClearCount);
        AuthoritativeCommitFixtures.Equal(SpinClearDisplayKind.Single, analysis.DisplayKind);
        AuthoritativeCommitFixtures.True(analysis.EventClass is not null);
    }

    internal static void VisualOnlyLockAcceptsCandidateScopedReplayEvidence()
    {
        CoreGridPoint[] cells =
        [
            new(4, 0), new(5, 0), new(6, 0), new(5, 1),
        ];
        var before = AuthoritativeCommitFixtures.FillAllExcept(new BoardSnapshot(), 0, 4, 5, 6)
            .WithCell(3, 1, CellKind.Garbage)
            .WithCell(6, 1, CellKind.Garbage);
        var simulation = new LockedPlacementSimulator().Simulate(
            before,
            CellKind.T,
            cells);
        AuthoritativeCommitFixtures.True(simulation.IsValid);
        var after = AuthoritativeCommitFixtures.NotNull(simulation.AfterBoard);
        var provider = new ReplayEvidenceProvider();
        var gate = new AuthoritativeBoardCommitGate(
            spinEvidenceProviders: [provider]);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.InitialSeed, gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                before,
                10,
                clearedRows: [],
                evidence: BoardEvidenceKind.InitialConsensus,
                queueEpoch: 1,
                parentBoardRevision: 0,
                boardRevision: 1,
                placementCount: 0),
            allowRecovery: false).Outcome);

        var committed = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                after,
                20,
                clearedRows: simulation.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCandidates:
                [
                    new BoardPlacementCandidate(
                        before,
                        after,
                        CellKind.T,
                        cells,
                        simulation.ClearedRows),
                ]),
            allowRecovery: false);

        AuthoritativeCommitFixtures.Equal(1, provider.Calls);
        AuthoritativeCommitFixtures.Equal(20L, committed.VisualTimestampTicks);
        var placement = AuthoritativeCommitFixtures.NotNull(committed.PlacementTransition);
        AuthoritativeCommitFixtures.Equal(SpinEvidenceProvenance.ReplayMetadata,
            AuthoritativeCommitFixtures.NotNull(placement.SpinEvidence).Provenance);
        var recognition = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(committed, expectedAxisColumn: 4)
            .SpinRecognition.Candidates.Single();
        AuthoritativeCommitFixtures.Equal(SpinEvidenceSource.ReplayMetadata, recognition.EvidenceSource);
        AuthoritativeCommitFixtures.True(recognition.Status is
            SpinRecognitionStatus.ConfirmedFull or
            SpinRecognitionStatus.ConfirmedMini);
    }

    internal static void ExternalEvidenceRequiresExactFreshContext()
    {
        var expectedContext = new SpinEvidenceContext(
            SessionId: 0,
            ParentBoardRevision: 1,
            BoardRevision: 2,
            Generation: 1,
            TimestampTicks: 20);
        Func<SpinEvidenceContext, SpinEvidenceContext>[] mutations =
        [
            static context => context with { SessionId = context.SessionId - 1 },
            static context => context with
            {
                ParentBoardRevision = context.ParentBoardRevision - 1,
            },
            static context => context with { BoardRevision = context.BoardRevision - 1 },
            static context => context with { Generation = context.Generation - 1 },
            static context => context with { TimestampTicks = context.TimestampTicks - 1 },
        ];

        var accepted = CommitVisualTssWithProvider(new ReplayEvidenceProvider());
        AuthoritativeCommitFixtures.NotNull(accepted.PlacementTransition?.SpinEvidence);
        AuthoritativeCommitFixtures.Equal(0, accepted.PlacementTransition!.RejectedSpinEvidence.Count);
        var acceptedRecognition = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(accepted, expectedAxisColumn: 4)
            .SpinRecognition;
        AuthoritativeCommitFixtures.True(acceptedRecognition.Consensus is
            SpinRecognitionConsensus.ConfirmedFull or
            SpinRecognitionConsensus.ConfirmedMini);

        foreach (var mutation in mutations)
        {
            var rejected = CommitVisualTssWithProvider(
                new ReplayEvidenceProvider(contextSelector: mutation));
            var placement = AuthoritativeCommitFixtures.NotNull(rejected.PlacementTransition);
            AuthoritativeCommitFixtures.True(placement.SpinEvidence is null);
            var rejectedEvidence = placement.RejectedSpinEvidence.Single();
            AuthoritativeCommitFixtures.Equal(SpinEvidenceRejectionReason.ContextMismatch,
                rejectedEvidence.Reason);
            AuthoritativeCommitFixtures.Equal<SpinEvidenceContext?>(
                mutation(expectedContext),
                rejectedEvidence.ClaimedContext);
            AuthoritativeCommitFixtures.Equal<SpinEvidenceContext?>(
                expectedContext,
                rejectedEvidence.ExpectedContext);
            AuthoritativeCommitFixtures.Equal(SpinEvidenceProvenance.ReplayMetadata,
                rejectedEvidence.Evidence.Provenance);
            AuthoritativeCommitFixtures.NotNull(rejectedEvidence.Evidence.FinalRotationKick);
            var recognition = new CommittedTerrainTransitionAnalyzer()
                .AnalyzeDetailed(rejected, expectedAxisColumn: 4)
                .SpinRecognition;
            AuthoritativeCommitFixtures.True(recognition.Reasons.Contains(
                SpinRecognitionFailureReason.EvidenceContextMismatch));
            AuthoritativeCommitFixtures.True(recognition.Consensus is not (
                SpinRecognitionConsensus.ConfirmedFull or
                SpinRecognitionConsensus.ConfirmedMini));
        }
    }

    internal static void RejectedCandidateEvidenceReasonsReachAnalyzer()
    {
        var wrongPose = CommitVisualTssWithProvider(new ReplayEvidenceProvider(
            evidenceSelector: static evidence => evidence with
            {
                FinalOrigin = new CoreGridPoint(
                    evidence.FinalOrigin!.Value.X + 1,
                    evidence.FinalOrigin.Value.Y),
            }));
        var wrongPosePlacement = AuthoritativeCommitFixtures.NotNull(wrongPose.PlacementTransition);
        AuthoritativeCommitFixtures.True(wrongPosePlacement.SpinEvidence is null);
        var wrongPoseEvidence = wrongPosePlacement.RejectedSpinEvidence.Single();
        AuthoritativeCommitFixtures.Equal(SpinEvidenceRejectionReason.PoseOrKickMismatch,
            wrongPoseEvidence.Reason);
        AuthoritativeCommitFixtures.True(wrongPoseEvidence.ClaimedContext.HasValue);
        AuthoritativeCommitFixtures.Equal(wrongPoseEvidence.ClaimedContext, wrongPoseEvidence.ExpectedContext);
        AuthoritativeCommitFixtures.True(wrongPoseEvidence.Evidence.FinalOrigin !=
            new CoreGridPoint(
                AuthoritativeCommitFixtures.NotNull(wrongPosePlacement.PoseEvidence).OriginX,
                wrongPosePlacement.PoseEvidence!.OriginY));
        var wrongPoseRecognition = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(wrongPose, expectedAxisColumn: 4)
            .SpinRecognition;
        AuthoritativeCommitFixtures.True(wrongPoseRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.PoseEvidenceMismatch));

        var wrongProfile = CommitVisualTssWithProvider(new ReplayEvidenceProvider(
            evidenceSelector: static evidence => evidence with
            {
                MovementRuleProfileId = "foreign-profile",
            }));
        var wrongProfilePlacement = AuthoritativeCommitFixtures.NotNull(wrongProfile.PlacementTransition);
        AuthoritativeCommitFixtures.True(wrongProfilePlacement.SpinEvidence is null);
        var wrongProfileEvidence = wrongProfilePlacement.RejectedSpinEvidence.Single();
        AuthoritativeCommitFixtures.Equal(SpinEvidenceRejectionReason.UnsupportedMovementProfile,
            wrongProfileEvidence.Reason);
        AuthoritativeCommitFixtures.True(wrongProfileEvidence.ClaimedContext.HasValue);
        AuthoritativeCommitFixtures.Equal(wrongProfileEvidence.ClaimedContext, wrongProfileEvidence.ExpectedContext);
        AuthoritativeCommitFixtures.Equal("foreign-profile", wrongProfileEvidence.Evidence.MovementRuleProfileId);
        var wrongProfileRecognition = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(wrongProfile, expectedAxisColumn: 4)
            .SpinRecognition;
        AuthoritativeCommitFixtures.True(wrongProfileRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.UnsupportedMovementProfile));

        var nestedWrongProfile = CommitVisualTssWithProvider(new ReplayEvidenceProvider(
            evidenceSelector: static evidence => evidence with
            {
                FinalRotationKick = evidence.FinalRotationKick! with
                {
                    MovementProfileId = "nested-foreign-profile",
                },
            }));
        var nestedPlacement = AuthoritativeCommitFixtures.NotNull(nestedWrongProfile.PlacementTransition);
        AuthoritativeCommitFixtures.True(nestedPlacement.SpinEvidence is null);
        var nestedRejected = nestedPlacement.RejectedSpinEvidence.Single();
        AuthoritativeCommitFixtures.Equal(SpinEvidenceRejectionReason.UnsupportedMovementProfile,
            nestedRejected.Reason);
        AuthoritativeCommitFixtures.Equal("nested-foreign-profile",
            nestedRejected.Evidence.FinalRotationKick?.MovementProfileId);
        var nestedRecognition = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(nestedWrongProfile, expectedAxisColumn: 4)
            .SpinRecognition;
        AuthoritativeCommitFixtures.True(nestedRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.UnsupportedMovementProfile));
        AuthoritativeCommitFixtures.True(nestedRecognition.Consensus is not (
            SpinRecognitionConsensus.ConfirmedFull or
            SpinRecognitionConsensus.ConfirmedMini));
    }

    internal static void UnsupportedGateMovementProfileNeverTrustsEvidence()
    {
        var kicks = new CountingKickProvider("unsupported:room-profile");
        var movementRules = new TetrioParity.Core.Gameplay.MovementRuleProfile(
            kicks.ProfileId,
            kicks);
        var committed = CommitVisualTssWithProvider(
            new ReplayEvidenceProvider(),
            movementRules);

        AuthoritativeCommitFixtures.Equal(0, kicks.Calls);
        var placement = AuthoritativeCommitFixtures.NotNull(committed.PlacementTransition);
        AuthoritativeCommitFixtures.True(placement.SpinEvidence is null);
        AuthoritativeCommitFixtures.Equal(SpinEvidenceRejectionReason.UnsupportedMovementProfile,
            placement.RejectedSpinEvidence.Single().Reason);

        // Even if a caller accidentally analyzes the transition with the
        // default profile, rejected provider evidence remains diagnostic-only.
        var recognition = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(committed, expectedAxisColumn: 4)
            .SpinRecognition;
        AuthoritativeCommitFixtures.True(recognition.Reasons.Contains(
            SpinRecognitionFailureReason.UnsupportedMovementProfile));
        AuthoritativeCommitFixtures.True(recognition.Consensus is not (
            SpinRecognitionConsensus.ConfirmedFull or
            SpinRecognitionConsensus.ConfirmedMini));
    }

    internal static BoardCommitResult CommitVisualTssWithProvider(
        ReplayEvidenceProvider provider,
        TetrioParity.Core.Gameplay.MovementRuleProfile? movementRules = null)
    {
        CoreGridPoint[] placedCells =
        [
            new(4, 0), new(5, 0), new(6, 0), new(5, 1),
        ];
        var before = AuthoritativeCommitFixtures.FillAllExcept(new BoardSnapshot(), 0, 4, 5, 6)
            .WithCell(3, 1, CellKind.Garbage)
            .WithCell(6, 1, CellKind.Garbage);
        var simulation = new LockedPlacementSimulator().Simulate(
            before,
            CellKind.T,
            placedCells);
        AuthoritativeCommitFixtures.True(simulation.IsValid);
        var after = AuthoritativeCommitFixtures.NotNull(simulation.AfterBoard);
        var gate = new AuthoritativeBoardCommitGate(
            movementRules,
            spinEvidenceProviders: [provider]);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.InitialSeed, gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                before,
                10,
                clearedRows: [],
                evidence: BoardEvidenceKind.InitialConsensus,
                queueEpoch: 1,
                parentBoardRevision: 0,
                boardRevision: 1,
                placementCount: 0),
            allowRecovery: false).Outcome);
        var pending = AuthoritativeCommitFixtures.NotNull(gate.BeginLock(
            AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 11),
            prediction: null));
        AuthoritativeCommitFixtures.Equal(1L, pending.Generation);

        var committed = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                after,
                20,
                clearedRows: simulation.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCandidates:
                [
                    new BoardPlacementCandidate(
                        before,
                        after,
                        CellKind.T,
                        placedCells,
                        simulation.ClearedRows),
                ]),
            allowRecovery: false);
        AuthoritativeCommitFixtures.True(committed.IsCommitted);
        AuthoritativeCommitFixtures.Equal(1L, committed.Generation);
        return committed;
    }

    internal static void AmbiguousVisualCandidatesArePreservedWithoutFirstSelection()
    {
        var fixture = AuthoritativeCommitFixtures.CreateTssFixture();
        var gate = AuthoritativeCommitFixtures.SeedVisualGate(fixture.Before);
        var tCandidate = AuthoritativeCommitFixtures.Candidate(fixture, CellKind.T);
        // Deliberately advertise the same occupancy under another piece. The
        // authority gate must retain that ambiguity; exact T geometry belongs
        // to the unified engine and must not turn a mixed batch into a T-only one.
        var iCandidate = AuthoritativeCommitFixtures.Candidate(fixture, CellKind.I);
        var duplicateT = AuthoritativeCommitFixtures.Candidate(fixture, CellKind.T);
        var committed = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                fixture.After,
                20,
                clearedRows: fixture.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCandidates:
                [iCandidate, duplicateT, tCandidate]),
            allowRecovery: false);

        AuthoritativeCommitFixtures.True(committed.IsCommitted);
        AuthoritativeCommitFixtures.Equal(2, committed.PlacementTransitions.Count);
        AuthoritativeCommitFixtures.True(committed.PlacementTransition is null);
        AuthoritativeCommitFixtures.SetEqual(
            new[] { CellKind.I, CellKind.T },
            committed.PlacementTransitions.Select(static transition => transition.Piece));
        AuthoritativeCommitFixtures.True(committed.PlacementTransitions.All(transition =>
            transition.PlacedCells.ToHashSet().SetEquals(fixture.PlacedCells)));
    }

    internal static void UnsafeVisualCandidatesFailClosed()
    {
        var fixture = AuthoritativeCommitFixtures.CreateTssFixture();

        var wrongClearsGate = AuthoritativeCommitFixtures.SeedVisualGate(fixture.Before);
        var wrongClears = new BoardPlacementCandidate(
            fixture.Before,
            fixture.After,
            CellKind.T,
            fixture.PlacedCells,
            [fixture.ReferenceRow + 1]);
        var wrongClearsCommit = wrongClearsGate.Observe(
            AuthoritativeCommitFixtures.Observed(
                fixture.After,
                20,
                clearedRows: fixture.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCandidates:
                [AuthoritativeCommitFixtures.Candidate(fixture, CellKind.T), wrongClears]),
            allowRecovery: false);
        AuthoritativeCommitFixtures.True(wrongClearsCommit.IsCommitted);
        AuthoritativeCommitFixtures.Equal(0, wrongClearsCommit.PlacementTransitions.Count);
        AuthoritativeCommitFixtures.True(wrongClearsCommit.PlacementTransition is null);

        var predicted = AuthoritativeCommitFixtures.BeginTsdScenario();
        var predictedCells = AuthoritativeCommitFixtures.ToCorePoints(
            AuthoritativeCommitFixtures.NotNull(predicted.Prediction.Snapshot.LastLock).LockedCells);
        var malformedAdvertisedCandidate = new BoardPlacementCandidate(
            predicted.Before,
            predicted.Prediction.Snapshot.Board,
            CellKind.T,
            predictedCells,
            [3]);
        var predictedCommit = predicted.Gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                predicted.Prediction.Snapshot.Board,
                101,
                clearedRows: [4, 5],
                evidence: BoardEvidenceKind.LegalPlacement,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCandidates: [malformedAdvertisedCandidate]),
            allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.ConfirmedPrediction, predictedCommit.Outcome);
        AuthoritativeCommitFixtures.True(predictedCommit.IsCommitted);
        AuthoritativeCommitFixtures.Equal(0, predictedCommit.PlacementTransitions.Count);
        AuthoritativeCommitFixtures.True(predictedCommit.PlacementTransition is null);

        var multiGate = AuthoritativeCommitFixtures.SeedVisualGate(fixture.Before);
        var multiCommit = multiGate.Observe(
            AuthoritativeCommitFixtures.Observed(
                fixture.After,
                30,
                clearedRows: fixture.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                parentBoardRevision: 1,
                boardRevision: 3,
                placementCount: 2,
                placementCandidates: [AuthoritativeCommitFixtures.Candidate(fixture, CellKind.T)]),
            allowRecovery: false);
        AuthoritativeCommitFixtures.True(multiCommit.IsCommitted);
        AuthoritativeCommitFixtures.Equal(0, multiCommit.PlacementTransitions.Count);

        var garbageGate = AuthoritativeCommitFixtures.SeedVisualGate(fixture.Before);
        var garbageCommit = garbageGate.Observe(
            AuthoritativeCommitFixtures.Observed(
                fixture.After,
                40,
                clearedRows: fixture.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                parentBoardRevision: 1,
                boardRevision: 2,
                garbageRowsAdded: 1,
                placementCandidates: [AuthoritativeCommitFixtures.Candidate(fixture, CellKind.T)]),
            allowRecovery: false);
        AuthoritativeCommitFixtures.True(garbageCommit.IsCommitted);
        AuthoritativeCommitFixtures.Equal(0, garbageCommit.PlacementTransitions.Count);
    }

}
