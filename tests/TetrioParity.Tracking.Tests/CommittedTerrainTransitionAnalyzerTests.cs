using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Engine.Models;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;
using GameplayRotationState = TetrioParity.Core.Gameplay.RotationState;

namespace TetrioParity.Tracking;

internal static class CommittedTerrainTransitionAnalyzerTests
{
    public static void RunAll()
    {
        Case(nameof(TssTsdAndTstUseTheSameAnalyzeEntry), TssTsdAndTstUseTheSameAnalyzeEntry);
        Case(nameof(EveryCandidateIsAnalyzedInBothPasses), EveryCandidateIsAnalyzedInBothPasses);
        Case(nameof(MixedCandidatesAreClassifiedIndividually), MixedCandidatesAreClassifiedIndividually);
        Case(nameof(NonSpinTClearsAreIneligible), NonSpinTClearsAreIneligible);
        Case(nameof(MiniClassificationRequiresExactFifthKick), MiniClassificationRequiresExactFifthKick);
        Case(nameof(ReplaySpinWithoutInputEvidenceUsesReachabilityStrength), ReplaySpinWithoutInputEvidenceUsesReachabilityStrength);
        Case(nameof(PartialMismatchAndWrongProfileEvidenceNeverConfirm), PartialMismatchAndWrongProfileEvidenceNeverConfirm);
        Case(nameof(UnsupportedProfilesFailClosed), UnsupportedProfilesFailClosed);
        Case(nameof(ZeroClearRecognitionIsIndependentFromTerminalParity), ZeroClearRecognitionIsIndependentFromTerminalParity);
        Case(nameof(IneligibleCommitKindsAndEmptyCandidateListsReturnNull), IneligibleCommitKindsAndEmptyCandidateListsReturnNull);
        Case(nameof(BoundaryMismatchesReturnUnknownWithEveryProbe), BoundaryMismatchesReturnUnknownWithEveryProbe);
        Case(nameof(UnsafeProbeReturnsUnknownWithoutSelectingAnotherCandidate), UnsafeProbeReturnsUnknownWithoutSelectingAnotherCandidate);
        Case(nameof(LegacySingletonIsIgnored), LegacySingletonIsIgnored);
        Case(nameof(ConsensusIsIndependentOfCandidateOrder), ConsensusIsIndependentOfCandidateOrder);
        Case(nameof(CandidateSpecificFramesUseQualityConsensus), CandidateSpecificFramesUseQualityConsensus);
        Case(nameof(TelemetryOwnsItsCollections), TelemetryOwnsItsCollections);
    }

    private static void Case(string name, Action action)
    {
        try
        {
            action();
        }
        catch (Exception exception)
        {
            throw new InvalidOperationException($"{name}: {exception.Message}", exception);
        }

        Console.WriteLine($"PASS analyzer {name}");
    }

    private static void TssTsdAndTstUseTheSameAnalyzeEntry()
    {
        var analyzer = new CommittedTerrainTransitionAnalyzer();
        foreach (var clearCount in new[] { 1, 2, 3 })
        {
            var fixture = CreateFixture(clearCount);
            var telemetry = NotNull(analyzer.Analyze(Commit(fixture.Transition)));

            Equal(new ParityFrame(fixture.Axis, fixture.ReferenceRow),
                telemetry.CanonicalFrame);
            Equal(1, telemetry.PlacementTransitions.Count);
            Equal(1, telemetry.Results.Count);
            Equal(TransitionScopeStatus.ExactAffine, telemetry.Results[0].ScopeStatus);
            Equal(clearCount, telemetry.Results[0].ActualClearCount);
            Equal((SpinClearDisplayKind)clearCount, telemetry.Results[0].DisplayKind);
            Equal(TransitionConsensusStatus.Confirmed, telemetry.Consensus.Status);
        }
    }

    private static void EveryCandidateIsAnalyzedInBothPasses()
    {
        var fixture = CreateFixture(1);
        LockedPlacementTransition[] placements =
        [
            fixture.Transition,
            Copy(fixture.Transition),
        ];
        var engine = new RecordingEngine(new UnifiedTerrainTransitionEngine());
        var reducer = new RecordingReducer(new PlacementCandidateConsensusReducer());
        var reachability = new RecordingReachability(new ReachableLockEnumerator());
        var telemetry = NotNull(new CommittedTerrainTransitionAnalyzer(
                engine,
                reducer,
                reachableLockEnumerator: reachability)
            .Analyze(Commit(placements)));

        Equal(4, engine.Requests.Count);
        Equal(2, engine.Requests.Count(request => request.TargetFrames.Count == 0));
        Equal(2, engine.Requests.Count(request =>
            request.TargetFrames.SequenceEqual(new[] { fixture.Frame })));
        Equal(2, engine.Requests.Count(request => ReferenceEquals(
            placements[0], request.Placement)));
        Equal(2, engine.Requests.Count(request => ReferenceEquals(
            placements[1], request.Placement)));
        Equal(1, reducer.Calls);
        Equal(1, reachability.Calls);
        Equal(2, reducer.LastResults!.Count);
        Equal(2, telemetry.Results.Count);
    }

    private static void MixedCandidatesAreClassifiedIndividually()
    {
        var fixture = CreateFixture(1);
        var engine = new RecordingEngine(new UnifiedTerrainTransitionEngine());
        var analyzer = new CommittedTerrainTransitionAnalyzer(engine);
        var nonT = WithPiece(fixture.Transition, CellKind.I);

        Null(analyzer.Analyze(Commit(nonT)));
        var detailed = analyzer.AnalyzeDetailed(Commit(fixture.Transition, nonT));
        NotNull(detailed.TerrainTransition);
        Equal(SpinRecognitionConsensus.Conditional,
            detailed.SpinRecognition.Consensus);
        True(detailed.SpinRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.MixedCandidateKinds));
        Equal(2, detailed.SpinRecognition.Candidates.Count);
        Equal(SpinRecognitionStatus.NotSpin,
            detailed.SpinRecognition.Candidates.Single(candidate =>
                candidate.Placement.Piece == CellKind.I).Status);
        Equal(TransitionConsensusStatus.Conditional,
            NotNull(detailed.TerrainTransition).Consensus.Status);
        Equal(TransitionQualityConsensusStatus.Conditional,
            detailed.TerrainTransition!.Consensus.QualityStatus);
        True(engine.Requests.Count > 0);
    }

    private static void NonSpinTClearsAreIneligible()
    {
        var fixture = CreateFixture(1);
        var transition = fixture.Transition;
        var analyzer = new CommittedTerrainTransitionAnalyzer();
        True(TetrominoGeometry.TryResolveTPose(
            transition.PlacedCells,
            EvidenceConfidence.GeometryDerived,
            out var resolvedPose));
        var pose = NotNull(resolvedPose);
        var noRotation = new LockedPlacementTransition(
            transition.BeforeBoard,
            transition.AfterBoard,
            CellKind.T,
            transition.PlacedCells,
            transition.ClearedRows,
            new SpinEvidence
            {
                LastSuccessfulActionWasRotation = false,
                FinalRotationQuarterTurns = (int)pose.Rotation,
                FinalOrigin = new CoreGridPoint(pose.OriginX, pose.OriginY),
            });
        Null(analyzer.Analyze(Commit(noRotation)));
        var nonRotationRecognition =
            analyzer.AnalyzeDetailed(Commit(noRotation)).SpinRecognition;
        Equal(SpinRecognitionConsensus.NotSpin, nonRotationRecognition.Consensus);
        Equal(SpinEvidenceSource.InputReconciled,
            nonRotationRecognition.Candidates.Single().EvidenceSource);

        var openBefore = transition.BeforeBoard
            .WithCell(4, fixture.ReferenceRow + 1, CellKind.Empty)
            .WithCell(6, fixture.ReferenceRow + 1, CellKind.Empty);
        var simulation = new LockedPlacementSimulator().Simulate(
            openBefore,
            CellKind.T,
            transition.PlacedCells);
        True(simulation.IsValid);
        var insufficientCorners = new LockedPlacementTransition(
            openBefore,
            NotNull(simulation.AfterBoard),
            CellKind.T,
            transition.PlacedCells,
            simulation.ClearedRows,
            new SpinEvidence
            {
                LastSuccessfulActionWasRotation = true,
                FinalRotationQuarterTurns = 0,
            });
        Null(analyzer.Analyze(Commit(insufficientCorners)));
    }

    private static void MiniClassificationRequiresExactFifthKick()
    {
        var before = new BoardSnapshot()
            .WithCell(5, 3, CellKind.Garbage)
            .WithCell(3, 3, CellKind.Garbage)
            .WithCell(3, 1, CellKind.Garbage)
            .WithCell(4, 0, CellKind.Garbage)
            // Blocks kick tests 2 and 3 while the Spawn predecessor can
            // still enter laterally at y=3, making test 5 a real BFS edge.
            .WithCell(4, 5, CellKind.Garbage);
        var pose = TetrominoGeometry.CreatePose(
            CellKind.T,
            GameplayRotationState.Right,
            originX: 3,
            originY: 1);
        var simulation = new LockedPlacementSimulator().Simulate(
            before,
            CellKind.T,
            pose.Cells.Select(static cell => new CoreGridPoint(cell.X, cell.Y)).ToArray());
        True(simulation.IsValid);
        var after = NotNull(simulation.AfterBoard);
        var reachable = new ReachableLockEnumerator().Enumerate(
            before,
            CellKind.T,
            MovementRuleProfile.TetrioSrsPlus);
        var lockPose = reachable.Locks.FirstOrDefault(candidate =>
            candidate.Pose.Rotation == pose.Rotation &&
            candidate.Pose.OriginX == pose.OriginX &&
            candidate.Pose.OriginY == pose.OriginY) ??
            throw new InvalidOperationException("The fifth-kick pose is not spawn-reachable.");
        var upgradedEdge = lockPose.RotationEndEdges.FirstOrDefault(candidate =>
            SpinRuleProfile.TetrioAllMiniPlus.UpgradeRules.Any(rule =>
                rule.Matches(candidate.KickEvidence))) ??
            throw new InvalidOperationException("No reachable fifth-kick upgrade edge was found.");
        var miniEdge = lockPose.RotationEndEdges.FirstOrDefault(candidate =>
            !SpinRuleProfile.TetrioAllMiniPlus.UpgradeRules.Any(rule =>
                rule.Matches(candidate.KickEvidence))) ??
            throw new InvalidOperationException("No reachable non-upgrade rotation edge was found.");
        var cells = pose.Cells.Select(static cell =>
            new CoreGridPoint(cell.X, cell.Y)).ToArray();
        var mini = new LockedPlacementTransition(
            before,
            after,
            CellKind.T,
            cells,
            simulation.ClearedRows,
            CreateQualifiedEvidence(pose, miniEdge.KickEvidence));
        var miniAnalysis = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(Commit(mini));
        Equal(SpinRecognitionConsensus.ConfirmedMini,
            miniAnalysis.SpinRecognition.Consensus);
        True(miniAnalysis.SpinRecognition.Candidates.Single().RuleResult is
            { Classification: TSpinClassification.Mini, UpgradedByKick: false });

        var upgraded = new LockedPlacementTransition(
            before,
            after,
            CellKind.T,
            cells,
            simulation.ClearedRows,
            CreateQualifiedEvidence(pose, upgradedEdge.KickEvidence) with
            {
                IsMini = true,
            });
        var upgradedAnalysis = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(Commit(upgraded));
        Equal(SpinRecognitionConsensus.ConfirmedFull,
            upgradedAnalysis.SpinRecognition.Consensus);
        True(upgradedAnalysis.SpinRecognition.Candidates.Single().RuleResult is
            { Classification: TSpinClassification.Full, UpgradedByKick: true });
        True(upgradedAnalysis.SpinRecognition.Candidates.Single().Diagnostic?.Contains(
            "External IsMini=True",
            StringComparison.Ordinal) == true);

        var mixed = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(Commit(mini, upgraded));
        Equal(SpinRecognitionConsensus.SpinConfirmedClassificationConditional,
            mixed.SpinRecognition.Consensus);

        var miniOnly = new CommittedTerrainTransitionAnalyzer(
                spinRules: SpinRuleProfile.TetrioMiniOnly)
            .AnalyzeDetailed(Commit(upgraded));
        Equal(SpinRecognitionConsensus.ConfirmedMini,
            miniOnly.SpinRecognition.Consensus);
        Equal(SpinRuleProfile.TetrioMiniOnly.Id,
            miniOnly.SpinRecognition.SpinRuleProfileId);
    }

    private static void ReplaySpinWithoutInputEvidenceUsesReachabilityStrength()
    {
        var source = CreateFixture(3).Transition;
        var visualOnly = new LockedPlacementTransition(
            source.BeforeBoard,
            source.AfterBoard,
            source.Piece,
            source.PlacedCells,
            source.ClearedRows);

        var analysis = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(Commit(visualOnly));
        NotNull(analysis.TerrainTransition);
        True(analysis.SpinRecognition.Consensus is
            SpinRecognitionConsensus.RotationEndReachable or
            SpinRecognitionConsensus.GeometryOnly);
        True(analysis.SpinRecognition.Candidates.Single().EvidenceSource is
            SpinEvidenceSource.GeometryAndReachability or
            SpinEvidenceSource.GeometryOnly);
        True(analysis.SpinRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.MissingRotationEvidence));

        CoreGridPoint[] floorCells =
        [
            new(4, 0), new(5, 0), new(6, 0), new(5, 1),
        ];
        var floorBefore = FillAllExcept(new BoardSnapshot(), 0, 4, 5, 6)
            .WithCell(3, 1, CellKind.Garbage)
            .WithCell(6, 1, CellKind.Garbage);
        var floorSimulation = new LockedPlacementSimulator().Simulate(
            floorBefore,
            CellKind.T,
            floorCells);
        True(floorSimulation.IsValid);
        var reachableReplay = new LockedPlacementTransition(
            floorBefore,
            NotNull(floorSimulation.AfterBoard),
            CellKind.T,
            floorCells,
            floorSimulation.ClearedRows);
        var reachableAnalysis = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(Commit(reachableReplay), expectedAxisColumn: 4);
        Equal(SpinRecognitionConsensus.RotationEndReachable,
            reachableAnalysis.SpinRecognition.Consensus);
        Equal(SpinEvidenceSource.GeometryAndReachability,
            reachableAnalysis.SpinRecognition.Candidates.Single().EvidenceSource);
        var reachableTerrain = NotNull(reachableAnalysis.TerrainTransition);
        Equal(new ParityFrame(4, 0), reachableTerrain.CanonicalFrame);
        Equal(TransitionScopeStatus.ExactAffine,
            reachableTerrain.Results.Single().ScopeStatus);
    }

    private static void PartialMismatchAndWrongProfileEvidenceNeverConfirm()
    {
        CoreGridPoint[] cells =
        [
            new(4, 0), new(5, 0), new(6, 0), new(5, 1),
        ];
        var before = FillAllExcept(new BoardSnapshot(), 0, 4, 5, 6)
            .WithCell(3, 1, CellKind.Garbage)
            .WithCell(6, 1, CellKind.Garbage);
        var simulation = new LockedPlacementSimulator().Simulate(before, CellKind.T, cells);
        True(simulation.IsValid);
        True(TetrominoGeometry.TryResolveTPose(
            cells,
            EvidenceConfidence.GeometryDerived,
            out var resolved));
        var pose = NotNull(resolved);
        var reachable = new ReachableLockEnumerator().Enumerate(
            before,
            CellKind.T,
            MovementRuleProfile.TetrioSrsPlus);
        var lockPose = NotNull(reachable.Locks.FirstOrDefault(candidate =>
            candidate.Pose.Rotation == pose.Rotation &&
            candidate.Pose.OriginX == pose.OriginX &&
            candidate.Pose.OriginY == pose.OriginY));
        var edge = NotNull(lockPose.RotationEndEdges.FirstOrDefault());
        var after = NotNull(simulation.AfterBoard);
        var origin = new CoreGridPoint(pose.OriginX, pose.OriginY);

        var partial = new LockedPlacementTransition(
            before,
            after,
            CellKind.T,
            cells,
            simulation.ClearedRows,
            new SpinEvidence
            {
                LastSuccessfulActionWasRotation = true,
                FinalRotationQuarterTurns = (int)pose.Rotation,
                FinalOrigin = origin,
                RotationEndOrigin = origin,
                KickIndex = edge.KickEvidence.OverallAttemptIndex,
            });
        var partialAnalysis = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(Commit(partial));
        var partialRecognition = partialAnalysis.SpinRecognition.Candidates.Single();
        Equal(SpinEvidenceSource.GeometryAndReachability,
            partialRecognition.EvidenceSource);
        Equal(SpinRecognitionStatus.RotationEndReachable,
            partialRecognition.Status);
        True(partialAnalysis.SpinRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.MissingRotationEvidence));

        var qualified = CreateQualifiedEvidence(pose, edge.KickEvidence);
        var wrongProfile = new LockedPlacementTransition(
            before,
            after,
            CellKind.T,
            cells,
            simulation.ClearedRows,
            qualified with
            {
                MovementRuleProfileId = "foreign-profile",
            });
        var profileAnalysis = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(Commit(wrongProfile));
        var profileRecognition = profileAnalysis.SpinRecognition.Candidates.Single();
        Equal(SpinEvidenceSource.GeometryAndReachability,
            profileRecognition.EvidenceSource);
        Equal(SpinRecognitionStatus.RotationEndReachable,
            profileRecognition.Status);
        True(profileAnalysis.SpinRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.UnsupportedMovementProfile));

        var wrongPose = new LockedPlacementTransition(
            before,
            after,
            CellKind.T,
            cells,
            simulation.ClearedRows,
            qualified with
            {
                FinalOrigin = new CoreGridPoint(origin.X + 1, origin.Y),
            });
        var poseAnalysis = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(Commit(wrongPose));
        var poseRecognition = poseAnalysis.SpinRecognition.Candidates.Single();
        Equal(SpinEvidenceSource.GeometryAndReachability,
            poseRecognition.EvidenceSource);
        Equal(SpinRecognitionStatus.RotationEndReachable,
            poseRecognition.Status);
        True(poseAnalysis.SpinRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.PoseEvidenceMismatch));

        var localOnlyEnumeration = new ReachabilityEnumeration(
            CellKind.T,
            [new ReachableLockPose(pose, [])],
            reachableStateCount: 1);
        var unreachableEdgeAnalysis = new CommittedTerrainTransitionAnalyzer(
                reachableLockEnumerator:
                    new FixedReachability(localOnlyEnumeration))
            .AnalyzeDetailed(Commit(new LockedPlacementTransition(
                before,
                after,
                CellKind.T,
                cells,
                simulation.ClearedRows,
                qualified)));
        var unreachableEdgeRecognition =
            unreachableEdgeAnalysis.SpinRecognition.Candidates.Single();
        Equal(SpinRecognitionStatus.GeometryOnly,
            unreachableEdgeRecognition.Status);
        Equal(SpinEvidenceSource.GeometryOnly,
            unreachableEdgeRecognition.EvidenceSource);
        True(unreachableEdgeAnalysis.SpinRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.MissingRotationEvidence));
        True(unreachableEdgeAnalysis.SpinRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.StaticPlacementUnreachable));
        True(unreachableEdgeRecognition.Diagnostic?.Contains(
            "not spawn-reachable",
            StringComparison.Ordinal) == true);
    }

    private static void UnsupportedProfilesFailClosed()
    {
        var fixture = CreateFixture(1);
        SpinRuleProfile[] invalidSpinRules =
        [
            new(
                "invalid-spin-enum",
                (SpinRecognitionRule)byte.MaxValue,
                MiniPolicy.FrontCorners),
            new(
                "invalid-mini-enum",
                SpinRecognitionRule.ThreeCorner,
                (MiniPolicy)byte.MaxValue),
            new(
                "malformed-upgrade",
                SpinRecognitionRule.ThreeCorner,
                MiniPolicy.FrontCorners,
                [
                    new SpinUpgradeRule(
                        string.Empty,
                        new TetrioParity.Core.Gameplay.RotationTransition(
                            GameplayRotationState.Spawn,
                            GameplayRotationState.Spawn),
                        -1,
                        TetrioParity.Core.Gameplay.KickOffset.Zero),
                ]),
            new(
                "null-upgrade",
                SpinRecognitionRule.ThreeCorner,
                MiniPolicy.FrontCorners,
                [null!]),
        ];
        foreach (var invalid in invalidSpinRules)
        {
            var spinAnalysis = new CommittedTerrainTransitionAnalyzer(
                    spinRules: invalid)
                .AnalyzeDetailed(Commit(fixture.Transition));
            Equal(SpinRecognitionConsensus.UnsupportedRule,
                spinAnalysis.SpinRecognition.Consensus);
            var candidate = spinAnalysis.SpinRecognition.Candidates.Single();
            Equal(SpinRecognitionStatus.UnsupportedRule, candidate.Status);
            NotNull(candidate.ParityTransition);
            True(spinAnalysis.SpinRecognition.Reasons.Contains(
                SpinRecognitionFailureReason.UnsupportedSpinRuleProfile));
            Null(spinAnalysis.TerrainTransition);
        }

        var invalidSrs = new TetrioParity.Core.Gameplay.SrsKickProvider(
            (SrsKickVariant)byte.MaxValue);
        MovementRuleProfile[] unsupportedMovementRules =
        [
            new(
                "renamed-profile",
                new TetrioParity.Core.Gameplay.SrsKickProvider()),
            new(
                invalidSrs.ProfileId,
                invalidSrs,
                supportsTetrioSpinRecognition: true),
        ];
        foreach (var unsupportedMovement in unsupportedMovementRules)
        {
            var movementAnalysis = new CommittedTerrainTransitionAnalyzer(
                    movementRules: unsupportedMovement)
                .AnalyzeDetailed(Commit(fixture.Transition));
            Equal(SpinRecognitionConsensus.UnsupportedRule,
                movementAnalysis.SpinRecognition.Consensus);
            var candidate = movementAnalysis.SpinRecognition.Candidates.Single();
            Equal(SpinRecognitionStatus.UnsupportedRule, candidate.Status);
            NotNull(candidate.ParityTransition);
            True(movementAnalysis.SpinRecognition.Reasons.Contains(
                SpinRecognitionFailureReason.UnsupportedMovementProfile));
            Null(movementAnalysis.TerrainTransition);
        }

        var bothInvalid = new CommittedTerrainTransitionAnalyzer(
                movementRules: unsupportedMovementRules[0],
                spinRules: invalidSpinRules[0])
            .AnalyzeDetailed(Commit(fixture.Transition));
        True(bothInvalid.SpinRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.UnsupportedMovementProfile));
        True(bothInvalid.SpinRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.UnsupportedSpinRuleProfile));
        Null(bothInvalid.TerrainTransition);
    }

    private static void ZeroClearRecognitionIsIndependentFromTerminalParity()
    {
        var before = new BoardSnapshot()
            .WithCell(3, 0, CellKind.Garbage)
            .WithCell(5, 0, CellKind.Garbage)
            .WithCell(3, 2, CellKind.Garbage);
        CoreGridPoint[] cells = [new(4, 2), new(3, 1), new(4, 1), new(5, 1)];
        var simulation = new LockedPlacementSimulator().Simulate(before, CellKind.T, cells);
        True(simulation.IsValid);
        Equal(0, simulation.ClearedRows.Count);
        var placement = new LockedPlacementTransition(
            before,
            NotNull(simulation.AfterBoard),
            CellKind.T,
            cells,
            [],
            new SpinEvidence
            {
                LastSuccessfulActionWasRotation = true,
                FinalRotationQuarterTurns = 0,
            });

        var analysis = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(Commit(placement));
        True(analysis.SpinRecognition.Consensus is
            SpinRecognitionConsensus.ConfirmedFull or
            SpinRecognitionConsensus.ConfirmedMini or
            SpinRecognitionConsensus.RotationEndReachable);
        Null(analysis.TerrainTransition);
        Equal(TransitionScopeStatus.DirectRecountOnly,
            analysis.SpinRecognition.Candidates.Single().ParityTransition!.ScopeStatus);
    }

    private static void IneligibleCommitKindsAndEmptyCandidateListsReturnNull()
    {
        var fixture = CreateFixture(1);
        var analyzer = new CommittedTerrainTransitionAnalyzer();
        foreach (var outcome in new[]
        {
            BoardCommitOutcome.InitialSeed,
            BoardCommitOutcome.HistoryLost,
            BoardCommitOutcome.NoChange,
            BoardCommitOutcome.AwaitingPostLockPixels,
        })
        {
            Null(analyzer.Analyze(Commit([fixture.Transition], outcome: outcome)));
        }

        Null(analyzer.Analyze(Commit(
            Array.Empty<LockedPlacementTransition>(),
            board: fixture.Transition.AfterBoard)));
        var multiPlacement = analyzer.AnalyzeDetailed(new BoardCommitResult(
            BoardCommitOutcome.AcceptedLegalRecovery,
            true,
            fixture.Transition.AfterBoard,
            fixture.Transition.ClearedRows,
            2,
            "opaque diagnostic")
        {
            PlacementCount = 2,
            GarbageRowsAdded = 0,
        });
        True(multiPlacement.SpinRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.MultiPlacementBatch));
        var garbageCombined = analyzer.AnalyzeDetailed(new BoardCommitResult(
            BoardCommitOutcome.AcceptedLegalRecovery,
            true,
            fixture.Transition.AfterBoard,
            fixture.Transition.ClearedRows,
            3,
            "opaque diagnostic")
        {
            PlacementCount = 1,
            GarbageRowsAdded = 2,
        });
        True(garbageCombined.SpinRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.GarbageCombinedWithLock));
        Null(analyzer.Analyze(Commit(
            [fixture.Transition],
            isCommitted: false)));
        Null(analyzer.Analyze(new BoardCommitResult(
            BoardCommitOutcome.ConfirmedPrediction,
            true,
            null,
            fixture.Transition.ClearedRows,
            1,
            "missing board")
        {
            PlacementTransitions = [fixture.Transition],
        }));
    }

    private static void BoundaryMismatchesReturnUnknownWithEveryProbe()
    {
        var fixture = CreateFixture(1);
        var baseTransition = fixture.Transition;
        var mismatches = new[]
        {
            Commit(
                [baseTransition],
                board: baseTransition.AfterBoard.WithCell(0, 20, CellKind.Garbage)),
            Commit(
                [baseTransition],
                clearedRows: [fixture.ReferenceRow + 1]),
            Commit(
                [baseTransition, new LockedPlacementTransition(
                    baseTransition.BeforeBoard.WithCell(0, 20, CellKind.Garbage),
                    baseTransition.AfterBoard,
                    CellKind.T,
                    baseTransition.PlacedCells,
                    baseTransition.ClearedRows,
                    baseTransition.SpinEvidence)]),
        };

        foreach (var commit in mismatches)
        {
            var engine = new RecordingEngine(new UnifiedTerrainTransitionEngine());
            var reducer = new RecordingReducer(new PlacementCandidateConsensusReducer());
            var telemetry = NotNull(
                new CommittedTerrainTransitionAnalyzer(engine, reducer).Analyze(commit));

            Equal(commit.PlacementTransitions.Count, engine.Requests.Count);
            True(engine.Requests.All(request => request.TargetFrames.Count == 0));
            Equal(commit.PlacementTransitions.Count, telemetry.PlacementTransitions.Count);
            Equal(commit.PlacementTransitions.Count, telemetry.Results.Count);
            Equal(TransitionConsensusStatus.Unknown, telemetry.Consensus.Status);
            Null(telemetry.CanonicalFrame);
            Equal(0, reducer.Calls);
        }
    }

    private static void UnsafeProbeReturnsUnknownWithoutSelectingAnotherCandidate()
    {
        var fixture = CreateFixture(1);
        var valid = fixture.Transition;
        var invalidBefore = valid.BeforeBoard.WithCell(
            1,
            29,
            CellKind.Garbage);
        var invalid = new LockedPlacementTransition(
            invalidBefore,
            valid.AfterBoard,
            CellKind.T,
            [new CoreGridPoint(0, 30), new(0, 29), new(0, 31), new(1, 30)],
            valid.ClearedRows,
            new SpinEvidence
            {
                LastSuccessfulActionWasRotation = true,
                FinalRotationQuarterTurns = 1,
                KickIndex = 4,
            });
        var engine = new RecordingEngine(new UnifiedTerrainTransitionEngine());
        var reducer = new RecordingReducer(new PlacementCandidateConsensusReducer());
        var analysis = new CommittedTerrainTransitionAnalyzer(engine, reducer)
            .AnalyzeDetailed(Commit(valid, invalid));
        var telemetry = NotNull(analysis.TerrainTransition);

        Equal(2, analysis.SpinRecognition.Candidates.Count);
        Equal(1, telemetry.Results.Count);
        Equal(TransitionScopeStatus.ExactAffine, telemetry.Results[0].ScopeStatus);
        Equal(TransitionConsensusStatus.Unknown, telemetry.Consensus.Status);
        Null(telemetry.CanonicalFrame);
        Equal(0, reducer.Calls);
    }

    private static void LegacySingletonIsIgnored()
    {
        var fixture = CreateFixture(1);
        var legacyOnly = new BoardCommitResult(
            BoardCommitOutcome.ConfirmedPrediction,
            true,
            fixture.Transition.AfterBoard,
            fixture.Transition.ClearedRows,
            1,
            "legacy",
            fixture.Transition);

        Null(new CommittedTerrainTransitionAnalyzer().Analyze(legacyOnly));
    }

    private static void ConsensusIsIndependentOfCandidateOrder()
    {
        var fixture = CreateFixture(2);
        var first = fixture.Transition;
        var second = Copy(first);
        var analyzer = new CommittedTerrainTransitionAnalyzer();

        var forward = NotNull(analyzer.Analyze(Commit(first, second)));
        var reverse = NotNull(analyzer.Analyze(Commit(second, first)));

        Equal(forward.Consensus.Status, reverse.Consensus.Status);
        Equal(forward.Consensus.ConfirmedRawState, reverse.Consensus.ConfirmedRawState);
        Equal(forward.Consensus.ConfirmedProjectedState,
            reverse.Consensus.ConfirmedProjectedState);
        Equal(forward.Consensus.ConfirmedGroup, reverse.Consensus.ConfirmedGroup);
        Equal(forward.CanonicalFrame, reverse.CanonicalFrame);
    }

    private static void CandidateSpecificFramesUseQualityConsensus()
    {
        var fixture = CreateFixture(1);
        var first = fixture.Transition;
        var second = Copy(first);
        var firstFrame = fixture.Frame;
        var secondFrame = new ParityFrame(
            fixture.Frame.AxisColumn + 1,
            fixture.Frame.ReferenceRow);
        var agreeingEngine = new CandidateFrameEngine(
            first,
            firstFrame,
            secondFrame,
            disturbSecondQuality: false,
            TransitionScopeStatus.DirectRecountOnly);
        var agreeing = NotNull(new CommittedTerrainTransitionAnalyzer(agreeingEngine)
            .Analyze(Commit(first, second)));

        Equal(2, agreeing.Results.Count);
        True(agreeing.Results.Select(static result => result.EventFrame).Distinct().Count() == 2);
        Equal(TransitionConsensusStatus.Conditional, agreeing.Consensus.Status);
        Equal(TransitionQualityConsensusStatus.QualityConfirmed,
            agreeing.Consensus.QualityStatus);
        True(agreeing.Consensus.ConfirmedQuality != TransitionTerrainQuality.Unknown);
        Null(agreeing.CanonicalFrame);

        var differingEngine = new CandidateFrameEngine(
            first,
            firstFrame,
            secondFrame,
            disturbSecondQuality: true,
            TransitionScopeStatus.ExactAffine);
        var differing = NotNull(new CommittedTerrainTransitionAnalyzer(differingEngine)
            .Analyze(Commit(first, second)));
        Equal(TransitionConsensusStatus.Conditional, differing.Consensus.Status);
        Equal(TransitionQualityConsensusStatus.Conditional,
            differing.Consensus.QualityStatus);
        Equal(TransitionTerrainQuality.Unknown, differing.Consensus.ConfirmedQuality);
    }

    private static void TelemetryOwnsItsCollections()
    {
        var fixture = CreateFixture(1);
        var placements = new List<LockedPlacementTransition> { fixture.Transition };
        var result = new UnifiedTerrainTransitionEngine().Analyze(
            new TerrainTransitionRequest(fixture.Transition, [fixture.Frame]));
        var results = new List<TerrainTransitionResult> { result };
        var telemetry = new TerrainTransitionTelemetry(
            placements,
            results,
            new PlacementCandidateConsensusReducer().Reduce(results),
            fixture.Frame);

        placements.Clear();
        results.Clear();
        Equal(1, telemetry.PlacementTransitions.Count);
        Equal(1, telemetry.Results.Count);

        Throws<ArgumentException>(() => new TerrainTransitionTelemetry(
            [fixture.Transition],
            Array.Empty<TerrainTransitionResult>(),
            telemetry.Consensus,
            fixture.Frame));
        Throws<ArgumentException>(() => new TerrainTransitionTelemetry(
            [null!],
            [result],
            telemetry.Consensus,
            fixture.Frame));
        Throws<ArgumentException>(() => new TerrainTransitionTelemetry(
            [fixture.Transition],
            [null!],
            telemetry.Consensus,
            fixture.Frame));
    }

    private static TransitionFixture CreateFixture(int clearCount)
    {
        const int axis = 4;
        const int referenceRow = 4;
        var before = new BoardSnapshot();
        for (var y = 0; y < referenceRow; y++)
        {
            before = FillAllExcept(before, y, axis);
        }

        CoreGridPoint[] placedCells;
        switch (clearCount)
        {
            case 1:
                placedCells =
                [
                    new(4, referenceRow),
                    new(5, referenceRow),
                    new(6, referenceRow),
                    new(5, referenceRow + 1),
                ];
                before = FillAllExcept(before, referenceRow, 4, 5, 6);
                before = before
                    .WithCell(4, referenceRow + 1, CellKind.Garbage)
                    .WithCell(6, referenceRow + 1, CellKind.Garbage);
                break;
            case 2:
                placedCells =
                [
                    new(5, referenceRow),
                    new(5, referenceRow + 1),
                    new(5, referenceRow + 2),
                    new(6, referenceRow + 1),
                ];
                before = FillAllExcept(before, referenceRow, 5);
                before = FillAllExcept(before, referenceRow + 1, 5, 6);
                before = before.WithCell(
                    4,
                    referenceRow + 2,
                    CellKind.Garbage);
                break;
            case 3:
                placedCells =
                [
                    new(axis, referenceRow),
                    new(axis, referenceRow + 1),
                    new(axis, referenceRow + 2),
                    new(axis + 1, referenceRow + 1),
                ];
                before = FillAllExcept(before, referenceRow, axis);
                before = FillAllExcept(before, referenceRow + 1, axis, axis + 1);
                before = FillAllExcept(before, referenceRow + 2, axis);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(clearCount));
        }

        var simulation = new LockedPlacementSimulator().Simulate(
            before,
            CellKind.T,
            placedCells);
        True(simulation.IsValid);
        var after = NotNull(simulation.AfterBoard);
        var clearedRows = Enumerable.Range(referenceRow, clearCount).ToArray();
        SequenceEqual(clearedRows, simulation.ClearedRows);
        return new TransitionFixture(
            new LockedPlacementTransition(
                before,
                after,
                CellKind.T,
                placedCells,
                clearedRows,
                CreateQualifiedEvidence(
                    before,
                    placedCells,
                    requireUpgradeKick: clearCount == 2)),
            new ParityFrame(axis, referenceRow));
    }

    private static SpinEvidence? CreateQualifiedEvidence(
        BoardSnapshot before,
        IReadOnlyCollection<CoreGridPoint> cells,
        bool requireUpgradeKick = false)
    {
        True(TetrominoGeometry.TryResolveTPose(
            cells,
            EvidenceConfidence.GeometryDerived,
            out var resolved));
        var pose = NotNull(resolved);
        var incomingEdges = new FinalRotationEdgeResolver().FindIncomingEdges(
            before,
            pose,
            MovementRuleProfile.TetrioSrsPlus);
        var edge = requireUpgradeKick
            ? incomingEdges.FirstOrDefault(candidate =>
                candidate.KickEvidence.DirectExcludedIndex == 3 &&
                SpinRuleProfile.TetrioAllMiniPlus.UpgradeRules.Any(rule =>
                    rule.Matches(candidate.KickEvidence)))
            : incomingEdges.FirstOrDefault();
        if (edge is null)
        {
            return null;
        }

        return CreateQualifiedEvidence(pose, edge.KickEvidence);
    }

    private static SpinEvidence CreateQualifiedEvidence(
        PlacementPoseEvidence pose,
        RotationKickEvidence kick)
    {
        var origin = new CoreGridPoint(pose.OriginX, pose.OriginY);
        return new SpinEvidence
        {
            LastSuccessfulActionWasRotation = true,
            FinalRotationQuarterTurns = (int)pose.Rotation,
            FinalOrigin = origin,
            FromRotationQuarterTurns = (int)kick.From,
            RotationEndOrigin = origin,
            KickIndex = kick.OverallAttemptIndex,
            RotationKickOffset = kick.Offset,
            DirectExcludedKickIndex = kick.DirectExcludedIndex,
            MovementRuleProfileId = kick.MovementProfileId,
            FinalRotationKick = kick,
        };
    }

    private static BoardSnapshot FillAllExcept(
        BoardSnapshot source,
        int row,
        params int[] emptyColumns)
    {
        var result = source;
        var empty = emptyColumns.ToHashSet();
        for (var x = 0; x < result.Width; x++)
        {
            if (!empty.Contains(x))
            {
                result = result.WithCell(x, row, CellKind.Garbage);
            }
        }

        return result;
    }

    private static BoardCommitResult Commit(
        params LockedPlacementTransition[] placements) => Commit(
            placements,
            board: placements.FirstOrDefault()?.AfterBoard);

    private static BoardCommitResult Commit(
        IReadOnlyList<LockedPlacementTransition> placements,
        BoardCommitOutcome outcome = BoardCommitOutcome.AcceptedLegalRecovery,
        bool isCommitted = true,
        BoardSnapshot? board = null,
        IReadOnlyList<int>? clearedRows = null)
    {
        board ??= placements.FirstOrDefault()?.AfterBoard;
        clearedRows ??= placements.FirstOrDefault()?.ClearedRows ?? Array.Empty<int>();
        return new BoardCommitResult(
            outcome,
            isCommitted,
            board,
            clearedRows,
            1,
            "test")
        {
            PlacementTransitions = placements,
        };
    }

    private static LockedPlacementTransition Copy(LockedPlacementTransition source) =>
        new(
            source.BeforeBoard,
            source.AfterBoard,
            source.Piece,
            source.PlacedCells,
            source.ClearedRows,
            source.SpinEvidence);

    private static LockedPlacementTransition WithPiece(
        LockedPlacementTransition source,
        CellKind piece) =>
        new(
            source.BeforeBoard,
            source.AfterBoard,
            piece,
            source.PlacedCells,
            source.ClearedRows,
            source.SpinEvidence);

    private sealed class RecordingEngine(IUnifiedTerrainTransitionEngine inner)
        : IUnifiedTerrainTransitionEngine
    {
        public List<TerrainTransitionRequest> Requests { get; } = [];

        public TerrainTransitionResult Analyze(TerrainTransitionRequest request)
        {
            Requests.Add(request);
            return inner.Analyze(request);
        }
    }

    private sealed class RecordingReducer(IPlacementCandidateConsensusReducer inner)
        : IPlacementCandidateConsensusReducer
    {
        public int Calls { get; private set; }

        public IReadOnlyList<TerrainTransitionResult>? LastResults { get; private set; }

        public TransitionConsensus Reduce(IReadOnlyList<TerrainTransitionResult> results)
        {
            Calls++;
            LastResults = results;
            return inner.Reduce(results);
        }
    }

    private sealed class RecordingReachability(IReachableLockEnumerator inner)
        : IReachableLockEnumerator
    {
        public int Calls { get; private set; }

        public ReachabilityEnumeration Enumerate(
            BoardSnapshot board,
            CellKind piece,
            MovementRuleProfile movementRules,
            CancellationToken cancellationToken = default)
        {
            Calls++;
            return inner.Enumerate(board, piece, movementRules, cancellationToken);
        }
    }

    private sealed class FixedReachability(ReachabilityEnumeration result)
        : IReachableLockEnumerator
    {
        public ReachabilityEnumeration Enumerate(
            BoardSnapshot board,
            CellKind piece,
            MovementRuleProfile movementRules,
            CancellationToken cancellationToken = default) =>
            result;
    }

    private sealed class CandidateFrameEngine(
        LockedPlacementTransition first,
        ParityFrame firstFrame,
        ParityFrame secondFrame,
        bool disturbSecondQuality,
        TransitionScopeStatus scopeStatus)
        : IUnifiedTerrainTransitionEngine
    {
        private readonly IUnifiedTerrainTransitionEngine _inner =
            new UnifiedTerrainTransitionEngine();

        public TerrainTransitionResult Analyze(TerrainTransitionRequest request)
        {
            var source = _inner.Analyze(new TerrainTransitionRequest(
                request.Placement,
                Array.Empty<ParityFrame>(),
                request.ExpectedAxisColumn));
            var isFirst = ReferenceEquals(request.Placement, first);
            var parity = source.CanonicalPostParity;
            if (!isFirst && disturbSecondQuality && parity is not null)
            {
                parity = parity with
                {
                    Left = parity.Left with { Difference = 2, Residue = 2 },
                    Right = parity.Right with { Difference = 2, Residue = 2 },
                };
            }

            return new TerrainTransitionResult(
                source.ActualClearCount,
                source.DisplayKind,
                isFirst ? firstFrame : secondFrame,
                source.SourceParity,
                parity,
                source.PlacedPieceContribution,
                source.EventTransform,
                source.EventProjection,
                source.EventClass,
                source.Targets,
                source.ActualClearedRows,
                scopeStatus,
                source.Diagnostic,
                source.SpinEvidence);
        }
    }

    private sealed record TransitionFixture(
        LockedPlacementTransition Transition,
        ParityFrame Frame)
    {
        public int Axis => Frame.AxisColumn;

        public int ReferenceRow => Frame.ReferenceRow;
    }

    private static void True(bool value)
    {
        if (!value)
        {
            throw new InvalidOperationException("Expected true.");
        }
    }

    private static void Null(object? value)
    {
        if (value is not null)
        {
            throw new InvalidOperationException($"Expected null; actual {value}.");
        }
    }

    private static T NotNull<T>(T? value)
        where T : class => value ?? throw new InvalidOperationException("Expected non-null.");

    private static void Same(object expected, object actual)
    {
        if (!ReferenceEquals(expected, actual))
        {
            throw new InvalidOperationException("Expected the same instance.");
        }
    }

    private static void Equal<T>(T expected, T actual)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException($"Expected {expected}; actual {actual}.");
        }
    }

    private static void SequenceEqual<T>(IEnumerable<T> expected, IEnumerable<T> actual)
    {
        if (!expected.SequenceEqual(actual))
        {
            throw new InvalidOperationException(
                $"Expected [{string.Join(',', expected)}]; actual [{string.Join(',', actual)}].");
        }
    }

    private static void Throws<TException>(Action action)
        where TException : Exception
    {
        try
        {
            action();
        }
        catch (TException)
        {
            return;
        }

        throw new InvalidOperationException($"Expected {typeof(TException).Name}.");
    }
}
