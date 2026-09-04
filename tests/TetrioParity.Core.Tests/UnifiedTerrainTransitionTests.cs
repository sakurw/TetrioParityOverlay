using System.Text.Json;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;

internal static class UnifiedTerrainTransitionTests
{
    private static readonly string[] ResidueSymbols = ["α", "β", "γ", "δ"];

    internal static void Register(TestSuite suite)
    {
        suite.Run(
            "unified Fumen fixture schema covers every state and projected map",
            FixtureSchemaAndProjectedMaps);
        suite.Run(
            "locked placement simulator reproduces all eight decoded Fumen examples",
            SimulatorReproducesActualExamples);
        suite.Run(
            "unified engine reproduces all eight actual Fumen class goldens",
            EngineReproducesActualExamples);
        suite.Run(
            "spin evidence remains metadata and never selects the parity formula",
            SpinEvidenceDoesNotSelectFormula);
        suite.Run(
            "one-line and three-line clears use the same odd parity operator",
            LineClearOperatorUsesOnlyClearCountParity);
        suite.Run(
            "independent T-spin triple fixture matches raw direct recount",
            IndependentTstFixtureMatchesRawRecount);
        suite.Run(
            "known axis resolves floor-level fixed well without overriding contradictions",
            KnownAxisResolvesFloorLevelFixedWell);
        suite.Run(
            "three thousand generated fixed-well transitions match raw direct recount",
            GeneratedFixedWellTransitionsMatchRawRecount);
        suite.Run(
            "unified engine fails closed for every unsafe transition scope",
            EngineFailsClosedForUnsafeScopes);
        suite.Run(
            "target frames remain ordered and compose rebase after event",
            TargetFramesRemainOrderedAndComposeCorrectly);
        suite.Run(
            "transition consensus distinguishes raw group conditional and unknown",
            ConsensusDistinguishesAllCertaintyLevels);
    }

    private static void FixtureSchemaAndProjectedMaps()
    {
        using var document = LoadFumenExamples();
        var root = document.RootElement;
        Assert.Equal(1, root.GetProperty("schemaVersion").GetInt32());
        Assert.Equal(10, root.GetProperty("theoryScope").GetProperty("boardWidth").GetInt32());

        var commonFrame = root.GetProperty("commonFrame");
        Assert.Equal(4, commonFrame.GetProperty("axisColumnZeroBased").GetInt32());
        Assert.Equal(5, commonFrame.GetProperty("axisColumnOneBased").GetInt32());
        Assert.Equal(4, commonFrame.GetProperty("referenceRowZeroBased").GetInt32());
        Assert.Equal(5, commonFrame.GetProperty("referenceRowOneBased").GetInt32());

        var states = root.GetProperty("states");
        Assert.Equal(16, states.GetArrayLength());
        var seen = new HashSet<PtVector>();
        foreach (var state in states.EnumerateArray())
        {
            var residues = new PtVector(
                state.GetProperty("evenResidue").GetInt32(),
                state.GetProperty("oddResidue").GetInt32());
            Assert.True(seen.Add(residues));
            Assert.Equal(StateName(residues), state.GetProperty("name").GetString()!);

            var raw = ReadVector(state.GetProperty("rawParity"));
            Assert.Equal(residues, PtAlgebra.ReduceModulo4(raw));
            var projection = PttProjection.Project(raw);
            Assert.Equal(projection.Q, state.GetProperty("q").GetInt32());
            Assert.Equal(projection.StateName, state.GetProperty("projectedState").GetString()!);
        }

        var expectedClasses = Enum.GetValues<ProjectedTransitionClass>();
        var mappings = root.GetProperty("fullMappingExamples");
        Assert.Equal(expectedClasses.Length, mappings.GetArrayLength());
        var seenClasses = new HashSet<ProjectedTransitionClass>();
        foreach (var entry in mappings.EnumerateArray())
        {
            var transitionClass = Enum.Parse<ProjectedTransitionClass>(
                entry.GetProperty("class").GetString()!);
            Assert.True(seenClasses.Add(transitionClass));
            var rowFlip = entry.GetProperty("r").GetInt32() == 1;
            var sigma = entry.GetProperty("sigma").GetInt32();
            var transform = new ProjectedTransform(rowFlip ? -1 : 1, sigma);
            Assert.Equal(transitionClass, ProjectedTransitionClassifier.Classify(transform));

            var classMappings = entry.GetProperty("mappings");
            Assert.Equal(4, classMappings.GetArrayLength());
            var seenInputs = new HashSet<int>();
            foreach (var mapping in classMappings.EnumerateArray())
            {
                var q0 = mapping.GetProperty("q0").GetInt32();
                var q1 = mapping.GetProperty("q1").GetInt32();
                Assert.True(seenInputs.Add(q0));
                var actual = PttProjection.Apply(transform, new ProjectedParity(q0));
                Assert.Equal(q1, actual.Q);
                Assert.Equal(
                    new ProjectedParity(q0).StateName,
                    mapping.GetProperty("beforeProjectedState").GetString()!);
                Assert.Equal(
                    actual.StateName,
                    mapping.GetProperty("afterProjectedState").GetString()!);
                Assert.Equal(
                    q0,
                    PttProjection.Project(ReadVector(
                        mapping.GetProperty("p0Representative"))).Q);
                Assert.Equal(
                    q1,
                    PttProjection.Project(ReadVector(
                        mapping.GetProperty("p1Representative"))).Q);
            }

            Assert.Equal(4, seenInputs.Count);
        }

        Assert.Equal(expectedClasses.Length, seenClasses.Count);
    }

    private static void SimulatorReproducesActualExamples()
    {
        var simulator = new LockedPlacementSimulator();
        foreach (var fixture in LoadActualFixtures())
        {
            var simulation = simulator.Simulate(
                fixture.BeforeBoard,
                CellKind.T,
                fixture.PlacedCells);
            Assert.True(simulation.IsValid);
            Assert.Null(simulation.Diagnostic);
            AssertSequenceEqual(fixture.ClearedRows, simulation.ClearedRows, fixture.Class);
            AssertBoardEqual(
                fixture.AfterBoard,
                Require(simulation.AfterBoard, fixture.Class + " after board"),
                fixture.Class);

            var p0 = AnalyzeRaw(fixture.BeforeBoard, fixture.Frame);
            var p1 = AnalyzeRaw(fixture.AfterBoard, fixture.Frame);
            var contribution = AnalyzePlacedCells(fixture.PlacedCells, fixture.Frame);
            Assert.Equal(fixture.P0, p0);
            Assert.Equal(fixture.P1, p1);
            Assert.Equal(fixture.PlacedContribution, contribution);

            var expectedTransform = CreateLineClearTransform(
                fixture.ClearCount,
                contribution);
            Assert.Equal(fixture.EventTransform, expectedTransform);
            Assert.Equal(fixture.P1, PtAlgebra.Apply(expectedTransform, fixture.P0));
            var projection = PttProjection.Project(expectedTransform);
            Assert.Equal(fixture.Q0, PttProjection.Project(fixture.P0).Q);
            Assert.Equal(fixture.Q1, PttProjection.Project(fixture.P1).Q);
            Assert.Equal(fixture.Q1, PttProjection.Apply(
                projection,
                new ProjectedParity(fixture.Q0)).Q);
            Assert.Equal(fixture.Sigma, projection.Offset);
            Assert.Equal(fixture.ProjectedClass, ProjectedTransitionClassifier.Classify(projection));
        }
    }

    private static void EngineReproducesActualExamples()
    {
        var engine = new UnifiedTerrainTransitionEngine();
        foreach (var fixture in LoadActualFixtures())
        {
            var evidence = new SpinEvidence
            {
                LastSuccessfulActionWasRotation = true,
                FinalRotationQuarterTurns = fixture.ClearCount,
                KickIndex = fixture.Class == "F3" ? 2 : 0,
                IsMini = fixture.Class == "F0",
            };
            var result = engine.Analyze(CreateRequest(
                fixture.BeforeBoard,
                fixture.AfterBoard,
                fixture.PlacedCells,
                fixture.ClearedRows.Reverse().ToArray(),
                [fixture.Frame],
                evidence));

            Assert.Equal(TransitionScopeStatus.ExactAffine, result.ScopeStatus);
            Assert.Null(result.Diagnostic);
            Assert.Equal(fixture.ClearCount, result.ActualClearCount);
            Assert.Equal(DisplayKind(fixture.ClearCount), result.DisplayKind);
            AssertSequenceEqual(fixture.ClearedRows, result.ActualClearedRows, fixture.Class);
            Assert.Equal(fixture.Frame, RequireValue(result.EventFrame, fixture.Class + " frame"));
            Assert.Equal(fixture.P0, ToRaw(Require(result.SourceParity, fixture.Class + " source")));
            Assert.Equal(fixture.P1, ToRaw(Require(
                result.CanonicalPostParity,
                fixture.Class + " canonical post")));
            Assert.Equal(fixture.PlacedContribution, RequireValue(
                result.PlacedPieceContribution,
                fixture.Class + " contribution"));
            Assert.Equal(fixture.EventTransform, RequireValue(
                result.EventTransform,
                fixture.Class + " event transform"));
            var projection = RequireValue(
                result.EventProjection,
                fixture.Class + " event projection");
            Assert.Equal(fixture.Sigma, projection.Offset);
            Assert.Equal(fixture.RowFlip == 1 ? -1 : 1, projection.Sign);
            Assert.Equal(fixture.ProjectedClass, RequireValue(
                result.EventClass,
                fixture.Class + " event class"));
            Assert.Equal(evidence, result.SpinEvidence!);

            Assert.Equal(1, result.Targets.Count);
            var target = result.Targets[0];
            Assert.Equal(fixture.Frame, target.TargetFrame);
            Assert.Equal(TransitionScopeStatus.ExactAffine, target.ScopeStatus);
            Assert.Equal(fixture.P1, ToRaw(Require(
                target.TargetParity,
                fixture.Class + " target parity")));
            Assert.Equal(PtAlgebra.Identity, RequireValue(
                target.RebaseTransform,
                fixture.Class + " identity rebase"));
            Assert.Equal(fixture.EventTransform, RequireValue(
                target.TotalTransform,
                fixture.Class + " total transform"));
            Assert.Equal(fixture.ProjectedClass, RequireValue(
                target.TransitionClass,
                fixture.Class + " target class"));
        }
    }

    private static void SpinEvidenceDoesNotSelectFormula()
    {
        var fixture = LoadActualFixtures().First(candidate => candidate.Class == "F0");
        var engine = new UnifiedTerrainTransitionEngine();
        var baseline = engine.Analyze(CreateRequest(
            fixture.BeforeBoard,
            fixture.AfterBoard,
            fixture.PlacedCells,
            fixture.ClearedRows,
            [fixture.Frame]));
        SpinEvidence[] evidenceVariants =
        [
            new()
            {
                LastSuccessfulActionWasRotation = false,
                FinalRotationQuarterTurns = 0,
                KickIndex = null,
                IsMini = true,
            },
            new()
            {
                LastSuccessfulActionWasRotation = true,
                FinalRotationQuarterTurns = 3,
                KickIndex = 4,
                IsMini = false,
            },
        ];

        foreach (var evidence in evidenceVariants)
        {
            var result = engine.Analyze(CreateRequest(
                fixture.BeforeBoard,
                fixture.AfterBoard,
                fixture.PlacedCells,
                fixture.ClearedRows,
                [fixture.Frame],
                evidence));
            Assert.Equal(baseline.ScopeStatus, result.ScopeStatus);
            Assert.Equal(baseline.ActualClearCount, result.ActualClearCount);
            Assert.Equal(baseline.DisplayKind, result.DisplayKind);
            Assert.Equal(baseline.EventTransform!.Value, result.EventTransform!.Value);
            Assert.Equal(baseline.EventProjection!.Value, result.EventProjection!.Value);
            Assert.Equal(baseline.EventClass!.Value, result.EventClass!.Value);
            Assert.Equal(evidence, result.SpinEvidence!);
        }
    }

    private static void LineClearOperatorUsesOnlyClearCountParity()
    {
        var calculator = new LineClearParityOperator();
        var contribution = new PtVector(-3, 2);
        var odd = new PtTransform(
            new PtVector(3, -1),
            V4Element.RowFlip);
        var even = new PtTransform(
            contribution,
            V4Element.Identity);

        Assert.Equal(odd, calculator.CreateTransform(1, contribution));
        Assert.Equal(even, calculator.CreateTransform(2, contribution));
        Assert.Equal(odd, calculator.CreateTransform(3, contribution));
        Assert.Equal(even, calculator.CreateTransform(0, contribution));
    }

    private static void IndependentTstFixtureMatchesRawRecount()
    {
        var fixture = CreateIndependentTstFixture();
        var simulator = new LockedPlacementSimulator();
        var simulation = simulator.Simulate(
            fixture.BeforeBoard,
            CellKind.T,
            fixture.PlacedCells);
        Assert.True(simulation.IsValid);
        AssertSequenceEqual(fixture.ClearedRows, simulation.ClearedRows, "TST");
        AssertBoardEqual(
            fixture.AfterBoard,
            Require(simulation.AfterBoard, "TST after board"),
            "TST");

        var well = new FixedWellValidator().Validate(
            fixture.BeforeBoard,
            fixture.Frame.ReferenceRow);
        Assert.Equal(TransitionScopeStatus.ExactAffine, well.ScopeStatus);
        Assert.Equal(fixture.Frame.AxisColumn, well.AxisColumn ?? -1);

        var analyzer = new TetrioParity.Core.Analysis.CheckerboardParityAnalyzer();
        var placedCalculator = new PlacedCellParityCalculator();
        var lineOperator = new LineClearParityOperator();
        var p0 = analyzer.AnalyzeRaw(fixture.BeforeBoard, fixture.Frame);
        var p1 = analyzer.AnalyzeRaw(fixture.AfterBoard, fixture.Frame);
        var contribution = placedCalculator.Calculate(
            fixture.BeforeBoard,
            fixture.Frame,
            fixture.PlacedCells);
        var transform = lineOperator.CreateTransform(3, contribution);

        Assert.Equal(new PtVector(0, 2), p0);
        Assert.Equal(new PtVector(0, -1), contribution);
        Assert.Equal(
            new PtTransform(new PtVector(0, 2), V4Element.RowFlip),
            transform);
        Assert.Equal(PtVector.Zero, p1);
        Assert.Equal(p1, PtAlgebra.Apply(transform, p0));
        Assert.Equal(ProjectedTransitionClass.F2, ProjectedTransitionClassifier.Classify(
            PttProjection.Project(transform)));

        var evidence = new SpinEvidence
        {
            LastSuccessfulActionWasRotation = true,
            FinalRotationQuarterTurns = 1,
            KickIndex = 3,
            IsMini = false,
        };
        var result = new UnifiedTerrainTransitionEngine().Analyze(CreateRequest(
            fixture.BeforeBoard,
            fixture.AfterBoard,
            fixture.PlacedCells,
            fixture.ClearedRows,
            [fixture.Frame],
            evidence));
        Assert.Equal(TransitionScopeStatus.ExactAffine, result.ScopeStatus);
        Assert.Equal(3, result.ActualClearCount);
        Assert.Equal(SpinClearDisplayKind.Triple, result.DisplayKind);
        Assert.Equal(transform, RequireValue(result.EventTransform, "TST transform"));
        Assert.Equal(ProjectedTransitionClass.F2, RequireValue(
            result.EventClass,
            "TST class"));
        Assert.Equal(evidence, result.SpinEvidence!);
    }

    private static void KnownAxisResolvesFloorLevelFixedWell()
    {
        var validator = new FixedWellValidator();
        var empty = new BoardSnapshot();
        Assert.Equal(
            TransitionScopeStatus.Ambiguous,
            validator.Validate(empty, referenceRow: 0).ScopeStatus);
        var resolved = validator.Validate(empty, referenceRow: 0, expectedAxisColumn: 4);
        Assert.Equal(TransitionScopeStatus.ExactAffine, resolved.ScopeStatus);
        Assert.Equal(4, resolved.AxisColumn ?? -1);

        var contradictory = BoardSnapshot.FromBottomRows("##########");
        Assert.Equal(
            TransitionScopeStatus.OutOfScope,
            validator.Validate(
                contradictory,
                referenceRow: 1,
                expectedAxisColumn: 4).ScopeStatus);
    }

    private static void GeneratedFixedWellTransitionsMatchRawRecount()
    {
        const int caseCount = 3_000;
        var random = new Random(0x5EED_2026);
        int[] referenceRows = [1, 4, 9, 15, 24];
        string[] rotations = ["spawn", "right", "reverse", "left"];
        var simulator = new LockedPlacementSimulator();
        var wellValidator = new FixedWellValidator();
        var analyzer = new TetrioParity.Core.Analysis.CheckerboardParityAnalyzer();
        var placedCalculator = new PlacedCellParityCalculator();
        var lineOperator = new LineClearParityOperator();
        var engine = new UnifiedTerrainTransitionEngine();
        var axesCovered = new HashSet<int>();
        var referencesCovered = new HashSet<int>();
        var rotationsCovered = new HashSet<string>(StringComparer.Ordinal);
        var clearCounts = new HashSet<int>();
        var executed = 0;

        for (var axis = 0; axis < BoardSnapshot.StandardWidth; axis++)
        {
            foreach (var referenceRow in referenceRows)
            {
                for (var rotationIndex = 0; rotationIndex < rotations.Length; rotationIndex++)
                {
                    var rotation = rotations[rotationIndex];
                    var maximumClearCount = rotation is "right" or "left" ? 3 : 2;
                    for (var clearCount = 1; clearCount <= maximumClearCount; clearCount++)
                    {
                        for (var variant = 0; variant < 6; variant++)
                        {
                            var generated = CreateGeneratedFixedWellFixture(
                                axis,
                                referenceRow,
                                rotation,
                                rotationIndex,
                                clearCount,
                                variant,
                                random);
                            var caseIndex = executed;
                            var before = generated.BeforeBoard;
                            var simulation = simulator.Simulate(
                                before,
                                CellKind.T,
                                generated.PlacedCells);
                            if (!simulation.IsValid)
                            {
                                throw new InvalidOperationException(
                                    $"Generated case {caseIndex} was not a valid locked " +
                                    $"{rotation} T placement: {simulation.Diagnostic}");
                            }

                            Assert.True(IsLocked(before, generated.PlacedCells));
                            Assert.True(HasThreeOccupiedCorners(
                                before,
                                generated.Center));
                            AssertSequenceEqual(
                                generated.ClearedRows,
                                simulation.ClearedRows,
                                $"generated case {caseIndex}");
                            var well = wellValidator.Validate(
                                before,
                                generated.Frame.ReferenceRow);
                            Assert.Equal(
                                TransitionScopeStatus.ExactAffine,
                                well.ScopeStatus);
                            Assert.Equal(generated.Frame.AxisColumn, well.AxisColumn ?? -1);

                            var after = Require(
                                simulation.AfterBoard,
                                $"generated case {caseIndex} after");
                            var p0 = analyzer.AnalyzeRaw(before, generated.Frame);
                            var contribution = placedCalculator.Calculate(
                                before,
                                generated.Frame,
                                generated.PlacedCells);
                            var transform = lineOperator.CreateTransform(
                                simulation.ClearedRows.Count,
                                contribution);
                            var predicted = PtAlgebra.Apply(transform, p0);
                            var recounted = analyzer.AnalyzeRaw(after, generated.Frame);
                            Assert.Equal(recounted, predicted);

                            var evidence = new SpinEvidence
                            {
                                LastSuccessfulActionWasRotation = true,
                                FinalRotationQuarterTurns = rotationIndex,
                                KickIndex = variant % 5,
                                IsMini = false,
                            };
                            var result = engine.Analyze(CreateRequest(
                                before,
                                after,
                                generated.PlacedCells,
                                caseIndex % 2 == 0
                                    ? simulation.ClearedRows.Reverse().ToArray()
                                    : simulation.ClearedRows,
                                [generated.Frame],
                                evidence));
                            if (result.ScopeStatus != TransitionScopeStatus.ExactAffine)
                            {
                                throw new InvalidOperationException(
                                    $"Generated case {caseIndex} " +
                                    $"axis={axis}, reference={referenceRow}, " +
                                    $"rotation={rotation}, L={clearCount} was " +
                                    $"{result.ScopeStatus}: {result.Diagnostic}");
                            }

                            Assert.Equal(
                                simulation.ClearedRows.Count,
                                result.ActualClearCount);
                            Assert.Equal(transform, RequireValue(
                                result.EventTransform,
                                $"generated case {caseIndex} transform"));
                            Assert.Equal(recounted, ToRaw(Require(
                                result.CanonicalPostParity,
                                $"generated case {caseIndex} post")));
                            Assert.Equal(1, result.Targets.Count);
                            Assert.Equal(
                                TransitionScopeStatus.ExactAffine,
                                result.Targets[0].ScopeStatus);
                            Assert.Equal(recounted, ToRaw(Require(
                                result.Targets[0].TargetParity,
                                $"generated case {caseIndex} target")));
                            Assert.Equal(evidence, result.SpinEvidence!);

                            axesCovered.Add(axis);
                            referencesCovered.Add(referenceRow);
                            rotationsCovered.Add(rotation);
                            clearCounts.Add(simulation.ClearedRows.Count);
                            executed++;
                        }
                    }
                }
            }
        }

        Assert.Equal(caseCount, executed);
        Assert.True(axesCovered.SetEquals(Enumerable.Range(0, 10)));
        Assert.True(referencesCovered.SetEquals(referenceRows));
        Assert.True(rotationsCovered.SetEquals(rotations));
        Assert.True(clearCounts.SetEquals([1, 2, 3]));
    }

    private static void EngineFailsClosedForUnsafeScopes()
    {
        var engine = new UnifiedTerrainTransitionEngine();
        var baseFixture = LoadActualFixtures().First(fixture => fixture.Class == "R0");

        var nonContiguous = CreateNonContiguousClearFixture();
        var nonContiguousSimulation = new LockedPlacementSimulator().Simulate(
            nonContiguous.BeforeBoard,
            CellKind.T,
            nonContiguous.PlacedCells);
        var nonContiguousAfter = Require(
            nonContiguousSimulation.AfterBoard,
            "non-contiguous after");
        var directOnly = engine.Analyze(CreateRequest(
            nonContiguous.BeforeBoard,
            nonContiguousAfter,
            nonContiguous.PlacedCells,
            nonContiguousSimulation.ClearedRows,
            [nonContiguous.Frame]));
        Assert.Equal(TransitionScopeStatus.DirectRecountOnly, directOnly.ScopeStatus);
        Assert.Equal(2, directOnly.ActualClearCount);
        Assert.Null(directOnly.EventTransform);
        Assert.Equal(1, directOnly.Targets.Count);
        Assert.Equal(
            TransitionScopeStatus.DirectRecountOnly,
            directOnly.Targets[0].ScopeStatus);
        Assert.True(directOnly.Targets[0].TargetParity is not null);
        Assert.Null(directOnly.Targets[0].TotalTransform);

        var directOnlyWithInvalidTarget = engine.Analyze(CreateRequest(
            nonContiguous.BeforeBoard,
            nonContiguousAfter,
            nonContiguous.PlacedCells,
            nonContiguousSimulation.ClearedRows,
            [
                nonContiguous.Frame,
                new ParityFrame(
                    nonContiguous.Frame.AxisColumn,
                    BoardSnapshot.StandardHeight),
            ]));
        Assert.Equal(
            TransitionScopeStatus.Invalid,
            directOnlyWithInvalidTarget.ScopeStatus);
        Assert.Equal(2, directOnlyWithInvalidTarget.Targets.Count);
        Assert.Equal(
            TransitionScopeStatus.DirectRecountOnly,
            directOnlyWithInvalidTarget.Targets[0].ScopeStatus);
        Assert.True(directOnlyWithInvalidTarget.Targets[0].TargetParity is not null);
        Assert.Equal(
            TransitionScopeStatus.Invalid,
            directOnlyWithInvalidTarget.Targets[1].ScopeStatus);
        Assert.Null(directOnlyWithInvalidTarget.Targets[1].TargetParity);
        Assert.Null(directOnlyWithInvalidTarget.EventTransform);

        var mismatchedHole = baseFixture.BeforeBoard.WithCell(0, 0, CellKind.Empty);
        var mismatchedHoleRequest = CreateSimulatedRequest(
            mismatchedHole,
            baseFixture.PlacedCells,
            [baseFixture.Frame]);
        var outOfScope = engine.Analyze(mismatchedHoleRequest);
        Assert.Equal(TransitionScopeStatus.OutOfScope, outOfScope.ScopeStatus);
        Assert.Null(outOfScope.EventTransform);

        var multipleAxes = baseFixture.BeforeBoard;
        for (var y = 0; y < baseFixture.Frame.ReferenceRow; y++)
        {
            multipleAxes = multipleAxes.WithCell(0, y, CellKind.Empty);
        }

        var ambiguous = engine.Analyze(CreateSimulatedRequest(
            multipleAxes,
            baseFixture.PlacedCells,
            [baseFixture.Frame]));
        Assert.Equal(TransitionScopeStatus.Ambiguous, ambiguous.ScopeStatus);
        Assert.Null(ambiguous.EventTransform);

        var incorrectAfter = baseFixture.AfterBoard.WithCell(9, 20, CellKind.Garbage);
        var invalid = engine.Analyze(CreateRequest(
            baseFixture.BeforeBoard,
            incorrectAfter,
            baseFixture.PlacedCells,
            baseFixture.ClearedRows,
            [baseFixture.Frame]));
        Assert.Equal(TransitionScopeStatus.Invalid, invalid.ScopeStatus);
        Assert.Null(invalid.EventTransform);

        var differentAxis = engine.Analyze(CreateRequest(
            baseFixture.BeforeBoard,
            baseFixture.AfterBoard,
            baseFixture.PlacedCells,
            baseFixture.ClearedRows,
            [new ParityFrame(baseFixture.Frame.AxisColumn + 1, baseFixture.Frame.ReferenceRow)]));
        Assert.Equal(TransitionScopeStatus.OutOfScope, differentAxis.ScopeStatus);
        Assert.True(differentAxis.EventTransform is not null);
        Assert.Equal(1, differentAxis.Targets.Count);
        Assert.Equal(TransitionScopeStatus.OutOfScope, differentAxis.Targets[0].ScopeStatus);
        Assert.Null(differentAxis.Targets[0].TotalTransform);

        var duplicateRows = engine.Analyze(CreateRequest(
            baseFixture.BeforeBoard,
            baseFixture.AfterBoard,
            baseFixture.PlacedCells,
            [baseFixture.ClearedRows[0], baseFixture.ClearedRows[0]],
            [baseFixture.Frame]));
        Assert.Equal(TransitionScopeStatus.Invalid, duplicateRows.ScopeStatus);
        Assert.Null(duplicateRows.EventTransform);
    }

    private static void TargetFramesRemainOrderedAndComposeCorrectly()
    {
        var fixture = LoadActualFixtures().First(candidate => candidate.Class == "R0");
        ParityFrame[] targetFrames =
        [
            new(fixture.Frame.AxisColumn, fixture.Frame.ReferenceRow + 2),
            fixture.Frame,
            new(fixture.Frame.AxisColumn, fixture.Frame.ReferenceRow + 1),
        ];
        var result = new UnifiedTerrainTransitionEngine().Analyze(CreateRequest(
            fixture.BeforeBoard,
            fixture.AfterBoard,
            fixture.PlacedCells,
            fixture.ClearedRows,
            targetFrames));
        Assert.Equal(TransitionScopeStatus.ExactAffine, result.ScopeStatus);
        Assert.Equal(targetFrames.Length, result.Targets.Count);
        AssertSequenceEqual(
            targetFrames,
            result.Targets.Select(target => target.TargetFrame).ToArray(),
            "target order");

        var sourceRaw = ToRaw(Require(result.SourceParity, "multi-target source"));
        var eventTransform = RequireValue(result.EventTransform, "multi-target event");
        var witnessedNonCommutativity = false;
        foreach (var target in result.Targets)
        {
            Assert.Equal(TransitionScopeStatus.ExactAffine, target.ScopeStatus);
            var rebase = RequireValue(target.RebaseTransform, "target rebase");
            var total = RequireValue(target.TotalTransform, "target total");
            Assert.Equal(PtAlgebra.Compose(rebase, eventTransform), total);
            Assert.Equal(
                ToRaw(Require(target.TargetParity, "target parity")),
                PtAlgebra.Apply(total, sourceRaw));
            witnessedNonCommutativity |=
                PtAlgebra.Compose(eventTransform, rebase) != total;
        }

        Assert.True(witnessedNonCommutativity);
        var consensus = new TransitionConsensusReducer().Reduce(result);
        Assert.Equal(TransitionConsensusStatus.Conditional, consensus.Status);
    }

    private static void ConsensusDistinguishesAllCertaintyLevels()
    {
        var reducer = new TransitionConsensusReducer();
        var confirmed = reducer.Reduce(CreateConsensusInput(
            CreateExactTarget(4, new PtVector(3, -2)),
            CreateExactTarget(5, new PtVector(3, -2))));
        Assert.Equal(TransitionConsensusStatus.Confirmed, confirmed.Status);
        Assert.Equal(new PtVector(3, -2), RequireValue(
            confirmed.ConfirmedRawState,
            "confirmed raw"));

        var groupConfirmed = reducer.Reduce(CreateConsensusInput(
            CreateExactTarget(4, new PtVector(0, 0)),
            CreateExactTarget(5, new PtVector(0, 1))));
        Assert.Equal(TransitionConsensusStatus.GroupConfirmed, groupConfirmed.Status);
        Assert.Equal(PttGroup.GroupA, RequireValue(
            groupConfirmed.ConfirmedGroup,
            "group confirmed"));
        Assert.Null(groupConfirmed.ConfirmedRawState);

        var conditional = reducer.Reduce(CreateConsensusInput(
            CreateExactTarget(4, new PtVector(0, 0)),
            CreateExactTarget(5, new PtVector(0, 2))));
        Assert.Equal(TransitionConsensusStatus.Conditional, conditional.Status);
        Assert.Null(conditional.ConfirmedGroup);

        var unsafeTarget = new TargetTerrainTransition(
            new ParityFrame(4, 4),
            null,
            null,
            null,
            null,
            null,
            TransitionScopeStatus.OutOfScope,
            "unsafe");
        var unknown = reducer.Reduce(new TerrainTransitionResult(
            1,
            SpinClearDisplayKind.Single,
            null,
            null,
            null,
            null,
            null,
            null,
            null,
            [unsafeTarget],
            [4],
            TransitionScopeStatus.OutOfScope,
            "unsafe"));
        Assert.Equal(TransitionConsensusStatus.Unknown, unknown.Status);
        Assert.Null(unknown.ConfirmedRawState);
        Assert.Null(unknown.ConfirmedProjectedState);
        Assert.Null(unknown.ConfirmedGroup);

        var incompleteExactTarget = new TargetTerrainTransition(
            new ParityFrame(4, 4),
            CreateParityAnalysis(new PtVector(0, 1), 4),
            null,
            null,
            null,
            null,
            TransitionScopeStatus.ExactAffine,
            null);
        var incompleteExact = reducer.Reduce(CreateConsensusInput(
            incompleteExactTarget));
        Assert.Equal(TransitionConsensusStatus.Unknown, incompleteExact.Status);
        Assert.Null(incompleteExact.ConfirmedRawState);
        Assert.Null(incompleteExact.ConfirmedProjectedState);
        Assert.Null(incompleteExact.ConfirmedGroup);
    }

    private static ActualFixture CreateIndependentTstFixture()
    {
        const int axis = 4;
        const int reference = 4;
        var before = new BoardSnapshot();
        for (var y = 0; y < reference; y++)
        {
            before = FillAllExcept(before, y, axis);
        }

        before = FillAllExcept(before, reference, axis);
        before = FillAllExcept(before, reference + 1, axis, axis + 1);
        before = FillAllExcept(before, reference + 2, axis);
        var after = new BoardSnapshot();
        for (var y = 0; y < reference; y++)
        {
            after = FillAllExcept(after, y, axis);
        }

        GridPoint[] cells =
        [
            new(axis, reference),
            new(axis, reference + 1),
            new(axis, reference + 2),
            new(axis + 1, reference + 1),
        ];
        return new ActualFixture(
            "TST-F2",
            ProjectedTransitionClass.F2,
            before,
            after,
            cells,
            [reference, reference + 1, reference + 2],
            new ParityFrame(axis, reference),
            3,
            new PtVector(0, 2),
            PtVector.Zero,
            new PtVector(0, 2),
            1,
            0,
            2,
            0,
            2);
    }

    private static GeneratedTransitionFixture CreateGeneratedFixedWellFixture(
        int axis,
        int referenceRow,
        string rotation,
        int rotationIndex,
        int clearCount,
        int variant,
        Random random)
    {
        var (minimumCenterX, maximumCenterX) = rotation switch
        {
            "spawn" or "reverse" => (1, 8),
            "right" => (0, 8),
            "left" => (1, 9),
            _ => throw new InvalidOperationException(
                $"Unknown generated rotation '{rotation}'."),
        };
        var centerRange = maximumCenterX - minimumCenterX + 1;
        var centerX = minimumCenterX +
            ((axis * 7) + (referenceRow * 3) + rotationIndex + variant) % centerRange;
        var centerY = rotation == "spawn" ? referenceRow : referenceRow + 1;
        var center = new GridPoint(centerX, centerY);
        var placedCells = GetTCells(rotation, center);

        var before = new BoardSnapshot();
        for (var y = 0; y < referenceRow; y++)
        {
            before = FillAllExcept(before, y, axis);
        }

        var clearedRows = Enumerable.Range(referenceRow, clearCount).ToArray();
        foreach (var row in clearedRows)
        {
            var pieceColumns = placedCells
                .Where(cell => cell.Y == row)
                .Select(cell => cell.X)
                .Distinct()
                .ToArray();
            if (pieceColumns.Length == 0)
            {
                throw new InvalidOperationException(
                    $"Generated {rotation} T has no cell on requested clear row {row}.");
            }

            before = FillAllExcept(before, row, pieceColumns);
        }

        before = EnsureThreeOccupiedCorners(
            before,
            center,
            referenceRow,
            placedCells);
        before = AddDeterministicRoofCells(
            before,
            placedCells,
            placedCells.Max(cell => cell.Y) + 1,
            random);
        return new GeneratedTransitionFixture(
            before,
            placedCells,
            new ParityFrame(axis, referenceRow),
            clearedRows,
            rotation,
            center);
    }

    private static BoardSnapshot EnsureThreeOccupiedCorners(
        BoardSnapshot source,
        GridPoint center,
        int referenceRow,
        IReadOnlyList<GridPoint> placedCells)
    {
        var result = source;
        var placed = placedCells.ToHashSet();
        GridPoint[] corners =
        [
            new(center.X - 1, center.Y - 1),
            new(center.X + 1, center.Y - 1),
            new(center.X - 1, center.Y + 1),
            new(center.X + 1, center.Y + 1),
        ];
        var occupied = corners.Count(corner =>
            corner.X < 0 || corner.X >= result.Width ||
            corner.Y < 0 || corner.Y >= result.Height ||
            result.IsOccupied(corner.X, corner.Y));
        foreach (var corner in corners)
        {
            if (occupied >= 3)
            {
                break;
            }

            if (corner.X < 0 || corner.X >= result.Width ||
                corner.Y < referenceRow || corner.Y >= result.Height ||
                placed.Contains(corner) || result.IsOccupied(corner.X, corner.Y))
            {
                continue;
            }

            result = result.WithCell(corner.X, corner.Y, CellKind.Garbage);
            occupied++;
        }

        if (!HasThreeOccupiedCorners(result, center))
        {
            throw new InvalidOperationException(
                $"Could not create three-corner support around ({center.X},{center.Y}).");
        }

        return result;
    }

    private static bool HasThreeOccupiedCorners(
        BoardSnapshot board,
        GridPoint center)
    {
        var occupied = 0;
        foreach (var (dx, dy) in new[] { (-1, -1), (1, -1), (-1, 1), (1, 1) })
        {
            var x = center.X + dx;
            var y = center.Y + dy;
            if (x < 0 || x >= board.Width || y < 0 || y >= board.Height ||
                board.IsOccupied(x, y))
            {
                occupied++;
            }
        }

        return occupied >= 3;
    }

    private static bool IsLocked(
        BoardSnapshot board,
        IReadOnlyList<GridPoint> placedCells) =>
        placedCells.Any(cell =>
            cell.Y == 0 || board.IsOccupied(cell.X, cell.Y - 1));

    private static MinimalTransitionFixture CreateNonContiguousClearFixture()
    {
        const int axis = 4;
        const int reference = 4;
        var before = new BoardSnapshot();
        for (var y = 0; y < reference; y++)
        {
            before = FillAllExcept(before, y, axis);
        }

        before = FillAllExcept(before, reference, axis);
        before = FillAllExcept(before, reference + 2, axis);
        GridPoint[] cells =
        [
            new(axis, reference),
            new(axis, reference + 1),
            new(axis, reference + 2),
            new(axis + 1, reference + 1),
        ];
        return new MinimalTransitionFixture(
            before,
            cells,
            new ParityFrame(axis, reference));
    }

    private static TerrainTransitionRequest CreateSimulatedRequest(
        BoardSnapshot before,
        IReadOnlyList<GridPoint> placedCells,
        IReadOnlyList<ParityFrame> targetFrames)
    {
        var simulation = new LockedPlacementSimulator().Simulate(
            before,
            CellKind.T,
            placedCells);
        if (!simulation.IsValid)
        {
            throw new InvalidOperationException(
                "Test setup produced an invalid placement: " + simulation.Diagnostic);
        }

        return CreateRequest(
            before,
            Require(simulation.AfterBoard, "simulated request after"),
            placedCells,
            simulation.ClearedRows,
            targetFrames);
    }

    private static TerrainTransitionRequest CreateRequest(
        BoardSnapshot before,
        BoardSnapshot after,
        IReadOnlyList<GridPoint> placedCells,
        IReadOnlyList<int> clearedRows,
        IReadOnlyList<ParityFrame> targetFrames,
        SpinEvidence? spinEvidence = null) =>
        new(
            new LockedPlacementTransition(
                before,
                after,
                CellKind.T,
                placedCells,
                clearedRows,
                spinEvidence),
            targetFrames);

    private static TargetTerrainTransition CreateExactTarget(
        int referenceRow,
        PtVector raw)
    {
        var transform = new PtTransform(raw, V4Element.Identity);
        var projection = PttProjection.Project(transform);
        return new TargetTerrainTransition(
            new ParityFrame(4, referenceRow),
            CreateParityAnalysis(raw, referenceRow),
            transform,
            transform,
            projection,
            ProjectedTransitionClassifier.Classify(projection),
            TransitionScopeStatus.ExactAffine,
            null);
    }

    private static TerrainTransitionResult CreateConsensusInput(
        params TargetTerrainTransition[] targets) =>
        new(
            1,
            SpinClearDisplayKind.Single,
            new ParityFrame(4, 4),
            CreateParityAnalysis(PtVector.Zero, 4),
            CreateParityAnalysis(PtVector.Zero, 4),
            PtVector.Zero,
            PtAlgebra.Identity,
            new ProjectedTransform(1, 0),
            ProjectedTransitionClass.R0,
            targets,
            [4],
            TransitionScopeStatus.ExactAffine,
            null);

    private static ParityAnalysis CreateParityAnalysis(
        PtVector raw,
        int referenceRow) =>
        new(
            4,
            0,
            referenceRow,
            CreateSideParity(BoardSide.Left, 4, raw.Even),
            CreateSideParity(BoardSide.Right, 5, raw.Odd));

    private static SideParity CreateSideParity(
        BoardSide side,
        int width,
        int difference)
    {
        var residue = PtAlgebra.Modulo4(difference);
        return new SideParity(
            side,
            width,
            Math.Max(0, difference),
            Math.Max(0, -difference),
            difference,
            residue,
            (ParityType)residue);
    }

    private static PtVector ToRaw(ParityAnalysis parity) => new(
        parity.EvenWidthSide.Difference,
        parity.OddWidthSide.Difference);

    private static SpinClearDisplayKind DisplayKind(int clearCount) => clearCount switch
    {
        1 => SpinClearDisplayKind.Single,
        2 => SpinClearDisplayKind.Double,
        3 => SpinClearDisplayKind.Triple,
        _ => SpinClearDisplayKind.Other,
    };

    private static BoardSnapshot FillAllExcept(
        BoardSnapshot board,
        int row,
        params int[] emptyColumns)
    {
        var empty = emptyColumns.ToHashSet();
        for (var x = 0; x < board.Width; x++)
        {
            if (!empty.Contains(x))
            {
                board = board.WithCell(x, row, CellKind.Garbage);
            }
        }

        return board;
    }

    private static BoardSnapshot AddDeterministicRoofCells(
        BoardSnapshot source,
        IReadOnlyList<GridPoint> placedCells,
        int firstSafeRow,
        Random random)
    {
        var result = source;
        var placed = placedCells.ToHashSet();
        var additions = random.Next(1, 17);
        for (var index = 0; index < additions; index++)
        {
            var x = random.Next(BoardSnapshot.StandardWidth);
            var y = random.Next(firstSafeRow, Math.Min(firstSafeRow + 12, result.Height));
            var point = new GridPoint(x, y);
            if (placed.Contains(point) || result.IsOccupied(x, y))
            {
                continue;
            }

            var occupiedInRow = Enumerable.Range(0, result.Width)
                .Count(column => result.IsOccupied(column, y));
            if (occupiedInRow >= result.Width - 1)
            {
                continue;
            }

            result = result.WithCell(x, y, CellKind.Garbage);
        }

        return result;
    }

    private static IReadOnlyList<ActualFixture> LoadActualFixtures()
    {
        using var document = LoadFumenExamples();
        var fixtures = new List<ActualFixture>();
        foreach (var entry in document.RootElement
                     .GetProperty("actualClassExamples")
                     .EnumerateArray())
        {
            var transitionClass = Enum.Parse<ProjectedTransitionClass>(
                entry.GetProperty("class").GetString()!);
            var axis = entry.GetProperty("axisColumnZeroBased").GetInt32();
            var reference = entry.GetProperty("referenceRowZeroBased").GetInt32();
            var clearCount = entry.GetProperty("clearCount").GetInt32();
            var center = ReadPoint(entry.GetProperty("center"));
            var placedCells = GetTCells(
                entry.GetProperty("rotation").GetString()!,
                center);
            fixtures.Add(new ActualFixture(
                transitionClass.ToString(),
                transitionClass,
                ReadBoard(entry.GetProperty(
                    "preFieldRowsInternalBottomToTopWithGarbageRowFirst")),
                ReadBoard(entry.GetProperty(
                    "postFieldRowsInternalBottomToTopWithGarbageRowFirst")),
                placedCells,
                Enumerable.Range(reference, clearCount).ToArray(),
                new ParityFrame(axis, reference),
                clearCount,
                ReadVector(entry.GetProperty("p0")),
                ReadVector(entry.GetProperty("p1")),
                ReadVector(entry.GetProperty("z")),
                entry.GetProperty("r").GetInt32(),
                entry.GetProperty("j").GetInt32(),
                entry.GetProperty("q0").GetInt32(),
                entry.GetProperty("q1").GetInt32(),
                entry.GetProperty("sigma").GetInt32()));
        }

        Assert.Equal(8, fixtures.Count);
        return fixtures;
    }

    private static BoardSnapshot ReadBoard(JsonElement rows)
    {
        Assert.Equal(24, rows.GetArrayLength());
        var board = new BoardSnapshot();
        for (var rowIndex = 1; rowIndex < rows.GetArrayLength(); rowIndex++)
        {
            var row = rows[rowIndex];
            Assert.Equal(BoardSnapshot.StandardWidth, row.GetArrayLength());
            var y = rowIndex - 1;
            for (var x = 0; x < row.GetArrayLength(); x++)
            {
                var kind = row[x].GetInt32() switch
                {
                    0 => CellKind.Empty,
                    5 => CellKind.T,
                    8 => CellKind.Garbage,
                    var value => throw new InvalidOperationException(
                        $"Unsupported Fumen cell value {value} at ({x},{y})."),
                };
                if (kind != CellKind.Empty)
                {
                    board = board.WithCell(x, y, kind);
                }
            }
        }

        return board;
    }

    private static IReadOnlyList<GridPoint> GetTCells(
        string rotation,
        GridPoint center)
    {
        (int X, int Y)[] offsets = rotation switch
        {
            "spawn" => [(-1, 0), (0, 0), (1, 0), (0, 1)],
            "right" => [(0, 1), (0, 0), (0, -1), (1, 0)],
            "reverse" => [(-1, 0), (0, 0), (1, 0), (0, -1)],
            "left" => [(0, 1), (0, 0), (0, -1), (-1, 0)],
            _ => throw new InvalidOperationException($"Unknown T rotation '{rotation}'."),
        };
        return offsets
            .Select(offset => new GridPoint(center.X + offset.X, center.Y + offset.Y))
            .ToArray();
    }

    private static PtTransform CreateLineClearTransform(
        int clearCount,
        PtVector contribution) =>
        clearCount % 2 == 0
            ? new PtTransform(contribution, V4Element.Identity)
            : new PtTransform(
                new PtVector(-contribution.Even, 1 - contribution.Odd),
                V4Element.RowFlip);

    private static PtVector AnalyzeRaw(BoardSnapshot board, ParityFrame frame)
    {
        var left = 0;
        var right = 0;
        for (var y = frame.ReferenceRow; y < board.Height; y++)
        {
            for (var x = 0; x < board.Width; x++)
            {
                if (x == frame.AxisColumn || !board.IsOccupied(x, y))
                {
                    continue;
                }

                if (x < frame.AxisColumn)
                {
                    left += CheckerboardWeight(x, y, frame, board.Width, true);
                }
                else
                {
                    right += CheckerboardWeight(x, y, frame, board.Width, false);
                }
            }
        }

        return frame.AxisColumn % 2 == 0
            ? new PtVector(left, right)
            : new PtVector(right, left);
    }

    private static PtVector AnalyzePlacedCells(
        IReadOnlyList<GridPoint> cells,
        ParityFrame frame)
    {
        var left = 0;
        var right = 0;
        foreach (var cell in cells)
        {
            if (cell.X == frame.AxisColumn || cell.Y < frame.ReferenceRow)
            {
                continue;
            }

            if (cell.X < frame.AxisColumn)
            {
                left += CheckerboardWeight(
                    cell.X,
                    cell.Y,
                    frame,
                    BoardSnapshot.StandardWidth,
                    true);
            }
            else
            {
                right += CheckerboardWeight(
                    cell.X,
                    cell.Y,
                    frame,
                    BoardSnapshot.StandardWidth,
                    false);
            }
        }

        return frame.AxisColumn % 2 == 0
            ? new PtVector(left, right)
            : new PtVector(right, left);
    }

    private static int CheckerboardWeight(
        int x,
        int y,
        ParityFrame frame,
        int boardWidth,
        bool isLeft)
    {
        var horizontalDistance = isLeft ? x : boardWidth - 1 - x;
        return (horizontalDistance + y - frame.ReferenceRow) % 2 == 0
            ? 1
            : -1;
    }

    private static void AssertBoardEqual(
        BoardSnapshot expected,
        BoardSnapshot actual,
        string context)
    {
        Assert.Equal(expected.Width, actual.Width);
        Assert.Equal(expected.Height, actual.Height);
        for (var y = 0; y < expected.Height; y++)
        {
            for (var x = 0; x < expected.Width; x++)
            {
                if (expected[x, y] != actual[x, y])
                {
                    throw new InvalidOperationException(
                        $"{context}: board differs at ({x},{y}); " +
                        $"expected {expected[x, y]}, got {actual[x, y]}.");
                }
            }
        }
    }

    private static void AssertSequenceEqual<T>(
        IReadOnlyList<T> expected,
        IReadOnlyList<T> actual,
        string context)
    {
        if (!expected.SequenceEqual(actual))
        {
            throw new InvalidOperationException(
                $"{context}: expected [{string.Join(",", expected)}], " +
                $"got [{string.Join(",", actual)}].");
        }
    }

    private static T Require<T>(T? value, string context)
        where T : class =>
        value ?? throw new InvalidOperationException($"Missing {context}.");

    private static T RequireValue<T>(T? value, string context)
        where T : struct =>
        value ?? throw new InvalidOperationException($"Missing {context}.");

    private static PtVector ReadVector(JsonElement value) => new(
        value[0].GetInt32(),
        value[1].GetInt32());

    private static GridPoint ReadPoint(JsonElement value) => new(
        value[0].GetInt32(),
        value[1].GetInt32());

    private static string StateName(PtVector state)
    {
        var reduced = PtAlgebra.ReduceModulo4(state);
        return ResidueSymbols[reduced.Even] + ResidueSymbols[reduced.Odd];
    }

    private static JsonDocument LoadFumenExamples()
    {
        var path = Path.Combine(
            AppContext.BaseDirectory,
            "TestData",
            "fumen_examples.json");
        return JsonDocument.Parse(File.ReadAllText(path));
    }

    private sealed record ActualFixture(
        string Class,
        ProjectedTransitionClass ProjectedClass,
        BoardSnapshot BeforeBoard,
        BoardSnapshot AfterBoard,
        IReadOnlyList<GridPoint> PlacedCells,
        IReadOnlyList<int> ClearedRows,
        ParityFrame Frame,
        int ClearCount,
        PtVector P0,
        PtVector P1,
        PtVector Translation,
        int RowFlip,
        int SideSwap,
        int Q0,
        int Q1,
        int Sigma)
    {
        internal PtVector PlacedContribution =>
            RowFlip == 0
                ? Translation
                : new PtVector(-Translation.Even, 1 - Translation.Odd);

        internal PtTransform EventTransform => new(
            Translation,
            (RowFlip == 1 ? V4Element.RowFlip : V4Element.Identity) |
                (SideSwap == 1 ? V4Element.SideSwap : V4Element.Identity));
    }

    private sealed record MinimalTransitionFixture(
        BoardSnapshot BeforeBoard,
        IReadOnlyList<GridPoint> PlacedCells,
        ParityFrame Frame);

    private sealed record GeneratedTransitionFixture(
        BoardSnapshot BeforeBoard,
        IReadOnlyList<GridPoint> PlacedCells,
        ParityFrame Frame,
        IReadOnlyList<int> ClearedRows,
        string Rotation,
        GridPoint Center);
}
