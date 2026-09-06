using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

internal static class Phase6Tests
{
    public static void Register(Action<string, Action> run)
    {
        run("phase 6 preserves no-HOLD, known-HOLD, and empty-HOLD plans", PreservesHoldPlans);
        run("phase 6 never reorders unlike NEXT pieces", DoesNotReorderUnlikePieces);
        run("phase 6 permutes equal-kind templates and preserves first moves", PermutesSameKindAndPreservesFirstMoves);
        run("phase 6 matches canonical structure masks to reachable actual poses", MatchesCanonicalMaskToActualPose);
        run("phase 6 merges only equivalent reachable non-T poses without extra frontier work", MergesEquivalentNonTPoses);
        run("phase 6 rejects every setup line clear without continuing", RejectsIntermediateLineClear);
        run("phase 6 records an early setup T-spin and stops its branch", RecordsEarlyTSpin);
        run("phase 6 retains every accepted final rotation edge including 180", RetainsAllFinalRotationEdges);
        run("phase 6 requires the exact actual clear-row set", RequiresExactClearRows);
        run("phase 6 rejects a terminal pose without a final rotation edge", RequiresFinalRotationEdge);
        run("phase 6 exact removal pass rejects a parking setup piece", RejectsParkingPiece);
        run("phase 6 integrates real Core BFS, spin rules, and collapse", IntegratesRealCoreRules);
    }

    private static void PreservesHoldPlans()
    {
        var terminal = Pose(CellKind.T, RotationState.Spawn, 6, -1);
        var terminalLock = Lock(terminal, DirectEdge(terminal, RotationState.Right));
        var reachability = new ScriptedReachability((_, piece) =>
            piece == CellKind.T ? [terminalLock] : []);
        var verifier = SyntheticVerifier(reachability);
        var analyzer = new PieceFlowAnalyzer();
        var plans = new[]
        {
            analyzer.Analyze(new PieceFlowInput(CellKind.T, []), 1).Plans.Single(),
            analyzer.Analyze(new PieceFlowInput(
                CellKind.I,
                [],
                HoldKnowledge.KnownPiece,
                heldPiece: CellKind.T), 1).Plans.Single(),
            analyzer.Analyze(new PieceFlowInput(CellKind.I, [CellKind.T]), 1).Plans.Single(),
        };
        var expected = new[]
        {
            PieceFlowHoldAction.None,
            PieceFlowHoldAction.SwapKnownPiece,
            PieceFlowHoldAction.StoreCurrentAndTakeNext,
        };

        for (var index = 0; index < plans.Length; index++)
        {
            var goal = Goal(plans[index], terminal, [0]);
            var outcome = Single(verifier.Verify(
                SearchBoard.Empty,
                goal,
                [],
                plans[index],
                MovementRuleProfile.TetrioSrsPlus,
                SpinRuleProfile.TetrioTSpins).Constructions);
            Equal(expected[index], outcome.TerminalStep.HoldAction);
            Equal(expected[index] != PieceFlowHoldAction.None, outcome.FirstMove.UsesHoldBeforePlacement);
        }
    }

    private static void DoesNotReorderUnlikePieces()
    {
        var terminal = Pose(CellKind.T, RotationState.Spawn, 6, -1);
        var plan = Plan(
            (CellKind.I, PieceFlowHoldAction.None),
            (CellKind.J, PieceFlowHoldAction.None),
            (CellKind.T, PieceFlowHoldAction.None));
        var goal = Goal(plan, terminal, [0]);
        var i = Template(0, CellKind.I, RotationState.Spawn, 0, -2);
        // Keep the two masks disjoint: the support DP now rejects their old
        // x=3 overlap before this test can observe fixed NEXT ordering.
        var j = Template(1, CellKind.J, RotationState.Spawn, 4, -1);
        var reachability = new ScriptedReachability((_, piece) =>
            piece == CellKind.J ? [Lock(Pose(j))] : []);

        var result = SyntheticVerifier(reachability).Verify(
            SearchBoard.Empty,
            goal,
            [i, j],
            plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins);

        Equal(0, result.Constructions.Count);
        SequenceEqual([CellKind.I], reachability.Queries.Select(static query => query.Piece));
    }

    private static void PermutesSameKindAndPreservesFirstMoves()
    {
        var terminal = Pose(CellKind.T, RotationState.Spawn, 6, -1);
        var terminalLock = Lock(terminal, DirectEdge(terminal, RotationState.Right));
        var plan = Plan(
            (CellKind.I, PieceFlowHoldAction.None),
            (CellKind.I, PieceFlowHoldAction.None),
            (CellKind.I, PieceFlowHoldAction.None),
            (CellKind.T, PieceFlowHoldAction.None));
        var goal = Goal(plan, terminal, [0]);
        var a = Template(0, CellKind.I, RotationState.Spawn, 0, -2);
        var b = Template(1, CellKind.I, RotationState.Spawn, 0, -1);
        var c = Template(2, CellKind.I, RotationState.Spawn, 0, 0);
        var templates = new[] { a, b, c };
        var all = new SearchBoard(a.Mask | b.Mask | c.Mask);
        var reachability = new ScriptedReachability((board, piece) => piece switch
        {
            CellKind.I => templates
                .Where(template => !board.Occupancy.ContainsAll(template.Mask))
                .Select(template => Lock(Pose(template)))
                .ToArray(),
            CellKind.T when board == all => [terminalLock],
            _ => [],
        });

        var result = SyntheticVerifier(reachability).Verify(
            SearchBoard.Empty,
            goal,
            templates,
            plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins);

        Equal(3, result.Constructions.Count);
        SetEqual(
            templates.Select(static template => template.Mask)
                .Select(MaskKey)
                .ToHashSet(StringComparer.Ordinal),
            result.Constructions
                .Select(candidate => PoseMask(candidate.Steps[0].Pose))
                .Select(MaskKey)
                .ToHashSet(StringComparer.Ordinal));
        True(result.Diagnostics.TranspositionHits > 0);
        True(result.Constructions.All(static candidate => candidate.EquivalentPathCount == 2));
    }

    private static void MatchesCanonicalMaskToActualPose()
    {
        var canonical = Template(0, CellKind.S, RotationState.Spawn, 0, -1);
        var actual = Pose(CellKind.S, RotationState.Reverse, 0, 0);
        Equal(canonical.Mask, PoseMask(actual));
        False(canonical.Rotation == actual.Rotation);

        var terminal = Pose(CellKind.T, RotationState.Spawn, 6, -1);
        var terminalLock = Lock(terminal, DirectEdge(terminal, RotationState.Right));
        var setupBoard = new SearchBoard(canonical.Mask);
        var plan = Plan(
            (CellKind.S, PieceFlowHoldAction.None),
            (CellKind.T, PieceFlowHoldAction.None));
        var goal = Goal(plan, terminal, [0]);
        var reachability = new ScriptedReachability((board, piece) => piece switch
        {
            CellKind.S when board == SearchBoard.Empty => [Lock(actual)],
            CellKind.T when board == setupBoard => [terminalLock],
            _ => [],
        });

        var outcome = Single(SyntheticVerifier(reachability).Verify(
            SearchBoard.Empty,
            goal,
            [canonical],
            plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins).Constructions);

        Equal(RotationState.Reverse, outcome.Steps[0].Pose.Rotation);
        Equal(0, outcome.Steps[0].Pose.OriginY);
        Equal(RotationState.Reverse, outcome.FirstMove.Rotation);
    }

    private static void MergesEquivalentNonTPoses()
    {
        foreach (var piece in new[] { CellKind.O, CellKind.I, CellKind.S, CellKind.Z, CellKind.L, CellKind.J })
        {
            // Real movement graph supplies the rotation variants, including
            // their shifted SRS origins. L/J have no equivalent masks.
            var locks = new SearchBoardReachableLockEnumerator().Enumerate(
                SearchBoard.Empty, piece, MovementRuleProfile.TetrioSrsPlus).Locks;
            var groups = locks.GroupBy(item => PoseMask(item.Pose)).ToArray();
            var expectedVariants = piece == CellKind.O ? 4 : piece is CellKind.L or CellKind.J ? 1 : 2;
            True(groups.All(group => group.Count() == expectedVariants));
            var equivalents = groups.First(group => group.First().Pose.Cells.All(cell => cell.X < 4))
                .OrderBy(item => PracticalRotationOrder.Priority(item.Pose.Rotation))
                .ThenBy(item => item.Pose.OriginY).ThenBy(item => item.Pose.OriginX).ToArray();
            var representative = equivalents[0];
            var template = Template(0, piece, representative.Pose.Rotation,
                representative.Pose.OriginX, representative.Pose.OriginY);
            var setupBoard = new SearchBoard(template.Mask);
            var terminal = Pose(CellKind.T, RotationState.Spawn, 6, -1);
            var terminalLock = Lock(terminal, DirectEdge(terminal, RotationState.Right));
            var plan = Plan((piece, PieceFlowHoldAction.None), (CellKind.T, PieceFlowHoldAction.None));
            var goal = Goal(plan, terminal, [0]);

            OrderedConstructionResult Verify(ReachableLockPose[] poses) =>
                SyntheticVerifier(new ScriptedReachability((board, requested) =>
                    requested == piece && board == SearchBoard.Empty ? poses :
                    requested == CellKind.T && board == setupBoard ? [terminalLock] : []))
                .Verify(SearchBoard.Empty, goal, [template], plan,
                    MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioTSpins);

            var single = Verify([representative]);
            var merged = Verify(equivalents.Reverse().ToArray());
            var expected = Single(single.Constructions);
            var actual = Single(merged.Constructions);
            Equal(expected.GameplayPathKey, actual.GameplayPathKey);
            Equal(expected.FirstMove, actual.FirstMove);
            Equal(expected.BeforeTerminalBoard, actual.BeforeTerminalBoard);
            SequenceEqual(expected.Routes, actual.Routes);
            Equal((long)expectedVariants, actual.EquivalentPathCount);
            Equal(single.Diagnostics.PlacementAttempts, merged.Diagnostics.PlacementAttempts);
            Equal(single.Diagnostics.VisitedStates, merged.Diagnostics.VisitedStates);
        }
    }

    private static void RejectsIntermediateLineClear()
    {
        var board = SearchBoard.Empty;
        for (var x = 4; x < SearchBitboard.Width; x++)
        {
            board = board.WithCell(x, 0);
        }

        var setup = Template(0, CellKind.I, RotationState.Spawn, 0, -2);
        var terminal = Pose(CellKind.T, RotationState.Spawn, 6, 2);
        var plan = Plan(
            (CellKind.I, PieceFlowHoldAction.None),
            (CellKind.T, PieceFlowHoldAction.None));
        var goal = Goal(plan, terminal, [2]);
        var reachability = new ScriptedReachability((_, piece) =>
            piece == CellKind.I ? [Lock(Pose(setup))] : []);

        var result = SyntheticVerifier(reachability).Verify(
            board,
            goal,
            [setup],
            plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins);

        Equal(0, result.Constructions.Count);
        Equal(1L, result.Diagnostics.IntermediateLineClearPrunes);
        False(reachability.Queries.Any(static query => query.Piece == CellKind.T));
    }

    private static void RecordsEarlyTSpin()
    {
        var fixture = SingleLineFixture();
        var earlyTemplate = new PlacedPieceTemplate(
            new PieceOccurrence(0, CellKind.T),
            fixture.Pose.Rotation,
            fixture.Pose.OriginX,
            fixture.Pose.OriginY);
        var unusedFuture = Template(1, CellKind.I, RotationState.Spawn, 0, 4);
        var plannedTerminal = Pose(CellKind.T, RotationState.Spawn, 0, 8);
        var plan = Plan(
            (CellKind.T, PieceFlowHoldAction.None),
            (CellKind.I, PieceFlowHoldAction.None),
            (CellKind.T, PieceFlowHoldAction.None));
        var goal = Goal(plan, plannedTerminal, [8]);
        var earlyLock = Lock(fixture.Pose, DirectEdge(fixture.Pose, RotationState.Right));
        var reachability = new ScriptedReachability((board, piece) =>
            board == fixture.Board && piece == CellKind.T ? [earlyLock] : []);
        var verifier = new OrderedConstructionVerifier(reachability);

        var result = verifier.Verify(
            fixture.Board,
            goal,
            [earlyTemplate, unusedFuture],
            plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins);
        var outcome = Single(result.Constructions);

        Equal(OrderedTerminalKind.EarlySetupTSpin, outcome.TerminalKind);
        Equal(1, outcome.ActualTotalPieceCount);
        Equal(1, outcome.ActualClearCount);
        Equal(0, outcome.TerminalStep.TurnIndex);
        False(reachability.Queries.Any(static query => query.Piece == CellKind.I));
        Equal(1L, result.Diagnostics.ReachableTerminalTs);
        Equal(1L, result.Diagnostics.EarlyTerminalCandidates);
    }

    private static void RetainsAllFinalRotationEdges()
    {
        var terminal = Pose(CellKind.T, RotationState.Spawn, 6, -1);
        var quarter = DirectEdge(terminal, RotationState.Right);
        var half = new RotationEndEdge(
            new ReachabilityPose(RotationState.Reverse, terminal.OriginX, terminal.OriginY),
            new ReachabilityPose(terminal.Rotation, terminal.OriginX, terminal.OriginY),
            ReachabilityEdgeKind.Rotate180,
            new RotationKickEvidence(
                MovementRuleProfile.TetrioSrsPlus.KickProvider.ProfileId,
                new RotationTransition(RotationState.Reverse, terminal.Rotation),
                new RotationKickAttempt(KickOffset.Zero, 0, null)));
        var reachability = new ScriptedReachability((_, piece) =>
            piece == CellKind.T ? [Lock(terminal, quarter, half)] : []);
        var verifier = new OrderedConstructionVerifier(
            reachability,
            new EdgeClassifyingSpinEvaluator(),
            new SyntheticSimulator([0]));
        var plan = Plan((CellKind.T, PieceFlowHoldAction.None));
        var goal = Goal(plan, terminal, [0]);

        var outcome = Single(verifier.Verify(
            SearchBoard.Empty,
            goal,
            [],
            plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins).Constructions);

        Equal(2, outcome.Routes.Count);
        True(outcome.Routes.Any(static route =>
            route.FinalRotationEdge.Kind == ReachabilityEdgeKind.Rotate180));
        Equal(TSpinClassification.Full, outcome.BestClassification);
        var halfRoute = outcome.Routes.Single(static route =>
            route.FinalRotationEdge.Kind == ReachabilityEdgeKind.Rotate180);
        var transition = outcome.CreatePlacementTransition(halfRoute);
        Equal(RotationState.Reverse, (RotationState)transition.SpinEvidence!.FromRotationQuarterTurns!.Value);
        Equal(ReachabilityEdgeKind.Rotate180, halfRoute.FinalRotationEdge.Kind);
        Equal(outcome.Simulation.AfterBoard, transition.AfterBoard);
    }

    private static void RequiresExactClearRows()
    {
        var terminal = Pose(CellKind.T, RotationState.Spawn, 6, -1);
        var reachability = new ScriptedReachability((_, piece) => piece == CellKind.T
            ? [Lock(terminal, DirectEdge(terminal, RotationState.Right))]
            : []);
        var plan = Plan((CellKind.T, PieceFlowHoldAction.None));
        var goal = Goal(plan, terminal, [1]);

        var result = SyntheticVerifier(reachability, actualRows: [0]).Verify(
            SearchBoard.Empty,
            goal,
            [],
            plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins);

        Equal(0, result.Constructions.Count);
    }

    private static void RequiresFinalRotationEdge()
    {
        var terminal = Pose(CellKind.T, RotationState.Spawn, 6, -1);
        var reachability = new ScriptedReachability((_, piece) =>
            piece == CellKind.T ? [Lock(terminal)] : []);
        var plan = Plan((CellKind.T, PieceFlowHoldAction.None));
        var goal = Goal(plan, terminal, [0]);

        var result = SyntheticVerifier(reachability).Verify(
            SearchBoard.Empty,
            goal,
            [],
            plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins);

        Equal(0, result.Constructions.Count);
    }

    private static void RejectsParkingPiece()
    {
        var setup = Template(0, CellKind.O, RotationState.Spawn, 0, -1);
        var setupBoard = new SearchBoard(setup.Mask);
        var terminal = Pose(CellKind.T, RotationState.Spawn, 6, -1);
        var terminalLock = Lock(terminal, DirectEdge(terminal, RotationState.Right));
        var plan = Plan(
            (CellKind.O, PieceFlowHoldAction.None),
            (CellKind.T, PieceFlowHoldAction.None));
        var goal = Goal(plan, terminal, [0]);
        var reachability = new ScriptedReachability((board, piece) => piece switch
        {
            CellKind.O when board == SearchBoard.Empty => [Lock(Pose(setup))],
            CellKind.T when board == setupBoard || board == SearchBoard.Empty => [terminalLock],
            _ => [],
        });

        var result = SyntheticVerifier(reachability).Verify(
            SearchBoard.Empty,
            goal,
            [setup],
            plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins);

        Equal(0, result.Constructions.Count);
        Equal(1L, result.Diagnostics.RelevanceChecks);
        Equal(1L, result.Diagnostics.RelevancePrunes);
    }

    private static void IntegratesRealCoreRules()
    {
        var fixture = SingleLineFixture();
        var plan = Plan((CellKind.T, PieceFlowHoldAction.None));
        var goal = Goal(plan, fixture.Pose, [0]);
        var outcome = Single(new OrderedConstructionVerifier().Verify(
            fixture.Board,
            goal,
            [],
            plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins).Constructions);

        Equal(1, outcome.ActualClearCount);
        True(outcome.Routes.All(static route => route.SpinRuleResult.IsSpin));
        NotNull(outcome.Simulation.AfterBoard);
        var transition = outcome.CreatePlacementTransition();
        SequenceEqual([0], transition.ClearedRows);
        Equal(outcome.Simulation.AfterBoard, transition.AfterBoard);
    }

    private static OrderedConstructionVerifier SyntheticVerifier(
        ScriptedReachability reachability,
        IReadOnlyList<int>? actualRows = null) => new(
            reachability,
            new AcceptingSpinEvaluator(),
            new SyntheticSimulator(actualRows ?? [0]));

    private static PieceFlowPlan Plan(params (CellKind Piece, PieceFlowHoldAction Hold)[] turns) =>
        new(
            turns.Select((turn, index) => new PieceTurn(index, turn.Piece, turn.Hold)),
            terminalTurnIndex: turns.Length - 1);

    private static TSpinGoal Goal(
        PieceFlowPlan plan,
        PlacementPoseEvidence terminal,
        IReadOnlyList<int> rows)
    {
        var terminalMask = PoseMask(terminal);
        var core = new TSpinGoalCore(
            terminal,
            rows,
            SearchBitboard.Empty,
            SearchBitboard.Empty,
            terminalMask,
            SearchBitboard.Empty,
            terminalMask);
        return new TSpinGoal(
            core,
            new AutoConstructionEnvelope(0, SearchBitboard.Width, 0, SearchBitboard.Height),
            plan,
            minLineFillPieces: 0,
            lowerBandAxisColumn: null);
    }

    private static PlacedPieceTemplate Template(
        int occurrence,
        CellKind piece,
        RotationState rotation,
        int originX,
        int originY) => new(new PieceOccurrence(occurrence, piece), rotation, originX, originY);

    private static PlacementPoseEvidence Pose(PlacedPieceTemplate template) =>
        Pose(template.Piece, template.Rotation, template.OriginX, template.OriginY);

    private static PlacementPoseEvidence Pose(
        CellKind piece,
        RotationState rotation,
        int originX,
        int originY) => TetrominoGeometry.CreatePose(
            piece,
            rotation,
            originX,
            originY,
            EvidenceConfidence.GeometryDerived);

    private static ReachableLockPose Lock(
        PlacementPoseEvidence pose,
        params RotationEndEdge[] edges) => new(pose, edges);

    private static RotationEndEdge DirectEdge(
        PlacementPoseEvidence target,
        RotationState from)
    {
        var to = new ReachabilityPose(target.Rotation, target.OriginX, target.OriginY);
        return new RotationEndEdge(
            new ReachabilityPose(from, target.OriginX, target.OriginY),
            to,
            from == RotationState.Reverse && target.Rotation == RotationState.Spawn
                ? ReachabilityEdgeKind.Rotate180
                : ReachabilityEdgeKind.RotateCounterClockwise,
            new RotationKickEvidence(
                MovementRuleProfile.TetrioSrsPlus.KickProvider.ProfileId,
                new RotationTransition(from, target.Rotation),
                new RotationKickAttempt(KickOffset.Zero, 0, null)));
    }

    private static SearchBitboard PoseMask(PlacementPoseEvidence pose)
    {
        var result = SearchBitboard.Empty;
        foreach (var cell in pose.Cells)
        {
            result = result.WithCell(cell.X, cell.Y);
        }

        return result;
    }

    private static string MaskKey(SearchBitboard mask) => string.Join(
        '-',
        mask.GetOccupiedCells().Select(static cell => $"{cell.X},{cell.Y}"));

    private static SingleFixture SingleLineFixture()
    {
        var pose = Pose(CellKind.T, RotationState.Spawn, 4, -1);
        var board = SearchBoard.Empty;
        for (var x = 0; x < SearchBitboard.Width; x++)
        {
            if (x is not (4 or 5 or 6))
            {
                board = board.WithCell(x, 0);
            }
        }

        board = board.WithCell(3, 1).WithCell(6, 1);
        return new SingleFixture(board, pose);
    }

    private static T Single<T>(IReadOnlyList<T> values)
    {
        if (values.Count != 1)
        {
            throw new InvalidOperationException($"Expected one value; actual {values.Count}.");
        }

        return values[0];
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

    private static void SetEqual<T>(IReadOnlySet<T> expected, IReadOnlySet<T> actual)
    {
        if (!expected.SetEquals(actual))
        {
            throw new InvalidOperationException("Sets differ.");
        }
    }

    private static void True(bool value)
    {
        if (!value)
        {
            throw new InvalidOperationException("Expected true; actual false.");
        }
    }

    private static void False(bool value) => True(!value);

    private static void NotNull(object? value)
    {
        if (value is null)
        {
            throw new InvalidOperationException("Expected a non-null value.");
        }
    }

    private sealed record SingleFixture(SearchBoard Board, PlacementPoseEvidence Pose);

    private sealed class ScriptedReachability(
        Func<SearchBoard, CellKind, IReadOnlyList<ReachableLockPose>> handler)
        : ISearchReachableLockEnumerator
    {
        public List<(SearchBoard Board, CellKind Piece)> Queries { get; } = [];

        public ReachabilityEnumeration Enumerate(
            SearchBoard board,
            CellKind piece,
            MovementRuleProfile movementRules,
            CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Queries.Add((board, piece));
            var locks = handler(board, piece);
            return new ReachabilityEnumeration(piece, locks, locks.Count);
        }
    }

    private sealed class AcceptingSpinEvaluator : ITSpinRuleEvaluator
    {
        public TSpinRuleResult Evaluate(TSpinEvaluationRequest request) => new(
            TSpinClassification.Mini,
            IsGrounded: true,
            IsImmobile: true,
            OccupiedCornerCount: 3,
            OccupiedFrontCornerCount: 1,
            UpgradedByKick: false,
            Diagnostic: null);
    }

    private sealed class EdgeClassifyingSpinEvaluator : ITSpinRuleEvaluator
    {
        public TSpinRuleResult Evaluate(TSpinEvaluationRequest request) => new(
            request.FinalRotationKick?.Transition.IsHalfTurn == true
                ? TSpinClassification.Full
                : TSpinClassification.Mini,
            IsGrounded: true,
            IsImmobile: true,
            OccupiedCornerCount: 3,
            OccupiedFrontCornerCount: 1,
            UpgradedByKick: request.FinalRotationKick?.Transition.IsHalfTurn == true,
            Diagnostic: null);
    }

    private sealed class SyntheticSimulator(IReadOnlyList<int> clearedRows)
        : ILockedPlacementSimulator
    {
        private readonly IReadOnlyList<int> _clearedRows = clearedRows.ToArray();

        public LockedPlacementSimulationResult Simulate(
            BoardSnapshot beforeBoard,
            CellKind piece,
            IReadOnlyList<GridPoint> placedCells) => new(
                isValid: true,
                preClearBoard: beforeBoard,
                afterBoard: beforeBoard,
                _clearedRows,
                diagnostic: null);
    }
}
