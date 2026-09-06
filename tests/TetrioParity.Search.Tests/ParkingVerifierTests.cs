using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

internal static class ParkingVerifierTests
{
    public static void Register(Action<string, Action> run)
    {
        run("parking verifier preserves strict defaults and excludes proof metadata from gameplay keys",
            StrictDefaultsAndOptions);
        run("parking identity follows same-kind geometry across every turn permutation",
            SameKindIdentity);
        run("exact one parking keeps all reachable locks outside envelope and with holes",
            ExactOneKeepsAllReachableLocks);
        run("parking cursor rejects required-empty, line-clear, and future-template collisions",
            RejectsInvalidParkingLocks);
        run("parking cursor validates the omitted multiset and structural core",
            ValidatesBoundary);
        run("parking cursor sliced and cancelled execution matches one-shot output",
            ResumeAndCancellation);
        run("parking preserves both known and empty-HOLD actions on the actual lock",
            PreservesHoldActions);
        run("two parking beam is provisional, diverse, and publishes only exact proofs",
            HeuristicTwoParking);
        run("real Core movement and spin rules prove an O-before-T parking route",
            RealOneParking);
    }

    private static void StrictDefaultsAndOptions()
    {
        var setup = Template(0, CellKind.O, RotationState.Spawn, 0, -1);
        var terminal = Pose(CellKind.T, RotationState.Spawn, 6, -1);
        var plan = Plan(CellKind.O, CellKind.T);
        var goal = Goal(plan, terminal, [0]);
        var setupBoard = new SearchBoard(setup.Mask);
        var reachability = new ScriptedReachability((board, piece) => piece switch
        {
            CellKind.O when board == SearchBoard.Empty => [Lock(Pose(setup))],
            CellKind.T when board == SearchBoard.Empty || board == setupBoard =>
                [Lock(terminal, DirectEdge(terminal))],
            _ => [],
        });
        var verifier = SyntheticVerifier(reachability);

        var strict = verifier.Verify(
            SearchBoard.Empty, goal, [setup], plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins);
        Equal(0, strict.Constructions.Count);

        var parked = Single(verifier.VerifyWithOptions(
            SearchBoard.Empty, goal, [setup], plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            new(ParkingOccurrenceIds: [0])).Constructions);
        True(parked.Steps[0].IsParking);

        var relevanceDisabled = Single(verifier.VerifyWithOptions(
            SearchBoard.Empty, goal, [setup], plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            new(RequireConstructionRelevance: false)).Constructions);
        False(relevanceDisabled.Steps[0].IsParking);
        Equal(parked.GameplayPathKey, relevanceDisabled.GameplayPathKey);

        Throws<ArgumentException>(() => verifier.VerifyWithOptions(
            SearchBoard.Empty, goal, [setup], plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            new(ParkingOccurrenceIds: [0, 0])));
        Throws<ArgumentException>(() => verifier.VerifyWithOptions(
            SearchBoard.Empty, goal, [setup], plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            new(ParkingOccurrenceIds: [1])));
    }

    private static void SameKindIdentity()
    {
        VerifyIdentity(parkingUsesLowGeometry: true);
        VerifyIdentity(parkingUsesLowGeometry: false);
    }

    private static void VerifyIdentity(bool parkingUsesLowGeometry)
    {
        var low = Template(0, CellKind.I, RotationState.Spawn, 0, -2);
        var high = Template(0, CellKind.I, RotationState.Spawn, 4, -2);
        var structuralGeometry = parkingUsesLowGeometry ? high : low;
        var parkingGeometry = parkingUsesLowGeometry ? low : high;
        var structural = Template(
            0, CellKind.I, structuralGeometry.Rotation,
            structuralGeometry.OriginX, structuralGeometry.OriginY);
        var parking = Template(
            1, CellKind.I, parkingGeometry.Rotation,
            parkingGeometry.OriginX, parkingGeometry.OriginY);
        var all = new SearchBoard(structural.Mask | parking.Mask);
        var terminal = Pose(CellKind.T, RotationState.Spawn, 6, 2);
        var plan = Plan(CellKind.I, CellKind.I, CellKind.T);
        var goal = Goal(plan, terminal, [0], requiredOccupied: all.Occupancy);
        var reachability = new ScriptedReachability((board, piece) => piece switch
        {
            CellKind.I => new[] { structural, parking }
                .Where(template => !board.Occupancy.Intersects(template.Mask))
                .Select(template => Lock(Pose(template))).ToArray(),
            CellKind.T when board == all =>
                [Lock(terminal, DirectEdge(terminal))],
            _ => [],
        });

        var results = SyntheticVerifier(reachability).VerifyWithOptions(
            SearchBoard.Empty, goal, [structural, parking], plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            new(ParkingOccurrenceIds: [1])).Constructions;
        True(results.Count > 0);
        foreach (var result in results)
        {
            foreach (var step in result.Steps.Take(2))
                Equal(step.Template!.Mask == parking.Mask, step.IsParking);
            Equal(1, result.Steps.Count(static step => step.IsParking));
        }
    }

    private static void ExactOneKeepsAllReachableLocks()
    {
        var fixture = ScriptedOneParking();
        var cursor = fixture.Verifier.CreateCursor(
            fixture.Board, fixture.Goal, [], fixture.Plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            ConstructionPolicy.ExactOneParking);
        var results = Drain(cursor, SearchSliceBudget.Unlimited);
        var masks = results
            .Select(result => PoseMask(result.Steps.Single(static step => step.IsParking).Pose))
            .ToHashSet();
        SetEqual(fixture.ParkingMasks.ToHashSet(), masks);
        Equal(0L, cursor.Metrics.BeamPrunes);
        False(cursor.Metrics.IsProvisional);
    }

    private static void RejectsInvalidParkingLocks()
    {
        var terminal = Pose(CellKind.T, RotationState.Spawn, 6, 3);

        var requiredEmptyParking = Pose(CellKind.O, RotationState.Spawn, 0, -1);
        var requiredPlan = Plan(CellKind.O, CellKind.T);
        var requiredGoal = Goal(
            requiredPlan, terminal, [0],
            requiredEmpty: PoseMask(terminal) | PoseMask(requiredEmptyParking));
        AssertNoParkingProof(
            SearchBoard.Empty, requiredGoal, [], requiredPlan,
            new ScriptedReachability((_, piece) => piece == CellKind.O
                ? [Lock(requiredEmptyParking)] : []));

        var lineParking = Pose(CellKind.O, RotationState.Spawn, 0, -1);
        var almostFull = SearchBoard.Empty;
        for (var x = 0; x < SearchBitboard.Width; x++)
        {
            if (x is not (1 or 2))
                almostFull = almostFull.WithCell(x, 0);
        }
        var lineGoal = Goal(requiredPlan, terminal, [0]);
        AssertNoParkingProof(
            almostFull, lineGoal, [], requiredPlan,
            new ScriptedReachability((_, piece) => piece == CellKind.O
                ? [Lock(lineParking)] : []));

        var structure = Template(0, CellKind.O, RotationState.Spawn, 0, -1);
        var overlappingParking = Pose(CellKind.I, RotationState.Spawn, 0, -2);
        var collisionPlan = Plan(CellKind.I, CellKind.O, CellKind.T);
        var collisionGoal = Goal(
            collisionPlan, terminal, [0],
            requiredOccupied: structure.Mask);
        AssertNoParkingProof(
            SearchBoard.Empty, collisionGoal, [structure], collisionPlan,
            new ScriptedReachability((_, piece) => piece switch
            {
                CellKind.I => [Lock(overlappingParking)],
                CellKind.O => [Lock(Pose(structure))],
                _ => [],
            }));
    }

    private static void AssertNoParkingProof(
        SearchBoard board,
        TSpinGoal goal,
        IReadOnlyList<PlacedPieceTemplate> structures,
        PieceFlowPlan plan,
        ScriptedReachability reachability)
    {
        var cursor = new ParkingConstructionVerifier(
            reachability, SyntheticVerifier(reachability)).CreateCursor(
            board, goal, structures, plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            ConstructionPolicy.ExactOneParking);
        Equal(0, Drain(cursor, SearchSliceBudget.Unlimited).Count);
        Equal(0L, cursor.Metrics.ExactVerifierCalls);
    }

    private static void ValidatesBoundary()
    {
        var terminal = Pose(CellKind.T, RotationState.Spawn, 6, 3);
        var plan = Plan(CellKind.O, CellKind.I, CellKind.T);
        var goal = Goal(plan, terminal, [0]);
        var reachability = new ScriptedReachability((_, _) => []);
        var verifier = new ParkingConstructionVerifier(
            reachability, SyntheticVerifier(reachability));
        Throws<ArgumentException>(() => verifier.CreateCursor(
            SearchBoard.Empty, goal,
            [Template(0, CellKind.Z, RotationState.Spawn, 0, -1)],
            plan, MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            ConstructionPolicy.ExactOneParking));
        Throws<ArgumentException>(() => verifier.CreateCursor(
            SearchBoard.Empty, goal,
            [Template(1, CellKind.I, RotationState.Spawn, 0, -2)],
            plan, MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            ConstructionPolicy.ExactOneParking));

        var structure = Template(0, CellKind.I, RotationState.Spawn, 0, -2);
        var missingCore = SearchBitboard.Empty.WithCell(9, 9);
        var structurallyInvalid = Goal(
            plan, terminal, [0], requiredOccupied: missingCore);
        var cursor = verifier.CreateCursor(
            SearchBoard.Empty, structurallyInvalid, [structure], plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            ConstructionPolicy.ExactOneParking);
        True(cursor.IsComplete);
        Equal(0L, cursor.Metrics.AttemptedParkingLocks);
    }

    private static void ResumeAndCancellation()
    {
        var baselineFixture = ScriptedOneParking();
        var baselineCursor = baselineFixture.Verifier.CreateCursor(
            baselineFixture.Board, baselineFixture.Goal, [], baselineFixture.Plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            ConstructionPolicy.ExactOneParking);
        var baseline = Drain(baselineCursor, SearchSliceBudget.Unlimited)
            .Select(static result => result.GameplayPathKey)
            .ToHashSet(StringComparer.Ordinal);

        var slicedFixture = ScriptedOneParking();
        var slicedCursor = slicedFixture.Verifier.CreateCursor(
            slicedFixture.Board, slicedFixture.Goal, [], slicedFixture.Plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            ConstructionPolicy.ExactOneParking);
        var tiny = new SearchSliceBudget(
            TimeSpan.FromSeconds(10), 1, 1, 1);
        var sliced = Drain(slicedCursor, tiny)
            .Select(static result => result.GameplayPathKey)
            .ToHashSet(StringComparer.Ordinal);
        SetEqual(baseline, sliced);

        var cancelFixture = ScriptedOneParking();
        var concrete = (ParkingConstructionCursor)
            cancelFixture.Verifier.CreateCursor(
                cancelFixture.Board, cancelFixture.Goal, [], cancelFixture.Plan,
                MovementRuleProfile.TetrioSrsPlus,
                SpinRuleProfile.TetrioTSpins,
                ConstructionPolicy.ExactOneParking);
        using var cancellation = new CancellationTokenSource();
        concrete.StepCompleted = () =>
        {
            if (concrete.Metrics.GeneratedVerifiedCandidates > 0)
                cancellation.Cancel();
        };
        Throws<OperationCanceledException>(() =>
            concrete.Advance(SearchSliceBudget.Unlimited, cancellation.Token));
        concrete.StepCompleted = null;
        var resumed = Drain(concrete, tiny)
            .Select(static result => result.GameplayPathKey)
            .ToArray();
        SetEqual(baseline, resumed.ToHashSet(StringComparer.Ordinal));
        Equal(resumed.Length, resumed.Distinct(StringComparer.Ordinal).Count());
    }

    private static void HeuristicTwoParking()
    {
        var terminal = Pose(CellKind.T, RotationState.Spawn, 6, 7);
        var plan = Plan(CellKind.O, CellKind.I, CellKind.T);
        var goal = Goal(plan, terminal, [0]);
        var oLocks = new[] { -1, 1, 3, 5, 7 }
            .Select(x => Lock(Pose(CellKind.O, RotationState.Spawn, x, -1)))
            .ToArray();
        var iLocks = new[] { 0, 2, 4, 6 }
            .Select(x => Lock(Pose(CellKind.I, RotationState.Spawn, x, 0)))
            .ToArray();
        var terminalLock = Lock(terminal, DirectEdge(terminal));
        var reachability = new ScriptedReachability((_, piece) => piece switch
        {
            CellKind.O => oLocks,
            CellKind.I => iLocks,
            CellKind.T => [terminalLock],
            _ => [],
        });
        var parking = new ParkingConstructionVerifier(
            reachability, SyntheticVerifier(reachability));
        var cursor = parking.CreateCursor(
            SearchBoard.Empty, goal, [], plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            ConstructionPolicy.HeuristicTwoParking,
            options: new ParkingSearchOptions(
                BeamWidth: 3,
                PerFirstMoveBeamQuota: 2,
                DeterministicSeed: 17));
        var results = Drain(cursor, SearchSliceBudget.Unlimited);

        True(results.Count > 0);
        True(cursor.Metrics.IsProvisional);
        True(cursor.Metrics.BeamPrunes > 0);
        True(results.Select(static result => result.FirstMove.OriginX)
            .Distinct().Count() > 1);
        foreach (var result in results)
        {
            Equal(2, result.Steps.Count(static step => step.IsParking));
            Equal(OrderedTerminalKind.PlannedGoal, result.TerminalKind);
            True(result.Routes.All(static route => route.SpinRuleResult.IsSpin));
        }
    }

    private static void PreservesHoldActions()
    {
        foreach (var hold in new[]
                 {
                     PieceFlowHoldAction.SwapKnownPiece,
                     PieceFlowHoldAction.StoreCurrentAndTakeNext,
                 })
        {
            var terminal = Pose(CellKind.T, RotationState.Spawn, 6, -1);
            var parking = Pose(CellKind.O, RotationState.Spawn, 0, -1);
            var plan = new PieceFlowPlan(
                [
                    new PieceTurn(0, CellKind.O, hold),
                    new PieceTurn(1, CellKind.T, PieceFlowHoldAction.None),
                ],
                terminalTurnIndex: 1);
            var goal = Goal(plan, terminal, [0]);
            var reachability = new ScriptedReachability((_, piece) => piece switch
            {
                CellKind.O => [Lock(parking)],
                CellKind.T => [Lock(terminal, DirectEdge(terminal))],
                _ => [],
            });
            var cursor = new ParkingConstructionVerifier(
                reachability, SyntheticVerifier(reachability)).CreateCursor(
                SearchBoard.Empty, goal, [], plan,
                MovementRuleProfile.TetrioSrsPlus,
                SpinRuleProfile.TetrioTSpins,
                ConstructionPolicy.ExactOneParking);
            var result = Single(Drain(cursor, SearchSliceBudget.Unlimited));
            Equal(hold, result.Steps[0].HoldAction);
            True(result.Steps[0].IsParking);
            True(result.FirstMove.UsesHoldBeforePlacement);
        }
    }

    private static void RealOneParking()
    {
        var terminal = Pose(CellKind.T, RotationState.Spawn, 4, -1);
        var board = SearchBoard.Empty;
        for (var x = 0; x < SearchBitboard.Width; x++)
        {
            if (x is not (4 or 5 or 6))
                board = board.WithCell(x, 0);
        }
        board = board.WithCell(3, 1).WithCell(6, 1);
        var plan = Plan(CellKind.O, CellKind.T);
        var goal = Goal(plan, terminal, [0]);
        var cursor = new ParkingConstructionVerifier().CreateCursor(
            board, goal, [], plan,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            ConstructionPolicy.ExactOneParking);
        var results = Drain(cursor, SearchSliceBudget.Unlimited);
        True(results.Any(result =>
            result.Steps[0].Pose.Piece == CellKind.O &&
            result.Steps[0].IsParking &&
            result.TerminalStep.Pose.Piece == CellKind.T));
    }

    private static ScriptedFixture ScriptedOneParking()
    {
        var terminal = Pose(CellKind.T, RotationState.Spawn, 6, -1);
        var plan = Plan(CellKind.O, CellKind.T);
        var parking = new[]
        {
            Pose(CellKind.O, RotationState.Spawn, 0, -1),
            Pose(CellKind.O, RotationState.Spawn, 3, -1),
            // Outside the narrow envelope, grounded on one existing cell;
            // the unfilled column below still contains holes.
            Pose(CellKind.O, RotationState.Spawn, 0, 3),
        };
        var goal = Goal(
            plan, terminal, [0],
            envelope: new AutoConstructionEnvelope(8, 10, 0, 2));
        var terminalLock = Lock(terminal, DirectEdge(terminal));
        var reachability = new ScriptedReachability((_, piece) => piece switch
        {
            CellKind.O => parking.Select(static pose => Lock(pose)).ToArray(),
            CellKind.T => [terminalLock],
            _ => [],
        });
        return new ScriptedFixture(
            SearchBoard.Empty.WithCell(1, 3),
            new ParkingConstructionVerifier(
                reachability, SyntheticVerifier(reachability)),
            goal,
            plan,
            parking.Select(PoseMask).ToArray());
    }

    private static IReadOnlyList<VerifiedOrderedConstruction> Drain(
        IParkingConstructionCursor cursor,
        SearchSliceBudget budget)
    {
        var results = new List<VerifiedOrderedConstruction>();
        for (var index = 0; index < 100_000; index++)
        {
            var slice = cursor.Advance(budget);
            results.AddRange(slice.VerifiedConstructions);
            if (cursor.IsComplete)
                return results;
        }
        throw new InvalidOperationException("Parking cursor did not terminate.");
    }

    private static OrderedConstructionVerifier SyntheticVerifier(
        ScriptedReachability reachability) => new(
        reachability,
        new AcceptingSpinEvaluator(),
        new SyntheticSimulator([0]));

    private static PieceFlowPlan Plan(params CellKind[] pieces) => new(
        pieces.Select((piece, index) =>
            new PieceTurn(index, piece, PieceFlowHoldAction.None)),
        pieces.Length - 1);

    private static TSpinGoal Goal(
        PieceFlowPlan plan,
        PlacementPoseEvidence terminal,
        IReadOnlyList<int> rows,
        SearchBitboard? requiredOccupied = null,
        SearchBitboard? requiredEmpty = null,
        AutoConstructionEnvelope? envelope = null)
    {
        var terminalMask = PoseMask(terminal);
        var core = new TSpinGoalCore(
            terminal,
            rows,
            SearchBitboard.Empty,
            requiredOccupied ?? SearchBitboard.Empty,
            requiredEmpty ?? terminalMask,
            SearchBitboard.Empty,
            terminalMask);
        return new TSpinGoal(
            core,
            envelope ?? new AutoConstructionEnvelope(
                0, SearchBitboard.Width, 0, SearchBitboard.Height),
            plan,
            minLineFillPieces: 0,
            lowerBandAxisColumn: null);
    }

    private static PlacedPieceTemplate Template(
        int occurrence,
        CellKind piece,
        RotationState rotation,
        int originX,
        int originY) => new(
        new PieceOccurrence(occurrence, piece),
        rotation,
        originX,
        originY);

    private static PlacementPoseEvidence Pose(
        PlacedPieceTemplate template) => Pose(
        template.Piece,
        template.Rotation,
        template.OriginX,
        template.OriginY);

    private static PlacementPoseEvidence Pose(
        CellKind piece,
        RotationState rotation,
        int originX,
        int originY) => TetrominoGeometry.CreatePose(
        piece, rotation, originX, originY,
        EvidenceConfidence.GeometryDerived);

    private static ReachableLockPose Lock(
        PlacementPoseEvidence pose,
        params RotationEndEdge[] edges) => new(pose, edges);

    private static RotationEndEdge DirectEdge(
        PlacementPoseEvidence target)
    {
        var from = RotationState.Right;
        return new RotationEndEdge(
            new ReachabilityPose(from, target.OriginX, target.OriginY),
            new ReachabilityPose(
                target.Rotation, target.OriginX, target.OriginY),
            ReachabilityEdgeKind.RotateCounterClockwise,
            new RotationKickEvidence(
                MovementRuleProfile.TetrioSrsPlus.KickProvider.ProfileId,
                new RotationTransition(from, target.Rotation),
                new RotationKickAttempt(KickOffset.Zero, 0, null)));
    }

    private static SearchBitboard PoseMask(PlacementPoseEvidence pose)
    {
        var result = SearchBitboard.Empty;
        foreach (var cell in pose.Cells)
            result = result.WithCell(cell.X, cell.Y);
        return result;
    }

    private static T Single<T>(IReadOnlyList<T> values)
    {
        if (values.Count != 1)
            throw new InvalidOperationException(
                $"Expected one value; actual {values.Count}.");
        return values[0];
    }

    private static void SetEqual<T>(
        IReadOnlySet<T> expected,
        IReadOnlySet<T> actual)
    {
        if (!expected.SetEquals(actual))
            throw new InvalidOperationException(
                $"Sets differ: expected {expected.Count}, actual {actual.Count}.");
    }

    private static void Equal<T>(T expected, T actual)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
            throw new InvalidOperationException(
                $"Expected {expected}; actual {actual}.");
    }

    private static void True(bool value)
    {
        if (!value)
            throw new InvalidOperationException("Expected true; actual false.");
    }

    private static void False(bool value) => True(!value);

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
        throw new InvalidOperationException(
            $"Expected {typeof(TException).Name}.");
    }

    private sealed record ScriptedFixture(
        SearchBoard Board,
        ParkingConstructionVerifier Verifier,
        TSpinGoal Goal,
        PieceFlowPlan Plan,
        IReadOnlyList<SearchBitboard> ParkingMasks);

    private sealed class ScriptedReachability(
        Func<SearchBoard, CellKind, IReadOnlyList<ReachableLockPose>> handler)
        : ISearchReachableLockEnumerator
    {
        public ReachabilityEnumeration Enumerate(
            SearchBoard board,
            CellKind piece,
            MovementRuleProfile movementRules,
            CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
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

    private sealed class SyntheticSimulator(IReadOnlyList<int> rows)
        : ILockedPlacementSimulator
    {
        private readonly IReadOnlyList<int> _rows = rows.ToArray();

        public LockedPlacementSimulationResult Simulate(
            BoardSnapshot beforeBoard,
            CellKind piece,
            IReadOnlyList<GridPoint> placedCells) => new(
            isValid: true,
            preClearBoard: beforeBoard,
            afterBoard: beforeBoard,
            _rows,
            diagnostic: null);
    }
}
