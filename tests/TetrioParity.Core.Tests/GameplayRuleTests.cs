using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;

internal static class GameplayRuleTests
{
    public static void Register(TestSuite suite)
    {
        suite.Run("T pose resolver recovers all four rotations", PoseResolution);
        suite.Run("T pose resolver rejects invalid cells", InvalidPose);
        suite.Run("SRS plus uses TETR.IO I kick ordering", SrsPlusIOrdering);
        suite.Run("SRS plus I left-side rows match TETR.IO", SrsPlusILeftRows);
        suite.Run("SRS profiles expose correct 180 tests", HalfTurns);
        suite.Run("kick ordinals exclude the direct test explicitly", KickOrdinals);
        suite.Run("T spin rules classify Full and Mini corners", CornerClassification);
        suite.Run("qualified fifth test promotes Mini to Full", FifthTestUpgrade);
        suite.Run("mini-only profile cannot be promoted by a kick", MiniOnlyStaysMini);
        suite.Run("wrong profile or offset cannot promote Mini", ExactUpgradeRule);
        suite.Run("standard rules reject non-rotation T locks", StandardRejectsNonRotation);
        suite.Run("all-mini plus keeps official immobility fallback", ImmobilityFallback);
        suite.Run("immobility fallback requires a final rotation", ImmobilityRequiresRotation);
        suite.Run("invalid spin profile values fail closed", InvalidSpinProfile);
        suite.Run("final rotation resolver finds an incoming edge", IncomingEdge);
        suite.Run("shared reachability exhausts empty-board T locks", EmptyBoardReachableLocks);
        suite.Run("shared reachability rejects a sealed static SRS pose", SealedStaticPoseIsUnreachable);
    }

    private static void PoseResolution()
    {
        foreach (var rotation in Enum.GetValues<RotationState>())
        {
            var expected = TetrominoGeometry.CreatePose(CellKind.T, rotation, 3, 7);
            Assert.True(TetrominoGeometry.TryResolveTPose(
                expected.Cells.Reverse().ToArray(), EvidenceConfidence.VisualExact, out var resolved));
            var actual = Assert.NotNull(resolved);
            Assert.Equal(rotation, actual.Rotation);
            Assert.Equal(3, actual.OriginX);
            Assert.Equal(7, actual.OriginY);
            Assert.Equal(new GameplayGridPoint(4, 8), actual.Pivot);
        }
    }

    private static void InvalidPose()
    {
        GameplayGridPoint[] cells = [(0, 0), (1, 0), (2, 0), (3, 1)];
        Assert.False(TetrominoGeometry.TryResolveTPose(
            cells, EvidenceConfidence.VisualExact, out var pose));
        Assert.Null(pose);
    }

    private static void SrsPlusIOrdering()
    {
        var standard = new SrsKickProvider(SrsKickVariant.Srs).GetKickAttempts(
            CellKind.I, RotationState.Spawn, RotationState.Right);
        var plus = new SrsKickProvider(SrsKickVariant.SrsPlus).GetKickAttempts(
            CellKind.I, RotationState.Spawn, RotationState.Right);

        Assert.Equal(new KickOffset(-2, 0), standard[1].Offset);
        Assert.Equal(new KickOffset(1, 0), plus[1].Offset);
        Assert.Equal(new KickOffset(-2, -1), plus[3].Offset);
        Assert.Equal(new KickOffset(1, 2), plus[4].Offset);
    }

    private static void SrsPlusILeftRows()
    {
        // TETR.IO SRS+ mirrors the right-side I kicks on the y axis (y up).
        // Verified against TETR.IO replay statistics (docs/RULES_CHECK_20261214.md).
        var plus = new SrsKickProvider(SrsKickVariant.SrsPlus);
        AssertKicks(
            plus.GetKicks(CellKind.I, RotationState.Left, RotationState.Spawn),
            (0, 0), (1, 0), (-2, 0), (1, -2), (-2, 1));
        AssertKicks(
            plus.GetKicks(CellKind.I, RotationState.Left, RotationState.Reverse),
            (0, 0), (1, 0), (-2, 0), (1, 2), (-2, -1));

        // Mirror check: L->0 is R->0 with x negated, L->2 is R->2 with x negated.
        var rightToSpawn = plus.GetKicks(CellKind.I, RotationState.Right, RotationState.Spawn);
        var rightToReverse = plus.GetKicks(CellKind.I, RotationState.Right, RotationState.Reverse);
        AssertKicks(
            plus.GetKicks(CellKind.I, RotationState.Left, RotationState.Spawn),
            rightToSpawn.Select(static k => new KickOffset(-k.X, k.Y)).ToArray());
        AssertKicks(
            plus.GetKicks(CellKind.I, RotationState.Left, RotationState.Reverse),
            rightToReverse.Select(static k => new KickOffset(-k.X, k.Y)).ToArray());
    }

    private static void AssertKicks(
        IReadOnlyList<KickOffset> actual,
        params KickOffset[] expected)
    {
        Assert.Equal(expected.Length, actual.Count);
        for (var index = 0; index < expected.Length; index++)
        {
            Assert.Equal(expected[index], actual[index]);
        }
    }

    private static void HalfTurns()
    {
        var standard = new SrsKickProvider(SrsKickVariant.Srs);
        var plus = new SrsKickProvider(SrsKickVariant.SrsPlus);
        var t = plus.GetKickAttempts(CellKind.T, RotationState.Spawn, RotationState.Reverse);
        var standardI = standard.GetKickAttempts(CellKind.I, RotationState.Spawn, RotationState.Reverse);
        var plusI = plus.GetKickAttempts(CellKind.I, RotationState.Spawn, RotationState.Reverse);

        Assert.Equal(6, t.Count);
        Assert.Equal(new KickOffset(1, 0), t[4].Offset);
        Assert.Equal(1, standardI.Count);
        Assert.Equal(2, plusI.Count);
        Assert.Equal(new KickOffset(0, 1), plusI[1].Offset);
    }

    private static void KickOrdinals()
    {
        var attempts = new SrsKickProvider().GetKickAttempts(
            CellKind.T, RotationState.Spawn, RotationState.Right);
        Assert.True(attempts[0].IsDirect);
        Assert.Null(attempts[0].DirectExcludedIndex);
        Assert.Equal(4, attempts[4].OverallAttemptIndex);
        Assert.Equal(3, attempts[4].DirectExcludedIndex ?? -1);
        Assert.Equal(new KickOffset(-1, -2), attempts[4].Offset);
    }

    private static void CornerClassification()
    {
        var pose = TetrominoGeometry.CreatePose(CellKind.T, RotationState.Spawn, 3, 0);
        var evaluator = new TSpinRuleEvaluator();
        var full = evaluator.Evaluate(
            Board((3, 2), (5, 2), (3, 0)), pose, true, SpinRuleProfile.TetrioTSpins);
        var mini = evaluator.Evaluate(
            Board((3, 2), (3, 0), (5, 0)), pose, true, SpinRuleProfile.TetrioTSpins);

        Assert.Equal(TSpinClassification.Full, full.Classification);
        Assert.Equal(3, full.OccupiedCornerCount);
        Assert.Equal(2, full.OccupiedFrontCornerCount);
        Assert.Equal(TSpinClassification.Mini, mini.Classification);
        Assert.Equal(1, mini.OccupiedFrontCornerCount);
    }

    private static void FifthTestUpgrade()
    {
        var pose = TetrominoGeometry.CreatePose(CellKind.T, RotationState.Right, 3, 1);
        var board = Board((5, 3), (3, 3), (3, 1), (4, 0));
        var provider = new SrsKickProvider(SrsKickVariant.SrsPlus);
        var attempt = provider.GetKickAttempts(
            CellKind.T, RotationState.Spawn, RotationState.Right)[4];
        var evidence = new RotationKickEvidence(
            provider.ProfileId,
            new RotationTransition(RotationState.Spawn, RotationState.Right),
            attempt);
        var result = new TSpinRuleEvaluator().Evaluate(
            board, pose, true, SpinRuleProfile.TetrioAllMiniPlus, evidence);

        Assert.Equal(TSpinClassification.Full, result.Classification);
        Assert.Equal(1, result.OccupiedFrontCornerCount);
        Assert.True(result.UpgradedByKick);
    }

    private static void ExactUpgradeRule()
    {
        var pose = TetrominoGeometry.CreatePose(CellKind.T, RotationState.Right, 3, 1);
        var board = Board((5, 3), (3, 3), (3, 1), (4, 0));
        var transition = new RotationTransition(RotationState.Spawn, RotationState.Right);
        var wrongOffset = new RotationKickEvidence(
            SrsKickProvider.TetrioSrsPlusProfileId,
            transition,
            new RotationKickAttempt(new KickOffset(-1, -1), 4, 3));
        var wrongProfile = new RotationKickEvidence(
            "custom-kicks",
            transition,
            new RotationKickAttempt(new KickOffset(-1, -2), 4, 3));
        var evaluator = new TSpinRuleEvaluator();

        Assert.Equal(TSpinClassification.Mini,
            evaluator.Evaluate(board, pose, true, SpinRuleProfile.TetrioTSpins, wrongOffset).Classification);
        Assert.Equal(TSpinClassification.Mini,
            evaluator.Evaluate(board, pose, true, SpinRuleProfile.TetrioTSpins, wrongProfile).Classification);
    }

    private static void MiniOnlyStaysMini()
    {
        var pose = TetrominoGeometry.CreatePose(CellKind.T, RotationState.Right, 3, 1);
        var board = Board((5, 3), (3, 3), (3, 1), (4, 0));
        var provider = new SrsKickProvider();
        var evidence = new RotationKickEvidence(
            provider.ProfileId,
            new RotationTransition(RotationState.Spawn, RotationState.Right),
            provider.GetKickAttempts(CellKind.T, RotationState.Spawn, RotationState.Right)[4]);

        var result = new TSpinRuleEvaluator().Evaluate(
            board, pose, true, SpinRuleProfile.TetrioMiniOnly, evidence);
        Assert.Equal(TSpinClassification.Mini, result.Classification);
        Assert.False(result.UpgradedByKick);
    }

    private static void StandardRejectsNonRotation()
    {
        var pose = TetrominoGeometry.CreatePose(CellKind.T, RotationState.Spawn, 3, 0);
        var result = new TSpinRuleEvaluator().Evaluate(
            Board((3, 2), (5, 2), (3, 0), (5, 0)),
            pose,
            false,
            SpinRuleProfile.TetrioTSpins);
        Assert.Equal(TSpinClassification.NotSpin, result.Classification);
        Assert.True(result.IsRuleSupported);
        Assert.Equal(TSpinRuleEvaluationStatus.Evaluated, result.EvaluationStatus);
        Assert.True(result.IsGrounded);
    }

    private static void ImmobilityFallback()
    {
        var pose = TetrominoGeometry.CreatePose(CellKind.T, RotationState.Spawn, 3, 0);
        var board = Board((4, 0), (3, 2), (5, 2));
        var evaluator = new TSpinRuleEvaluator();
        var plus = evaluator.Evaluate(board, pose, true, SpinRuleProfile.TetrioAllMiniPlus);
        var standard = evaluator.Evaluate(board, pose, true, SpinRuleProfile.TetrioTSpins);

        Assert.True(plus.IsGrounded);
        Assert.True(plus.IsImmobile);
        Assert.Equal(2, plus.OccupiedCornerCount);
        Assert.Equal(TSpinClassification.Mini, plus.Classification);
        Assert.Equal(TSpinClassification.NotSpin, standard.Classification);
    }

    private static void ImmobilityRequiresRotation()
    {
        // Same immobile two-corner T as ImmobilityFallback, but it was never
        // rotated (e.g. locked at spawn). TETR.IO records no spin for this.
        var pose = TetrominoGeometry.CreatePose(CellKind.T, RotationState.Spawn, 3, 0);
        var board = Board((4, 0), (3, 2), (5, 2));
        var evaluator = new TSpinRuleEvaluator();
        SpinRuleProfile[] immobileProfiles =
        [
            SpinRuleProfile.TetrioAllMiniPlus,
            SpinRuleProfile.TetrioTSpinsPlus,
            SpinRuleProfile.TetrioAllPlus,
            SpinRuleProfile.TetrioMiniOnly,
        ];

        foreach (var profile in immobileProfiles)
        {
            var result = evaluator.Evaluate(board, pose, false, profile);
            Assert.True(result.IsImmobile);
            Assert.Equal(TSpinClassification.NotSpin, result.Classification);
            Assert.False(result.IsSpin);
        }

        // Synthetic analogue of replay afc7838dc75c #102: T locked unmoved at spawn height.
        var spawnPose = TetrominoGeometry.CreatePose(CellKind.T, RotationState.Spawn, 3, 20);
        var tall = Board((4, 20), (3, 22), (5, 22));
        var spawn = evaluator.Evaluate(tall, spawnPose, false, SpinRuleProfile.TetrioAllMiniPlus);
        Assert.True(spawn.IsImmobile);
        Assert.Equal(TSpinClassification.NotSpin, spawn.Classification);
    }

    private static void InvalidSpinProfile()
    {
        var pose = TetrominoGeometry.CreatePose(
            CellKind.T,
            RotationState.Spawn,
            3,
            0);
        SpinRuleProfile[] invalidProfiles =
        [
            new(
                "invalid-recognition-enum",
                (SpinRecognitionRule)byte.MaxValue,
                MiniPolicy.FrontCorners),
            new(
                "invalid-mini-enum",
                SpinRecognitionRule.ThreeCorner,
                (MiniPolicy)byte.MaxValue),
            new(
                "empty-upgrade-profile",
                SpinRecognitionRule.ThreeCorner,
                MiniPolicy.FrontCorners,
                [
                    new SpinUpgradeRule(
                        string.Empty,
                        new RotationTransition(RotationState.Spawn, RotationState.Right),
                        3,
                        new KickOffset(-1, -2)),
                ]),
            new(
                "invalid-upgrade-transition",
                SpinRecognitionRule.ThreeCorner,
                MiniPolicy.FrontCorners,
                [
                    new SpinUpgradeRule(
                        SrsKickProvider.TetrioSrsPlusProfileId,
                        new RotationTransition(RotationState.Spawn, RotationState.Spawn),
                        -1,
                        KickOffset.Zero),
                ]),
            new(
                "null-upgrade-rule",
                SpinRecognitionRule.ThreeCorner,
                MiniPolicy.FrontCorners,
                [null!]),
        ];

        foreach (var invalid in invalidProfiles)
        {
            Assert.False(invalid.IsSupported);
            var result = new TSpinRuleEvaluator().Evaluate(
                Board((3, 2), (5, 2), (3, 0), (5, 0)),
                pose,
                true,
                invalid);
            Assert.Equal(TSpinClassification.NotSpin, result.Classification);
            Assert.False(result.IsRuleSupported);
            Assert.Equal(
                TSpinRuleEvaluationStatus.UnsupportedRule,
                result.EvaluationStatus);
            Assert.True(result.Diagnostic?.Contains(
                "unsupported",
                StringComparison.OrdinalIgnoreCase) == true);
        }

        Assert.True(MovementRuleProfile.TetrioSrs.IsSupportedTetrioRecognitionProfile);
        Assert.True(MovementRuleProfile.TetrioSrsPlus.IsSupportedTetrioRecognitionProfile);
        Assert.False(new MovementRuleProfile(
            "renamed-profile",
            new SrsKickProvider()).IsSupportedTetrioRecognitionProfile);
        Assert.False(new MovementRuleProfile(
            "renamed-opt-in",
            new SrsKickProvider(),
            supportsTetrioSpinRecognition: true).IsSupportedTetrioRecognitionProfile);
        var invalidSrs = new SrsKickProvider((SrsKickVariant)byte.MaxValue);
        Assert.False(new MovementRuleProfile(
            invalidSrs.ProfileId,
            invalidSrs,
            supportsTetrioSpinRecognition: true).IsSupportedTetrioRecognitionProfile);
        var custom = new DirectOnlyKickProvider("custom:TETR.IO-room");
        Assert.True(new MovementRuleProfile(
            custom.ProfileId,
            custom,
            supportsTetrioSpinRecognition: true).IsSupportedTetrioRecognitionProfile);
    }

    private static void IncomingEdge()
    {
        var pose = TetrominoGeometry.CreatePose(CellKind.T, RotationState.Spawn, 3, 0);
        var resolver = new FinalRotationEdgeResolver();
        var edges = resolver.FindIncomingEdges(
            new BoardSnapshot(), pose, MovementRuleProfile.TetrioSrsPlus);
        Assert.True(edges.Any(edge => edge.KickEvidence.Attempt.IsDirect));
        Assert.True(resolver.HasReachableFinalRotationEdge(
            new BoardSnapshot(), pose, MovementRuleProfile.TetrioSrsPlus));
    }

    private static void EmptyBoardReachableLocks()
    {
        var enumerator = new ReachableLockEnumerator();
        var first = enumerator.Enumerate(
            new BoardSnapshot(), CellKind.T, MovementRuleProfile.TetrioSrsPlus);
        var second = enumerator.Enumerate(
            new BoardSnapshot(), CellKind.T, MovementRuleProfile.TetrioSrsPlus);

        Assert.Equal(34, first.Locks.Count);
        Assert.True(first.ReachableStateCount > first.Locks.Count);
        Assert.True(first.Locks.Any(static item => item.CanEndWithRotation));
        Assert.Equal(ReachabilitySignature(first), ReachabilitySignature(second));
        Assert.True(first.Locks.All(item => item.Pose.Cells.Any(cell => cell.Y == 0)));
    }

    private static void SealedStaticPoseIsUnreachable()
    {
        var board = new BoardSnapshot();
        for (var y = 4; y <= 6; y++)
        {
            // Leave a one-cell chimney so the fixture contains no completed
            // rows. Every T orientation is at least two cells wide, and the
            // three-row roof is thicker than every SRS/SRS+ vertical kick.
            for (var x = 0; x < board.Width - 1; x++)
            {
                board = board.WithCell(x, y, CellKind.Garbage);
            }
        }

        var sealedPose = TetrominoGeometry.CreatePose(
            CellKind.T, RotationState.Right, 3, 0);
        Assert.True(sealedPose.Cells.All(cell => !board.IsOccupied(cell.X, cell.Y)));
        Assert.True(sealedPose.Cells
            .Select(static cell => new GameplayGridPoint(cell.X, cell.Y - 1))
            .Any(cell => cell.Y < 0 || board.IsOccupied(cell.X, cell.Y)));
        Assert.True(new FinalRotationEdgeResolver().HasReachableFinalRotationEdge(
            board, sealedPose, MovementRuleProfile.TetrioSrsPlus));

        var result = new ReachableLockEnumerator().Enumerate(
            board, CellKind.T, MovementRuleProfile.TetrioSrsPlus);
        Assert.False(result.Locks.Any(item =>
            item.Pose.Rotation == sealedPose.Rotation &&
            item.Pose.OriginX == sealedPose.OriginX &&
            item.Pose.OriginY == sealedPose.OriginY));
    }

    private static string ReachabilitySignature(ReachabilityEnumeration result) =>
        string.Join('|', result.Locks.Select(item =>
            $"{item.Pose.Rotation}:{item.Pose.OriginX}:{item.Pose.OriginY}=" +
            string.Join(',', item.RotationEndEdges.Select(edge =>
                $"{edge.Kind}:{edge.From}:{edge.KickEvidence.OverallAttemptIndex}"))));

    private static BoardSnapshot Board(params GameplayGridPoint[] occupied)
    {
        var board = new BoardSnapshot();
        foreach (var point in occupied)
        {
            board = board.WithCell(point.X, point.Y, CellKind.Garbage);
        }

        return board;
    }

    private sealed class DirectOnlyKickProvider(string profileId) : IRotationKickProvider
    {
        private static readonly IReadOnlyList<RotationKickAttempt> Direct =
            [new RotationKickAttempt(KickOffset.Zero, 0, null)];

        public string ProfileId { get; } = profileId;

        public IReadOnlyList<RotationKickAttempt> GetKickAttempts(
            CellKind piece,
            RotationState from,
            RotationState to)
        {
            _ = piece;
            _ = from;
            _ = to;
            return Direct;
        }
    }
}
