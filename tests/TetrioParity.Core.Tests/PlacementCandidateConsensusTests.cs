using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;

internal static class PlacementCandidateConsensusTests
{
    private static readonly ParityFrame SharedFrame = new(4, 4);

    internal static void Register(TestSuite suite)
    {
        suite.Run(
            "placement consensus confirms one raw state across every target recount",
            ConfirmsOneRawStateAcrossEveryTargetRecount);
        suite.Run(
            "placement consensus confirms one group across different raw phases",
            ConfirmsOneGroupAcrossDifferentRawPhases);
        suite.Run(
            "placement consensus flattens every target and is order independent",
            FlattensEveryTargetAndIsOrderIndependent);
        suite.Run(
            "placement consensus rejects different target frames",
            RejectsDifferentTargetFrames);
        suite.Run(
            "placement consensus rejects an unsafe candidate",
            RejectsUnsafeCandidate);
        suite.Run(
            "placement consensus rejects inconsistent exact metadata",
            RejectsInconsistentExactMetadata);
        suite.Run(
            "placement consensus rejects empty input and missing targets",
            RejectsEmptyInputAndMissingTargets);
    }

    private static void ConfirmsOneRawStateAcrossEveryTargetRecount()
    {
        var raw = new PtVector(3, -2);
        var consensus = new PlacementCandidateConsensusReducer().Reduce(
        [
            CreateExactResult(SharedFrame, raw, raw),
            CreateExactResult(SharedFrame, raw),
        ]);

        Assert.Equal(TransitionConsensusStatus.Confirmed, consensus.Status);
        Assert.Equal(raw, RequireValue(consensus.ConfirmedRawState, "confirmed raw state"));
        Assert.Equal(
            PttProjection.Project(raw),
            RequireValue(consensus.ConfirmedProjectedState, "confirmed projected state"));
        Assert.Equal(
            PttProjection.Project(raw).Group,
            RequireValue(consensus.ConfirmedGroup, "confirmed group"));
        Assert.Null(consensus.Diagnostic);
    }

    private static void ConfirmsOneGroupAcrossDifferentRawPhases()
    {
        var consensus = new PlacementCandidateConsensusReducer().Reduce(
        [
            CreateExactResult(SharedFrame, new PtVector(0, 0), new PtVector(0, 1)),
            CreateExactResult(SharedFrame, new PtVector(4, 1)),
        ]);

        Assert.Equal(TransitionConsensusStatus.GroupConfirmed, consensus.Status);
        Assert.Null(consensus.ConfirmedRawState);
        Assert.Null(consensus.ConfirmedProjectedState);
        Assert.Equal(
            PttGroup.GroupA,
            RequireValue(consensus.ConfirmedGroup, "group-confirmed group"));
    }

    private static void FlattensEveryTargetAndIsOrderIndependent()
    {
        var groupATargets = CreateExactResult(
            SharedFrame,
            new PtVector(0, 0),
            new PtVector(0, 1));
        var hiddenGroupBTarget = CreateExactResult(
            SharedFrame,
            new PtVector(4, 0),
            new PtVector(0, 2));
        var reducer = new PlacementCandidateConsensusReducer();

        var forward = reducer.Reduce([groupATargets, hiddenGroupBTarget]);
        var reverse = reducer.Reduce([
            CreateExactResult(
                SharedFrame,
                new PtVector(0, 2),
                new PtVector(4, 0)),
            CreateExactResult(
                SharedFrame,
                new PtVector(0, 1),
                new PtVector(0, 0)),
        ]);

        Assert.Equal(TransitionConsensusStatus.Conditional, forward.Status);
        Assert.Equal(forward.Status, reverse.Status);
        Assert.Equal(forward.Diagnostic!, reverse.Diagnostic!);
        Assert.Null(forward.ConfirmedRawState);
        Assert.Null(forward.ConfirmedProjectedState);
        Assert.Null(forward.ConfirmedGroup);
    }

    private static void RejectsDifferentTargetFrames()
    {
        var raw = new PtVector(0, 0);
        var consensus = new PlacementCandidateConsensusReducer().Reduce(
        [
            CreateExactResult(SharedFrame, raw),
            CreateExactResult(new ParityFrame(4, 5), raw),
        ]);

        AssertUnknown(consensus);
    }

    private static void RejectsUnsafeCandidate()
    {
        var consensus = new PlacementCandidateConsensusReducer().Reduce(
        [
            CreateExactResult(SharedFrame, new PtVector(0, 0)),
            CreateUnsafeResult(SharedFrame),
        ]);

        AssertUnknown(consensus);
    }

    private static void RejectsInconsistentExactMetadata()
    {
        var inconsistentTarget = new TargetTerrainTransition(
            SharedFrame,
            CreateParityAnalysis(new PtVector(0, 1), SharedFrame.ReferenceRow),
            PtAlgebra.Identity,
            PtAlgebra.Identity,
            new ProjectedTransform(1, 0),
            ProjectedTransitionClass.R0,
            TransitionScopeStatus.ExactAffine,
            null);
        var consensus = new PlacementCandidateConsensusReducer().Reduce(
        [
            CreateExactResult(SharedFrame, new PtVector(0, 0)),
            CreateResult([inconsistentTarget]),
        ]);

        AssertUnknown(consensus);
    }

    private static void RejectsEmptyInputAndMissingTargets()
    {
        var reducer = new PlacementCandidateConsensusReducer();

        AssertUnknown(reducer.Reduce([]));
        AssertUnknown(reducer.Reduce([CreateResult([])]));
    }

    private static TerrainTransitionResult CreateExactResult(
        ParityFrame targetFrame,
        params PtVector[] rawStates) =>
        CreateResult(rawStates
            .Select(raw => CreateExactTarget(targetFrame, raw))
            .ToArray());

    private static TerrainTransitionResult CreateResult(
        IReadOnlyList<TargetTerrainTransition> targets) =>
        new(
            1,
            SpinClearDisplayKind.Single,
            SharedFrame,
            CreateParityAnalysis(PtVector.Zero, SharedFrame.ReferenceRow),
            CreateParityAnalysis(PtVector.Zero, SharedFrame.ReferenceRow),
            PtVector.Zero,
            PtAlgebra.Identity,
            new ProjectedTransform(1, 0),
            ProjectedTransitionClass.R0,
            targets,
            [SharedFrame.ReferenceRow],
            TransitionScopeStatus.ExactAffine,
            null);

    private static TargetTerrainTransition CreateExactTarget(
        ParityFrame frame,
        PtVector raw)
    {
        var transform = new PtTransform(raw, V4Element.Identity);
        var projection = PttProjection.Project(transform);
        return new TargetTerrainTransition(
            frame,
            CreateParityAnalysis(raw, frame.ReferenceRow),
            transform,
            transform,
            projection,
            ProjectedTransitionClassifier.Classify(projection),
            TransitionScopeStatus.ExactAffine,
            null);
    }

    private static TerrainTransitionResult CreateUnsafeResult(ParityFrame frame)
    {
        var target = new TargetTerrainTransition(
            frame,
            null,
            null,
            null,
            null,
            null,
            TransitionScopeStatus.OutOfScope,
            "unsafe fixture");
        return new TerrainTransitionResult(
            1,
            SpinClearDisplayKind.Single,
            null,
            null,
            null,
            null,
            null,
            null,
            null,
            [target],
            [SharedFrame.ReferenceRow],
            TransitionScopeStatus.OutOfScope,
            "unsafe fixture");
    }

    private static ParityAnalysis CreateParityAnalysis(
        PtVector raw,
        int referenceRow) =>
        new(
            SharedFrame.AxisColumn,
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

    private static T RequireValue<T>(T? value, string name)
        where T : struct =>
        value ?? throw new InvalidOperationException("Missing " + name + ".");

    private static void AssertUnknown(TransitionConsensus consensus)
    {
        Assert.Equal(TransitionConsensusStatus.Unknown, consensus.Status);
        Assert.Null(consensus.ConfirmedRawState);
        Assert.Null(consensus.ConfirmedProjectedState);
        Assert.Null(consensus.ConfirmedGroup);
        Assert.True(!string.IsNullOrWhiteSpace(consensus.Diagnostic));
    }
}
