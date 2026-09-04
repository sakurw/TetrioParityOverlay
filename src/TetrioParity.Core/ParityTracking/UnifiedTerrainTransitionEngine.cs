using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;

namespace TetrioParity.Core.ParityTracking;

/// <summary>Runs every locked T placement through one terrain-transition path.</summary>
public interface IUnifiedTerrainTransitionEngine
{
    /// <summary>Analyzes actual placement evidence and fails closed when unsafe.</summary>
    TerrainTransitionResult Analyze(TerrainTransitionRequest request);
}

/// <summary>
/// Unified TSS/TSD/TST transition engine. Display kind is derived only after
/// actual rows are detected and is never used to select a parity equation.
/// </summary>
public sealed class UnifiedTerrainTransitionEngine : IUnifiedTerrainTransitionEngine
{
    private readonly ILockedPlacementSimulator _simulator;
    private readonly IFixedWellValidator _wellValidator;
    private readonly IFrameAwareParityAnalyzer _analyzer;
    private readonly IPlacedCellParityCalculator _placedCellCalculator;
    private readonly ILineClearParityOperator _lineClearOperator;
    private readonly IFrameRebaseResolver _rebaseResolver;

    /// <summary>Creates an engine with independently replaceable pure components.</summary>
    public UnifiedTerrainTransitionEngine(
        ILockedPlacementSimulator? simulator = null,
        IFixedWellValidator? wellValidator = null,
        IFrameAwareParityAnalyzer? analyzer = null,
        IPlacedCellParityCalculator? placedCellCalculator = null,
        ILineClearParityOperator? lineClearOperator = null,
        IFrameRebaseResolver? rebaseResolver = null)
    {
        _simulator = simulator ?? new LockedPlacementSimulator();
        _wellValidator = wellValidator ?? new FixedWellValidator();
        _analyzer = analyzer ?? new CheckerboardParityAnalyzer();
        _placedCellCalculator = placedCellCalculator ?? new PlacedCellParityCalculator();
        _lineClearOperator = lineClearOperator ?? new LineClearParityOperator();
        _rebaseResolver = rebaseResolver ?? new FrameRebaseResolver(_analyzer);
    }

    /// <inheritdoc />
    public TerrainTransitionResult Analyze(TerrainTransitionRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var placement = request.Placement;
        var simulation = _simulator.Simulate(
            placement.BeforeBoard,
            placement.Piece,
            placement.PlacedCells);
        if (!simulation.IsValid ||
            simulation.PreClearBoard is null ||
            simulation.AfterBoard is null)
        {
            return NonExact(
                request,
                0,
                Array.Empty<int>(),
                TransitionScopeStatus.Invalid,
                simulation.Diagnostic ?? "The locked placement could not be simulated.");
        }

        var actualRows = simulation.ClearedRows;
        var actualCount = actualRows.Count;
        var suppliedRowsDiagnostic = ValidateSuppliedRows(
            placement.ClearedRows,
            placement.BeforeBoard.Height,
            actualRows);
        if (suppliedRowsDiagnostic is not null)
        {
            return NonExact(
                request,
                actualCount,
                actualRows,
                TransitionScopeStatus.Invalid,
                suppliedRowsDiagnostic);
        }

        if (!OccupancyEquals(simulation.AfterBoard, placement.AfterBoard))
        {
            return NonExact(
                request,
                actualCount,
                actualRows,
                TransitionScopeStatus.Invalid,
                "The supplied post-board does not match simulated collapse occupancy.");
        }

        if (placement.BeforeBoard.Width != BoardSnapshot.StandardWidth)
        {
            return NonExact(
                request,
                actualCount,
                actualRows,
                TransitionScopeStatus.OutOfScope,
                $"Exact transitions require a {BoardSnapshot.StandardWidth}-wide board.");
        }

        if (actualCount == 0)
        {
            return DirectRecountOnly(
                request,
                actualCount,
                actualRows,
                simulation.AfterBoard,
                "A zero-clear placement has no canonical event reference row in version one.");
        }

        if (actualCount > 3)
        {
            return NonExact(
                request,
                actualCount,
                actualRows,
                TransitionScopeStatus.OutOfScope,
                "Version one supports one through three actual clears.");
        }

        if (!AreContiguous(actualRows))
        {
            return DirectRecountOnly(
                request,
                actualCount,
                actualRows,
                simulation.AfterBoard,
                "Non-contiguous clears do not share the common affine line-clear operator.");
        }

        var referenceRow = actualRows[0];
        var well = _wellValidator.Validate(
            placement.BeforeBoard,
            referenceRow,
            request.ExpectedAxisColumn);
        if (well.ScopeStatus != TransitionScopeStatus.ExactAffine ||
            well.AxisColumn is not { } axis)
        {
            return NonExact(
                request,
                actualCount,
                actualRows,
                well.ScopeStatus,
                well.Diagnostic ?? "The fixed-well axis was not uniquely resolved.");
        }

        var eventFrame = new ParityFrame(axis, referenceRow);
        ParityAnalysis sourceParity;
        ParityAnalysis postParity;
        PtVector contribution;
        PtTransform eventTransform;
        try
        {
            sourceParity = _analyzer.Analyze(placement.BeforeBoard, eventFrame);
            postParity = _analyzer.Analyze(placement.AfterBoard, eventFrame);
            contribution = _placedCellCalculator.Calculate(
                placement.BeforeBoard,
                eventFrame,
                placement.PlacedCells);
            eventTransform = _lineClearOperator.CreateTransform(actualCount, contribution);
        }
        catch (Exception exception) when (
            exception is ArgumentException or ArithmeticException)
        {
            return NonExact(
                request,
                actualCount,
                actualRows,
                TransitionScopeStatus.Invalid,
                $"Event calculation rejected its inputs: {exception.Message}",
                eventFrame);
        }

        var sourceRaw = FrameRebaseResolver.ToRaw(sourceParity);
        var postRaw = FrameRebaseResolver.ToRaw(postParity);
        var predicted = PtAlgebra.Apply(eventTransform, sourceRaw);
        if (predicted != postRaw)
        {
            return CreateResult(
                request,
                actualCount,
                actualRows,
                eventFrame,
                sourceParity,
                postParity,
                contribution,
                null,
                null,
                null,
                UnavailableTargets(
                    request.TargetFrames,
                    TransitionScopeStatus.Invalid,
                    "No target transform is safe after an event recount mismatch."),
                TransitionScopeStatus.Invalid,
                $"Raw event prediction ({predicted.Even},{predicted.Odd}) differs from direct recount ({postRaw.Even},{postRaw.Odd}).");
        }

        var eventProjection = PttProjection.Project(eventTransform);
        var eventClass = ProjectedTransitionClassifier.Classify(eventProjection);
        var targets = ResolveTargets(
            request.TargetFrames,
            placement.AfterBoard,
            eventFrame,
            sourceRaw,
            eventTransform);
        var overallStatus = AggregateStatus(
            TransitionScopeStatus.ExactAffine,
            targets);
        var diagnostic = overallStatus == TransitionScopeStatus.ExactAffine
            ? null
            : "At least one requested target frame is not an exact same-axis rebase.";

        return CreateResult(
            request,
            actualCount,
            actualRows,
            eventFrame,
            sourceParity,
            postParity,
            contribution,
            eventTransform,
            eventProjection,
            eventClass,
            targets,
            overallStatus,
            diagnostic);
    }

    private IReadOnlyList<TargetTerrainTransition> ResolveTargets(
        IReadOnlyList<ParityFrame> targetFrames,
        BoardSnapshot postBoard,
        ParityFrame eventFrame,
        PtVector eventSourceRaw,
        PtTransform eventTransform)
    {
        var results = new List<TargetTerrainTransition>(targetFrames.Count);
        foreach (var targetFrame in targetFrames)
        {
            var rebase = _rebaseResolver.Resolve(postBoard, eventFrame, targetFrame);
            if (rebase.ScopeStatus != TransitionScopeStatus.ExactAffine ||
                rebase.TargetParity is null ||
                rebase.RebaseTransform is not { } rebaseTransform)
            {
                results.Add(new TargetTerrainTransition(
                    targetFrame,
                    rebase.TargetParity,
                    null,
                    null,
                    null,
                    null,
                    rebase.ScopeStatus,
                    rebase.Diagnostic));
                continue;
            }

            var total = PtAlgebra.Compose(rebaseTransform, eventTransform);
            var targetRaw = FrameRebaseResolver.ToRaw(rebase.TargetParity);
            if (PtAlgebra.Apply(total, eventSourceRaw) != targetRaw)
            {
                results.Add(new TargetTerrainTransition(
                    targetFrame,
                    rebase.TargetParity,
                    null,
                    null,
                    null,
                    null,
                    TransitionScopeStatus.Invalid,
                    "Compose(rebase,event) failed the target raw recount invariant."));
                continue;
            }

            var projection = PttProjection.Project(total);
            results.Add(new TargetTerrainTransition(
                targetFrame,
                rebase.TargetParity,
                rebaseTransform,
                total,
                projection,
                ProjectedTransitionClassifier.Classify(projection),
                TransitionScopeStatus.ExactAffine,
                null));
        }

        return results;
    }

    private static TransitionScopeStatus AggregateStatus(
        TransitionScopeStatus eventStatus,
        IReadOnlyList<TargetTerrainTransition> targets)
    {
        if (eventStatus == TransitionScopeStatus.Invalid ||
            targets.Any(candidate => candidate.ScopeStatus == TransitionScopeStatus.Invalid))
        {
            return TransitionScopeStatus.Invalid;
        }

        if (eventStatus == TransitionScopeStatus.Ambiguous ||
            targets.Any(candidate => candidate.ScopeStatus == TransitionScopeStatus.Ambiguous))
        {
            return TransitionScopeStatus.Ambiguous;
        }

        if (eventStatus == TransitionScopeStatus.OutOfScope ||
            targets.Any(candidate => candidate.ScopeStatus == TransitionScopeStatus.OutOfScope))
        {
            return TransitionScopeStatus.OutOfScope;
        }

        if (eventStatus == TransitionScopeStatus.DirectRecountOnly ||
            targets.Any(candidate => candidate.ScopeStatus == TransitionScopeStatus.DirectRecountOnly))
        {
            return TransitionScopeStatus.DirectRecountOnly;
        }

        return TransitionScopeStatus.ExactAffine;
    }

    private static string? ValidateSuppliedRows(
        IReadOnlyList<int> suppliedRows,
        int boardHeight,
        IReadOnlyList<int> actualRows)
    {
        if (suppliedRows.Any(row => row < 0 || row >= boardHeight))
        {
            return "A supplied clear row lies outside the board.";
        }

        if (suppliedRows.Count != suppliedRows.Distinct().Count())
        {
            return "Supplied clear rows contain duplicates.";
        }

        var normalized = suppliedRows.Order().ToArray();
        return normalized.SequenceEqual(actualRows)
            ? null
            : $"Supplied clear rows [{string.Join(',', normalized)}] do not match detected rows [{string.Join(',', actualRows)}].";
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

    private static bool AreContiguous(IReadOnlyList<int> rows)
    {
        for (var index = 1; index < rows.Count; index++)
        {
            if (rows[index] != rows[index - 1] + 1)
            {
                return false;
            }
        }

        return true;
    }

    private static TerrainTransitionResult NonExact(
        TerrainTransitionRequest request,
        int actualCount,
        IReadOnlyList<int> actualRows,
        TransitionScopeStatus status,
        string diagnostic,
        ParityFrame? eventFrame = null) =>
        CreateResult(
            request,
            actualCount,
            actualRows,
            eventFrame,
            null,
            null,
            null,
            null,
            null,
            null,
            UnavailableTargets(request.TargetFrames, status, diagnostic),
            status,
            diagnostic);

    private TerrainTransitionResult DirectRecountOnly(
        TerrainTransitionRequest request,
        int actualCount,
        IReadOnlyList<int> actualRows,
        BoardSnapshot simulatedAfterBoard,
        string diagnostic)
    {
        var targets = new List<TargetTerrainTransition>(request.TargetFrames.Count);
        foreach (var frame in request.TargetFrames)
        {
            if (frame.AxisColumn < 0 || frame.AxisColumn >= simulatedAfterBoard.Width ||
                frame.ReferenceRow < 0 || frame.ReferenceRow >= simulatedAfterBoard.Height)
            {
                targets.Add(new TargetTerrainTransition(
                    frame,
                    null,
                    null,
                    null,
                    null,
                    null,
                    TransitionScopeStatus.Invalid,
                    "The direct-recount target frame lies outside the board."));
                continue;
            }

            targets.Add(new TargetTerrainTransition(
                frame,
                _analyzer.Analyze(simulatedAfterBoard, frame),
                null,
                null,
                null,
                null,
                TransitionScopeStatus.DirectRecountOnly,
                diagnostic));
        }

        var overallStatus = AggregateStatus(
            TransitionScopeStatus.DirectRecountOnly,
            targets);
        var overallDiagnostic = overallStatus == TransitionScopeStatus.DirectRecountOnly
            ? diagnostic
            : targets.FirstOrDefault(target => target.ScopeStatus == overallStatus)?.Diagnostic
                ?? diagnostic;

        return CreateResult(
            request,
            actualCount,
            actualRows,
            null,
            null,
            null,
            null,
            null,
            null,
            null,
            targets,
            overallStatus,
            overallDiagnostic);
    }

    private static TerrainTransitionResult CreateResult(
        TerrainTransitionRequest request,
        int actualCount,
        IReadOnlyList<int> actualRows,
        ParityFrame? eventFrame,
        ParityAnalysis? sourceParity,
        ParityAnalysis? postParity,
        PtVector? contribution,
        PtTransform? eventTransform,
        ProjectedTransform? eventProjection,
        ProjectedTransitionClass? eventClass,
        IReadOnlyList<TargetTerrainTransition> targets,
        TransitionScopeStatus status,
        string? diagnostic) => new(
            actualCount,
            DisplayKind(actualCount),
            eventFrame,
            sourceParity,
            postParity,
            contribution,
            eventTransform,
            eventProjection,
            eventClass,
            targets,
            actualRows,
            status,
            diagnostic,
            request.Placement.SpinEvidence);

    private static IReadOnlyList<TargetTerrainTransition> UnavailableTargets(
        IReadOnlyList<ParityFrame> targetFrames,
        TransitionScopeStatus status,
        string diagnostic) => targetFrames
        .Select(frame => new TargetTerrainTransition(
            frame,
            null,
            null,
            null,
            null,
            null,
            status,
            diagnostic))
        .ToArray();

    private static SpinClearDisplayKind DisplayKind(int actualCount) => actualCount switch
    {
        1 => SpinClearDisplayKind.Single,
        2 => SpinClearDisplayKind.Double,
        3 => SpinClearDisplayKind.Triple,
        _ => SpinClearDisplayKind.Other,
    };
}

/// <summary>Reduces all target candidates without selecting one by ordering.</summary>
public interface ITransitionConsensusReducer
{
    /// <summary>Returns confirmed, group-confirmed, conditional, or unknown.</summary>
    TransitionConsensus Reduce(TerrainTransitionResult result);
}

/// <summary>
/// Compares directly recounted target states. It reports certainty only when
/// every requested candidate is exact; no leftmost or display-kind tie-break is
/// applied.
/// </summary>
public sealed class TransitionConsensusReducer : ITransitionConsensusReducer
{
    /// <inheritdoc />
    public TransitionConsensus Reduce(TerrainTransitionResult result)
    {
        ArgumentNullException.ThrowIfNull(result);
        if (result.ScopeStatus != TransitionScopeStatus.ExactAffine ||
            result.Targets.Count == 0 ||
            result.EventFrame is null ||
            result.SourceParity is null ||
            result.CanonicalPostParity is null ||
            result.PlacedPieceContribution is null ||
            result.EventTransform is null ||
            result.EventProjection is null ||
            result.EventClass is null ||
            result.Targets.Any(target =>
                target.ScopeStatus != TransitionScopeStatus.ExactAffine ||
                target.TargetParity is null ||
                target.RebaseTransform is null ||
                target.TotalTransform is null ||
                target.Projection is null ||
                target.TransitionClass is null))
        {
            return new(
                TransitionConsensusStatus.Unknown,
                null,
                null,
                null,
                "Consensus requires at least one exact target and no unsafe candidates.");
        }

        if (!HasConsistentTransformMetadata(result))
        {
            return new(
                TransitionConsensusStatus.Unknown,
                null,
                null,
                null,
                "Exact target transform metadata is incomplete or internally inconsistent.");
        }

        var rawStates = result.Targets
            .Select(target => FrameRebaseResolver.ToRaw(target.TargetParity!))
            .ToArray();
        var projectedStates = rawStates.Select(PttProjection.Project).ToArray();
        if (rawStates.All(state => state == rawStates[0]))
        {
            return new(
                TransitionConsensusStatus.Confirmed,
                rawStates[0],
                projectedStates[0],
                projectedStates[0].Group,
                null);
        }

        if (projectedStates.All(state => state.Group == projectedStates[0].Group))
        {
            return new(
                TransitionConsensusStatus.GroupConfirmed,
                null,
                null,
                projectedStates[0].Group,
                "All candidates remain in one PTT group but have different phases.");
        }

        return new(
            TransitionConsensusStatus.Conditional,
            null,
            null,
            null,
            "Exact candidates lead to different PTT groups; present every condition.");
    }

    private static bool HasConsistentTransformMetadata(
        TerrainTransitionResult result)
    {
        try
        {
            var eventTransform = result.EventTransform!.Value;
            var eventProjection = result.EventProjection!.Value;
            if (PttProjection.Project(eventTransform) != eventProjection ||
                ProjectedTransitionClassifier.Classify(eventProjection) != result.EventClass!.Value)
            {
                return false;
            }

            var sourceRaw = FrameRebaseResolver.ToRaw(result.SourceParity!);
            var canonicalPostRaw = FrameRebaseResolver.ToRaw(result.CanonicalPostParity!);
            if (PtAlgebra.Apply(eventTransform, sourceRaw) != canonicalPostRaw)
            {
                return false;
            }

            foreach (var target in result.Targets)
            {
                var rebase = target.RebaseTransform!.Value;
                var total = target.TotalTransform!.Value;
                var projection = target.Projection!.Value;
                if (PtAlgebra.Compose(rebase, eventTransform) != total ||
                    PttProjection.Project(total) != projection ||
                    ProjectedTransitionClassifier.Classify(projection) != target.TransitionClass!.Value ||
                    PtAlgebra.Apply(total, sourceRaw) !=
                        FrameRebaseResolver.ToRaw(target.TargetParity!))
                {
                    return false;
                }
            }

            return true;
        }
        catch (Exception exception) when (
            exception is ArgumentException or ArithmeticException or InvalidOperationException)
        {
            return false;
        }
    }
}
