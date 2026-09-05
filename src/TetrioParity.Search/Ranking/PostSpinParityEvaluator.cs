using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Ordering;

namespace TetrioParity.Search.Ranking;

public interface IPostSpinFrameResolver
{
    PostSpinFrameResolution Resolve(BoardSnapshot afterBoard);
}

/// <summary>
/// Re-runs the ordinary board frame selectors after collapse. The selected
/// next-frame axis is never reused as evidence for the earlier event axis.
/// </summary>
public sealed class PostSpinFrameResolver : IPostSpinFrameResolver
{
    private readonly IAxisSelector _axisSelector;
    private readonly IReferenceRowSelector _referenceRowSelector;

    public PostSpinFrameResolver(
        IAxisSelector? axisSelector = null,
        IReferenceRowSelector? referenceRowSelector = null)
    {
        _axisSelector = axisSelector ?? new DeepestColumnAxisSelector();
        _referenceRowSelector = referenceRowSelector ?? new AdjacentColumnsReferenceRowSelector();
    }

    public PostSpinFrameResolution Resolve(BoardSnapshot afterBoard)
    {
        ArgumentNullException.ThrowIfNull(afterBoard);
        var axis = _axisSelector.Select(afterBoard);
        var surface = afterBoard.GetSurfaceHeight(axis);
        var referenceRow = _referenceRowSelector.Select(afterBoard, axis);
        if (referenceRow is not { } row)
        {
            return new(
                PostSpinFrameResolutionStatus.ReferenceRowUnavailable,
                axis,
                surface,
                null,
                "The post-spin board has no adjacent-column reference row for its deepest axis.");
        }

        return new(
            PostSpinFrameResolutionStatus.Resolved,
            axis,
            surface,
            new ParityFrame(axis, row),
            null);
    }
}

public interface IOrderedParityEvaluator
{
    RankedTerminalPath Evaluate(
        VerifiedOrderedConstruction construction,
        int? knownEventAxisColumn = null,
        int? inputCost = null);
}

public interface IDirectTerrainEvaluator
{
    DirectTerrainAssessment Evaluate(BoardSnapshot board);
}

/// <summary>Evaluates the ordinary current-board quality with the same frame and residue rules.</summary>
public sealed class DirectTerrainEvaluator : IDirectTerrainEvaluator
{
    private readonly IPostSpinFrameResolver _frameResolver;
    private readonly IFrameAwareParityAnalyzer _analyzer;
    private readonly ITerrainQualityClassifier _qualityClassifier;

    public DirectTerrainEvaluator(
        IPostSpinFrameResolver? frameResolver = null,
        IFrameAwareParityAnalyzer? analyzer = null,
        ITerrainQualityClassifier? qualityClassifier = null)
    {
        _frameResolver = frameResolver ?? new PostSpinFrameResolver();
        _analyzer = analyzer ?? new CheckerboardParityAnalyzer();
        _qualityClassifier = qualityClassifier ?? new TerrainQualityClassifier();
    }

    public DirectTerrainAssessment Evaluate(BoardSnapshot board)
    {
        ArgumentNullException.ThrowIfNull(board);
        var resolution = _frameResolver.Resolve(board);
        if (resolution.Frame is not { } frame)
        {
            return new(resolution, null, TerrainQuality.Unknown);
        }

        var parity = _analyzer.Analyze(board, frame);
        return new(resolution, parity, _qualityClassifier.Classify(parity));
    }
}

/// <summary>
/// Sends every ordered terminal through the shared event engine, then derives
/// ranking quality independently from the exact post-collapse board.
/// </summary>
public sealed class OrderedParityEvaluator : IOrderedParityEvaluator
{
    private readonly IUnifiedTerrainTransitionEngine _transitionEngine;
    private readonly IPostSpinFrameResolver _frameResolver;
    private readonly IFrameAwareParityAnalyzer _directAnalyzer;
    private readonly ITerrainQualityClassifier _qualityClassifier;

    public OrderedParityEvaluator(
        IUnifiedTerrainTransitionEngine? transitionEngine = null,
        IPostSpinFrameResolver? frameResolver = null,
        IFrameAwareParityAnalyzer? directAnalyzer = null,
        ITerrainQualityClassifier? qualityClassifier = null)
    {
        _transitionEngine = transitionEngine ?? new UnifiedTerrainTransitionEngine();
        _frameResolver = frameResolver ?? new PostSpinFrameResolver();
        _directAnalyzer = directAnalyzer ?? new CheckerboardParityAnalyzer();
        _qualityClassifier = qualityClassifier ?? new TerrainQualityClassifier();
    }

    public RankedTerminalPath Evaluate(
        VerifiedOrderedConstruction construction,
        int? knownEventAxisColumn = null,
        int? inputCost = null)
    {
        ArgumentNullException.ThrowIfNull(construction);
        if (knownEventAxisColumn is < 0 or >= BoardSnapshot.StandardWidth)
        {
            throw new ArgumentOutOfRangeException(nameof(knownEventAxisColumn));
        }

        var afterBoard = construction.Simulation.AfterBoard
            ?? throw new ArgumentException("The verified terminal has no after-board.", nameof(construction));
        var frameResolution = _frameResolver.Resolve(afterBoard);
        var targetFrames = frameResolution.Frame is { } frame
            ? new[] { frame }
            : Array.Empty<ParityFrame>();

        // A planned lower-band axis is independent evidence. An early setup
        // T-spin must not inherit that future goal's axis. In particular, the
        // post-board selector's deterministic leftmost tie-break is never used
        // to resolve a floor-level event axis.
        var expectedEventAxis = knownEventAxisColumn;
        if (expectedEventAxis is null &&
            construction.TerminalKind == OrderedTerminalKind.PlannedGoal)
        {
            expectedEventAxis = construction.PlannedGoal.LowerBandAxisColumn;
        }

        var transition = _transitionEngine.Analyze(new TerrainTransitionRequest(
            construction.CreatePlacementTransition(),
            targetFrames,
            expectedEventAxis));

        // Absence of a FUTURE TSD reference is not absence of this verified
        // event's post-board evaluation. Preserve the usual next-frame method
        // whenever available; otherwise use only the engine's proven canonical
        // frame, never a guessed post-board axis or an arbitrary floor row.
        if (frameResolution.Frame is null &&
            transition.ScopeStatus == TransitionScopeStatus.ExactAffine &&
            transition.EventFrame is { } eventFrame &&
            transition.CanonicalPostParity is not null)
        {
            frameResolution = new(PostSpinFrameResolutionStatus.ResolvedEventFrame,
                eventFrame.AxisColumn, afterBoard.GetSurfaceHeight(eventFrame.AxisColumn), eventFrame,
                "No next-TSD frame; post-spin quality is recounted in the proven event frame.");
        }

        ParityAnalysis? directParity = null;
        var quality = TerrainQuality.Unknown;
        var certainty = ParityEvaluationCertainty.Unknown;
        string? diagnostic = transition.ScopeStatus == TransitionScopeStatus.Invalid
            ? transition.Diagnostic ?? "The unified transition engine rejected the terminal evidence."
            : frameResolution.Diagnostic;
        if (frameResolution.Frame is { } targetFrame)
        {
            directParity = _directAnalyzer.Analyze(afterBoard, targetFrame);
            if (transition.ScopeStatus == TransitionScopeStatus.Invalid)
            {
                // A board/row/event inconsistency invalidates the candidate;
                // retaining the recount is useful for diagnosis but unsafe for rank.
                diagnostic = transition.Diagnostic ??
                    "The unified transition engine rejected the terminal evidence.";
            }
            else
            {
                quality = _qualityClassifier.Classify(directParity);
                certainty = IsExactTransitionTarget(transition, targetFrame, directParity)
                    ? ParityEvaluationCertainty.ExactAffine
                    : ParityEvaluationCertainty.QualityConfirmed;
                diagnostic = frameResolution.Status == PostSpinFrameResolutionStatus.ResolvedEventFrame
                    ? frameResolution.Diagnostic
                    : certainty == ParityEvaluationCertainty.ExactAffine
                    ? null
                    : transition.Diagnostic ??
                        "Post-spin quality is directly confirmed, but no exact affine transition is available.";
            }
        }

        return new RankedTerminalPath(
            construction,
            new PostSpinParityAssessment(
                transition,
                frameResolution,
                directParity,
                quality,
                certainty,
                diagnostic),
            inputCost);
    }

    private static bool IsExactTransitionTarget(
        TerrainTransitionResult transition,
        ParityFrame frame,
        ParityAnalysis directParity)
    {
        if (transition.ScopeStatus != TransitionScopeStatus.ExactAffine)
        {
            return false;
        }

        if (transition.EventFrame == frame && transition.CanonicalPostParity is { } eventParity)
            return SameRecount(eventParity, directParity);

        var matching = transition.Targets
            .Where(target => target.TargetFrame == frame)
            .ToArray();
        return matching.Length == 1 &&
            matching[0].ScopeStatus == TransitionScopeStatus.ExactAffine &&
            matching[0].TargetParity is { } targetParity &&
            SameRecount(targetParity, directParity);
    }

    private static bool SameRecount(ParityAnalysis left, ParityAnalysis right) =>
        left.AxisColumn == right.AxisColumn &&
        left.ReferenceRow == right.ReferenceRow &&
        left.Left.Difference == right.Left.Difference &&
        left.Right.Difference == right.Right.Difference;
}
