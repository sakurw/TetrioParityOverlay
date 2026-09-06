using System.Collections.ObjectModel;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Structural;

namespace TetrioParity.Search.Ordering;

/// <summary>The user-visible identity of the first locked piece in one route.</summary>
public readonly record struct FirstMoveKey(
    bool UsesHoldBeforePlacement,
    CellKind Piece,
    RotationState Rotation,
    int OriginX,
    int OriginY);

public enum OrderedTerminalKind
{
    PlannedGoal,
    EarlySetupTSpin,
}

/// <summary>
/// One actually reachable lock selected while ordering a structural placement
/// set. <see cref="Template"/> is null only for the planned terminal T.
/// </summary>
public sealed record OrderedPlacementStep(
    int TurnIndex,
    PieceFlowHoldAction HoldAction,
    PlacementPoseEvidence Pose,
    PlacedPieceTemplate? Template)
{
    public bool UsesHold => HoldAction != PieceFlowHoldAction.None;

    /// <summary>
    /// The concrete template is a deliberately parked setup piece. This is
    /// proof metadata only and is excluded from physical gameplay identity.
    /// </summary>
    public bool IsParking { get; init; }
}

/// <summary>
/// Options for the final ordered proof. Disabling relevance skips only the
/// exact removal/minimality pass; movement, spin, clear-row, and goal geometry
/// validation remain authoritative.
/// </summary>
public sealed record OrderedVerificationOptions(
    bool RequireConstructionRelevance = true,
    IReadOnlyCollection<int>? ParkingOccurrenceIds = null)
{
    public static OrderedVerificationOptions Strict { get; } = new();
}

/// <summary>One legal final-rotation edge and its profile-derived spin result.</summary>
public sealed record OrderedTSpinRoute(
    RotationEndEdge FinalRotationEdge,
    TSpinRuleResult SpinRuleResult);

/// <summary>An exact, ordered route ending at the first line-clearing T-spin.</summary>
public sealed class VerifiedOrderedConstruction
{
    private readonly IReadOnlyList<OrderedPlacementStep> _steps;
    private readonly IReadOnlyList<OrderedTSpinRoute> _routes;

    public VerifiedOrderedConstruction(
        OrderedTerminalKind terminalKind,
        TSpinGoal plannedGoal,
        IEnumerable<OrderedPlacementStep> steps,
        SearchBoard beforeTerminalBoard,
        IEnumerable<OrderedTSpinRoute> routes,
        LockedPlacementSimulationResult simulation,
        long equivalentPathCount = 1)
    {
        PlannedGoal = plannedGoal ?? throw new ArgumentNullException(nameof(plannedGoal));
        ArgumentNullException.ThrowIfNull(steps);
        var stepCopy = steps.ToArray();
        if (stepCopy.Length == 0 || stepCopy[^1].Pose.Piece != CellKind.T)
        {
            throw new ArgumentException("An ordered result must end in a T placement.", nameof(steps));
        }

        ArgumentNullException.ThrowIfNull(routes);
        var routeCopy = routes.ToArray();
        if (routeCopy.Length == 0 || routeCopy.Any(static route => !route.SpinRuleResult.IsSpin))
        {
            throw new ArgumentException(
                "An ordered result requires at least one accepted final-rotation T-spin route.",
                nameof(routes));
        }

        Simulation = simulation ?? throw new ArgumentNullException(nameof(simulation));
        if (!simulation.IsValid || simulation.AfterBoard is null ||
            simulation.ClearedRows.Count is < 1 or > 3)
        {
            throw new ArgumentException(
                "An ordered terminal requires a valid one-through-three-line simulation.",
                nameof(simulation));
        }

        if (equivalentPathCount <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(equivalentPathCount));
        }

        TerminalKind = terminalKind;
        _steps = new ReadOnlyCollection<OrderedPlacementStep>(stepCopy);
        BeforeTerminalBoard = beforeTerminalBoard;
        _routes = new ReadOnlyCollection<OrderedTSpinRoute>(routeCopy);
        EquivalentPathCount = equivalentPathCount;
        GameplayPathKey = CreateGameplayPathKey(stepCopy, simulation.ClearedRows);
        StableKey = $"{terminalKind}:{GameplayPathKey}";
    }

    public OrderedTerminalKind TerminalKind { get; }

    /// <summary>
    /// Goal which led to this search branch. For an early terminal, its actual
    /// terminal pose and rows are instead exposed by <see cref="TerminalStep"/>
    /// and <see cref="Simulation"/>.
    /// </summary>
    public TSpinGoal PlannedGoal { get; }

    /// <summary>Every consumed placement, including the terminal T.</summary>
    public IReadOnlyList<OrderedPlacementStep> Steps => _steps;

    public OrderedPlacementStep TerminalStep => _steps[^1];

    public PlacementPoseEvidence TerminalPose => TerminalStep.Pose;

    public SearchBoard BeforeTerminalBoard { get; }

    public IReadOnlyList<OrderedTSpinRoute> Routes => _routes;

    public LockedPlacementSimulationResult Simulation { get; }

    public int ActualTotalPieceCount => _steps.Count;

    public int ActualClearCount => Simulation.ClearedRows.Count;

    public TSpinClassification BestClassification => _routes.Any(
        static route => route.SpinRuleResult.Classification == TSpinClassification.Full)
            ? TSpinClassification.Full
            : TSpinClassification.Mini;

    public FirstMoveKey FirstMove => new(
        _steps[0].UsesHold,
        _steps[0].Pose.Piece,
        _steps[0].Pose.Rotation,
        _steps[0].Pose.OriginX,
        _steps[0].Pose.OriginY);

    /// <summary>
    /// Number of equivalent ordered prefixes, including reachable non-T
    /// rotation variants with identical occupied cells. The displayed pose is
    /// an actually reachable representative. This must not affect ranking.
    /// </summary>
    public long EquivalentPathCount { get; }

    public string StableKey { get; }

    /// <summary>
    /// Physical ordered path identity. Unlike <see cref="StableKey"/>, this
    /// excludes whether the same endpoint was discovered as a planned or early
    /// terminal, so search provenance cannot duplicate gameplay paths.
    /// </summary>
    public string GameplayPathKey { get; }

    /// <summary>
    /// Builds the authoritative transition consumed by the shared parity
    /// engine. The route changes spin metadata only; terrain math is derived
    /// from exact cells, actual rows, and before/after boards.
    /// </summary>
    public LockedPlacementTransition CreatePlacementTransition(
        OrderedTSpinRoute? selectedRoute = null)
    {
        var route = selectedRoute ?? _routes[0];
        if (!_routes.Contains(route))
        {
            throw new ArgumentException("The selected route does not belong to this terminal.", nameof(selectedRoute));
        }

        var edge = route.FinalRotationEdge;
        var kick = edge.KickEvidence;
        var placedCells = TerminalPose.Cells
            .Select(static point => new GridPoint(point.X, point.Y))
            .ToArray();
        var evidence = new SpinEvidence
        {
            LastSuccessfulActionWasRotation = true,
            FromRotationQuarterTurns = (int)edge.From.Rotation,
            FinalRotationQuarterTurns = (int)TerminalPose.Rotation,
            FinalOrigin = new GridPoint(TerminalPose.OriginX, TerminalPose.OriginY),
            RotationEndOrigin = new GridPoint(edge.To.OriginX, edge.To.OriginY),
            KickIndex = kick.OverallAttemptIndex,
            RotationKickOffset = kick.Offset,
            DirectExcludedKickIndex = kick.DirectExcludedIndex,
            MovementRuleProfileId = kick.MovementProfileId,
            FinalRotationKick = kick,
            IsMini = route.SpinRuleResult.Classification == TSpinClassification.Mini,
        };

        return new LockedPlacementTransition(
            BeforeTerminalBoard.ToBoardSnapshot(),
            Simulation.AfterBoard!,
            CellKind.T,
            placedCells,
            Simulation.ClearedRows,
            evidence,
            TerminalPose);
    }

    private static string CreateGameplayPathKey(
        IReadOnlyList<OrderedPlacementStep> steps,
        IReadOnlyList<int> clearedRows) =>
        string.Join(
            '>',
            steps.Select(static step =>
                $"{step.TurnIndex}:{step.HoldAction}:{step.Pose.Piece}:" +
                $"{step.Pose.Rotation}:{step.Pose.OriginX}:{step.Pose.OriginY}")) +
        $":rows={string.Join(',', clearedRows)}";
}

public sealed record OrderedVerificationDiagnostics(
    long VisitedStates,
    long TranspositionHits,
    long ReachabilityEnumerations,
    long ReachabilityCacheHits,
    long PlacementAttempts,
    long UnreachablePlacementPrunes,
    long IntermediateLineClearPrunes,
    long TerminalPoseChecks,
    long ReachableTerminalTs,
    long EarlyTerminalCandidates,
    long RelevanceChecks,
    long RelevancePrunes)
{
    public TetrioParity.Search.Models.SafePruningMetrics Pruning { get; init; } = new();
}

public sealed class OrderedConstructionResult
{
    private readonly IReadOnlyList<VerifiedOrderedConstruction> _constructions;

    public OrderedConstructionResult(
        IEnumerable<VerifiedOrderedConstruction> constructions,
        OrderedVerificationDiagnostics diagnostics)
    {
        ArgumentNullException.ThrowIfNull(constructions);
        _constructions = new ReadOnlyCollection<VerifiedOrderedConstruction>(
            constructions
                .OrderBy(static item => item.ActualTotalPieceCount)
                .ThenBy(static item => item.StableKey, StringComparer.Ordinal)
                .ToArray());
        Diagnostics = diagnostics ?? throw new ArgumentNullException(nameof(diagnostics));
    }

    public IReadOnlyList<VerifiedOrderedConstruction> Constructions => _constructions;

    public IReadOnlyList<VerifiedOrderedConstruction> Candidates => _constructions;

    public OrderedVerificationDiagnostics Diagnostics { get; }

    /// <summary>Cancellation throws; an ordinary returned result is exhaustive.</summary>
    public bool IsComplete => true;
}

public interface IOrderedConstructionVerifier
{
    OrderedConstructionResult Verify(
        SearchBoard initialBoard,
        TSpinGoal goal,
        IReadOnlyList<PlacedPieceTemplate> selectedPlacements,
        PieceFlowPlan pieceFlowPlan,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        CancellationToken cancellationToken = default);
}
