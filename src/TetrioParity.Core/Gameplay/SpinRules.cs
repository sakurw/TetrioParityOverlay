using System.Collections.ObjectModel;
using TetrioParity.Core.Domain;

namespace TetrioParity.Core.Gameplay;

public enum SpinRecognitionRule : byte
{
    ThreeCorner,
    ThreeCornerOrImmobile,
}

public enum MiniPolicy : byte
{
    FrontCorners,
    AlwaysFull,
    AlwaysMini,
}

/// <summary>An exact movement-profile kick that promotes a Mini to Full.</summary>
public sealed record SpinUpgradeRule(
    string MovementProfileId,
    RotationTransition Transition,
    int DirectExcludedKickIndex,
    KickOffset RequiredOffset)
{
    public bool IsWellFormed =>
        !string.IsNullOrWhiteSpace(MovementProfileId) &&
        Enum.IsDefined(Transition.From) &&
        Enum.IsDefined(Transition.To) &&
        Transition.From != Transition.To &&
        DirectExcludedKickIndex >= 0;

    public bool Matches(RotationKickEvidence evidence) =>
        IsWellFormed &&
        string.Equals(MovementProfileId, evidence.MovementProfileId, StringComparison.Ordinal) &&
        Transition == evidence.Transition &&
        evidence.DirectExcludedIndex == DirectExcludedKickIndex &&
        evidence.Offset == RequiredOffset;
}

/// <summary>TETR.IO T-spin recognition and Mini-classification policy.</summary>
public sealed record SpinRuleProfile
{
    public SpinRuleProfile(
        string id,
        SpinRecognitionRule recognitionRule,
        MiniPolicy miniPolicy,
        IEnumerable<SpinUpgradeRule>? upgradeRules = null)
    {
        if (string.IsNullOrWhiteSpace(id))
        {
            throw new ArgumentException("A spin-rule profile id is required.", nameof(id));
        }

        Id = id;
        RecognitionRule = recognitionRule;
        MiniPolicy = miniPolicy;
        UpgradeRules = new HashSet<SpinUpgradeRule>(upgradeRules ?? []);
    }

    public string Id { get; }

    public SpinRecognitionRule RecognitionRule { get; }

    public MiniPolicy MiniPolicy { get; }

    public IReadOnlySet<SpinUpgradeRule> UpgradeRules { get; }

    /// <summary>
    /// Gets whether every enum and qualified upgrade rule is understood by the
    /// current evaluator. Invalid cast values fail closed instead of falling
    /// through a switch default.
    /// </summary>
    public bool IsSupported =>
        Enum.IsDefined(RecognitionRule) &&
        Enum.IsDefined(MiniPolicy) &&
        UpgradeRules.All(static rule => rule is not null && rule.IsWellFormed);

    public static SpinRuleProfile TetrioTSpins { get; } = new(
        "T-spins",
        SpinRecognitionRule.ThreeCorner,
        MiniPolicy.FrontCorners,
        TetrioUpgradeRules.All);

    public static SpinRuleProfile TetrioTSpinsPlus { get; } = new(
        "T-spins+",
        SpinRecognitionRule.ThreeCornerOrImmobile,
        MiniPolicy.FrontCorners,
        TetrioUpgradeRules.All);

    public static SpinRuleProfile TetrioAllMiniPlus { get; } = new(
        "all-mini+",
        SpinRecognitionRule.ThreeCornerOrImmobile,
        MiniPolicy.FrontCorners,
        TetrioUpgradeRules.All);

    public static SpinRuleProfile TetrioAllPlus { get; } = new(
        "all+",
        SpinRecognitionRule.ThreeCornerOrImmobile,
        MiniPolicy.FrontCorners,
        TetrioUpgradeRules.All);

    public static SpinRuleProfile TetrioAll { get; } = new(
        "all",
        SpinRecognitionRule.ThreeCorner,
        MiniPolicy.FrontCorners,
        TetrioUpgradeRules.All);

    public static SpinRuleProfile TetrioAllMini { get; } = new(
        "all-mini",
        SpinRecognitionRule.ThreeCorner,
        MiniPolicy.FrontCorners,
        TetrioUpgradeRules.All);

    public static SpinRuleProfile TetrioMiniOnly { get; } = new(
        "mini-only",
        SpinRecognitionRule.ThreeCornerOrImmobile,
        MiniPolicy.AlwaysMini,
        TetrioUpgradeRules.All);
}

internal static class TetrioUpgradeRules
{
    private static readonly IReadOnlyDictionary<RotationTransition, KickOffset> UpgradeOffsets =
        new Dictionary<RotationTransition, KickOffset>
        {
            [new(RotationState.Spawn, RotationState.Right)] = (-1, -2),
            [new(RotationState.Right, RotationState.Spawn)] = (1, 2),
            [new(RotationState.Right, RotationState.Reverse)] = (1, 2),
            [new(RotationState.Reverse, RotationState.Right)] = (-1, -2),
            [new(RotationState.Reverse, RotationState.Left)] = (1, -2),
            [new(RotationState.Left, RotationState.Reverse)] = (-1, 2),
            [new(RotationState.Left, RotationState.Spawn)] = (-1, 2),
            [new(RotationState.Spawn, RotationState.Left)] = (1, -2),
            [new(RotationState.Spawn, RotationState.Reverse)] = (1, 0),
            [new(RotationState.Right, RotationState.Left)] = (0, 2),
            [new(RotationState.Reverse, RotationState.Spawn)] = (-1, 0),
            [new(RotationState.Left, RotationState.Right)] = (0, 2),
        };

    public static IReadOnlyList<SpinUpgradeRule> All { get; } =
        new ReadOnlyCollection<SpinUpgradeRule>(
            new[]
            {
                SrsKickProvider.TetrioSrsProfileId,
                SrsKickProvider.TetrioSrsPlusProfileId,
            }
            .SelectMany(profileId => UpgradeOffsets.Select(pair => new SpinUpgradeRule(
                profileId,
                pair.Key,
                DirectExcludedKickIndex: 3,
                pair.Value)))
            .ToArray());
}

public enum TSpinClassification : byte
{
    NotSpin,
    Mini,
    Full,
}

/// <summary>Whether the configured rule set was evaluated or rejected.</summary>
public enum TSpinRuleEvaluationStatus : byte
{
    Evaluated,
    UnsupportedRule,
}

/// <summary>All authoritative evidence needed to classify one final T pose.</summary>
public sealed record TSpinEvaluationRequest
{
    public TSpinEvaluationRequest(
        BoardSnapshot beforeBoard,
        PlacementPoseEvidence finalPose,
        bool lastSuccessfulActionWasRotation,
        SpinRuleProfile spinRules,
        RotationKickEvidence? finalRotationKick = null)
    {
        BeforeBoard = beforeBoard ?? throw new ArgumentNullException(nameof(beforeBoard));
        FinalPose = finalPose ?? throw new ArgumentNullException(nameof(finalPose));
        LastSuccessfulActionWasRotation = lastSuccessfulActionWasRotation;
        SpinRules = spinRules ?? throw new ArgumentNullException(nameof(spinRules));
        FinalRotationKick = finalRotationKick;
    }

    public BoardSnapshot BeforeBoard { get; }

    public PlacementPoseEvidence FinalPose { get; }

    public bool LastSuccessfulActionWasRotation { get; }

    public SpinRuleProfile SpinRules { get; }

    public RotationKickEvidence? FinalRotationKick { get; }
}

/// <summary>Profile-derived T-spin classification with inspectable corner facts.</summary>
public sealed record TSpinRuleResult(
    TSpinClassification Classification,
    bool IsGrounded,
    bool IsImmobile,
    int OccupiedCornerCount,
    int OccupiedFrontCornerCount,
    bool UpgradedByKick,
    string? Diagnostic,
    TSpinRuleEvaluationStatus EvaluationStatus =
        TSpinRuleEvaluationStatus.Evaluated)
{
    public bool IsSpin => Classification is TSpinClassification.Mini or TSpinClassification.Full;

    public bool IsRuleSupported => EvaluationStatus == TSpinRuleEvaluationStatus.Evaluated;

    public int OccupiedCorners => OccupiedCornerCount;

    public int OccupiedFrontCorners => OccupiedFrontCornerCount;
}

public interface ITSpinRuleEvaluator
{
    TSpinRuleResult Evaluate(TSpinEvaluationRequest request);
}

/// <summary>
/// Shared TETR.IO-compatible T evaluator. It classifies from geometry and
/// qualified rotation evidence; externally supplied Mini labels are not used.
/// </summary>
public sealed class TSpinRuleEvaluator : ITSpinRuleEvaluator
{
    public TSpinRuleResult Evaluate(
        BoardSnapshot beforeBoard,
        PlacementPoseEvidence finalPose,
        bool lastSuccessfulActionWasRotation,
        SpinRuleProfile spinRules,
        RotationKickEvidence? finalRotationKick = null) =>
        Evaluate(new TSpinEvaluationRequest(
            beforeBoard,
            finalPose,
            lastSuccessfulActionWasRotation,
            spinRules,
            finalRotationKick));

    public TSpinRuleResult Evaluate(TSpinEvaluationRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var board = request.BeforeBoard;
        var pose = request.FinalPose;

        if (!request.SpinRules.IsSupported)
        {
            return NotSpin(
                "The supplied spin-rule profile is unsupported.",
                isRuleSupported: false);
        }

        if (pose.Piece != CellKind.T)
        {
            return NotSpin("Only T placements can be evaluated as T-spins.");
        }

        var expectedPivot = new GameplayGridPoint(pose.OriginX + 1, pose.OriginY + 1);
        if (pose.Pivot != expectedPivot || !IsLegal(board, pose.Cells))
        {
            return NotSpin("The final T pose is inconsistent with the pre-lock board.");
        }

        var grounded = !IsLegalShift(board, pose.Cells, 0, -1);
        var immobile =
            !IsLegalShift(board, pose.Cells, -1, 0) &&
            !IsLegalShift(board, pose.Cells, 1, 0) &&
            !IsLegalShift(board, pose.Cells, 0, 1) &&
            !IsLegalShift(board, pose.Cells, 0, -1);

        var corners = GetCorners(pose.Pivot);
        var occupiedCorners = corners.Count(point => IsOccupiedOrOutside(board, point));
        var front = GetFrontCorners(pose.Pivot, pose.Rotation);
        var occupiedFrontCorners = front.Count(point => IsOccupiedOrOutside(board, point));

        var standardRecognized =
            grounded &&
            request.LastSuccessfulActionWasRotation &&
            occupiedCorners >= 3;

        if (standardRecognized)
        {
            var classification = request.SpinRules.MiniPolicy switch
            {
                MiniPolicy.AlwaysMini => TSpinClassification.Mini,
                MiniPolicy.AlwaysFull => TSpinClassification.Full,
                _ => occupiedFrontCorners == 2
                    ? TSpinClassification.Full
                    : TSpinClassification.Mini,
            };

            var upgraded = classification == TSpinClassification.Mini &&
                request.SpinRules.MiniPolicy != MiniPolicy.AlwaysMini &&
                request.FinalRotationKick is not null &&
                request.FinalRotationKick.To == pose.Rotation &&
                request.SpinRules.UpgradeRules.Any(
                    rule => rule.Matches(request.FinalRotationKick));

            return new TSpinRuleResult(
                upgraded ? TSpinClassification.Full : classification,
                grounded,
                immobile,
                occupiedCorners,
                occupiedFrontCorners,
                upgraded,
                upgraded ? "Mini promoted by the qualified TETR.IO kick test." : null);
        }

        // TETR.IO only recognizes a spin when the last successful action was a
        // rotation; the immobility fallback is no exception. A T locked where it
        // spawned (or after a shift) is not a spin even if it cannot move.
        if (request.SpinRules.RecognitionRule == SpinRecognitionRule.ThreeCornerOrImmobile &&
            request.LastSuccessfulActionWasRotation &&
            immobile)
        {
            return new TSpinRuleResult(
                TSpinClassification.Mini,
                grounded,
                immobile,
                occupiedCorners,
                occupiedFrontCorners,
                UpgradedByKick: false,
                "Recognized as Mini by the profile's immobility fallback.");
        }

        var reason = !grounded
            ? "The final T is not grounded."
            : !request.LastSuccessfulActionWasRotation
                ? "The last successful action was not a rotation."
                : "Fewer than three pivot corners are occupied.";

        return new TSpinRuleResult(
            TSpinClassification.NotSpin,
            grounded,
            immobile,
            occupiedCorners,
            occupiedFrontCorners,
            UpgradedByKick: false,
            reason);
    }

    private static TSpinRuleResult NotSpin(
        string diagnostic,
        bool isRuleSupported = true) =>
        new(
            TSpinClassification.NotSpin,
            IsGrounded: false,
            IsImmobile: false,
            OccupiedCornerCount: 0,
            OccupiedFrontCornerCount: 0,
            UpgradedByKick: false,
            diagnostic,
            isRuleSupported
                ? TSpinRuleEvaluationStatus.Evaluated
                : TSpinRuleEvaluationStatus.UnsupportedRule);

    private static GameplayGridPoint[] GetCorners(GameplayGridPoint pivot) =>
        [
            new(pivot.X - 1, pivot.Y + 1),
            new(pivot.X + 1, pivot.Y + 1),
            new(pivot.X - 1, pivot.Y - 1),
            new(pivot.X + 1, pivot.Y - 1),
        ];

    private static GameplayGridPoint[] GetFrontCorners(
        GameplayGridPoint pivot,
        RotationState rotation) => rotation switch
    {
        RotationState.Spawn => [new(pivot.X - 1, pivot.Y + 1), new(pivot.X + 1, pivot.Y + 1)],
        RotationState.Right => [new(pivot.X + 1, pivot.Y + 1), new(pivot.X + 1, pivot.Y - 1)],
        RotationState.Reverse => [new(pivot.X - 1, pivot.Y - 1), new(pivot.X + 1, pivot.Y - 1)],
        RotationState.Left => [new(pivot.X - 1, pivot.Y + 1), new(pivot.X - 1, pivot.Y - 1)],
        _ => throw new ArgumentOutOfRangeException(nameof(rotation)),
    };

    internal static bool IsLegal(
        BoardSnapshot board,
        IReadOnlyList<GameplayGridPoint> cells) =>
        cells.All(point =>
            point.X >= 0 && point.X < board.Width &&
            point.Y >= 0 && point.Y < board.Height &&
            !board.IsOccupied(point.X, point.Y));

    internal static bool IsLegalShift(
        BoardSnapshot board,
        IReadOnlyList<GameplayGridPoint> cells,
        int deltaX,
        int deltaY) =>
        cells.All(point =>
        {
            var x = point.X + deltaX;
            var y = point.Y + deltaY;
            return x >= 0 && x < board.Width &&
                y >= 0 && y < board.Height &&
                !board.IsOccupied(x, y);
        });

    private static bool IsOccupiedOrOutside(BoardSnapshot board, GameplayGridPoint point) =>
        point.X < 0 || point.X >= board.Width ||
        point.Y < 0 || point.Y >= board.Height ||
        board.IsOccupied(point.X, point.Y);
}
