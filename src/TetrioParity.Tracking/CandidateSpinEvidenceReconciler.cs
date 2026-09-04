using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;
using GameplayRotationState = TetrioParity.Core.Gameplay.RotationState;
using GameplayRotationTransition = TetrioParity.Core.Gameplay.RotationTransition;

namespace TetrioParity.Tracking;

/// <summary>
/// Describes how one input-derived maneuver claim relates to one visually
/// reconstructed T pose. A mismatch is deliberately not a negative rotation
/// claim: it only means that the input belongs to another hypothesis, or that
/// the deterministic input model drifted from the rendered pose.
/// </summary>
internal enum CandidateRotationEvidenceStatus : byte
{
    Missing,
    ReconciledRotation,
    ReconciledNonRotation,
    Mismatch,
    UnsupportedMovementProfile,
}

internal readonly record struct CandidateRotationEvidenceReconciliation(
    CandidateRotationEvidenceStatus Status,
    SpinEvidence? Evidence,
    RotationKickEvidence? KickEvidence)
{
    internal bool IsRotationReconciled =>
        Status == CandidateRotationEvidenceStatus.ReconciledRotation;

    internal bool IsNonRotationReconciled =>
        Status == CandidateRotationEvidenceStatus.ReconciledNonRotation;

    internal bool IsMissing => Status is
        CandidateRotationEvidenceStatus.Missing or
        CandidateRotationEvidenceStatus.Mismatch or
        CandidateRotationEvidenceStatus.UnsupportedMovementProfile;
}

/// <summary>
/// Qualifies input evidence against a single final visual pose and the exact
/// configured kick table. Legacy partial evidence never proves a rotation.
/// </summary>
internal static class CandidateSpinEvidenceReconciler
{
    internal static CandidateRotationEvidenceReconciliation Reconcile(
        PlacementPoseEvidence pose,
        SpinEvidence? input,
        MovementRuleProfile movementRules,
        IReadOnlyList<FinalRotationEdge> incomingEdges)
    {
        ArgumentNullException.ThrowIfNull(pose);
        ArgumentNullException.ThrowIfNull(movementRules);
        ArgumentNullException.ThrowIfNull(incomingEdges);

        if (pose.Piece != CellKind.T || input is null)
        {
            return Missing();
        }

        // A deterministic non-rotation claim describes the final successful
        // action of the lock as a whole, not one positive kick edge. It remains
        // authoritative for every visual T hypothesis even when legacy senders
        // did not include a pose. Only positive rotation claims require the
        // complete candidate-specific pose/profile/edge qualification below.
        if (!input.LastSuccessfulActionWasRotation)
        {
            return new(
                CandidateRotationEvidenceStatus.ReconciledNonRotation,
                input with
                {
                    FinalRotationQuarterTurns = (int)pose.Rotation,
                    FinalOrigin = new CoreGridPoint(pose.OriginX, pose.OriginY),
                    FromRotationQuarterTurns = null,
                    RotationEndOrigin = null,
                    KickIndex = null,
                    RotationKickOffset = null,
                    DirectExcludedKickIndex = null,
                    MovementRuleProfileId = null,
                    FinalRotationKick = null,
                },
                null);
        }

        if (input.FinalRotationQuarterTurns is not int rotation ||
            NormalizeRotation(rotation) != pose.Rotation ||
            input.FinalOrigin is not { } finalOrigin ||
            finalOrigin.X != pose.OriginX ||
            finalOrigin.Y != pose.OriginY)
        {
            return Mismatch();
        }

        var expectedProfile = movementRules.KickProvider.ProfileId;
        if ((input.MovementRuleProfileId is { } evidenceProfile &&
             !string.Equals(evidenceProfile, expectedProfile, StringComparison.Ordinal)) ||
            (input.FinalRotationKick is { } advertisedKick &&
             !string.Equals(
                 advertisedKick.MovementProfileId,
                 expectedProfile,
                 StringComparison.Ordinal)))
        {
            return new(
                CandidateRotationEvidenceStatus.UnsupportedMovementProfile,
                null,
                null);
        }

        if (!TryNormalizeKick(input, pose, movementRules, out var kickEvidence))
        {
            return Missing();
        }

        if (!incomingEdges.Any(edge => edge.KickEvidence == kickEvidence))
        {
            return Mismatch();
        }

        var normalized = input with
        {
            FinalRotationQuarterTurns = (int)pose.Rotation,
            FinalOrigin = new CoreGridPoint(pose.OriginX, pose.OriginY),
            RotationEndOrigin = new CoreGridPoint(pose.OriginX, pose.OriginY),
            FromRotationQuarterTurns = (int)kickEvidence!.From,
            KickIndex = kickEvidence.OverallAttemptIndex,
            RotationKickOffset = kickEvidence.Offset,
            DirectExcludedKickIndex = kickEvidence.DirectExcludedIndex,
            MovementRuleProfileId = kickEvidence.MovementProfileId,
            FinalRotationKick = kickEvidence,
        };
        return new(
            CandidateRotationEvidenceStatus.ReconciledRotation,
            normalized,
            kickEvidence);
    }

    private static bool TryNormalizeKick(
        SpinEvidence evidence,
        PlacementPoseEvidence pose,
        MovementRuleProfile movementRules,
        out RotationKickEvidence? normalized)
    {
        normalized = evidence.FinalRotationKick;
        if (normalized is not null)
        {
            return normalized.To == pose.Rotation &&
                   string.Equals(
                       normalized.MovementProfileId,
                       movementRules.KickProvider.ProfileId,
                       StringComparison.Ordinal) &&
                   (evidence.FromRotationQuarterTurns is null ||
                    evidence.FromRotationQuarterTurns == (int)normalized.From) &&
                   (evidence.KickIndex is null ||
                    evidence.KickIndex == normalized.OverallAttemptIndex) &&
                   (evidence.RotationKickOffset is null ||
                    evidence.RotationKickOffset == normalized.Offset) &&
                   (evidence.DirectExcludedKickIndex is null ||
                    evidence.DirectExcludedKickIndex == normalized.DirectExcludedIndex) &&
                   (evidence.MovementRuleProfileId is null ||
                    string.Equals(
                        evidence.MovementRuleProfileId,
                        normalized.MovementProfileId,
                        StringComparison.Ordinal));
        }

        // The compatibility form is accepted only when it carries the complete,
        // profile-qualified edge. KickIndex alone is ambiguous and cannot prove
        // which directed rotation succeeded.
        if (evidence.MovementRuleProfileId is not { } profileId ||
            !string.Equals(
                profileId,
                movementRules.KickProvider.ProfileId,
                StringComparison.Ordinal) ||
            evidence.FromRotationQuarterTurns is not int fromRotation ||
            fromRotation is < 0 or > 3 ||
            evidence.KickIndex is not int overallAttemptIndex ||
            overallAttemptIndex < 0 ||
            evidence.RotationKickOffset is not { } suppliedOffset)
        {
            return false;
        }

        var from = (GameplayRotationState)fromRotation;
        var attempts = movementRules.KickProvider.GetKickAttempts(
            CellKind.T,
            from,
            pose.Rotation);
        if ((uint)overallAttemptIndex >= (uint)attempts.Count)
        {
            return false;
        }

        var attempt = attempts[overallAttemptIndex];
        if (attempt.Offset != suppliedOffset ||
            attempt.DirectExcludedIndex != evidence.DirectExcludedKickIndex)
        {
            return false;
        }

        normalized = new RotationKickEvidence(
            movementRules.KickProvider.ProfileId,
            new GameplayRotationTransition(from, pose.Rotation),
            attempt);
        return true;
    }

    private static GameplayRotationState NormalizeRotation(int quarterTurns) =>
        (GameplayRotationState)(((quarterTurns % 4) + 4) % 4);

    private static CandidateRotationEvidenceReconciliation Missing() =>
        new(CandidateRotationEvidenceStatus.Missing, null, null);

    private static CandidateRotationEvidenceReconciliation Mismatch() =>
        new(CandidateRotationEvidenceStatus.Mismatch, null, null);
}
