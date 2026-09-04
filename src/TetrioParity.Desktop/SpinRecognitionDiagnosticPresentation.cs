using System.Text;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;
using GameplayKickOffset = TetrioParity.Core.Gameplay.KickOffset;

namespace TetrioParity.Desktop;

/// <summary>
/// Formats recognition evidence for the application, the compact event latch,
/// and structured diagnostics. Expert details are never promoted into Guide.
/// </summary>
internal static class SpinRecognitionDiagnosticPresentation
{
    public static string CreateEventStatus(AnalysisSnapshot? snapshot)
    {
        if (snapshot?.CurrentSpinRecognition is not { } recognition)
        {
            return "検知 —";
        }

        if (snapshot.CommittedTerrainTransition is not null &&
            TerrainTransitionPresentation.Create(snapshot) is { } transition)
        {
            return $"検知 {transition.StatusLabel} · {transition.EventClassLabel} · " +
                   $"{transition.ResultLabel} · {transition.FrameLabel} · " +
                   transition.CandidateLabel;
        }

        var recognitionLabel = recognition.Consensus switch
        {
            SpinRecognitionConsensus.ConfirmedFull => "T-SPIN Full",
            SpinRecognitionConsensus.ConfirmedMini => "T-SPIN Mini",
            SpinRecognitionConsensus.SpinConfirmedClassificationConditional =>
                "T-SPIN Full/Mini",
            SpinRecognitionConsensus.RotationEndReachable => "T-SPIN候補（回転終端到達）",
            SpinRecognitionConsensus.GeometryOnly => "T候補（形状のみ）",
            SpinRecognitionConsensus.Conditional => "T-SPIN条件分岐",
            SpinRecognitionConsensus.Ambiguous => "T-SPIN判定不能",
            SpinRecognitionConsensus.NotSpin => "非T-SPIN",
            SpinRecognitionConsensus.UnsupportedRule => "規則未対応",
            _ => "T-SPIN判定不能",
        };
        return $"検知 {recognitionLabel} · 地形— · 候補{recognition.Candidates.Count}";
    }

    public static string? Create(AnalysisSnapshot? snapshot)
    {
        if (snapshot is null ||
            snapshot.CurrentSpinRecognition is null &&
            snapshot.CommittedTerrainTransition is null)
        {
            return null;
        }

        var text = new StringBuilder("T-SPIN検知診断");
        if (snapshot.CurrentSpinRecognition is { } recognition)
        {
            var reasons = recognition.Reasons.Count == 0
                ? "None"
                : string.Join(',', recognition.Reasons);
            text.AppendLine()
                .Append("検知: consensus=").Append(recognition.Consensus)
                .Append(" / stage=").Append(recognition.LastCompletedStage)
                .Append(" / reason=").Append(reasons)
                .AppendLine()
                .Append("規則: movement=")
                .Append(recognition.MovementRuleProfileId ?? "未確定")
                .Append(" / spin=")
                .Append(recognition.SpinRuleProfileId ?? "未確定")
                .AppendLine()
                .Append("候補: total=").Append(recognition.Candidates.Count)
                .Append(" / pose=")
                .Append(recognition.Candidates.Count(static candidate => candidate.Pose is not null))
                .Append(" / terrain=")
                .Append(snapshot.CommittedTerrainTransition?.Results.Count ?? 0);

            for (var index = 0; index < recognition.Candidates.Count; index++)
            {
                var candidate = recognition.Candidates[index];
                text.AppendLine()
                    .Append("候補#").Append(index + 1)
                    .Append(": ");
                AppendCandidate(text, candidate, includeFreeFormDiagnostic: true);
            }

            if (!string.IsNullOrWhiteSpace(recognition.Diagnostic))
            {
                text.AppendLine()
                    .Append("検知diagnostic: ").Append(recognition.Diagnostic);
            }
        }

        if (snapshot.CommittedTerrainTransition is { } transition)
        {
            var consensus = transition.Consensus;
            text.AppendLine()
                .Append("遷移: consensus=").Append(consensus.Status)
                .Append(" / qualityStatus=").Append(consensus.QualityStatus)
                .Append(" / confirmedQuality=").Append(consensus.ConfirmedQuality);

            if (!string.IsNullOrWhiteSpace(consensus.Diagnostic))
            {
                text.Append(" / diagnostic=").Append(consensus.Diagnostic);
            }
        }

        return text.ToString();
    }

    /// <summary>
    /// Produces one structured, single-line record for a committed T boundary.
    /// It intentionally excludes input key names and all free-form observation
    /// detail so logs can be shared without exposing bindings.
    /// </summary>
    public static string CreateCommitLog(
        BoardCommitResult commit,
        TerrainTransitionTelemetry? analyzed,
        TSpinRecognitionTelemetry recognition,
        bool retainedLast)
    {
        ArgumentNullException.ThrowIfNull(commit);
        ArgumentNullException.ThrowIfNull(recognition);

        var candidateCounts = recognition.Candidates
            .GroupBy(static candidate => candidate.Placement.Piece)
            .OrderBy(static group => group.Key)
            .Select(static group => $"{group.Key}:{group.Count()}");
        var text = new StringBuilder("TSPIN")
            .Append(" session=").Append(commit.SessionId)
            .Append(" context=").Append(recognition.ContextId?.ToString() ?? "missing")
            .Append(" parentRevision=").Append(commit.ParentBoardRevision)
            .Append(" boardRevision=").Append(commit.BoardRevision)
            .Append(" generation=").Append(commit.Generation)
            .Append(" timestampTicks=").Append(commit.VisualTimestampTicks)
            .Append(" commit=").Append(commit.Outcome)
            .Append(" placementCount=").Append(commit.PlacementCount)
            .Append(" garbageRows=").Append(commit.GarbageRowsAdded)
            .Append(" candidateCount=").Append(recognition.Candidates.Count)
            .Append(" candidatesByPiece={").Append(string.Join(',', candidateCounts)).Append('}')
            .Append(" poseCount=")
            .Append(recognition.Candidates.Count(static candidate => candidate.Pose is not null))
            .Append(" movement=").Append(recognition.MovementRuleProfileId ?? "missing")
            .Append(" spinProfile=").Append(recognition.SpinRuleProfileId ?? "missing")
            .Append(" consensus=").Append(recognition.Consensus)
            .Append(" stage=").Append(recognition.LastCompletedStage)
            .Append(" reasons=[").Append(string.Join(',', recognition.Reasons)).Append(']')
            .Append(" terrainCandidates=").Append(analyzed?.Results.Count ?? 0)
            .Append(" terrainConsensus=").Append(analyzed?.Consensus.Status.ToString() ?? "none")
            .Append(" qualityStatus=")
            .Append(analyzed?.Consensus.QualityStatus.ToString() ?? "none")
            .Append(" quality=")
            .Append(analyzed?.Consensus.ConfirmedQuality.ToString() ?? "none")
            .Append(" canonicalFrame=")
            .Append(FormatFrame(analyzed?.CanonicalFrame))
            .Append(" retained=").Append(retainedLast ? "yes" : "no");

        for (var index = 0; index < recognition.Candidates.Count; index++)
        {
            text.Append(" candidate[").Append(index).Append("]={");
            AppendCandidate(text, recognition.Candidates[index], includeFreeFormDiagnostic: false);
            text.Append('}');
        }

        return text.ToString();
    }

    private static void AppendCandidate(
        StringBuilder text,
        CandidateSpinRecognition candidate,
        bool includeFreeFormDiagnostic)
    {
        var placement = candidate.Placement;
        var parity = candidate.ParityTransition;
        text.Append("status=").Append(candidate.Status)
            .Append(" / piece=").Append(placement.Piece)
            .Append(" / evidence=").Append(candidate.EvidenceSource)
            .Append(" / reachable=").Append(candidate.IsReachable ? "yes" : "no")
            .Append(" / pose=").Append(FormatPose(candidate.Pose))
            .Append(" / maneuver=").Append(FormatSpinEvidence(placement.SpinEvidence))
            .Append(" / rejected=").Append(FormatRejectedEvidence(placement.RejectedSpinEvidence))
            .Append(" / rule=").Append(FormatRule(candidate.RuleResult))
            .Append(" / clear=").Append(parity?.ActualClearCount.ToString() ?? "unknown")
            .Append(" / parity=").Append(parity?.ScopeStatus.ToString() ?? "not-evaluated")
            .Append(" / eventFrame=").Append(FormatFrame(parity?.EventFrame))
            .Append(" / targetFrames=").Append(FormatTargets(parity));

        if (parity?.ActualClearCount == 0 && candidate.Status is not SpinRecognitionStatus.NotSpin)
        {
            text.Append(" / terminal=outside-default-search");
        }
        else if (candidate.Status == SpinRecognitionStatus.NotSpin)
        {
            text.Append(" / terminal=not-spin");
        }

        if (includeFreeFormDiagnostic && !string.IsNullOrWhiteSpace(candidate.Diagnostic))
        {
            text.Append(" / diagnostic=").Append(candidate.Diagnostic);
        }
    }

    private static string FormatPose(PlacementPoseEvidence? pose) => pose is null
        ? "missing"
        : $"{pose.Piece}:{pose.Rotation}@{pose.OriginX},{pose.OriginY};" +
          $"pivot={pose.Pivot.X},{pose.Pivot.Y};confidence={pose.Confidence}";

    private static string FormatSpinEvidence(SpinEvidence? evidence)
    {
        if (evidence is null)
        {
            return "missing";
        }

        var kick = evidence.FinalRotationKick;
        return kick is not null
            ? $"{evidence.Provenance};rotated={evidence.LastSuccessfulActionWasRotation};" +
              $"kick={kick.From}>{kick.To}@{kick.Offset.X},{kick.Offset.Y};" +
              $"attempt={kick.OverallAttemptIndex};ordinal={kick.DirectExcludedIndex?.ToString() ?? "direct"};" +
              $"profile={kick.MovementProfileId}"
            : $"{evidence.Provenance};rotated={evidence.LastSuccessfulActionWasRotation};" +
              $"from={evidence.FromRotationQuarterTurns?.ToString() ?? "missing"};" +
              $"to={evidence.FinalRotationQuarterTurns?.ToString() ?? "missing"};" +
              $"offset={FormatOffset(evidence.RotationKickOffset)};" +
              $"attempt={evidence.KickIndex?.ToString() ?? "missing"};" +
              $"ordinal={evidence.DirectExcludedKickIndex?.ToString() ?? "missing"};" +
              $"profile={evidence.MovementRuleProfileId ?? "missing"}";
    }

    private static string FormatRejectedEvidence(IReadOnlyList<RejectedSpinEvidence> rejected) =>
        rejected.Count == 0
            ? "none"
            : string.Join('|', rejected.Select(static item =>
                $"{item.Reason}:{FormatSpinEvidence(item.Evidence)};" +
                $"claimed={FormatContext(item.ClaimedContext)};" +
                $"expected={FormatContext(item.ExpectedContext)}"));

    private static string FormatRule(TSpinRuleResult? rule) => rule is null
        ? "not-evaluated"
        : $"{rule.Classification};grounded={rule.IsGrounded};immobile={rule.IsImmobile};" +
          $"corners={rule.OccupiedCornerCount};front={rule.OccupiedFrontCornerCount};" +
          $"kickUpgrade={rule.UpgradedByKick};evaluation={rule.EvaluationStatus}";

    private static string FormatTargets(TerrainTransitionResult? parity) => parity is null ||
        parity.Targets.Count == 0
            ? "none"
            : string.Join('|', parity.Targets.Select(static target =>
                $"{FormatFrame(target.TargetFrame)}:{target.ScopeStatus}"));

    private static string FormatFrame(ParityFrame? frame) => frame is { } value
        ? $"{value.AxisColumn},{value.ReferenceRow}"
        : "none";

    private static string FormatFrame(ParityFrame frame) =>
        $"{frame.AxisColumn},{frame.ReferenceRow}";

    private static string FormatContext(SpinEvidenceContext? context) => context is { } value
        ? $"{value.SessionId},{value.ParentBoardRevision},{value.BoardRevision}," +
          $"{value.Generation},{value.TimestampTicks}"
        : "none";

    private static string FormatOffset(GameplayKickOffset? offset) => offset is { } value
        ? $"{value.X},{value.Y}"
        : "missing";
}
