using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Engine.Models;

namespace TetrioParity.Desktop;

/// <summary>
/// Projects immutable unified-transition telemetry into one fail-closed view
/// shared by the main window and the OBS overlay.
/// </summary>
internal sealed record TerrainTransitionPresentation(
    string ClearLabel,
    string EventClassLabel,
    string ResultLabel,
    string FrameLabel,
    string StatusLabel,
    string SummaryText,
    string AxisText,
    string ReferenceRowText,
    string CandidateLabel,
    ParityAnalysis? ConfirmedParity,
    bool IsSpinConfirmed)
{
    public static TerrainTransitionPresentation? Create(AnalysisSnapshot snapshot)
    {
        ArgumentNullException.ThrowIfNull(snapshot);
        if (snapshot.CommittedTerrainTransition is not { } telemetry)
        {
            return null;
        }

        var spinGuarantee = ResolveSpinGuarantee(snapshot.CurrentSpinRecognition);
        var clearLabel = FormatClearLabel(telemetry.Results, spinGuarantee, snapshot.CurrentSpinRecognition?.Consensus);
        var isSpinConfirmed = spinGuarantee == SpinGuarantee.Confirmed;
        var classLabel = !isSpinConfirmed ||
                         telemetry.Consensus.Status == TransitionConsensusStatus.Unknown
            ? "CLASS —"
            : FormatEventClasses(telemetry.Results);
        var resultLabel = isSpinConfirmed
            ? FormatResult(telemetry.Consensus)
            : FormatRecognitionResult(spinGuarantee);
        var frameLabel = telemetry.CanonicalFrame is { } frame
            ? $"軸{frame.AxisColumn + 1} / 段{frame.ReferenceRow + 1}"
            : "FRAME —";
        var statusLabel = isSpinConfirmed
            ? telemetry.Consensus.Status switch
            {
                TransitionConsensusStatus.Confirmed => $"{clearLabel} / 遷移確定",
                TransitionConsensusStatus.GroupConfirmed => $"{clearLabel} / 群確定",
                TransitionConsensusStatus.Conditional => $"{clearLabel} / 条件分岐",
                TransitionConsensusStatus.Unknown => $"{clearLabel} / 判定不能",
                _ => $"{clearLabel} / 判定不能",
            }
            : $"{clearLabel} / {FormatRecognitionStatus(spinGuarantee)}";
        var recognitionCandidateCount = snapshot.CurrentSpinRecognition?.Candidates.Count ??
                                        telemetry.PlacementTransitions.Count;
        var terrainCandidateCount = telemetry.Results.Count;
        var candidateLabel = recognitionCandidateCount == terrainCandidateCount
            ? $"候補{recognitionCandidateCount}"
            : $"認識{recognitionCandidateCount}/地形{terrainCandidateCount}";

        return new TerrainTransitionPresentation(
            clearLabel,
            classLabel,
            resultLabel,
            frameLabel,
            statusLabel,
            $"{clearLabel} · {classLabel} · {resultLabel} · {frameLabel} · {candidateLabel}",
            telemetry.CanonicalFrame is { } axisFrame
                ? (axisFrame.AxisColumn + 1).ToString()
                : "—",
            telemetry.CanonicalFrame is { } rowFrame
                ? (rowFrame.ReferenceRow + 1).ToString()
                : "—",
            candidateLabel,
            isSpinConfirmed ? TryGetConfirmedParity(telemetry) : null,
            isSpinConfirmed);
    }

    private static string FormatClearLabel(
        IReadOnlyList<TerrainTransitionResult> results,
        SpinGuarantee guarantee,
        SpinRecognitionConsensus? recognition)
    {
        var clears = results
            .Select(result => result.ActualClearCount)
            .Distinct()
            .ToArray();
        if (clears.Length != 1)
        {
            return guarantee switch
            {
                SpinGuarantee.Confirmed => "T-SPIN",
                SpinGuarantee.RotationEndReachable => "T-SPIN候補",
                _ => "T消し",
            };
        }

        var confirmed = clears[0] switch
        {
            1 => "TSS",
            2 => "TSD",
            3 => "TST",
            0 => "T-SPIN 0",
            var count => $"T-SPIN {count}",
        };
        if (guarantee == SpinGuarantee.Confirmed)
        {
            var mini = clears[0] == 1 ? "TSM" : $"TSM {clears[0]}";
            if (recognition == SpinRecognitionConsensus.ConfirmedMini) confirmed = mini;
            else if (recognition == SpinRecognitionConsensus.SpinConfirmedClassificationConditional)
                confirmed = $"{confirmed}/{mini}";
        }
        return guarantee switch
        {
            SpinGuarantee.Confirmed => confirmed,
            SpinGuarantee.RotationEndReachable => $"{confirmed}候補",
            _ => $"T消し{clears[0]}ライン",
        };
    }

    private static SpinGuarantee ResolveSpinGuarantee(
        TSpinRecognitionTelemetry? recognition)
    {
        if (recognition is null)
        {
            return SpinGuarantee.Unknown;
        }

        var candidatesConfirmSpin = recognition.Candidates.Count > 0 &&
                                    recognition.Candidates.All(static candidate =>
                                        candidate.Status is
                                            SpinRecognitionStatus.ConfirmedFull or
                                            SpinRecognitionStatus.ConfirmedMini);
        var aggregateConfirmsSpin = recognition.Consensus is
            SpinRecognitionConsensus.ConfirmedFull or
            SpinRecognitionConsensus.ConfirmedMini or
            SpinRecognitionConsensus.SpinConfirmedClassificationConditional;
        if (candidatesConfirmSpin && aggregateConfirmsSpin)
        {
            return SpinGuarantee.Confirmed;
        }

        return recognition.Consensus switch
        {
            SpinRecognitionConsensus.RotationEndReachable =>
                SpinGuarantee.RotationEndReachable,
            SpinRecognitionConsensus.GeometryOnly => SpinGuarantee.GeometryOnly,
            SpinRecognitionConsensus.Conditional or
            SpinRecognitionConsensus.Ambiguous => SpinGuarantee.Conditional,
            SpinRecognitionConsensus.NotSpin => SpinGuarantee.NotSpin,
            SpinRecognitionConsensus.UnsupportedRule => SpinGuarantee.Unsupported,
            _ => SpinGuarantee.Unknown,
        };
    }

    private static string FormatRecognitionResult(SpinGuarantee guarantee) => guarantee switch
    {
        SpinGuarantee.RotationEndReachable => "回転終端到達",
        SpinGuarantee.GeometryOnly => "形状のみ・未確定",
        SpinGuarantee.Conditional => "候補条件分岐・未確定",
        SpinGuarantee.NotSpin => "非T-SPIN",
        SpinGuarantee.Unsupported => "規則未対応",
        _ => "T-spin未確定",
    };

    private static string FormatRecognitionStatus(SpinGuarantee guarantee) => guarantee switch
    {
        SpinGuarantee.RotationEndReachable => "回転終端到達",
        SpinGuarantee.GeometryOnly => "形状のみ・T-spin未確定",
        SpinGuarantee.Conditional => "T-spin未確定",
        SpinGuarantee.NotSpin => "非T-SPIN",
        SpinGuarantee.Unsupported => "T-spin規則未対応",
        _ => "T-spin判定不能",
    };

    private static string FormatEventClasses(IReadOnlyList<TerrainTransitionResult> results)
    {
        if (results.Count == 0 || results.Any(result => result.EventClass is null))
        {
            return "CLASS —";
        }

        var classes = results
            .Select(result => result.EventClass!.Value.ToString())
            .Distinct(StringComparer.Ordinal)
            .Order(StringComparer.Ordinal)
            .ToArray();
        return string.Join("/", classes);
    }

    private static string FormatResult(TransitionConsensus consensus)
    {
        return consensus.Status switch
        {
            TransitionConsensusStatus.Confirmed =>
                $"{ResolveProjectedState(consensus)?.StateName ?? "?"} 確定",
            TransitionConsensusStatus.GroupConfirmed => consensus.ConfirmedGroup switch
            {
                PttGroup.GroupA => "A群 確定",
                PttGroup.GroupB => "B群 確定",
                _ => "群確定",
            },
            TransitionConsensusStatus.Conditional => "条件分岐",
            TransitionConsensusStatus.Unknown => "不明",
            _ => "不明",
        };
    }

    private static ProjectedParity? ResolveProjectedState(TransitionConsensus consensus)
    {
        if (consensus.ConfirmedProjectedState is { } projected)
        {
            return projected;
        }

        return consensus.ConfirmedRawState is { } raw
            ? PttProjection.Project(raw)
            : null;
    }

    private static ParityAnalysis? TryGetConfirmedParity(TerrainTransitionTelemetry telemetry)
    {
        if (telemetry.Consensus.Status != TransitionConsensusStatus.Confirmed ||
            telemetry.Consensus.ConfirmedRawState is not { } confirmedRaw ||
            telemetry.CanonicalFrame is not { } canonicalFrame ||
            telemetry.Results.Any(result =>
                result.ScopeStatus != TransitionScopeStatus.ExactAffine))
        {
            return null;
        }

        var targets = telemetry.Results
            .SelectMany(result => result.Targets)
            .ToArray();
        if (targets.Length == 0 ||
            targets.Any(target =>
                target.ScopeStatus != TransitionScopeStatus.ExactAffine ||
                target.TargetFrame != canonicalFrame ||
                target.TargetParity is null ||
                ToRaw(target.TargetParity) != confirmedRaw))
        {
            return null;
        }

        var parities = targets.Select(target => target.TargetParity!).ToArray();
        var anchor = parities[0];
        return parities.All(parity =>
                parity.AxisColumn == anchor.AxisColumn &&
                parity.ReferenceRow == anchor.ReferenceRow &&
                parity.Left.Type == anchor.Left.Type &&
                parity.Left.HasEvenWidth == anchor.Left.HasEvenWidth &&
                parity.Right.Type == anchor.Right.Type &&
                parity.Right.HasEvenWidth == anchor.Right.HasEvenWidth)
            ? anchor
            : null;
    }

    private static PtVector ToRaw(ParityAnalysis parity) => new(
        parity.EvenWidthSide.Difference,
        parity.OddWidthSide.Difference);

    private enum SpinGuarantee
    {
        Confirmed,
        RotationEndReachable,
        GeometryOnly,
        Conditional,
        NotSpin,
        Unsupported,
        Unknown,
    }
}
