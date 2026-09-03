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
    ParityAnalysis? ConfirmedParity)
{
    public static TerrainTransitionPresentation? Create(AnalysisSnapshot snapshot)
    {
        ArgumentNullException.ThrowIfNull(snapshot);
        if (snapshot.CommittedTerrainTransition is not { } telemetry)
        {
            return null;
        }

        var clearLabel = FormatClearLabel(telemetry.Results);
        var classLabel = telemetry.Consensus.Status == TransitionConsensusStatus.Unknown
            ? "CLASS —"
            : FormatEventClasses(telemetry.Results);
        var resultLabel = FormatResult(telemetry.Consensus);
        var frameLabel = telemetry.CanonicalFrame is { } frame
            ? $"軸{frame.AxisColumn + 1} / 段{frame.ReferenceRow + 1}"
            : "FRAME —";
        var statusLabel = telemetry.Consensus.Status switch
        {
            TransitionConsensusStatus.Confirmed => $"{clearLabel} / 遷移確定",
            TransitionConsensusStatus.GroupConfirmed => $"{clearLabel} / 群確定",
            TransitionConsensusStatus.Conditional => $"{clearLabel} / 条件分岐",
            TransitionConsensusStatus.Unknown => $"{clearLabel} / 判定不能",
            _ => $"{clearLabel} / 判定不能",
        };
        var candidateLabel = $"候補{telemetry.PlacementTransitions.Count}";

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
            TryGetConfirmedParity(telemetry));
    }

    private static string FormatClearLabel(IReadOnlyList<TerrainTransitionResult> results)
    {
        var clears = results
            .Select(result => result.ActualClearCount)
            .Distinct()
            .ToArray();
        if (clears.Length != 1)
        {
            return "T-SPIN";
        }

        return clears[0] switch
        {
            1 => "TSS",
            2 => "TSD",
            3 => "TST",
            0 => "T-SPIN 0",
            var count => $"T-SPIN {count}",
        };
    }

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
}
