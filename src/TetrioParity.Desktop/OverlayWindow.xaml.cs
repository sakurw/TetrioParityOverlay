using System.Windows;
using System.Windows.Input;
using System.Windows.Interop;
using TetrioParity.Capture.Windows;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;

namespace TetrioParity.Desktop;

public partial class OverlayWindow : Window, IOverlaySink
{
    public OverlayWindow()
    {
        InitializeComponent();
    }

    public bool IsCaptureAllowed { get; private set; }

    public int CaptureAffinityErrorCode { get; private set; }

    protected override void OnSourceInitialized(EventArgs e)
    {
        base.OnSourceInitialized(e);
        var handle = new WindowInteropHelper(this).Handle;
        IsCaptureAllowed = WindowCaptureAffinity.TryAllow(handle, out var errorCode);
        CaptureAffinityErrorCode = errorCode;
    }

    public void Present(AnalysisSnapshot snapshot)
    {
        ArgumentNullException.ThrowIfNull(snapshot);
        OverlaySpinEventStatus.Text =
            SpinRecognitionDiagnosticPresentation.CreateEventStatus(snapshot);
        if (snapshot.CurrentDecisionAnalysis is { } decision)
        {
            var presentation = DecisionAnalysisPresentation.Create(decision);
            if (presentation.HasRecommendation)
            {
                PresentDecision(presentation);
                return;
            }

            // A current search boundary always suppresses retained historical
            // transition telemetry. Prefer the current board when it is known.
            PresentCurrentParity(snapshot, presentation);
            return;
        }

        if (TerrainTransitionPresentation.Create(snapshot) is { } transition)
        {
            PresentTransition(transition);
            return;
        }

        PresentCurrentParity(snapshot, decision: null);
    }

    private void PresentCurrentParity(
        AnalysisSnapshot snapshot,
        DecisionAnalysisPresentation? decision)
    {
        ResetLegacyLayout();
        OverlayLeftHeading.Text = "LEFT 屋根";
        OverlayRightHeading.Text = "RIGHT 屋根";
        OverlayTransitionClear.Text = "—";
        OverlayTransitionClass.Text = "—";
        OverlayTransitionResult.Text = "—";
        OverlayTransitionFrame.Text = "—";
        OverlayTransitionCandidate.Text = "—";
        if (snapshot.Parity is not { } parity)
        {
            OverlayLeftType.Text = "—";
            OverlayRightType.Text = "—";
            OverlayAxis.Text = snapshot.AxisColumnNumber?.ToString() ?? "—";
            OverlayStatus.Text = decision?.MoveText ?? "判定保留";
            OverlayStatus.ToolTip = decision?.MoveText;
            PresentSearchFooter(decision);
            return;
        }

        OverlayLeftType.Text = parity.Left.Type.Symbol();
        OverlayRightType.Text = parity.Right.Type.Symbol();
        OverlayAxis.Text = (snapshot.AxisColumnNumber ?? parity.AxisColumnNumber).ToString();
        OverlayStatus.Text = decision?.CompletenessText ?? snapshot.SyncState switch
        {
            SyncState.Tracking => $"REALTIME  {snapshot.Confidence:P0}",
            SyncState.Recovering => "再同期中",
            SyncState.Mock => $"MOCK  {snapshot.Confidence:P0}",
            SyncState.Suspended => "停止中",
            _ => "判定保留",
        };
        OverlayStatus.ToolTip = decision?.MoveText;
        PresentSearchFooter(decision);
    }

    private void PresentDecision(DecisionAnalysisPresentation decision)
    {
        ResetLegacyLayout();
        var move = decision.SelectedFirstMove!.Value;
        var candidate = decision.Candidates[0];
        OverlayLeftHeading.Text = move.UsesHoldBeforePlacement
            ? "PARITY BEST / HOLD"
            : "PARITY BEST";
        OverlayRightHeading.Text = $"{move.OriginX + 1}列 / 現在の最善手";
        OverlayLeftType.Text = move.Piece.ToString();
        OverlayRightType.Text = FormatRotation(move.Rotation);
        OverlayLeftType.FontSize = 34;
        OverlayRightType.FontSize = 18;
        OverlayAxisHeading.Text = "TOTAL";
        OverlayAxis.Text = candidate.Source.BestPath.Construction.ActualTotalPieceCount.ToString();
        OverlayAxisSuffix.Text = " ミノ";
        OverlayStatus.Text = $"{candidate.Terminal} / {CompactCompleteness(decision.CompletenessText)}";

        OverlayTransitionClearHeading.Text = "TERMINAL";
        OverlayTransitionClassHeading.Text = "TOTAL";
        OverlayTransitionResultHeading.Text = "QUALITY";
        OverlayTransitionFrameHeading.Text = "COMPLETENESS";
        OverlayTransitionCandidateHeading.Text = "COUNTS";
        OverlayTransitionClear.Text = candidate.Terminal;
        OverlayTransitionClass.Text = candidate.TotalPieces;
        OverlayTransitionResult.Text = decision.QualityText;
        OverlayTransitionFrame.Text = CompactCompleteness(decision.CompletenessText);
        OverlayTransitionFrame.ToolTip = decision.CompletenessText;
        OverlayTransitionCandidate.Text = CompactCounts(decision.CountsText);
        OverlayTransitionCandidate.ToolTip = decision.CountsText;
    }

    private void PresentTransition(TerrainTransitionPresentation transition)
    {
        ResetLegacyLayout();
        OverlayLeftHeading.Text = transition.IsSpinConfirmed
            ? "LEFT / 発火後"
            : "LEFT / 候補盤面";
        OverlayRightHeading.Text = transition.IsSpinConfirmed
            ? "RIGHT / 発火後"
            : "RIGHT / 候補盤面";
        OverlayAxis.Text = transition.AxisText;
        OverlayStatus.Text = transition.StatusLabel;
        OverlayTransitionClear.Text = transition.ClearLabel;
        OverlayTransitionClass.Text = transition.EventClassLabel;
        OverlayTransitionResult.Text = transition.ResultLabel;
        OverlayTransitionFrame.Text = transition.FrameLabel;
        OverlayTransitionCandidate.Text = transition.CandidateLabel;

        if (transition.ConfirmedParity is not { } parity)
        {
            OverlayLeftType.Text = "—";
            OverlayRightType.Text = "—";
            return;
        }

        OverlayLeftType.Text = parity.Left.Type.Symbol();
        OverlayRightType.Text = parity.Right.Type.Symbol();
    }

    private void PresentSearchFooter(DecisionAnalysisPresentation? decision)
    {
        if (decision is null)
        {
            return;
        }

        OverlayTransitionClearHeading.Text = "SEARCH";
        OverlayTransitionClassHeading.Text = "TERMINAL";
        OverlayTransitionResultHeading.Text = "QUALITY";
        OverlayTransitionFrameHeading.Text = "COMPLETENESS";
        OverlayTransitionCandidateHeading.Text = "COUNTS";
        OverlayTransitionClear.Text = decision.HasRecommendation ? "BEST" : "—";
        OverlayTransitionClass.Text = decision.TerminalText;
        OverlayTransitionResult.Text = decision.QualityText;
        OverlayTransitionFrame.Text = CompactCompleteness(decision.CompletenessText);
        OverlayTransitionFrame.ToolTip = decision.CompletenessText;
        OverlayTransitionCandidate.Text = CompactCounts(decision.CountsText);
        OverlayTransitionCandidate.ToolTip = decision.CountsText;
    }

    private void ResetLegacyLayout()
    {
        OverlayLeftType.FontSize = 38;
        OverlayRightType.FontSize = 38;
        OverlayAxisHeading.Text = "AXIS";
        OverlayAxisSuffix.Text = " 列目";
        OverlayTransitionClearHeading.Text = "CLEAR";
        OverlayTransitionClassHeading.Text = "CLASS";
        OverlayTransitionResultHeading.Text = "STATE";
        OverlayTransitionFrameHeading.Text = "FRAME";
        OverlayTransitionCandidateHeading.Text = "CAND.";
        OverlayTransitionFrame.ToolTip = null;
        OverlayTransitionCandidate.ToolTip = null;
        OverlayStatus.ToolTip = null;
    }

    private static string CompactCompleteness(string value)
    {
        if (value.StartsWith("最高評価候補5件", StringComparison.Ordinal))
        {
            return "最高5件確定";
        }

        if (value.StartsWith("自動範囲", StringComparison.Ordinal))
        {
            return "自動範囲完了";
        }

        return value.Length <= 14 ? value : value[..14] + "…";
    }

    private static string CompactCounts(string value) => value
        .Replace("OBS ", "O", StringComparison.Ordinal)
        .Replace("SAME ", "S", StringComparison.Ordinal)
        .Replace("FIRST ", "F", StringComparison.Ordinal)
        .Replace("PATH ", "P", StringComparison.Ordinal)
        .Replace("GOAL ", "G", StringComparison.Ordinal)
        .Replace(" / ", "/", StringComparison.Ordinal);

    private static string FormatRotation(TetrioParity.Core.Gameplay.RotationState rotation) =>
        rotation switch
        {
            TetrioParity.Core.Gameplay.RotationState.Spawn => "上向き",
            TetrioParity.Core.Gameplay.RotationState.Right => "右向き",
            TetrioParity.Core.Gameplay.RotationState.Reverse => "下向き",
            TetrioParity.Core.Gameplay.RotationState.Left => "左向き",
            _ => "向き不明",
        };

    private void Window_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (e.ButtonState == MouseButtonState.Pressed)
        {
            DragMove();
        }
    }

    private void CloseButton_Click(object sender, RoutedEventArgs e) => Close();
}
