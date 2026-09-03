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
        if (TerrainTransitionPresentation.Create(snapshot) is { } transition)
        {
            PresentTransition(transition);
            return;
        }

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
            OverlayStatus.Text = "判定保留";
            return;
        }

        OverlayLeftType.Text = parity.Left.Type.Symbol();
        OverlayRightType.Text = parity.Right.Type.Symbol();
        OverlayAxis.Text = (snapshot.AxisColumnNumber ?? parity.AxisColumnNumber).ToString();
        OverlayStatus.Text = snapshot.SyncState switch
        {
            SyncState.Tracking => $"REALTIME  {snapshot.Confidence:P0}",
            SyncState.Recovering => "再同期中",
            SyncState.Mock => $"MOCK  {snapshot.Confidence:P0}",
            SyncState.Suspended => "停止中",
            _ => "判定保留",
        };
    }

    private void PresentTransition(TerrainTransitionPresentation transition)
    {
        OverlayLeftHeading.Text = "LEFT / 発火後";
        OverlayRightHeading.Text = "RIGHT / 発火後";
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

    private void Window_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (e.ButtonState == MouseButtonState.Pressed)
        {
            DragMove();
        }
    }

    private void CloseButton_Click(object sender, RoutedEventArgs e) => Close();
}
