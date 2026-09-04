using System.Runtime.InteropServices;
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
    private const double PlacementGapPixels = 12;
    private const uint MonitorDefaultToNearest = 2;
    private const uint SwpNoSize = 0x0001;
    private const uint SwpNoZOrder = 0x0004;
    private const uint SwpNoActivate = 0x0010;
    private const uint SwpShowWindow = 0x0040;

    public OverlayWindow()
    {
        InitializeComponent();
    }

    public bool IsCaptureAllowed { get; private set; }

    public int CaptureAffinityErrorCode { get; private set; }

    internal void PrepareForTargetPlacement()
    {
        WindowStartupLocation = WindowStartupLocation.Manual;
        Left = -32000;
        Top = -32000;
    }

    internal bool PlaceOutsideTarget(WindowTarget target)
    {
        ArgumentNullException.ThrowIfNull(target);
        var handle = new WindowInteropHelper(this).Handle;
        if (handle == nint.Zero)
        {
            return false;
        }

        var workAreas = EnumerateWorkAreas(target.Handle);
        var targetBounds = new Rect(
            target.ClientScreenX,
            target.ClientScreenY,
            target.ClientWidth,
            target.ClientHeight);
        for (var attempt = 0; attempt < 3; attempt++)
        {
            if (!GetWindowRect(handle, out var windowRect))
            {
                return false;
            }

            // GetWindowRect and SetWindowPos both use physical pixels. Re-read
            // after every move because WPF may resize its 960x360 DIP window
            // when WM_DPICHANGED fires on a mixed-DPI monitor.
            var position = ChooseOverlayPosition(
                targetBounds,
                new Size(
                    windowRect.Right - windowRect.Left,
                    windowRect.Bottom - windowRect.Top),
                workAreas);
            if (!SetWindowPos(
                    handle,
                    nint.Zero,
                    (int)Math.Round(position.X),
                    (int)Math.Round(position.Y),
                    0,
                    0,
                    SwpNoSize | SwpNoZOrder | SwpNoActivate | SwpShowWindow))
            {
                return false;
            }

            if (GetWindowRect(handle, out var placed) &&
                !new Rect(
                    placed.Left,
                    placed.Top,
                    placed.Right - placed.Left,
                    placed.Bottom - placed.Top).IntersectsWith(targetBounds))
            {
                return true;
            }
        }

        return false;
    }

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
        PresentSupplementalSearch(snapshot.CurrentDecisionAnalysis);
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
        OverlayLeftType.FontSize = 40;
        OverlayRightType.FontSize = 22;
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

    private void PresentSupplementalSearch(DecisionAnalysisTelemetry? telemetry)
    {
        var budget = DecisionAnalysisExecutionProfiles.RealtimeStructuralBudget;
        OverlaySearchBudget.Text =
            $"既定予算 {DecisionAnalysisExecutionProfiles.RealtimeTimeLimit.TotalMilliseconds:F0}ms · " +
            $"states {budget.MaxVisitedStates:N0} · results {budget.MaxResults:N0} · " +
            $"memo {budget.MaxMemoEntries:N0}";

        if (telemetry is null)
        {
            OverlaySearchState.Text = "探索 待機";
            OverlaySearchState.ToolTip = null;
            OverlayTopCandidates.Text = "候補 —";
            return;
        }

        var presentation = DecisionAnalysisPresentation.Create(telemetry);
        var state = telemetry.State switch
        {
            DecisionAnalysisState.Searching => "探索中",
            DecisionAnalysisState.Completed when presentation.HasRecommendation => "候補あり",
            DecisionAnalysisState.Completed => "候補なし",
            DecisionAnalysisState.Unavailable => "条件未確定",
            DecisionAnalysisState.Failed => "探索エラー",
            _ => "状態不明",
        };
        OverlaySearchState.Text =
            $"探索 {state} · 最大{telemetry.MaxTotalPieces}ミノ · " +
            $"rev {telemetry.SourceBoardRevision} · {telemetry.Elapsed.TotalMilliseconds:F1}ms";
        OverlaySearchState.ToolTip = telemetry.Reason;

        OverlayTopCandidates.Text = presentation.Candidates.Count == 0
            ? $"状態 · {presentation.MoveText} · {presentation.CompletenessText}"
            : string.Join(
                Environment.NewLine,
                presentation.Candidates.Take(3).Select(candidate =>
                    $"{candidate.Rank}. {candidate.FirstMove} · {candidate.Terminal} · " +
                    $"{candidate.TotalPieces} · {candidate.PostState} · {candidate.Quality}"));
    }

    private void ResetLegacyLayout()
    {
        OverlayLeftType.FontSize = 46;
        OverlayRightType.FontSize = 46;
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
        if (value.StartsWith("最善手を確定", StringComparison.Ordinal))
        {
            return "最善手確定";
        }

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

    private static Point ChooseOverlayPosition(
        Rect targetBounds,
        Size overlaySize,
        IReadOnlyList<Rect> workAreas)
    {
        ArgumentNullException.ThrowIfNull(workAreas);
        if (overlaySize.Width <= 0 || overlaySize.Height <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(overlaySize));
        }

        foreach (var workArea in workAreas)
        {
            foreach (var candidate in PlacementCandidates(
                         targetBounds,
                         overlaySize,
                         workArea))
            {
                if (Contains(workArea, candidate) &&
                    !candidate.IntersectsWith(targetBounds))
                {
                    return candidate.TopLeft;
                }
            }
        }

        Rect? bestPartial = null;
        var bestVisibleArea = 0d;
        foreach (var workArea in workAreas)
        {
            foreach (var candidate in PlacementCandidates(
                         targetBounds,
                         overlaySize,
                         workArea).Take(4))
            {
                if (candidate.IntersectsWith(targetBounds))
                {
                    continue;
                }

                var visible = Rect.Intersect(candidate, workArea);
                var visibleArea = visible.IsEmpty ? 0 : visible.Width * visible.Height;
                if (visibleArea > bestVisibleArea)
                {
                    bestVisibleArea = visibleArea;
                    bestPartial = candidate;
                }
            }
        }

        if (bestPartial is { } partial)
        {
            return partial.TopLeft;
        }

        var virtualRight = workAreas.Count == 0
            ? targetBounds.Right
            : Math.Max(targetBounds.Right, workAreas.Max(static area => area.Right));
        var fallbackTop = workAreas.Count == 0
            ? targetBounds.Top
            : workAreas[0].Top;
        return new Point(virtualRight + PlacementGapPixels, fallbackTop);
    }

    private static IEnumerable<Rect> PlacementCandidates(
        Rect target,
        Size overlay,
        Rect workArea)
    {
        var alignedTop = ClampToSpan(
            target.Top,
            workArea.Top,
            workArea.Bottom,
            overlay.Height);
        var alignedLeft = ClampToSpan(
            target.Left,
            workArea.Left,
            workArea.Right,
            overlay.Width);
        yield return new Rect(
            target.Right + PlacementGapPixels,
            alignedTop,
            overlay.Width,
            overlay.Height);
        yield return new Rect(
            target.Left - PlacementGapPixels - overlay.Width,
            alignedTop,
            overlay.Width,
            overlay.Height);
        yield return new Rect(
            alignedLeft,
            target.Bottom + PlacementGapPixels,
            overlay.Width,
            overlay.Height);
        yield return new Rect(
            alignedLeft,
            target.Top - PlacementGapPixels - overlay.Height,
            overlay.Width,
            overlay.Height);
        yield return new Rect(
            workArea.Left,
            workArea.Top,
            overlay.Width,
            overlay.Height);
    }

    private static double ClampToSpan(
        double preferred,
        double start,
        double end,
        double length) =>
        length >= end - start
            ? start
            : Math.Clamp(preferred, start, end - length);

    private static bool Contains(Rect outer, Rect inner) =>
        inner.Left >= outer.Left &&
        inner.Top >= outer.Top &&
        inner.Right <= outer.Right &&
        inner.Bottom <= outer.Bottom;

    private static IReadOnlyList<Rect> EnumerateWorkAreas(nint targetWindow)
    {
        var targetMonitor = MonitorFromWindow(targetWindow, MonitorDefaultToNearest);
        var monitors = new List<(nint Handle, Rect WorkArea)>();
        MonitorEnumProc callback = (monitor, _, _, _) =>
        {
            var info = new MonitorInfo
            {
                Size = (uint)Marshal.SizeOf<MonitorInfo>(),
            };
            if (GetMonitorInfo(monitor, ref info))
            {
                monitors.Add((
                    monitor,
                    new Rect(
                        info.Work.Left,
                        info.Work.Top,
                        info.Work.Right - info.Work.Left,
                        info.Work.Bottom - info.Work.Top)));
            }

            return true;
        };
        _ = EnumDisplayMonitors(nint.Zero, nint.Zero, callback, nint.Zero);
        GC.KeepAlive(callback);
        return monitors
            .OrderBy(item => item.Handle == targetMonitor ? 0 : 1)
            .Select(static item => item.WorkArea)
            .ToArray();
    }

    private delegate bool MonitorEnumProc(
        nint monitor,
        nint deviceContext,
        nint monitorRect,
        nint data);

    [StructLayout(LayoutKind.Sequential)]
    private struct NativeRect
    {
        public int Left;
        public int Top;
        public int Right;
        public int Bottom;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MonitorInfo
    {
        public uint Size;
        public NativeRect Monitor;
        public NativeRect Work;
        public uint Flags;
    }

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetWindowRect(nint window, out NativeRect rectangle);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetWindowPos(
        nint window,
        nint insertAfter,
        int x,
        int y,
        int width,
        int height,
        uint flags);

    [DllImport("user32.dll")]
    private static extern nint MonitorFromWindow(nint window, uint flags);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetMonitorInfo(nint monitor, ref MonitorInfo info);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool EnumDisplayMonitors(
        nint deviceContext,
        nint clipRectangle,
        MonitorEnumProc callback,
        nint data);

    private void Window_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (e.ButtonState == MouseButtonState.Pressed)
        {
            DragMove();
        }
    }

    private void CloseButton_Click(object sender, RoutedEventArgs e) => Close();
}
