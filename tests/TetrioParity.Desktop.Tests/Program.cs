using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows.Interop;
using System.Windows.Media;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Analysis;
using TetrioParity.Desktop;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;

namespace TetrioParity.Desktop.Tests;

internal static class Program
{
    private const int ExpectedColumns = BoardSnapshot.StandardWidth;
    private const int ExpectedRows = BoardSnapshot.StandardHeight;
    private const double Epsilon = 0.5;

    [STAThread]
    private static void Main()
    {
        var app = new App
        {
            ShutdownMode = ShutdownMode.OnExplicitShutdown,
        };
        app.InitializeComponent();

        var window = new MainWindow
        {
            Width = 1120,
            Height = 760,
            Left = -20000,
            Top = -20000,
            WindowStartupLocation = WindowStartupLocation.Manual,
            ShowInTaskbar = false,
        };

        try
        {
            window.Show();
            AssertLayout(window, 760);
            AssertMainWindowReferenceRow(window);
            AssertLayout(window, 900);
            AssertLivePublicationTransitions();
            AssertHiddenRowLossRequiresRetry();
            AssertPendingOverlaySeparatesAxisFromParity();
            AssertOverlayCaptureContract();
        }
        finally
        {
            window.Close();
            app.Shutdown();
        }
    }
    private static void AssertHiddenRowLossRequiresRetry()
    {
        var window = new MainWindow
        {
            ShowInTaskbar = false,
            WindowStartupLocation = WindowStartupLocation.Manual,
            Left = -20000,
            Top = -20000,
        };

        try
        {
            SetPrivateField(window, "_boardCommitGate", new AuthoritativeBoardCommitGate());
            SetPrivateField(window, "_parityAnalyzer", new CheckerboardParityAnalyzer());
            SetPrivateField(window, "_boardTracker", new DeterministicBoardTracker());

            var observation = new BoardObservation(
                BoardSnapshot.FromBottomRows("####.#####"),
                1,
                40,
                "tetrio-grid-lineage-v6:history-lost-hidden-rows",
                Evidence: BoardEvidenceKind.HistoryLost,
                ParentBoardRevision: 2,
                BoardRevision: 2,
                PlacementCount: 0);
            InvokePrivate(window, "EnterHistoryRecovery", observation);

            var snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.SyncState == SyncState.Recovering,
                "Hidden-row loss did not keep parity in fail-closed recovery.");
            Assert(snapshot.Parity is null && snapshot.AxisColumn is null,
                "Hidden-row loss exposed stale parity or axis.");
            Assert(
                RequireElement<TextBlock>(window, "BoardPipelineText").Text ==
                    "上端へ押し出し / Retry必要",
                "Hidden-row loss did not state that Retry is required.");
            Assert(
                RequireElement<TextBlock>(window, "StatusText").Text == "Retry待ち",
                "Hidden-row loss looks like an automatic rebootstrap.");
            Console.WriteLine("PASS hidden-row loss explicitly requires Retry");
        }
        finally
        {
            window.Close();
        }
    }

    private static void AssertMainWindowReferenceRow(MainWindow window)
    {
        var referenceRow = RequireElement<TextBlock>(window, "ReferenceRowText");
        var bounds = referenceRow.TransformToAncestor(window).TransformBounds(
            new Rect(0, 0, referenceRow.ActualWidth, referenceRow.ActualHeight));
        Assert(referenceRow.Text == "7", $"Expected initial reference row 7, got {referenceRow.Text}.");
        Assert(
            referenceRow.ActualWidth > 0 &&
            referenceRow.ActualHeight > 0 &&
            bounds.Top >= -Epsilon &&
            bounds.Bottom <= window.ActualHeight + Epsilon,
            $"Reference row is clipped at minimum height: {bounds}.");
        Console.WriteLine("PASS main application displays visible one-based reference row");
    }

    private static void AssertLivePublicationTransitions()
    {
        var window = new MainWindow
        {
            ShowInTaskbar = false,
            WindowStartupLocation = WindowStartupLocation.Manual,
            Left = -20000,
            Top = -20000,
        };

        try
        {
            var gate = new AuthoritativeBoardCommitGate();
            var parityAnalyzer = new CheckerboardParityAnalyzer();
            var boardTracker = new DeterministicBoardTracker();
            SetPrivateField(window, "_boardCommitGate", gate);
            SetPrivateField(window, "_parityAnalyzer", parityAnalyzer);
            SetPrivateField(window, "_boardTracker", boardTracker);

            var firstBoard = BoardSnapshot.FromBottomRows("####.#####");
            var firstCommit = gate.Observe(
                new BoardObservation(
                    firstBoard,
                    1,
                    10,
                    "desktop-transition-first",
                    Evidence: BoardEvidenceKind.InitialConsensus,
                    BoardRevision: 0,
                    PlacementCount: 0),
                allowRecovery: false);
            Assert(firstCommit.IsCommitted, "Initial fixture board was not committed.");
            InvokePrivate(window, "PublishCommittedBoard", firstCommit);

            var snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.Parity is not null, "Known reference did not publish parity.");
            Assert(snapshot.AxisColumnNumber == 5, "Initial confirmed axis is incorrect.");
            Assert(snapshot.ReferenceRowNumber == 3, "Initial known reference row is incorrect.");
            Assert(snapshot.SyncState == SyncState.Tracking, "Initial commit is not tracking.");

            var hardDrop = new InputSignal(GameAction.HardDrop, KeyTransition.Down, 20);
            var pending = gate.BeginLock(hardDrop);
            Assert(pending is not null, "Hard Drop did not create a pending generation.");
            InvokePrivate(window, "MarkLockPending", pending!, hardDrop);

            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.Parity is null, "Pending lock exposed stale parity.");
            Assert(snapshot.AxisColumnNumber == 5, "Pending lock lost the last confirmed axis.");
            Assert(snapshot.ReferenceRowNumber == 3, "Pending lock lost the known reference row.");
            Assert(RequireElement<TextBlock>(window, "LeftTypeText").Text == "—", "Pending lock exposed LEFT parity.");
            Assert(RequireElement<TextBlock>(window, "AxisText").Text == "5", "Pending lock hid the confirmed axis.");
            Assert(RequireElement<TextBlock>(window, "ReferenceRowText").Text == "3", "Pending lock hid the known reference row.");

            var reseedBoard = BoardSnapshot.FromBottomRows("#######.##");
            var historyLost = new BoardObservation(
                reseedBoard,
                1,
                30,
                "desktop-transition-history-lost",
                Evidence: BoardEvidenceKind.HistoryLost,
                BoardRevision: 0,
                PlacementCount: 0);
            InvokePrivate(window, "EnterHistoryRecovery", historyLost);

            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.Parity is null, "HistoryLost retained stale parity.");
            Assert(snapshot.AxisColumn is null, "HistoryLost retained the old axis.");
            Assert(snapshot.ReferenceRow is null, "HistoryLost retained the old reference row.");
            Assert(snapshot.SyncState == SyncState.Recovering, "HistoryLost did not enter recovery.");

            var reseedCommit = gate.Observe(
                historyLost with { Evidence = BoardEvidenceKind.InitialConsensus },
                allowRecovery: false);
            Assert(reseedCommit.IsCommitted, "History recovery board was not re-seeded.");
            InvokePrivate(window, "PublishCommittedBoard", reseedCommit);

            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.Parity is not null, "Valid re-seed did not restore parity immediately.");
            Assert(snapshot.AxisColumnNumber == 8, "Re-seed did not publish the new confirmed axis.");
            Assert(snapshot.ReferenceRowNumber == 3, "Re-seed did not derive reference row 3.");
            Assert(snapshot.SyncState == SyncState.Tracking, "Valid re-seed did not resume tracking.");
            Assert(RequireElement<TextBlock>(window, "AxisText").Text == "8", "Main UI hid the re-seeded axis.");
            Assert(RequireElement<TextBlock>(window, "ReferenceRowText").Text == "3", "Main UI hid the re-seeded reference row.");
            Assert(
                RequireElement<TextBlock>(window, "StatusText").Text == "認識中",
                "Valid BoardRevision-zero re-seed did not resume tracking display.");

            gate.Reset();
            var noPairCommit = gate.Observe(
                new BoardObservation(
                    BoardSnapshot.FromBottomRows("####..####"),
                    1,
                    35,
                    "desktop-transition-no-pair",
                    Evidence: BoardEvidenceKind.InitialConsensus,
                    BoardRevision: 0,
                    PlacementCount: 0),
                allowRecovery: false);
            Assert(noPairCommit.IsCommitted, "No-pair fixture board was not committed.");
            InvokePrivate(window, "PublishCommittedBoard", noPairCommit);

            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.Parity is null, "No-pair board invented parity.");
            Assert(snapshot.AxisColumnNumber == 5, "No-pair board lost its authoritative axis.");
            Assert(snapshot.ReferenceRow is null, "No-pair board invented a reference row.");
            Assert(snapshot.SyncState == SyncState.Tracking, "No-pair authoritative board is not tracking.");
            Assert(RequireElement<TextBlock>(window, "AxisText").Text == "5", "No-pair axis was hidden.");
            Assert(RequireElement<TextBlock>(window, "ReferenceRowText").Text == "—", "No-pair reference was not cleared.");
            Assert(
                RequireElement<TextBlock>(window, "StatusText").Text == "盤面確定 / 基準段なし",
                "No-pair authoritative board has the wrong status.");

            var retry = new InputSignal(GameAction.Retry, KeyTransition.Down, 40);
            InvokePrivate(window, "ResetLiveAnalysis", retry, 0L);

            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.Parity is null, "Retry empty board invented parity.");
            Assert(snapshot.AxisColumnNumber == 1, "Retry did not replace the old axis with empty-board axis 1.");
            Assert(snapshot.ReferenceRow is null, "Retry empty board invented a reference row.");
            Assert(snapshot.SyncState == SyncState.Tracking, "Retry known-empty board is not tracking.");
            Assert(RequireElement<TextBlock>(window, "AxisText").Text == "1", "Retry empty-board axis was hidden.");
            Assert(RequireElement<TextBlock>(window, "ReferenceRowText").Text == "—", "Retry empty-board reference was not cleared.");
            Assert(
                RequireElement<TextBlock>(window, "StatusText").Text == "盤面確定 / 基準段なし",
                "Retry empty board did not show reference-unavailable status.");

            var firstPieceDrop = new InputSignal(GameAction.HardDrop, KeyTransition.Down, 50);
            var emptyBoardPending = gate.BeginLock(firstPieceDrop);
            Assert(emptyBoardPending is not null, "Empty-board Hard Drop did not create a pending generation.");
            InvokePrivate(window, "MarkLockPending", emptyBoardPending!, firstPieceDrop);

            snapshot = GetPrivateField<AnalysisSnapshot>(window, "_snapshot");
            Assert(snapshot.SyncState == SyncState.Recovering, "Empty-board Hard Drop is not pending.");
            Assert(snapshot.AxisColumnNumber == 1, "Empty-board pending state lost the confirmed axis.");
            Assert(snapshot.ReferenceRow is null, "Empty-board pending state invented a reference row.");
            Assert(
                RequireElement<TextBlock>(window, "StatusText").Text == "盤面確定待ち",
                "Empty-board pending state was confused with a confirmed no-reference board.");
            Console.WriteLine("PASS live publication transitions keep axis and reference states independent");
        }
        finally
        {
            window.Close();
        }
    }
    private static void AssertPendingOverlaySeparatesAxisFromParity()
    {
        var overlay = new OverlayWindow();
        var noBoardContext = new AnalysisSnapshot(
            null,
            Array.Empty<CellKind>(),
            0.8,
            SyncState.Recovering,
            null,
            10);
        overlay.Present(noBoardContext);

        Assert(((TextBlock)overlay.FindName("OverlayLeftType")).Text == "—", "Pending LEFT parity was not cleared.");
        Assert(((TextBlock)overlay.FindName("OverlayRightType")).Text == "—", "Pending RIGHT parity was not cleared.");
        Assert(((TextBlock)overlay.FindName("OverlayAxis")).Text == "—", "Axis was shown without a confirmed board.");
        Assert(((TextBlock)overlay.FindName("OverlayStatus")).Text == "判定保留", "Pending status is incorrect.");

        var axisOnly = noBoardContext with { BoardAxisColumn = 4 };
        overlay.Present(axisOnly);

        Assert(axisOnly.AxisColumnNumber == 5, "One-based axis projection is incorrect.");
        Assert(((TextBlock)overlay.FindName("OverlayLeftType")).Text == "—", "Axis-only state exposed LEFT parity.");
        Assert(((TextBlock)overlay.FindName("OverlayRightType")).Text == "—", "Axis-only state exposed RIGHT parity.");
        Assert(((TextBlock)overlay.FindName("OverlayAxis")).Text == "5", "Confirmed axis was hidden with parity pending.");
        var overlayLabels = Descendants(overlay)
            .OfType<TextBlock>()
            .Select(text => text.Text);
        Assert(
            !overlayLabels.Any(text =>
                text.Contains("基準段", StringComparison.Ordinal) ||
                text.Contains("REFERENCE", StringComparison.OrdinalIgnoreCase)),
            "Reference row must not be added to the overlay.");
        overlay.Close();
        Console.WriteLine("PASS pending display keeps confirmed axis independent from parity");
    }

    private static void AssertOverlayCaptureContract()
    {
        const uint wdaNone = 0;
        const uint wsExToolWindow = 0x00000080;
        const uint wsExLayered = 0x00080000;
        const int gwlExStyle = -20;
        const uint gaRoot = 2;
        const uint gwOwner = 4;

        var workArea = SystemParameters.WorkArea;
        var overlay = new OverlayWindow
        {
            Left = workArea.Left + 24,
            Top = workArea.Top + 24,
            WindowStartupLocation = WindowStartupLocation.Manual,
        };

        try
        {
            overlay.Show();
            overlay.UpdateLayout();
            var handle = new WindowInteropHelper(overlay).Handle;

            Assert(handle != 0, "Overlay did not create a Win32 window handle.");
            Assert(overlay.Title == "TETR.IO Parity Overlay", $"Overlay title is not stable: {overlay.Title}.");
            Assert(overlay.ShowInTaskbar, "OBS capture window must not be a taskbar-hidden tool window.");
            Assert(!overlay.AllowsTransparency, "OBS capture window must not use a layered WPF transparency window.");
            Assert(
                overlay.Background is SolidColorBrush { Color.A: byte.MaxValue },
                "OBS capture window background must be opaque.");
            Assert(overlay.IsCaptureAllowed, $"Overlay did not allow capture ({overlay.CaptureAffinityErrorCode}).");
            Assert(overlay.CaptureAffinityErrorCode == 0, "Successful capture affinity setup retained an error code.");

            Assert(
                GetWindowDisplayAffinity(handle, out var affinity),
                $"GetWindowDisplayAffinity failed with Win32 error {Marshal.GetLastWin32Error()}.");
            Assert(affinity == wdaNone, $"Expected WDA_NONE, got 0x{affinity:X8}.");
            Assert(IsWindowVisible(handle), "Overlay HWND is not visible.");
            Assert(!IsIconic(handle), "Overlay HWND is minimized.");
            Assert(GetAncestor(handle, gaRoot) == handle, "Overlay HWND is not a root top-level window.");
            Assert(GetWindow(handle, gwOwner) == 0, "Overlay HWND unexpectedly has an owner.");

            var exStyle = unchecked((uint)GetWindowLong(handle, gwlExStyle));
            Assert((exStyle & wsExToolWindow) == 0, "Overlay HWND has WS_EX_TOOLWINDOW and may be hidden from capture lists.");
            Assert((exStyle & wsExLayered) == 0, "Overlay HWND has WS_EX_LAYERED and is not capture-method neutral.");

            var enumerated = false;
            _ = EnumWindows((candidate, _) =>
            {
                if (candidate != handle)
                {
                    return true;
                }

                enumerated = true;
                return false;
            }, 0);
            Assert(enumerated, "Overlay HWND was not returned by EnumWindows.");

            var title = new StringBuilder(128);
            _ = GetWindowText(handle, title, title.Capacity);
            Assert(title.ToString() == "TETR.IO Parity Overlay", $"Win32 title is not stable: {title}.");
            Console.WriteLine($"PASS overlay capture contract affinity=0x{affinity:X8} exStyle=0x{exStyle:X8}");
        }
        finally
        {
            overlay.Close();
        }
    }
    private static void AssertLayout(MainWindow window, double height)
    {
        window.Height = height;
        window.UpdateLayout();

        var viewport = RequireElement<Viewbox>(window, "BoardViewport");
        var board = RequireElement<UniformGrid>(window, "BoardGrid");
        var expectedCellCount = ExpectedColumns * ExpectedRows;

        Assert(board.Columns == ExpectedColumns, $"Expected {ExpectedColumns} columns, got {board.Columns}.");
        Assert(board.Rows == ExpectedRows, $"Expected {ExpectedRows} rows, got {board.Rows}.");
        Assert(board.Children.Count == expectedCellCount, $"Expected {expectedCellCount} cells, got {board.Children.Count}.");
        Assert(viewport.ActualWidth > 0 && viewport.ActualHeight > 0, "Board viewport was not arranged.");

        var viewportBounds = new Rect(0, 0, viewport.ActualWidth, viewport.ActualHeight);
        var transformedCellWidth = 0.0;
        var transformedCellHeight = 0.0;
        for (var index = 0; index < board.Children.Count; index++)
        {
            var cell = (FrameworkElement)board.Children[index];
            Assert(cell.ActualWidth > 0 && cell.ActualHeight > 0, $"Cell {index} has no rendered size.");

            var bounds = cell.TransformToAncestor(viewport).TransformBounds(
                new Rect(0, 0, cell.ActualWidth, cell.ActualHeight));
            transformedCellWidth = bounds.Width;
            transformedCellHeight = bounds.Height;
            Assert(
                bounds.Left >= viewportBounds.Left - Epsilon &&
                bounds.Top >= viewportBounds.Top - Epsilon &&
                bounds.Right <= viewportBounds.Right + Epsilon &&
                bounds.Bottom <= viewportBounds.Bottom + Epsilon,
                $"Cell {index} overflows viewport at height {height}: {bounds} vs {viewportBounds}.");
        }

        Assert(
            Math.Abs(transformedCellWidth - transformedCellHeight) <= Epsilon,
            $"Cells are not square at height {height}: {transformedCellWidth:F2}x{transformedCellHeight:F2}.");

        Console.WriteLine(
            $"PASS desktop-layout height={height:F0} cells={board.Children.Count} " +
            $"cell={transformedCellWidth:F1}x{transformedCellHeight:F1} " +
            $"viewport={viewport.ActualWidth:F1}x{viewport.ActualHeight:F1}");
    }

    private static void SetPrivateField(object target, string name, object? value)
    {
        var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"Private field {name} was not found.");
        field.SetValue(target, value);
    }

    private static T GetPrivateField<T>(object target, string name)
    {
        var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"Private field {name} was not found.");
        return field.GetValue(target) is T value
            ? value
            : throw new InvalidOperationException($"Private field {name} did not contain {typeof(T).Name}.");
    }

    private static void InvokePrivate(object target, string name, params object?[] arguments)
    {
        var method = target.GetType().GetMethod(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"Private method {name} was not found.");
        _ = method.Invoke(target, arguments);
    }

    private static IEnumerable<DependencyObject> Descendants(DependencyObject root)
    {
        foreach (var child in LogicalTreeHelper.GetChildren(root).OfType<DependencyObject>())
        {
            yield return child;
            foreach (var descendant in Descendants(child))
            {
                yield return descendant;
            }
        }
    }

    private static T RequireElement<T>(MainWindow window, string name)
        where T : FrameworkElement =>
        window.FindName(name) as T ?? throw new InvalidOperationException($"{name} was not found.");

    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    private delegate bool EnumWindowsProc(nint window, nint parameter);

    [DllImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetWindowDisplayAffinity(nint window, out uint affinity);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool IsWindowVisible(nint window);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool IsIconic(nint window);

    [DllImport("user32.dll")]
    private static extern nint GetAncestor(nint window, uint flags);

    [DllImport("user32.dll")]
    private static extern nint GetWindow(nint window, uint command);

    [DllImport("user32.dll", EntryPoint = "GetWindowLongW")]
    private static extern int GetWindowLong(nint window, int index);

    [DllImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool EnumWindows(EnumWindowsProc callback, nint parameter);

    [DllImport("user32.dll", EntryPoint = "GetWindowTextW", CharSet = CharSet.Unicode)]
    private static extern int GetWindowText(nint window, StringBuilder text, int maximumCount);
}
