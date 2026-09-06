using System.IO;
using System.Reflection;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using TetrioParity.Core.Domain;
using TetrioParity.Desktop;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;

namespace TetrioParity.Desktop.Tests;

internal static class MainLayoutUiTests
{
    public static void Run(MainWindow window)
    {
        var savedHistory = Field(window, "_pieceFlowHistory");
        var savedTracker = Field(window, "_boardTracker");
        var width = window.Width; var height = window.Height;
        var left = Element<TabControl>(window, "ResultTabs");
        var right = Element<TabControl>(window, "DecisionTabs");
        var ranks = Element<ItemsControl>(window, "DecisionCandidatesItems");
        var source = ranks.ItemsSource;
        try
        {
            SetField(window, "_boardTracker", null);
            SetField(window, "_pieceFlowHistory", null);
            Invoke(window, "RenderPieceFlow");
            Require(Text(window, "CurrentPieceText") == "未確定" && Text(window, "HoldPieceText") == "未確定",
                "Missing lineage guessed CURRENT or treated unknown HOLD as empty.");
            var history = new CausalPieceFlowHistory();
            SetField(window, "_pieceFlowHistory", history);
            history.Reset(0, knownEmptyHold: true, sessionId: 1);
            Invoke(window, "RenderPieceFlow");
            Require(Text(window, "HoldPieceText") == "空" && Text(window, "CurrentPieceText") == "未確定",
                "Known-empty HOLD and unknown CURRENT were not distinct.");
            history.ObserveNext(Next("TILJS", 10));
            Invoke(window, "RenderPieceFlow");
            Require(Text(window, "CurrentPieceText") == "未確定", "Visible NEXT[0] was guessed as CURRENT.");
            history.ObserveInput(new(GameAction.HardDrop, KeyTransition.Down, 20));
            history.ObserveNext(Next("ILJSO", 30));
            Invoke(window, "RenderPieceFlow");
            Require(Text(window, "CurrentPieceText") == "T" && Text(window, "HoldPieceText") == "空",
                "A deterministic queue promotion did not update CURRENT.");
            history.ObserveInput(new(GameAction.Hold, KeyTransition.Down, 40));
            history.ObserveNext(Next("LJSOZ", 50));
            Invoke(window, "RenderPieceFlow");
            Require(Text(window, "CurrentPieceText") == "I" && Text(window, "HoldPieceText") == "T" &&
                Text(window, "HoldAvailabilityText") == "使用済", "HOLD swap or availability was not displayed.");
            Require(Element<Canvas>(window, "CurrentPiecePreview").Children.Count == 4 &&
                Element<Canvas>(window, "HoldPiecePreview").Children.Count == 4,
                "Confirmed pieces did not render four-cell previews.");

            VerifyTrackerFallbackDoesNotReadActivePiece();
            foreach (var size in new[] { (Width: 1120d, Height: 760d), (Width: 1440d, Height: 900d) })
            {
                window.Width = size.Width; window.Height = size.Height;
                left.SelectedIndex = 0; right.SelectedIndex = 0;
                window.UpdateLayout();
                foreach (var name in new[] { "ResultTabs", "BoardPanel", "DecisionRail", "PieceFlowPanel",
                    "CurrentPieceTile", "HoldPieceTile", "NextQueuePanel", "PieceFlowStatusText" })
                    AssertInside(window, name, "WorkspaceGrid");
                var next = Element<Panel>(window, "NextQueuePanel");
                Require(next.Children.Count == 5, "Known NEXT prefix was truncated or duplicated.");
                foreach (FrameworkElement tile in next.Children)
                {
                    Require(tile.ActualWidth > 25 && tile.ActualHeight >= 35, "NEXT tile became too small to read.");
                    AssertInside(tile, next, "NEXT tile");
                }
                // Normal panels must fit without scrolling; unbounded diagnostics/logs
                // retain an internal scroll surface so their full content remains accessible.
                for (var tab = 0; tab < 3; tab++)
                {
                    left.SelectedIndex = tab; window.UpdateLayout();
                    AssertNoScroll(left, $"left tab {tab} / {size}");
                    if (size.Height == 760) Capture(window, $"main-layout-{size.Width:F0}x{size.Height:F0}-left-{tab}.png");
                }
                left.SelectedIndex = 0;
                for (var tab = 0; tab < 3; tab++)
                {
                    if (tab == 1)
                        ranks.ItemsSource = Enumerable.Range(1, 5).Select(index => new RankFixture(
                            $"{index}. HOLD後 Tを5列・右90度 | TST / hole 0 / 合計7ミノ / αβ / 高品質 / 検証済み",
                            "Candidate details remain available by tooltip.")).ToArray();
                    right.SelectedIndex = tab; window.UpdateLayout();
                    AssertNoScroll(right, $"right tab {tab} / {size}");
                    if (tab == 2)
                        foreach (var name in new[] { "MaxTotalPiecesCombo", "SearchProfileCombo", "ConstructionPolicyCombo",
                            "PatternDatabaseManageButton", "PatternDatabaseSelectionText", "EffectiveSearchSettingsText" })
                            AssertInside(window, name, "DecisionRail");
                    if (size.Height == 760) Capture(window, $"main-layout-{size.Width:F0}x{size.Height:F0}-right-{tab}.png");
                }
                right.SelectedIndex = 0; window.UpdateLayout();
                Capture(window, $"main-layout-{size.Width:F0}x{size.Height:F0}-overview.png");
                Console.WriteLine($"PASS main compact layout {size.Width:F0}x{size.Height:F0}: all primary panels and controls fit, CURRENT/HOLD/NEXT remain visible");
            }
            history.Reset(60, knownEmptyHold: false, sessionId: 2);
            Invoke(window, "RenderPieceFlow");
            Require(Text(window, "CurrentPieceText") == "未確定" && Text(window, "HoldPieceText") == "未確定" &&
                Element<Canvas>(window, "CurrentPiecePreview").Children.Count == 0 &&
                Element<Canvas>(window, "HoldPiecePreview").Children.Count == 0,
                "Reset retained stale CURRENT/HOLD glyphs.");
            Console.WriteLine("PASS CURRENT/HOLD display: unknown vs empty, authoritative promotion/HOLD, availability, no visual guess, reset clears stale pieces");
        }
        finally
        {
            SetField(window, "_pieceFlowHistory", savedHistory);
            SetField(window, "_boardTracker", savedTracker);
            ranks.ItemsSource = source;
            left.SelectedIndex = 0; right.SelectedIndex = 0;
            window.Width = width; window.Height = height;
            Invoke(window, "RenderAll"); window.UpdateLayout();
        }
    }

    private static void VerifyTrackerFallbackDoesNotReadActivePiece()
    {
        var tracker = new DeterministicBoardTracker().Snapshot with
        {
            ActivePiece = new(CellKind.L, TetrioParity.Tracking.RotationState.Spawn, 3, 18, []),
            CurrentPieceKind = CellKind.Z, CurrentPieceIsDeterministic = false,
            HeldPiece = null, HoldContainsUnknownPiece = true,
        };
        var displayType = typeof(MainWindow).Assembly.GetType("TetrioParity.Desktop.PieceFlowDisplay")!;
        var from = displayType.GetMethod("From", BindingFlags.Static | BindingFlags.NonPublic)!;
        var display = from.Invoke(null, [null, tracker])!;
        Require(displayType.GetProperty("Current")!.GetValue(display) is null,
            "Optional active geometry or non-authoritative CURRENT was used as proof.");
        tracker = tracker with { CurrentPieceKind = CellKind.J, CurrentPieceIsDeterministic = true };
        display = from.Invoke(null, [null, tracker])!;
        Require((CellKind?)displayType.GetProperty("Current")!.GetValue(display) == CellKind.J,
            "Deterministic tracker fallback was lost.");
        var history = new CausalPieceFlowHistory();
        display = from.Invoke(null, [history.Snapshot, tracker])!;
        Require(displayType.GetProperty("Current")!.GetValue(display) is null,
            "Uncertain causal history was overwritten by stale tracker CURRENT.");
    }

    private static void AssertNoScroll(TabControl tabs, string label)
    {
        var scroll = (ScrollViewer)((TabItem)tabs.SelectedItem).Content;
        Require(scroll.ViewportHeight > 0 && scroll.ScrollableHeight <= 0.5 && scroll.ScrollableWidth <= 0.5,
            $"{label} requires scrolling: extent={scroll.ExtentWidth:F1}x{scroll.ExtentHeight:F1} viewport={scroll.ViewportWidth:F1}x{scroll.ViewportHeight:F1}");
    }
    private static void AssertInside(MainWindow window, string child, string ancestor) =>
        AssertInside(Element<FrameworkElement>(window, child), Element<FrameworkElement>(window, ancestor), child);
    private static void AssertInside(FrameworkElement child, FrameworkElement parent, string label)
    {
        var bounds = child.TransformToAncestor(parent).TransformBounds(new Rect(0, 0, child.ActualWidth, child.ActualHeight));
        Require(child.ActualWidth > 0 && child.ActualHeight > 0 && bounds.Left >= -0.5 && bounds.Top >= -0.5 &&
            bounds.Right <= parent.ActualWidth + 0.5 && bounds.Bottom <= parent.ActualHeight + 0.5,
            $"{label} is outside its panel: {bounds} vs {parent.ActualWidth}x{parent.ActualHeight}");
    }
    private static void Capture(Window window, string name)
    {
        var directory = Environment.GetEnvironmentVariable("TETRIO_MAIN_LAYOUT_SCREENSHOT_DIR");
        if (string.IsNullOrWhiteSpace(directory)) return;
        window.UpdateLayout();
        var image = new RenderTargetBitmap((int)Math.Ceiling(window.ActualWidth), (int)Math.Ceiling(window.ActualHeight), 96, 96, PixelFormats.Pbgra32);
        image.Render(window);
        var encoder = new PngBitmapEncoder(); encoder.Frames.Add(BitmapFrame.Create(image));
        Directory.CreateDirectory(directory);
        using var output = File.Create(Path.Combine(directory, name)); encoder.Save(output);
    }
    private static NextObservation Next(string kinds, long timestamp) => new(kinds.Select(kind =>
        Enum.Parse<CellKind>(kind.ToString())).ToArray(), 1, timestamp, "layout-test", 0, 1);
    private static T Element<T>(MainWindow window, string name) where T : FrameworkElement =>
        window.FindName(name) as T ?? throw new InvalidOperationException(name);
    private static string Text(MainWindow window, string name) => Element<TextBlock>(window, name).Text;
    private static object? Field(object target, string name) => target.GetType().GetField(name, BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(target);
    private static void SetField(object target, string name, object? value) => target.GetType().GetField(name, BindingFlags.NonPublic | BindingFlags.Instance)!.SetValue(target, value);
    private static void Invoke(object target, string name) => target.GetType().GetMethod(name, BindingFlags.NonPublic | BindingFlags.Instance)!.Invoke(target, null);
    private static void Require(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
    private sealed record RankFixture(string Summary, string DetailSummary);
}
