// Draws the overlay in all its states into PNG files WITHOUT opening a window: Show, ShowDialog, Activate and EnsureHandle are never
// called, no message loop runs, and WindowWatch counts the visible windows of this process the whole time (exit code 2 if there is one).
//   OverlayRender <output folder> [--prefix text] [--only text]
// Not drawn: the resize grip and the frame that Windows adds. The size of the client area is taken into account.
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using TetrioParity.Desktop;
using TetrioParity.Engine.Models;

namespace TetrioParity.OverlayRender;

internal static class Program
{
    private static readonly Color WindowColor = Color.FromRgb(0x09, 0x0C, 0x12);

    [StructLayout(LayoutKind.Sequential)] private struct NativeRect { public int Left, Top, Right, Bottom; }
    [DllImport("user32.dll")] private static extern bool AdjustWindowRectExForDpi(ref NativeRect rect, uint style, bool menu, uint extendedStyle, uint dpi);

    [STAThread]
    private static int Main(string[] args)
    {
        if (args.Length == 0) { Console.WriteLine("OverlayRender <output folder> [--prefix text] [--only text]"); return 1; }
        string Option(string name) => Array.IndexOf(args, name) is >= 0 and var i && i + 1 < args.Length ? args[i + 1] : "";
        var (folder, prefix, only) = (Path.GetFullPath(args[0]), Option("--prefix"), Option("--only"));
        Directory.CreateDirectory(folder);
        Console.OutputEncoding = System.Text.Encoding.UTF8;
        System.Diagnostics.Process.GetCurrentProcess().PriorityClass = System.Diagnostics.ProcessPriorityClass.BelowNormal;

        var before = WindowWatch.Count();
        int problems = 0;
        using var watch = new WindowWatch();
        // A plain Application: implicit styles reach the insides of templates (buttons, tooltips) only from application resources.
        _ = new Application { ShutdownMode = ShutdownMode.OnExplicitShutdown, Resources = AppResources() };
        foreach (var state in States.All().Where(s => s.Name.Contains(only, StringComparison.Ordinal)))
            foreach (var dpi in new[] { 96, 144 })
            {
                var overlay = Create(state);
                var root = (FrameworkElement)overlay.Content;
                var size = Layout(root, overlay, dpi);
                Save(root, size, dpi, WindowColor, Path.Combine(folder, $"{prefix}{state.Name}-{dpi}.png"));
                foreach (var problem in Checks.Run(root, WindowColor, dpi / 96.0)) { problems++; Console.WriteLine($"{state.Name} {dpi}: {problem}"); }
                if (state.Feature && dpi == 96)
                {
                    var columns = Enumerable.Range(1, 5).Select(n => (FrameworkElement)((FrameworkElement)overlay.FindName($"OverlayContinuationP{n}")).Parent);
                    Console.WriteLine($"{state.Name} {dpi}: P1..P5 start at {string.Join(" ", columns.Select(c => Checks.Left(c, root).ToString("F0")))}; row \"{Row(overlay)}\"");
                }
                if (state.Tooltip) problems += Tooltip(overlay, state, dpi, Path.Combine(folder, $"{prefix}{state.Name}-tooltip-{dpi}.png"));
            }

        var after = WindowWatch.Count();
        watch.Dispose();
        Console.WriteLine($"windows: visible before {before.Visible}, after {after.Visible}, most in {watch.Samples} samples {watch.MostVisible}; had the focus: {watch.HadFocus}; " +
            $"hidden after: {string.Join(", ", after.Hidden)}; handles of OverlayWindow: {Application.Current.Windows.OfType<Window>().Count(w => new System.Windows.Interop.WindowInteropHelper(w).Handle != 0)}");
        Console.WriteLine($"problems: {problems}");
        return watch.MostVisible > 0 || after.Visible > 0 || watch.HadFocus ? 2 : 0;
    }

    private static ResourceDictionary AppResources()
    {
        using var reader = new StreamReader(Assembly.GetExecutingAssembly().GetManifestResourceStream("App.xaml")!);
        var xaml = reader.ReadToEnd();
        const string open = "<Application.Resources>", close = "</Application.Resources>";
        var inner = xaml[(xaml.IndexOf(open, StringComparison.Ordinal) + open.Length)..xaml.IndexOf(close, StringComparison.Ordinal)];
        return (ResourceDictionary)XamlReader.Parse("<ResourceDictionary xmlns=\"http://schemas.microsoft.com/winfx/2006/xaml/presentation\" " +
            $"xmlns:x=\"http://schemas.microsoft.com/winfx/2006/xaml\">{inner}</ResourceDictionary>");
    }

    private static OverlayWindow Create(RenderState state)
    {
        var overlay = new OverlayWindow(); // no handle and nothing on the screen until Show
        if (state.Feature)
            typeof(OverlayWindow).GetMethod("EnableContinuationRow", BindingFlags.Instance | BindingFlags.NonPublic)!.Invoke(overlay, null);
        overlay.Present(new AnalysisSnapshot(null, [], 0.97, SyncState.Tracking, null, 1) { CurrentContinuationProbability = state.Telemetry });
        Fill(overlay);
        return overlay;
    }

    /// <summary>Long but possible texts for the other rows (the ranking is the one of Phase8Tests), so that the picture is not empty.</summary>
    private static void Fill(OverlayWindow overlay)
    {
        TextBlock Get(string name) => (TextBlock)overlay.FindName(name);
        var ranking = Get("OverlayTopCandidates");
        ranking.Inlines.Clear();
        ranking.Inlines.Add(new Run("1. HOLD後 Tを10列・下向き · TST · 合計7ミノ") { FontSize = 26, FontWeight = FontWeights.Bold });
        ranking.Inlines.Add(new Run(" · 継続✓ TST地形 / 7手 / 99候補") { FontSize = 15 });
        ranking.Inlines.Add(new LineBreak());
        ranking.Inlines.Add(new Run("2. Iを5列・右向き · TSD · 合計3ミノ · 継続△ 評価中"));
        ranking.Inlines.Add(new LineBreak());
        ranking.Inlines.Add(new Run("3. Tを7列・左向き · TSS · 合計4ミノ · 継続× T-spin地形なし"));
        foreach (var (name, text) in new[]
                 {
                     ("OverlayRankingSummary", "左右とも整う · 良好候補・未証明 / 探索継続中"), ("OverlayTransitionClearHeading", "CLEAR / 予測"), ("OverlayTransitionResultHeading", "STATE / 発火後"),
                     ("OverlayTransitionClear", "TSD"), ("OverlayTransitionClass", "E2/R1"), ("OverlayTransitionResult", "α / β"), ("OverlayTransitionFrame", "軸5 / 段3"),
                     ("OverlayTransitionCandidate", "TOP 3/99"), ("OverlaySearchState", "探索 候補あり · 最大7ミノ · 良好候補・未証明"), ("OverlayAxis", "5"), ("OverlayLeftType", "α"), ("OverlayRightType", "β"),
                 })
            Get(name).Text = text;
    }

    private static Size Layout(FrameworkElement root, Window overlay, int dpi)
    {
        // WindowStyle=None with a resizable frame: Windows takes the frame from the size of the window
        var frame = new NativeRect();
        const uint thickFrame = 0x00040000;
        AdjustWindowRectExForDpi(ref frame, thickFrame, false, 0, (uint)dpi);
        var scale = dpi / 96.0;
        var size = new Size(overlay.Width - (frame.Right - frame.Left) / scale, overlay.Height - (frame.Bottom - frame.Top) / scale);
        VisualTreeHelper.SetRootDpi(root, new DpiScale(scale, scale));
        root.Measure(size);
        root.Arrange(new Rect(size));
        root.UpdateLayout();
        return size;
    }

    private static int Tooltip(OverlayWindow overlay, RenderState state, int dpi, string file)
    {
        var scale = dpi / 96.0;
        var content = ((FrameworkElement)overlay.FindName("OverlayContinuationSection")).ToolTip;
        // the tooltip that WPF would make for a plain text; it is never opened, so there is no popup window
        var tip = content as ToolTip ?? new ToolTip { Content = content };
        VisualTreeHelper.SetRootDpi(tip, new DpiScale(scale, scale));
        tip.Measure(new Size(double.PositiveInfinity, double.PositiveInfinity));
        tip.Arrange(new Rect(tip.DesiredSize));
        tip.UpdateLayout();
        var background = (tip.Background as SolidColorBrush)?.Color ?? Colors.White;
        Save(tip, tip.DesiredSize, dpi, Colors.Gray, file);
        var problems = Checks.Run(tip, background, scale).ToList();
        if (tip.DesiredSize.Width > 1920 / scale * 0.75) problems.Add($"WIDE tooltip: {tip.DesiredSize.Width:F0} of {1920 / scale:F0}");
        Console.WriteLine($"{state.Name} {dpi}: tooltip {tip.DesiredSize.Width:F0}x{tip.DesiredSize.Height:F0}, background {background}");
        if (dpi == 96) Console.WriteLine(Checks.Texts(tip).Select(t => t.Text).FirstOrDefault());
        foreach (var problem in problems) Console.WriteLine($"{state.Name} {dpi}: tooltip {problem}");
        return problems.Count;
    }

    private static string Row(OverlayWindow overlay) => string.Join(" ", Enumerable.Range(1, 5).Select(n => $"OverlayContinuationP{n}")
        .Concat(["OverlayContinuationExtra", "OverlayContinuationStatus"]).Select(name => ((TextBlock)overlay.FindName(name)).Text));

    private static void Save(Visual visual, Size size, int dpi, Color background, string file)
    {
        var scale = dpi / 96.0;
        var bitmap = new RenderTargetBitmap((int)Math.Ceiling(size.Width * scale), (int)Math.Ceiling(size.Height * scale), dpi, dpi, PixelFormats.Pbgra32);
        var fill = new DrawingVisual();
        using (var context = fill.RenderOpen()) context.DrawRectangle(new SolidColorBrush(background), null, new Rect(size));
        bitmap.Render(fill);
        bitmap.Render(visual);
        var encoder = new PngBitmapEncoder();
        encoder.Frames.Add(BitmapFrame.Create(bitmap));
        using var stream = File.Create(file);
        encoder.Save(stream);
    }
}
