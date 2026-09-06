using System.IO;
using System.Reflection;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using TetrioParity.Desktop;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.Planning;

namespace TetrioParity.Desktop.Tests;

internal static class PatternDatabaseUiTests
{
    public static void Run()
    {
        var directory = Path.Combine(Path.GetTempPath(), "TetrioPatternEditor-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        PatternDatabaseWindow? manager = null;
        MainWindow? main = null;
        try
        {
            manager = new PatternDatabaseWindow { Left = -20000, Top = -20000,
                WindowStartupLocation = WindowStartupLocation.Manual, ShowInTaskbar = false };
            manager.Show(); manager.UpdateLayout();
            var grid = (DataGrid)manager.FindName("PatternGrid");
            Assert(grid.Items.Count == 1526, "Embedded pattern browser did not preserve 113 reference and 1413 production patterns.");
            Capture(manager, "pattern-db-browser.png");
            manager.Close();

            var emptyPath = Path.Combine(directory, "empty.tspdb");
            PatternDatabaseEditor.Save(PatternDatabaseEditor.CreateEmpty(), emptyPath);
            manager = new PatternDatabaseWindow(emptyPath) { Left = -20000, Top = -20000,
                WindowStartupLocation = WindowStartupLocation.Manual, ShowInTaskbar = false };
            manager.Show();
            var tabs = (TabControl)manager.FindName("PatternTabs"); tabs.SelectedIndex = 1;
            var board = (TextBox)manager.FindName("ManualBoardInput");
            var steps = (TextBox)manager.FindName("ManualStepsInput");
            Assert(board.Text.Replace("\r", "") == PatternDatabaseWindow.ExampleBoard, "Manual example text differs.");
            Pump(manager.Dispatcher.InvokeAsync(manager.ValidateManualAsync).Task.Unwrap());
            var add = (Button)manager.FindName("AddPatternButton");
            Assert(add.IsEnabled, "Real manual TSD did not pass the UI verification path.");
            foreach (var height in new[] { 810d, 650d })
            {
                manager.Height = height; manager.UpdateLayout();
                var bottom = add.TranslatePoint(new Point(0, add.ActualHeight), manager);
                Assert(add.ActualHeight > 0 && bottom.Y < manager.ActualHeight - 25,
                    "Manual confirmation/add action is outside the visible window.");
            }
            manager.Height = 810; manager.UpdateLayout();
            Capture(manager, "pattern-db-manual.png");
            Assert(manager.AddValidatedPattern() && manager.Database.Patterns.Count == 1 && manager.IsDirty,
                "Verified pattern was not added as an unsaved change.");
            Assert(!manager.AddValidatedPattern() && manager.Database.Patterns.Count == 1,
                "Repeated addition duplicated a normalized pattern.");

            var saved = Path.Combine(directory, "saved.tspdb");
            manager.SaveToPath(saved);
            Assert(!manager.IsDirty && PatternDatabaseEditor.Load(saved).Patterns.Count == 1, "UI save did not produce a reloadable database.");
            var draft = Path.Combine(directory, "manual.json");
            File.WriteAllText(draft, manager.ExportManualInputJson());
            steps.Text = "T Reverse 50 0";
            Assert(!add.IsEnabled, "Editing the input retained a stale verified candidate.");
            Pump(manager.Dispatcher.InvokeAsync(manager.ValidateManualAsync).Task.Unwrap());
            Assert(!manager.AddValidatedPattern() && manager.Database.Patterns.Count == 1,
                "Invalid manual pose entered the database.");
            manager.LoadManualInput(draft);
            Assert(steps.Text == PatternDatabaseWindow.ExampleSteps, "Draft JSON did not restore the original input.");
            tabs.SelectedIndex = 2; Capture(manager, "pattern-db-help.png");

            main = new MainWindow { Left = -20000, Top = -20000, ShowInTaskbar = false };
            string? chosen = null;
            manager.DatabaseSelected += path =>
            {
                chosen = path;
                Invoke(main, "ApplyPatternDatabase", path);
            };
            Invoke(manager, "ApplyDatabase");
            Assert(chosen == saved, "Apply did not select the saved database.");
            var options = (PersistentSearchOptions)Invoke(main, "BuildDecisionSearchOptions")!;
            Assert(options.EnablePatternDatabase && options.PatternDatabasePath == saved,
                "Selected database path or ON flag was not transported into runtime search options.");
            Invoke(main, "ApplySearchProfile", SearchExecutionProfile.ReviewDeep, false);
            options = (PersistentSearchOptions)Invoke(main, "BuildDecisionSearchOptions")!;
            Assert(!options.EnablePatternDatabase && options.PatternDatabasePath == saved,
                "Changing profile did not reset flags while retaining the explicitly selected file.");
            Invoke(main, "ApplyPatternDatabase", new object?[] { null });
            options = (PersistentSearchOptions)Invoke(main, "BuildDecisionSearchOptions")!;
            Assert(options.EnablePatternDatabase && options.PatternDatabasePath is null, "Embedded database reset did not reach runtime settings.");
            Console.WriteLine("PASS Pattern DB UI: 1526-template browsing, real manual proof, add/dedup, stale-input rejection, save/draft reload and runtime application");
        }
        finally
        {
            manager?.Close(); main?.Close();
            Directory.Delete(directory, recursive: true);
        }
    }

    private static object? Invoke(object target, string name, params object?[] arguments) =>
        (target.GetType().GetMethod(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException(name)).Invoke(target, arguments);

    private static void Pump(Task task)
    {
        var frame = new DispatcherFrame();
        var dispatcher = Dispatcher.CurrentDispatcher;
        _ = task.ContinueWith(_ => dispatcher.BeginInvoke(new Action(() => frame.Continue = false)), TaskScheduler.Default);
        Dispatcher.PushFrame(frame);
        task.GetAwaiter().GetResult();
    }

    private static void Capture(Window window, string name)
    {
        var directory = Environment.GetEnvironmentVariable("TETRIO_PATTERN_EDITOR_SCREENSHOT_DIR");
        if (string.IsNullOrWhiteSpace(directory)) return;
        window.UpdateLayout();
        var image = new RenderTargetBitmap((int)Math.Ceiling(window.ActualWidth), (int)Math.Ceiling(window.ActualHeight), 96, 96, PixelFormats.Pbgra32);
        image.Render(window);
        var encoder = new PngBitmapEncoder();
        encoder.Frames.Add(BitmapFrame.Create(image));
        Directory.CreateDirectory(directory);
        using var output = File.Create(Path.Combine(directory, name));
        encoder.Save(output);
    }

    private static void Assert(bool condition, string message)
    { if (!condition) throw new InvalidOperationException(message); }
}
