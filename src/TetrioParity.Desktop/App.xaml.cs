using System.Windows;
using System.Windows.Threading;
using TetrioParity.Desktop.Diagnostics;

namespace TetrioParity.Desktop;

public partial class App : Application
{
    protected override void OnStartup(StartupEventArgs e)
    {
        DiagnosticLog.Initialize();
        DispatcherUnhandledException += OnDispatcherUnhandledException;
        AppDomain.CurrentDomain.UnhandledException += OnUnhandledException;
        TaskScheduler.UnobservedTaskException += OnUnobservedTaskException;
        base.OnStartup(e);
    }

    protected override void OnExit(ExitEventArgs e)
    {
        DiagnosticLog.Info("APPLICATION exiting");
        DiagnosticLog.Shutdown(TimeSpan.FromSeconds(2));
        base.OnExit(e);
    }

    private static void OnDispatcherUnhandledException(
        object sender,
        DispatcherUnhandledExceptionEventArgs e)
    {
        DiagnosticLog.Error("dispatcher-unhandled", e.Exception);
        DiagnosticLog.Flush(TimeSpan.FromSeconds(1));
    }

    private static void OnUnhandledException(object sender, UnhandledExceptionEventArgs e)
    {
        if (e.ExceptionObject is not Exception exception)
        {
            return;
        }

        DiagnosticLog.Error(
            $"appdomain-unhandled terminating={e.IsTerminating}",
            exception);
        DiagnosticLog.Flush(TimeSpan.FromSeconds(1));
    }

    private static void OnUnobservedTaskException(
        object? sender,
        UnobservedTaskExceptionEventArgs e)
    {
        DiagnosticLog.Error("task-unobserved", e.Exception);
        DiagnosticLog.Flush(TimeSpan.FromSeconds(1));
    }
}
