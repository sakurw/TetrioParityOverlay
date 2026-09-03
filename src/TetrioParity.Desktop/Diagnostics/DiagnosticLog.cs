using System.IO;
using System.Reflection;
using System.Threading.Channels;

namespace TetrioParity.Desktop.Diagnostics;

/// <summary>
/// Non-blocking, session-scoped diagnostics for failures that cannot be reconstructed
/// from the seven lines retained by the on-screen event view.
/// </summary>
internal static class DiagnosticLog
{
    private const int Capacity = 8192;
    private static readonly object InitializationGate = new();
    private static Channel<LogCommand>? _channel;
    private static Task? _writerTask;
    private static string? _currentLogPath;

    internal static string CurrentLogPath
    {
        get
        {
            EnsureInitialized();
            return _currentLogPath!;
        }
    }

    internal static void Initialize(string? logDirectory = null)
    {
        lock (InitializationGate)
        {
            if (_channel is not null)
            {
                return;
            }

            logDirectory ??= Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "TetrioParityOverlay",
                "logs");
            _currentLogPath = Path.Combine(
                logDirectory,
                $"session-{DateTimeOffset.Now:yyyyMMdd-HHmmss-fff}-p{Environment.ProcessId}.log");
            _channel = Channel.CreateBounded<LogCommand>(
                new BoundedChannelOptions(Capacity)
                {
                    SingleReader = true,
                    SingleWriter = false,
                    AllowSynchronousContinuations = false,
                    FullMode = BoundedChannelFullMode.DropOldest,
                });
            _writerTask = Task.Run(() => WriteLoopAsync(_currentLogPath, _channel.Reader));
        }

        var version = Assembly.GetEntryAssembly()?
            .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?
            .InformationalVersion ?? "unknown";
        Info($"APPLICATION started version={version} pid={Environment.ProcessId}");
    }

    internal static void Info(string message) => Write("INFO", message);

    internal static void Error(string context, Exception exception)
    {
        ArgumentNullException.ThrowIfNull(exception);
        Write("ERROR", $"{context} exception={Flatten(exception.ToString())}");
    }

    internal static bool Flush(TimeSpan timeout)
    {
        EnsureInitialized();
        var completion = new TaskCompletionSource(
            TaskCreationOptions.RunContinuationsAsynchronously);
        if (!_channel!.Writer.TryWrite(new FlushCommand(completion)))
        {
            return false;
        }

        try
        {
            return completion.Task.Wait(timeout);
        }
        catch
        {
            return false;
        }
    }

    internal static void Shutdown(TimeSpan timeout)
    {
        Channel<LogCommand>? channel;
        Task? writerTask;
        lock (InitializationGate)
        {
            channel = _channel;
            writerTask = _writerTask;
        }

        if (channel is null || writerTask is null)
        {
            return;
        }

        channel.Writer.TryComplete();
        try
        {
            _ = writerTask.Wait(timeout);
        }
        catch
        {
            // Diagnostics must never prevent application shutdown.
        }
    }

    private static void Write(string level, string message)
    {
        EnsureInitialized();
        var line =
            $"{DateTimeOffset.Now:O} [{level}] [T{Environment.CurrentManagedThreadId}] {Flatten(message)}";
        _channel!.Writer.TryWrite(new LineCommand(line));
    }

    private static void EnsureInitialized()
    {
        if (Volatile.Read(ref _channel) is null)
        {
            Initialize();
        }
    }

    private static async Task WriteLoopAsync(
        string path,
        ChannelReader<LogCommand> reader)
    {
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            await using var stream = new FileStream(
                path,
                FileMode.Append,
                FileAccess.Write,
                FileShare.ReadWrite,
                bufferSize: 16 * 1024,
                useAsync: true);
            await using var writer = new StreamWriter(stream)
            {
                AutoFlush = true,
            };

            await foreach (var command in reader.ReadAllAsync().ConfigureAwait(false))
            {
                switch (command)
                {
                    case LineCommand line:
                        await writer.WriteLineAsync(line.Value).ConfigureAwait(false);
                        break;
                    case FlushCommand flush:
                        await writer.FlushAsync().ConfigureAwait(false);
                        flush.Completion.TrySetResult();
                        break;
                }
            }

            await writer.FlushAsync().ConfigureAwait(false);
        }
        catch
        {
            // Logging is best-effort and must not become a new runtime failure.
        }
    }

    private static string Flatten(string value) => value
        .Replace("\r\n", "\\n", StringComparison.Ordinal)
        .Replace('\r', '\n')
        .Replace("\n", "\\n", StringComparison.Ordinal);

    private abstract record LogCommand;

    private sealed record LineCommand(string Value) : LogCommand;

    private sealed record FlushCommand(TaskCompletionSource Completion) : LogCommand;
}
