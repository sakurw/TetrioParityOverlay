using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using TetrioParity.Capture.Windows;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;

namespace TetrioParity.Input.Windows;

/// <summary>
/// Captures configured game keys only while one exact top-level window is in the
/// foreground. The low-level hook never blocks on consumers and never stores text.
/// </summary>
public sealed class ForegroundWindowKeyboardInputSource : IInputSource
{
    private readonly WindowTarget _target;
    private KeyboardHookEventFilter _filter;
    private readonly OrderedInputSignalChannel _signals = new();
    private readonly TaskCompletionSource _started = new(
        TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly Thread _hookThread;
    private NativeKeyboardMethods.LowLevelKeyboardProcedure? _hookProcedure;
    private nint _hook;
    private uint _hookThreadId;
    private int _readerStarted;
    private int _disposed;

    private ForegroundWindowKeyboardInputSource(
        WindowTarget target,
        IEnumerable<GameKeyBinding> bindings)
    {
        _target = target;
        _filter = new KeyboardHookEventFilter(target.Handle, bindings);
        _hookThread = new Thread(HookThreadMain)
        {
            IsBackground = true,
            Name = "TETR.IO scoped keyboard input",
        };
    }

    public WindowTarget Target => _target;

    internal KeyboardHookEventFilter EventFilter => Volatile.Read(ref _filter);

    /// <summary>Atomically replaces the map without restarting capture or losing its FIFO.</summary>
    public void UpdateBindings(IEnumerable<GameKeyBinding> bindings)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        var replacement = new KeyboardHookEventFilter(_target.Handle, bindings);
        Volatile.Write(ref _filter, replacement);
    }

    /// <summary>
    /// Starts a WH_KEYBOARD_LL hook on its own message-pump thread. The returned
    /// source is ready before this method completes.
    /// </summary>
    public static async Task<ForegroundWindowKeyboardInputSource> StartAsync(
        WindowTarget target,
        IEnumerable<GameKeyBinding> bindings,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(target);
        if (target.Handle == 0 || !NativeKeyboardMethods.IsWindow(target.Handle))
        {
            throw new ArgumentException("The target window no longer exists.", nameof(target));
        }

        var source = new ForegroundWindowKeyboardInputSource(target, bindings);
        source._hookThread.Start();
        try
        {
            await source._started.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
            return source;
        }
        catch
        {
            await source.DisposeAsync().ConfigureAwait(false);
            throw;
        }
    }

    public async IAsyncEnumerable<InputSignal> ReadAllAsync(
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (Interlocked.Exchange(ref _readerStarted, 1) != 0)
        {
            throw new InvalidOperationException("An input source supports one active reader.");
        }

        try
        {
            await foreach (var signal in _signals.ReadAllAsync(cancellationToken).ConfigureAwait(false))
            {
                yield return signal;
            }
        }
        finally
        {
            Interlocked.Exchange(ref _readerStarted, 0);
        }
    }

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }

        var threadId = Volatile.Read(ref _hookThreadId);
        if (threadId != 0)
        {
            _ = NativeKeyboardMethods.PostThreadMessage(
                threadId,
                NativeKeyboardMethods.WmQuit,
                0,
                0);
        }

        if (_hookThread.IsAlive && Thread.CurrentThread != _hookThread)
        {
            await Task.Run(_hookThread.Join).ConfigureAwait(false);
        }

        _signals.Complete();
    }

    private void HookThreadMain()
    {
        Exception? completionError = null;
        try
        {
            _hookThreadId = NativeKeyboardMethods.GetCurrentThreadId();
            _ = NativeKeyboardMethods.PeekMessage(
                out _,
                0,
                0,
                0,
                NativeKeyboardMethods.PmNoRemove);

            if (Volatile.Read(ref _disposed) != 0)
            {
                _started.TrySetCanceled();
                return;
            }

            _hookProcedure = HookCallback;
            _hook = NativeKeyboardMethods.SetWindowsHookEx(
                NativeKeyboardMethods.WhKeyboardLl,
                _hookProcedure,
                NativeKeyboardMethods.GetModuleHandle(null),
                0);
            if (_hook == 0)
            {
                throw new Win32Exception(Marshal.GetLastWin32Error());
            }

            _started.TrySetResult();
            while (true)
            {
                var result = NativeKeyboardMethods.GetMessage(out var message, 0, 0, 0);
                if (result == 0)
                {
                    break;
                }

                if (result < 0)
                {
                    throw new Win32Exception(Marshal.GetLastWin32Error());
                }

                _ = NativeKeyboardMethods.TranslateMessage(in message);
                _ = NativeKeyboardMethods.DispatchMessage(in message);
            }
        }
        catch (Exception exception)
        {
            completionError = exception;
            _started.TrySetException(exception);
        }
        finally
        {
            if (_hook != 0)
            {
                _ = NativeKeyboardMethods.UnhookWindowsHookEx(_hook);
                _hook = 0;
            }

            _signals.Complete(completionError);
        }
    }

    private nint HookCallback(int code, nint message, nint data)
    {
        if (code >= 0)
        {
            try
            {
                var hookData = Marshal.PtrToStructure<NativeKeyboardMethods.LowLevelKeyboardData>(data);
                if (EventFilter.TryTranslate(
                        (uint)message,
                        hookData.VirtualKeyCode,
                        hookData.Flags,
                        NativeKeyboardMethods.GetForegroundWindow(),
                        Stopwatch.GetTimestamp(),
                        out var signal) &&
                    signal is not null)
                {
                    _ = _signals.TryWrite(signal);
                }
            }
            catch
            {
                // A global hook must always return promptly. Invalid native data is
                // ignored and deliberately not exposed as logging or user input.
            }
        }

        return NativeKeyboardMethods.CallNextHookEx(0, code, message, data);
    }
}
