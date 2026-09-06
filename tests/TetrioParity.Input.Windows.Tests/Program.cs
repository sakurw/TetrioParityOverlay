using System.Diagnostics;
using System.Windows;
using System.Windows.Interop;
using System.Windows.Threading;
using TetrioParity.Capture.Windows;
using TetrioParity.Engine.Models;
using TetrioParity.Input.Windows;

namespace TetrioParity.Input.Windows.Tests;

internal static class Program
{
    private const int VkLeft = 0x25;
    private const int VkRight = 0x27;
    private const int VkSpace = 0x20;

    [STAThread]
    private static int Main()
    {
        try
        {
            TestFilteringAndMapping();
            TestDuplicateBindingsRejected();
            TestOrderedLosslessQueueAsync().GetAwaiter().GetResult();
            TestHookLifecycle();
            return 0;
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"FAIL {exception}");
            return 1;
        }
    }

    private static void TestFilteringAndMapping()
    {
        var target = (nint)0x1234;
        var filter = new KeyboardHookEventFilter(
            target,
            new[]
            {
                new GameKeyBinding(GameAction.MoveLeft, VkLeft),
                new GameKeyBinding(GameAction.MoveRight, VkRight),
            });

        Assert(filter.TryTranslate(
            NativeKeyboardMethods.WmKeyDown,
            VkLeft,
            0,
            target,
            10,
            out var down), "Configured foreground key-down was rejected.");
        Assert(down is { Action: GameAction.MoveLeft, Transition: KeyTransition.Down, TimestampTicks: 10,
                PhysicalPressId: > 0, IsRepeat: false },
            "Key-down mapping was incorrect.");
        Assert(!filter.TryTranslate(
            NativeKeyboardMethods.WmKeyDown,
            VkLeft,
            0,
            target,
            10,
            out _), "An OS key-repeat escaped as a second physical Down.");
        Assert(filter.TryTranslate(
            NativeKeyboardMethods.WmKeyUp,
            VkLeft,
            0,
            target,
            10,
            out var released), "The physical key release was rejected.");
        Assert(released?.PhysicalPressId == down!.PhysicalPressId, "Down and Up lost their physical press identity.");
        Assert(filter.TryTranslate(
            NativeKeyboardMethods.WmKeyDown,
            VkLeft,
            0,
            target,
            10,
            out var secondPress), "A new press after release was rejected.");
        Assert(secondPress!.PhysicalPressId > down.PhysicalPressId, "A new press reused the previous physical press ID.");

        Assert(filter.TryTranslate(
            NativeKeyboardMethods.WmKeyUp,
            VkRight,
            0,
            target,
            11,
            out var up), "Configured foreground key-up was rejected.");
        Assert(up == new InputSignal(GameAction.MoveRight, KeyTransition.Up, 11),
            "Key-up mapping was incorrect.");

        Assert(!filter.TryTranslate(
            NativeKeyboardMethods.WmKeyDown,
            VkSpace,
            0,
            target,
            12,
            out _), "An unknown key escaped the filter.");
        Assert(!filter.TryTranslate(
            NativeKeyboardMethods.WmKeyDown,
            VkLeft,
            0,
            (nint)0x5678,
            13,
            out _), "A background-window key escaped the filter.");
        Assert(!filter.TryTranslate(
            NativeKeyboardMethods.WmKeyDown,
            VkLeft,
            NativeKeyboardMethods.LlkhfInjected,
            target,
            14,
            out _), "An injected key escaped the filter.");
        Assert(!filter.TryTranslate(
            0x9999,
            VkLeft,
            0,
            target,
            15,
            out _), "A non-key transition escaped the filter.");

        Console.WriteLine("PASS filter=foreground+known+physical transitions only");
    }

    private static void TestDuplicateBindingsRejected()
    {
        AssertThrows<ArgumentException>(() => new KeyboardHookEventFilter(
            (nint)1,
            new[]
            {
                new GameKeyBinding(GameAction.MoveLeft, VkLeft),
                new GameKeyBinding(GameAction.MoveRight, VkLeft),
            }));
        AssertThrows<ArgumentException>(() => new KeyboardHookEventFilter(
            (nint)1,
            new[]
            {
                new GameKeyBinding(GameAction.MoveLeft, VkLeft),
                new GameKeyBinding(GameAction.MoveLeft, VkRight),
            }));
        Console.WriteLine("PASS duplicate-bindings=rejected");
    }

    private static async Task TestOrderedLosslessQueueAsync()
    {
        const int signalCount = 50_000;
        var signals = new OrderedInputSignalChannel();
        var stopwatch = Stopwatch.StartNew();
        for (var index = 0; index < signalCount; index++)
        {
            var action = (index & 1) == 0 ? GameAction.MoveLeft : GameAction.MoveRight;
            Assert(signals.TryWrite(new InputSignal(action, KeyTransition.Down, index)),
                $"FIFO rejected signal {index}.");
        }

        signals.Complete();
        var read = 0;
        await foreach (var signal in signals.ReadAllAsync(CancellationToken.None))
        {
            Assert(signal.TimestampTicks == read, $"FIFO order changed at signal {read}.");
            read++;
        }

        stopwatch.Stop();
        Assert(read == signalCount, $"FIFO lost {signalCount - read} signals.");
        var rate = signalCount / stopwatch.Elapsed.TotalSeconds;
        Assert(rate > 16, $"Measured handoff rate {rate:N0}/s is below 16/s.");
        Console.WriteLine($"PASS fifo={read:N0} loss=0 handoff={rate:N0}/s");
    }

    private static void TestHookLifecycle()
    {
        var window = new Window
        {
            Title = "Parity Input Hook Smoke Fixture",
            Width = 400,
            Height = 300,
            WindowStartupLocation = WindowStartupLocation.CenterScreen,
            ShowInTaskbar = false,
        };

        try
        {
            window.Show();
            window.Dispatcher.Invoke(static () => { }, DispatcherPriority.ApplicationIdle);
            var handle = new WindowInteropHelper(window).Handle;
            var target = WindowCatalog.FindVisible("Parity Input Hook Smoke Fixture")
                .Single(candidate => candidate.Handle == handle);

            var source = ForegroundWindowKeyboardInputSource.StartAsync(
                    target,
                    new[] { new GameKeyBinding(GameAction.HardDrop, VkSpace) })
                .GetAwaiter()
                .GetResult();
            try
            {
                Assert(source.Target.Handle == handle, "Hook target changed during startup.");
                source.UpdateBindings([new GameKeyBinding(GameAction.RotateClockwise, VkSpace)]);
                Assert(source.EventFilter.TryTranslate(NativeKeyboardMethods.WmKeyDown,
                    VkSpace, 0, handle, 50, out var changed) && changed!.Action == GameAction.RotateClockwise,
                    "A live binding update retained the previous Hard Drop mapping.");
                var acceptedFilter = source.EventFilter;
                AssertThrows<ArgumentException>(() => source.UpdateBindings([
                    new GameKeyBinding(GameAction.Hold, VkSpace), new GameKeyBinding(GameAction.HardDrop, VkSpace)]));
                Assert(ReferenceEquals(acceptedFilter, source.EventFilter), "Invalid update replaced the active key map.");
                Console.WriteLine($"PASS hook=start/dispose target=0x{handle:X}");
            }
            finally
            {
                source.DisposeAsync().AsTask().GetAwaiter().GetResult();
            }
        }
        finally
        {
            window.Close();
        }
    }

    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    private static void AssertThrows<TException>(Action action)
        where TException : Exception
    {
        try
        {
            action();
        }
        catch (TException)
        {
            return;
        }

        throw new InvalidOperationException($"Expected {typeof(TException).Name} was not thrown.");
    }
}
