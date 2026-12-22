// Threads of the queue-aware search and its deadline. On a busy PC the threads below normal priority can stand still for tens of
// milliseconds, and a loop that waits for all of them stands still with them. Here the leading thread computes the parts of a thread that
// does not come back itself, and the caller only waits for the clock, so a slow helper does not hold up the answer. Every thread stays
// below normal priority, always: the game, OBS and the recognition go first, even when the value comes later or is rougher for it.
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace TetrioParity.ContinuationRuntime;

/// <summary>The search ended before its result.</summary>
internal sealed class SearchStoppedException : Exception;

/// <summary>When a search has to stop: at a time (Stopwatch ticks), when cancelled, or when told to.</summary>
internal sealed class SearchStop(long end, CancellationToken token)
{
    private volatile bool _now;
    private long _end = end;

    /// <summary>Sets the time.</summary>
    public void At(long ticks) => Volatile.Write(ref _end, ticks);
    public CancellationToken Token => token;
    public void Now() => _now = true;
    public void Check()
    {
        token.ThrowIfCancellationRequested();
        if (_now || Stopwatch.GetTimestamp() >= Volatile.Read(ref _end)) throw new SearchStoppedException();
    }
}

/// <summary>
/// A leading thread (the one that calls For) and helpers that wait for the next loop. The parts of a loop must be repeatable: a part may run
/// twice, at the same time or long after the loop has ended. So a part writes only final values, and only to memory that no later
/// part of this search uses for something else.
/// </summary>
internal sealed class SearchTeam
{
    /// <summary>What a thread needs for itself.</summary>
    public sealed class Worker
    {
        public readonly ProverMoves? Moves = ProverMoves.IsSupported ? new() : null;
        public readonly ContinuationLookAhead? Look = ProverMoves.IsSupported ? new() : null;
        public readonly SpinFilter Filter = new();
        public readonly ushort[] Rows = new ushort[ContinuationValueConstants.RowCount];
        public readonly List<(ContinuationMove Move, ulong Spins)> Found = [];
    }

    private sealed class Loop(int count, int threads, Action<int, Worker> body)
    {
        public readonly int Count = count, Threads = threads;
        public readonly byte[] Finished = new byte[count];
        public int Next, Done;
        public Exception? Error;

        public int Claim() => Volatile.Read(ref Next) >= Count ? Count : Interlocked.Increment(ref Next) - 1;

        public void Run(int i, Worker worker)
        {
            try { body(i, worker); }
            catch (Exception e) { Interlocked.CompareExchange(ref Error, e, null); }
            if (Interlocked.Exchange(ref Finished[i], 1) == 0) Interlocked.Increment(ref Done);
        }
    }

    private sealed class Helper
    {
        public readonly Worker Worker = new();
        public readonly SemaphoreSlim Wake = new(0);
        public int Asleep;
    }

    private static readonly long SpinTicks = Stopwatch.Frequency / 50_000; // 20 us: most loops follow each other faster
    private readonly Worker _own = new();
    private readonly List<Helper> _helpers = [];
    private volatile Loop? _loop;
    private Thread? _lead;
    private Action? _work;
    private readonly SemaphoreSlim _start = new(0);
    private int _busy;

    /// <summary>Checked before every part, by the leading thread.</summary>
    public SearchStop? Stop { get; set; }

    /// <summary>Parts that the leading thread took over from a helper that did not come back (measurements).</summary>
    public long TakenOver { get; private set; }

    /// <summary>Ends when every part has been run. Throws what a part has thrown, or what Stop throws.</summary>
    public void For(int count, int threads, Action<int, Worker> body)
    {
        if (count == 0) return;
        threads = Math.Min(threads, count);
        if (threads <= 1)
        {
            for (var i = 0; i < count; i++) { Stop?.Check(); body(i, _own); }
            return;
        }
        while (_helpers.Count < threads - 1) Add();
        var loop = new Loop(count, threads, body);
        var start = Stopwatch.GetTimestamp();
        _loop = loop;
        Interlocked.MemoryBarrier();
        for (var h = 0; h < threads - 1; h++)
            if (Volatile.Read(ref _helpers[h].Asleep) != 0 && Interlocked.Exchange(ref _helpers[h].Asleep, 0) != 0) _helpers[h].Wake.Release();
        try
        {
            for (int i; (i = loop.Claim()) < count;) { Stop?.Check(); loop.Run(i, _own); }
            if (Volatile.Read(ref loop.Done) < count) Finish(loop, start);
        }
        finally { Interlocked.Exchange(ref loop.Next, count); } // no new parts
        if (loop.Error is { } error) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(error);
    }

    /// <summary>Waits about as long as the last parts should take, then runs them here.</summary>
    private void Finish(Loop loop, long start)
    {
        var now = Stopwatch.GetTimestamp();
        var until = now + Math.Max(3 * (now - start) * loop.Threads / loop.Count, Stopwatch.Frequency / 20_000);
        while (Volatile.Read(ref loop.Done) < loop.Count && Stopwatch.GetTimestamp() < until) Thread.SpinWait(10);
        for (var i = 0; i < loop.Count && Volatile.Read(ref loop.Done) < loop.Count; i++)
        {
            if (Volatile.Read(ref loop.Finished[i]) != 0) continue;
            Stop?.Check();
            TakenOver++;
            loop.Run(i, _own);
        }
    }

    /// <summary>True when no helper is inside a part any more: only then the memory may be used for another search.</summary>
    public bool IsIdle => Volatile.Read(ref _busy) == 0;

    private void Add()
    {
        var helper = new Helper();
        var index = _helpers.Count;
        _helpers.Add(helper);
        new Thread(() => { FastCores.Apply(); Help(helper, index); }) { IsBackground = true, Name = $"continuation-{index}", Priority = ThreadPriority.BelowNormal }.Start();
    }

    private void Help(Helper me, int index)
    {
        Loop? last = null;
        while (true)
        {
            var loop = _loop;
            if (loop == last || loop is null)
            {
                var until = Stopwatch.GetTimestamp() + SpinTicks;
                while ((loop = _loop) == last && Stopwatch.GetTimestamp() < until) Thread.SpinWait(10);
                if (loop == last || loop is null)
                {
                    Interlocked.Exchange(ref me.Asleep, 1);
                    // a loop that came before the flag was up: whoever takes the flag down has to act on it
                    if (_loop == last || Interlocked.Exchange(ref me.Asleep, 0) == 0) me.Wake.Wait();
                    continue;
                }
            }
            last = loop;
            if (index >= loop.Threads - 1) continue;
            Interlocked.Increment(ref _busy);
            for (int i; (i = loop.Claim()) < loop.Count;) loop.Run(i, me.Worker);
            Interlocked.Decrement(ref _busy);
        }
    }

    // ------------------------------------------------------------------ the leading thread, for a caller that does not wait for the end

    /// <summary>Runs work on the leading thread of the team, below normal priority.</summary>
    public void Post(Action work)
    {
        if (_lead is null)
        {
            _lead = new Thread(() => { FastCores.Apply(); while (true) { _start.Wait(); _work!(); } }) { IsBackground = true, Name = "continuation-lead", Priority = ThreadPriority.BelowNormal };
            _lead.Start();
        }
        _work = work;
        _start.Release();
    }

    // ------------------------------------------------------------------ the threads outlive the search objects

    private static readonly System.Collections.Concurrent.ConcurrentBag<SearchTeam> Unused = [];

    public static SearchTeam Take() => Unused.TryTake(out var team) ? team : new SearchTeam();

    /// <summary>Only when IsIdle.</summary>
    public void Return() => Unused.Add(this);
}

/// <summary>
/// Windows likes to run threads below normal priority on the efficient cores of a hybrid processor, where the int8 layers take about
/// 2.8 times as long. With TETRIO_D1_FAST_CORES=1 the search threads ask for the fast ones (no power throttling; the priority stays). Off by
/// default: the game, OBS and the recognition need those cores.
/// </summary>
internal static class FastCores
{
    private struct State { public uint Version, Control, Throttled; }

    public const string Variable = "TETRIO_D1_FAST_CORES";
    public static bool Enabled { get; } = Environment.GetEnvironmentVariable(Variable)?.Trim() == "1";

    /// <summary>For the calling thread. No effect where Windows does not know the setting.</summary>
    public static void Apply()
    {
        if (!Enabled || !OperatingSystem.IsWindows()) return;
        var state = new State { Version = 1, Control = 1 /* execution speed */, Throttled = 0 };
        SetThreadInformation(GetCurrentThread(), 3 /* power throttling */, in state, 12);
    }

    [DllImport("kernel32.dll")]
    private static extern nint GetCurrentThread();

    [DllImport("kernel32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetThreadInformation(nint thread, int kind, in State state, int size);
}

/// <summary>
/// Waits with a precision of about a millisecond; the timeouts of the ordinary waits are rounded up to the clock tick of Windows, 15.6 ms.
/// </summary>
internal sealed class Alarm : IDisposable
{
    private readonly EventWaitHandle? _timer;

    public Alarm()
    {
        if (!OperatingSystem.IsWindows()) return;
        var handle = CreateWaitableTimerExW(0, 0, 2 /* high resolution */, 0x1F0003);
        if (handle == 0) return;
        _timer = new EventWaitHandle(false, EventResetMode.AutoReset);
        _timer.SafeWaitHandle.Dispose();
        _timer.SafeWaitHandle = new Microsoft.Win32.SafeHandles.SafeWaitHandle(handle, ownsHandle: true);
    }

    /// <summary>Index of the signalled handle, or -1 at the time `end` (Stopwatch ticks).</summary>
    public int Wait(long end, params ReadOnlySpan<WaitHandle> handles)
    {
        if (end == long.MaxValue) return WaitHandle.WaitAny([.. handles]);
        var left = end - Stopwatch.GetTimestamp();
        var due = left <= 0 ? 0 : -Math.Max(1, (long)(left * (1e7 / Stopwatch.Frequency))); // 100 ns, negative = from now on
        WaitHandle[] all = [.. handles];
        if (due == 0 || _timer is null || !SetWaitableTimer(_timer.SafeWaitHandle.DangerousGetHandle(), due, 0, 0, 0, false))
        {
            var i = WaitHandle.WaitAny(all, TimeSpan.FromTicks(-due));
            return i == WaitHandle.WaitTimeout ? -1 : i;
        }
        var at = WaitHandle.WaitAny([.. all, _timer]);
        return at == all.Length ? -1 : at;
    }

    public void Dispose() => _timer?.Dispose();

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    private static extern nint CreateWaitableTimerExW(nint attributes, nint name, uint flags, uint access);

    [DllImport("kernel32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetWaitableTimer(nint timer, in long due, int period, nint completion, nint argument, [MarshalAs(UnmanagedType.Bool)] bool resume);
}
