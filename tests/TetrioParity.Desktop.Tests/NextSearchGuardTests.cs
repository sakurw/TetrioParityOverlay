using System.Reflection;
using TetrioParity.Core.Domain;
using TetrioParity.Desktop;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Engine.Realtime;
using TetrioParity.Search.Planning;

namespace TetrioParity.Desktop.Tests;

internal static class NextSearchGuardTests
{
    public static void Run(MainWindow window)
    {
        using var search = new WaitForCancellationSearch();
        var coordinator = new LatestDecisionAnalysisCoordinator(search);
        var host = new RealtimeAnalysisHost(new NoFrames(), new NoNext());
        FieldInfo Field(string name) => typeof(MainWindow).GetField(name, BindingFlags.NonPublic | BindingFlags.Instance)!;
        var names = new[] { "_liveHost", "_decisionCoordinator", "_liveVisionSessionId", "_liveResetAtTicks" };
        var saved = names.ToDictionary(name => name, name => Field(name).GetValue(window));
        var handler = typeof(MainWindow).GetMethod("LiveHost_Updated", BindingFlags.NonPublic | BindingFlags.Instance)!;
        NextObservation Next(CellKind first, long time, long session = 5) => new([first, CellKind.J, CellKind.L], 1, time, "UI-guard", SessionId: session);
        var snapshot = new AnalysisSnapshot(null, [], 1, SyncState.Tracking, null, 10);
        void Deliver(object sender, NextObservation next)
        {
            // Block the actual WPF dispatcher while the recognition callback runs.
            Task.Run(() => handler.Invoke(window, [sender,
                new RealtimeAnalysisUpdate(snapshot, null, next, next.TimestampTicks, TimeSpan.Zero)]))
                .GetAwaiter().GetResult();
        }
        try
        {
            Field("_liveHost").SetValue(window, host);
            Field("_decisionCoordinator").SetValue(window, coordinator);
            Field("_liveVisionSessionId").SetValue(window, 5L);
            Field("_liveResetAtTicks").SetValue(window, 10L);
            coordinator.ObserveNext(Next(CellKind.I, 10));
            var pending = coordinator.Submit(new DecisionAnalysisRequest(new BoardSnapshot(), CellKind.T,
                [CellKind.I, CellKind.J, CellKind.L], DecisionHoldKnowledge.KnownEmpty, null, true, 1, 1, 10,
                sourceNextTimestampTicks: 10));
            Assert(search.Started.Wait(TimeSpan.FromSeconds(2)), "UI guard search never started.");
            Deliver(new object(), Next(CellKind.O, 15));
            Deliver(host, Next(CellKind.O, 18, session: 4));
            Deliver(host, Next(CellKind.I, 20));
            Assert(!search.Cancelled.IsSet && coordinator.LatestContextId == pending.ContextId,
                "Foreign host/session or unchanged NEXT cancelled valid work.");
            Deliver(host, Next(CellKind.O, 30));
            Assert(search.Cancelled.IsSet && coordinator.LatestContextId > pending.ContextId,
                "NEXT cancellation was delayed until the WPF dispatcher could run.");
            Console.WriteLine("PASS NEXT cancels on recognition thread with blocked WPF dispatcher; host/session guards preserved");
        }
        finally
        {
            coordinator.DisposeAsync().AsTask().GetAwaiter().GetResult();
            host.DisposeAsync().AsTask().GetAwaiter().GetResult();
            foreach (var item in saved) Field(item.Key).SetValue(window, item.Value);
            // Queued UI callbacks now fail the restored host-identity check.
        }
    }

    private static void Assert(bool condition, string message) { if (!condition) throw new InvalidOperationException(message); }
    private sealed class WaitForCancellationSearch : IGoalDirectedTSpinSearch, IDisposable
    {
        public ManualResetEventSlim Started { get; } = new();
        public ManualResetEventSlim Cancelled { get; } = new();
        public GoalDirectedTSpinSearchResult Search(GoalDirectedSearchRequest request, CancellationToken cancellationToken = default)
        {
            using var registration = cancellationToken.Register(Cancelled.Set);
            Started.Set();
            if (!Cancelled.Wait(TimeSpan.FromSeconds(5))) throw new TimeoutException("NEXT guard did not cancel.");
            cancellationToken.ThrowIfCancellationRequested();
            throw new InvalidOperationException("Cancellation event has no cancelled token.");
        }
        public void Dispose() { Started.Dispose(); Cancelled.Dispose(); }
    }
    private sealed class NoFrames : IFrameSource
    {
        public IAsyncEnumerable<CapturedFrame> ReadAllAsync(CancellationToken token) => throw new NotSupportedException();
        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
    private sealed class NoNext : IPieceClassifier
    { public ValueTask<NextObservation?> ClassifyNextAsync(CapturedFrame frame, CancellationToken token) => ValueTask.FromResult<NextObservation?>(null); }
}
