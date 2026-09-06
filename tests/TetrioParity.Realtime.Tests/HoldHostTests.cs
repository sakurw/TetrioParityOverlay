using System.Runtime.CompilerServices;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Ports;
using TetrioParity.Engine.Realtime;

namespace TetrioParity.Realtime.Tests;

internal static class HoldHostTests
{
    internal static async Task Run()
    {
        ObservationInvariants();
        await SameFrameOrderAndTiming();
        await HoldOnlyDoesNotInventBoardOrFlow();
        await FrameCompletionWithoutObservations();
        await RejectConflictingContext();
        await NullHoldStillRunsBoard();
        await CancellationAfterHoldSuppressesPublication();
        Console.WriteLine("PASS HOLD host: model invariants, shared frame order, context, cancellation and measured stages");
    }

    private static void ObservationInvariants()
    {
        foreach (var piece in new[] { CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.T, CellKind.Z })
            Require(new HoldObservation(HoldVisualState.Piece, piece, 1, 10, "skin", 2, 1, 11).Piece == piece,
                "A tetromino was rejected.");
        foreach (var state in new[] { HoldVisualState.Empty, HoldVisualState.Unknown })
            Require(new HoldObservation(state, null, 0, 10, "skin", 2, 1).Piece is null, "An absent piece was fabricated.");
        Throws(() => new HoldObservation(HoldVisualState.Empty, CellKind.T, 1, 10, "skin", 2, 1));
        Throws(() => new HoldObservation(HoldVisualState.Unknown, CellKind.T, 1, 10, "skin", 2, 1));
        Throws(() => new HoldObservation(HoldVisualState.Piece, null, 1, 10, "skin", 2, 1));
        Throws(() => new HoldObservation(HoldVisualState.Piece, CellKind.Garbage, 1, 10, "skin", 2, 1));
        Throws(() => new HoldObservation(HoldVisualState.Piece, CellKind.T, double.NaN, 10, "skin", 2, 1));
        Throws(() => new HoldObservation(HoldVisualState.Piece, CellKind.T, 1, 10, "skin", 2, 1, 9));
        Require(typeof(HoldObservation).GetProperty("HoldAvailable") is null, "Visual evidence must not own HOLD availability.");
    }

    private static async Task SameFrameOrderAndTiming()
    {
        var calls = new List<string>();
        var source = new FrameSource();
        var recognizers = new Recognizers(source.Frame, calls);
        await using var host = new RealtimeAnalysisHost(source, recognizers, recognizers, holdRecognizer: recognizers);
        var updates = new List<RealtimeAnalysisUpdate>();
        host.Updated += (_, update) =>
        {
            calls.Add(update.Next is not null ? "publish-next" : update.Hold is not null ? "publish-hold" : "publish-board");
            updates.Add(update);
        };
        host.FrameProcessed += (_, frame) =>
        {
            Require(frame.SourceTimestampTicks == 100 && frame.CaptureCompletedAtTicks == 101,
                "Frame-completion scene evidence lost source capture metadata.");
            calls.Add("processed");
        };
        await host.RunAsync();
        Require(calls.SequenceEqual(new[] { "next", "publish-next", "hold", "publish-hold", "board", "publish-board", "processed" }),
            "NEXT/HOLD/BOARD did not run and publish in order.");
        Require(source.Lease.Disposed == 1, "The shared captured frame was not released exactly once.");
        Require(updates.Count == 3 && updates[1].Hold!.CaptureCompletedAtTicks == source.Frame.CaptureCompletedAtTicks &&
            updates.All(update => update.SourceTimestampTicks == source.Frame.TimestampTicks), "Capture metadata was lost.");
        var measured = host.Diagnostics;
        Require(measured.Frames == 1 && measured.NextCalls == 1 && measured.HoldCalls == 1 && measured.BoardCalls == 1 &&
            measured.NextTicks >= 0 && measured.HoldTicks >= 0 && measured.BoardTicks >= 0 && measured.RejectedContext == 0,
            "Stage diagnostics do not reflect actual calls.");
    }

    private static async Task HoldOnlyDoesNotInventBoardOrFlow()
    {
        var source = new FrameSource();
        var recognizers = new Recognizers(source.Frame, []) { HasNext = false };
        await using var host = new RealtimeAnalysisHost(source, recognizers, holdRecognizer: recognizers);
        var updates = new List<RealtimeAnalysisUpdate>();
        host.Updated += (_, update) => updates.Add(update);
        await host.RunAsync();
        Require(updates.Count == 1 && updates[0].Hold?.Piece == CellKind.T && updates[0].Next is null && updates[0].Board is null &&
            updates[0].Snapshot.Parity is null && updates[0].Snapshot.NextQueue.Count == 0,
            "HOLD transport required or invented a board/NEXT observation.");
    }

    private static async Task RejectConflictingContext()
    {
        foreach (var conflict in new[] { "session", "layout", "time", "board-session" })
        {
            var source = new FrameSource();
            var recognizers = new Recognizers(source.Frame, []) { Conflict = conflict };
            await using var host = new RealtimeAnalysisHost(source, recognizers, recognizers, holdRecognizer: recognizers);
            var updates = new List<RealtimeAnalysisUpdate>();
            host.Updated += (_, update) => updates.Add(update);
            await host.RunAsync();
            Require(conflict == "board-session" ? updates.All(update => update.Board is null) : updates.All(update => update.Hold is null),
                $"Conflicting {conflict} observation was published.");
            Require(host.Diagnostics.RejectedContext == 1 && recognizers.BoardCalls == 1,
                "A rejected HOLD context blocked the independent board pipeline or lacked diagnostics.");
        }
    }

    private static async Task FrameCompletionWithoutObservations()
    {
        var source = new FrameSource();
        var recognizers = new Recognizers(source.Frame, []) { HasNext = false, HasHold = false };
        await using var host = new RealtimeAnalysisHost(source, recognizers, holdRecognizer: recognizers);
        var completed = 0;
        var updates = 0;
        host.FrameProcessed += (_, _) => completed++;
        host.Updated += (_, _) => updates++;
        await host.RunAsync();
        Require(completed == 1 && updates == 0 && source.Lease.Disposed == 1,
            "A frame without piece observations could not update scene continuity.");
    }

    private static async Task NullHoldStillRunsBoard()
    {
        var source = new FrameSource();
        var recognizers = new Recognizers(source.Frame, []) { HasHold = false };
        await using var host = new RealtimeAnalysisHost(source, recognizers, recognizers, holdRecognizer: recognizers);
        var boards = 0;
        host.Updated += (_, update) => { if (update.Board is not null) boards++; };
        await host.RunAsync();
        Require(boards == 1 && host.Diagnostics.HoldCalls == 1, "An unknown HOLD delayed or dropped board recognition.");
    }

    private static async Task CancellationAfterHoldSuppressesPublication()
    {
        using var cancellation = new CancellationTokenSource();
        var source = new FrameSource();
        var recognizers = new Recognizers(source.Frame, []) { AfterHold = cancellation.Cancel };
        await using var host = new RealtimeAnalysisHost(source, recognizers, recognizers, holdRecognizer: recognizers);
        var holds = 0;
        var completed = 0;
        host.Updated += (_, update) => { if (update.Hold is not null) holds++; };
        host.FrameProcessed += (_, _) => completed++;
        await host.RunAsync(cancellation.Token);
        Require(holds == 0 && completed == 0 && recognizers.BoardCalls == 0 && source.Lease.Disposed == 1,
            "Cancelled recognition published stale HOLD, entered board processing or leaked its frame.");
    }

    private sealed class Recognizers(CapturedFrame expected, List<string> calls) : IPieceClassifier, IHoldRecognizer, IBoardRecognizer
    {
        internal bool HasNext { get; init; } = true;
        internal bool HasHold { get; init; } = true;
        internal string? Conflict { get; init; }
        internal Action? AfterHold { get; init; }
        internal int BoardCalls { get; private set; }
        private void Check(CapturedFrame frame, string name)
        { Require(ReferenceEquals(frame, expected), "Recognizers received different captured frames."); calls.Add(name); }
        public ValueTask<NextObservation?> ClassifyNextAsync(CapturedFrame frame, CancellationToken token)
        {
            Check(frame, "next");
            return ValueTask.FromResult<NextObservation?>(HasNext ? new NextObservation([CellKind.I], 1, frame.TimestampTicks,
                "fixture", SessionId: 1, LayoutRevision: 2, CaptureCompletedAtTicks: frame.CaptureCompletedAtTicks) : null);
        }
        public ValueTask<HoldObservation?> RecognizeHoldAsync(CapturedFrame frame, CancellationToken token)
        {
            Check(frame, "hold"); AfterHold?.Invoke();
            return ValueTask.FromResult<HoldObservation?>(HasHold ? new HoldObservation(HoldVisualState.Piece, CellKind.T, 1,
                frame.TimestampTicks + (Conflict == "time" ? -1 : 0), "fixture", Conflict == "layout" ? 7 : 2,
                Conflict == "session" ? 7 : 1, frame.CaptureCompletedAtTicks) : null);
        }
        public ValueTask<BoardObservation?> RecognizeAsync(CapturedFrame frame, CancellationToken token)
        {
            Check(frame, "board"); BoardCalls++;
            return ValueTask.FromResult<BoardObservation?>(new BoardObservation(new BoardSnapshot(), 1,
                frame.TimestampTicks, "fixture", SessionId: Conflict == "board-session" ? 7 : 1));
        }
    }

    private sealed class FrameSource : IFrameSource
    {
        internal Lease Lease { get; } = new();
        internal CapturedFrame Frame { get; }
        internal FrameSource() { Frame = new CapturedFrame(new byte[4], 1, 1, 4, 100, 101, Lease); }
        public async IAsyncEnumerable<CapturedFrame> ReadAllAsync([EnumeratorCancellation] CancellationToken token)
        { token.ThrowIfCancellationRequested(); yield return Frame; await Task.CompletedTask; }
        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }
    private sealed class Lease : IDisposable { internal int Disposed; public void Dispose() => Disposed++; }
    private static void Require(bool condition, string message) { if (!condition) throw new InvalidOperationException(message); }
    private static void Throws(Action action)
    { try { action(); } catch (ArgumentException) { return; } throw new InvalidOperationException("Invalid HOLD observation was accepted."); }
}
