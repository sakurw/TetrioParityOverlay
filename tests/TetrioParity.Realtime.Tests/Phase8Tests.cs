using System.Collections.Concurrent;
using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Structural;

namespace TetrioParity.Realtime.Tests;

internal static partial class Program
{
    /// <summary>Phase 8 registration point; Program.cs intentionally remains root-owned.</summary>
    private static async Task AssertPhase8LatestDecisionAnalysisAsync()
    {
        await AssertPersistentCoordinatorAsync();
        await AssertRerootCoordinatorAsync();
        await AssertLatestContextWinsAndBoardIsNotMutatedAsync();
        await AssertEquivalentInFlightContextRefreshesObservationMetadataAsync();
        await AssertConcurrentSubmitPreservesNewestAsync();
        await AssertUnknownPieceFlowFailsClosedAsync();
        await AssertKnownEventAxisIsPropagatedAsync();
        await AssertRealtimeResourceLimitsArePropagatedAsync();
        await AssertNextChangeCancelsBeforeUiOrBoardAsync();
        AssertMaxTotalPiecesValidation();
        Console.WriteLine("PASS phase8 latest-only decision coordinator");
    }

    private static async Task AssertConcurrentSubmitPreservesNewestAsync()
    {
        using var firstStarted = new ManualResetEventSlim();
        using var releaseFirst = new ManualResetEventSlim();
        using var firstCancelled = new ManualResetEventSlim();
        var search = new BlockingDecisionSearch(firstStarted, releaseFirst, firstCancelled);
        await using var coordinator = new LatestDecisionAnalysisCoordinator(search);
        var publications = new ConcurrentQueue<DecisionAnalysisTelemetry>();
        coordinator.Updated += (_, update) => publications.Enqueue(update);

        var board = new BoardSnapshot().WithCell(0, 0, CellKind.Garbage);
        _ = coordinator.Submit(CreateDecisionRequest(board, 1, sourceBoardRevision: 1));
        Assert(firstStarted.Wait(TimeSpan.FromSeconds(2)),
            "The concurrency fixture's initial decision did not start.");

        var submissions = Enumerable.Range(0, 128)
            .Select(index => Task.Run(() => coordinator.Submit(CreateDecisionRequest(
                board,
                maxTotalPieces: 2,
                sourceBoardRevision: 100 + index))))
            .ToArray();
        var pending = await Task.WhenAll(submissions);
        var newest = pending.MaxBy(item => item.ContextId)
            ?? throw new InvalidOperationException("The concurrency fixture produced no contexts.");

        releaseFirst.Set();
        await WaitUntilAsync(
            () => publications.Any(item => item.ContextId == newest.ContextId),
            TimeSpan.FromSeconds(5));

        Assert(coordinator.LatestContextId == newest.ContextId,
            "Concurrent submission lost the highest assigned context identity.");
        Assert(publications.All(item => item.ContextId == newest.ContextId),
            "Concurrent submission allowed an older physical queue writer to publish.");
    }

    private static async Task AssertEquivalentInFlightContextRefreshesObservationMetadataAsync()
    {
        using var firstStarted = new ManualResetEventSlim();
        using var releaseFirst = new ManualResetEventSlim();
        using var firstCancelled = new ManualResetEventSlim();
        var search = new BlockingDecisionSearch(firstStarted, releaseFirst, firstCancelled);
        await using var coordinator = new LatestDecisionAnalysisCoordinator(search);
        var completion = new TaskCompletionSource<DecisionAnalysisTelemetry>(
            TaskCreationOptions.RunContinuationsAsynchronously);
        coordinator.Updated += (_, update) => completion.TrySetResult(update);

        var board = new BoardSnapshot();
        var initial = coordinator.Submit(CreateDecisionRequest(
            board,
            1,
            observationInterpretationCount: 2,
            sourceBoardRevision: 7));
        Assert(firstStarted.Wait(TimeSpan.FromSeconds(2)),
            "The metadata fixture's decision did not start.");
        var refreshed = coordinator.Submit(CreateDecisionRequest(
            board,
            1,
            observationInterpretationCount: 9,
            sourceBoardRevision: 7));
        Assert(refreshed.ContextId == initial.ContextId &&
               refreshed.ObservationInterpretationCount == 9,
            "An equivalent context did not refresh its OBS metadata in place.");
        Assert(!firstCancelled.IsSet,
            "Refreshing OBS metadata cancelled an otherwise identical search.");

        releaseFirst.Set();
        var published = await completion.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert(published.ContextId == initial.ContextId &&
               published.ObservationInterpretationCount == 9,
            "Search completion overwrote refreshed OBS metadata with the original request.");
    }

    private static async Task AssertLatestContextWinsAndBoardIsNotMutatedAsync()
    {
        using var firstStarted = new ManualResetEventSlim();
        using var releaseFirst = new ManualResetEventSlim();
        using var firstCancelled = new ManualResetEventSlim();
        var search = new BlockingDecisionSearch(firstStarted, releaseFirst, firstCancelled);
        await using var coordinator = new LatestDecisionAnalysisCoordinator(search);
        var publications = new ConcurrentQueue<DecisionAnalysisTelemetry>();
        var latestPublished = new TaskCompletionSource<DecisionAnalysisTelemetry>(
            TaskCreationOptions.RunContinuationsAsynchronously);
        coordinator.Updated += (_, update) =>
        {
            publications.Enqueue(update);
            if (update.MaxTotalPieces == 3)
            {
                latestPublished.TrySetResult(update);
            }
        };

        var board = new BoardSnapshot().WithCell(0, 0, CellKind.Garbage);
        var originalOccupied = board.IsOccupied(0, 0);
        var first = coordinator.Submit(CreateDecisionRequest(board, maxTotalPieces: 1));
        Assert(first.State == DecisionAnalysisState.Searching, "First context was not published as searching.");
        Assert(firstStarted.Wait(TimeSpan.FromSeconds(2)), "First decision search did not start.");

        var duplicateSearching = coordinator.Submit(CreateDecisionRequest(
            board,
            maxTotalPieces: 1,
            observationInterpretationCount: 17));
        Assert(
            duplicateSearching.ContextId == first.ContextId &&
            duplicateSearching.State == DecisionAnalysisState.Searching,
            "An equivalent in-flight decision restarted instead of preserving Searching.");
        Assert(!firstCancelled.IsSet,
            "Timestamp/OBS-only changes cancelled an equivalent in-flight decision.");

        var submitTimer = Stopwatch.StartNew();
        _ = coordinator.Submit(CreateDecisionRequest(board, maxTotalPieces: 2));
        var latestPending = coordinator.Submit(CreateDecisionRequest(board, maxTotalPieces: 3));
        submitTimer.Stop();
        Assert(
            submitTimer.Elapsed < TimeSpan.FromMilliseconds(100),
            $"Submitting latest contexts blocked for {submitTimer.Elapsed.TotalMilliseconds:F1}ms.");
        Assert(firstCancelled.Wait(TimeSpan.FromSeconds(2)), "A newer context did not cancel the active search token.");

        releaseFirst.Set();
        var latest = await latestPublished.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await Task.Delay(50);

        Assert(latest.ContextId == latestPending.ContextId, "The published result did not belong to the newest context.");
        Assert(latest.Result?.MaxTotalPieces == 3, "The newest context payload was not preserved.");
        var duplicateCompleted = coordinator.Submit(CreateDecisionRequest(
            board,
            maxTotalPieces: 3,
            observationInterpretationCount: 99));
        Assert(
            duplicateCompleted.ContextId == latest.ContextId &&
            duplicateCompleted.State == DecisionAnalysisState.Completed,
            "An equivalent completed decision restarted instead of preserving its result.");
        await Task.Delay(50);
        Assert(
            publications.All(item => item.ContextId == latestPending.ContextId),
            "A dropped or cancelled decision context was published.");
        Assert(search.VisitedMaximums.SequenceEqual([1, 3]),
            $"Capacity-one DropOldest did not discard the middle context: {string.Join(',', search.VisitedMaximums)}.");
        Assert(board.IsOccupied(0, 0) == originalOccupied,
            "Decision search changed the authoritative board instance.");
    }

    private static async Task AssertUnknownPieceFlowFailsClosedAsync()
    {
        await using var coordinator = new LatestDecisionAnalysisCoordinator();
        var completion = new TaskCompletionSource<DecisionAnalysisTelemetry>(
            TaskCreationOptions.RunContinuationsAsynchronously);
        coordinator.Updated += (_, update) => completion.TrySetResult(update);
        var pending = coordinator.Submit(new DecisionAnalysisRequest(
            new BoardSnapshot(),
            currentPiece: null,
            nextQueue: [],
            DecisionHoldKnowledge.Unknown,
            heldPiece: null,
            holdAvailable: true,
            maxTotalPieces: 1,
            sourceBoardRevision: 1,
            sourceTimestampTicks: Stopwatch.GetTimestamp()));
        var result = await completion.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert(result.ContextId == pending.ContextId, "Unknown-state result lost its context identity.");
        Assert(
            result.Result?.Completeness == SearchCompleteness.UnknownCurrentPiece,
            $"Unknown CURRENT was guessed: {result.Result?.Completeness}.");
    }

    private static async Task AssertKnownEventAxisIsPropagatedAsync()
    {
        var search = new AxisCapturingDecisionSearch();
        await using var coordinator = new LatestDecisionAnalysisCoordinator(search);
        var completion = new TaskCompletionSource<DecisionAnalysisTelemetry>(
            TaskCreationOptions.RunContinuationsAsynchronously);
        coordinator.Updated += (_, update) => completion.TrySetResult(update);

        var board = new BoardSnapshot();
        var first = coordinator.Submit(CreateDecisionRequest(
            board,
            maxTotalPieces: 1,
            sourceBoardRevision: 41,
            knownEventAxisColumn: 4));
        var published = await completion.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert(published.ContextId == first.ContextId,
            "Known-axis fixture published the wrong context.");
        Assert(search.ObservedAxes.TryPeek(out var observedAxis) && observedAxis == 4,
            "Decision coordination dropped the independently known event axis.");

        var changedAxis = coordinator.Submit(CreateDecisionRequest(
            board,
            maxTotalPieces: 1,
            sourceBoardRevision: 41,
            knownEventAxisColumn: 5));
        Assert(changedAxis.ContextId > first.ContextId,
            "Known event axis was omitted from the exact decision fingerprint.");

        AssertThrows<ArgumentOutOfRangeException>(() => CreateDecisionRequest(
            board,
            1,
            knownEventAxisColumn: -1));
        AssertThrows<ArgumentOutOfRangeException>(() => CreateDecisionRequest(
            board,
            1,
            knownEventAxisColumn: BoardSnapshot.StandardWidth));
    }

    private static async Task AssertNextChangeCancelsBeforeUiOrBoardAsync()
    {
        using var started = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        using var cancelled = new ManualResetEventSlim();
        var search = new BlockingDecisionSearch(started, release, cancelled);
        await using var coordinator = new LatestDecisionAnalysisCoordinator(search);
        var published = new ConcurrentQueue<DecisionAnalysisTelemetry>();
        coordinator.Updated += (_, value) => published.Enqueue(value);
        NextObservation Next(string text, long time, double confidence = 1) => new(
            text.Select(letter => Enum.Parse<CellKind>(letter.ToString())).ToArray(), confidence, time, "next-guard");
        DecisionAnalysisRequest Request(long nextTime) => new(new BoardSnapshot(), CellKind.T,
            [CellKind.I, CellKind.J], DecisionHoldKnowledge.KnownEmpty, null, true, 1, 1,
            sourceTimestampTicks: 1_000_000, sourceNextTimestampTicks: nextTime);
        try
        {
            Assert(coordinator.ObserveNext(Next("IJLOS", 10)), "Initial queue not recorded.");
            var first = coordinator.Submit(Request(10));
            Assert(started.Wait(TimeSpan.FromSeconds(2)), "Guard fixture search did not start.");
            Assert(!coordinator.ObserveNext(Next("IJLOS", 20)), "Unchanged refresh invalidated work.");
            Assert(!coordinator.ObserveNext(Next("JLOST", 15)), "An old capture rewound the guard.");
            Assert(!coordinator.ObserveNext(Next("JLOST", 25, 0.2)), "Low-confidence pixels cancelled valid work.");
            Assert(!cancelled.IsSet && coordinator.LatestContextId == first.ContextId,
                "An unchanged/old/uncertain queue cancelled the search.");
            Assert(coordinator.ObserveNext(Next("JLOST", 30)), "New NEXT did not invalidate work.");
            Assert(cancelled.IsSet, "Cancellation waited for a UI submission or board update.");
            var stale = coordinator.Submit(Request(10));
            Assert(stale.State == DecisionAnalysisState.Unavailable,
                "A new input timestamp allowed an old NEXT callback to restart work.");
            var newest = coordinator.Submit(Request(30));
            var newestId = coordinator.LatestContextId;
            _ = coordinator.Submit(Request(20));
            Assert(coordinator.LatestContextId == newestId, "Stale UI submission invalidated fresh work.");
            release.Set();
            await WaitUntilAsync(() => published.Any(item => item.ContextId == newest.ContextId), TimeSpan.FromSeconds(5));
            Assert(published.All(item => item.ContextId == newest.ContextId), "Pre-NEXT result escaped publication guard.");
        }
        finally { release.Set(); }
        Console.WriteLine("PASS NEXT-change immediate cancellation, unchanged refresh, stale submission and publication guards");
    }

    private static async Task AssertRealtimeResourceLimitsArePropagatedAsync()
    {
        var search = new RequestCapturingDecisionSearch();
        await using var coordinator = new LatestDecisionAnalysisCoordinator(search);
        var firstPublished = new TaskCompletionSource<DecisionAnalysisTelemetry>(
            TaskCreationOptions.RunContinuationsAsynchronously);
        coordinator.Updated += (_, update) => firstPublished.TrySetResult(update);

        var board = new BoardSnapshot();
        var first = coordinator.Submit(CreateDecisionRequest(
            board,
            maxTotalPieces: 7,
            sourceBoardRevision: 73));
        _ = await firstPublished.Task.WaitAsync(TimeSpan.FromSeconds(5));
        var observed = search.Requests.TryPeek(out var captured)
            ? captured
            : throw new InvalidOperationException(
                "The coordinator did not invoke the resource-limit fixture search.");
        Assert(observed.StructuralBudget ==
               DecisionAnalysisExecutionProfiles.RealtimeStructuralBudget,
            "The live structural budget was not propagated to goal-directed search.");
        Assert(observed.TimeLimit == DecisionAnalysisExecutionProfiles.RealtimeTimeLimit,
            "The live wall-clock limit was not propagated to goal-directed search.");
        Assert(observed.TimeLimit == TimeSpan.FromMilliseconds(100), "Live computation budget is not 100 ms.");

        var changedTime = coordinator.Submit(new DecisionAnalysisRequest(
            board,
            CellKind.T,
            Array.Empty<CellKind>(),
            DecisionHoldKnowledge.KnownEmpty,
            heldPiece: null,
            holdAvailable: true,
            maxTotalPieces: 7,
            sourceBoardRevision: 73,
            sourceTimestampTicks: Stopwatch.GetTimestamp(),
            timeLimit: TimeSpan.FromMilliseconds(41)));
        Assert(changedTime.ContextId > first.ContextId,
            "Changing only the time limit did not create a new decision fingerprint.");

        await WaitUntilAsync(
            () => search.Requests.Count >= 2,
            TimeSpan.FromSeconds(5));
        var timeOnlyRequests = search.Requests.ToArray();
        Assert(timeOnlyRequests[^1].StructuralBudget ==
               DecisionAnalysisExecutionProfiles.RealtimeStructuralBudget &&
               timeOnlyRequests[^1].TimeLimit == TimeSpan.FromMilliseconds(41),
            "A time-only override was not propagated without changing the budget.");

        var customBudget = new SearchBudget(
            MaxVisitedStates: 321,
            MaxResults: 17,
            MaxMemoEntries: 23);
        var changedBudget = coordinator.Submit(new DecisionAnalysisRequest(
            board,
            CellKind.T,
            Array.Empty<CellKind>(),
            DecisionHoldKnowledge.KnownEmpty,
            heldPiece: null,
            holdAvailable: true,
            maxTotalPieces: 7,
            sourceBoardRevision: 73,
            sourceTimestampTicks: Stopwatch.GetTimestamp(),
            timeLimit: TimeSpan.FromMilliseconds(41),
            structuralBudget: customBudget));
        Assert(changedBudget.ContextId > changedTime.ContextId,
            "Changing only the structural budget did not create a new decision fingerprint.");

        await WaitUntilAsync(
            () => search.Requests.Count >= 3,
            TimeSpan.FromSeconds(5));
        var budgetOnlyRequests = search.Requests.ToArray();
        Assert(budgetOnlyRequests[^1].StructuralBudget == customBudget &&
               budgetOnlyRequests[^1].TimeLimit == TimeSpan.FromMilliseconds(41),
            "A budget-only override was not propagated without changing the time limit.");
    }

    private static void AssertMaxTotalPiecesValidation()
    {
        for (var max = 1; max <= 7; max++)
        {
            _ = CreateDecisionRequest(new BoardSnapshot(), max);
        }

        AssertThrows<ArgumentOutOfRangeException>(() =>
            CreateDecisionRequest(new BoardSnapshot(), 0));
        AssertThrows<ArgumentOutOfRangeException>(() =>
            CreateDecisionRequest(new BoardSnapshot(), 8));
    }

    private static DecisionAnalysisRequest CreateDecisionRequest(
        BoardSnapshot board,
        int maxTotalPieces,
        int observationInterpretationCount = 0,
        long? sourceBoardRevision = null,
        int? knownEventAxisColumn = null) =>
        new(
            board,
            CellKind.T,
            Array.Empty<CellKind>(),
            DecisionHoldKnowledge.KnownEmpty,
            heldPiece: null,
            holdAvailable: true,
            maxTotalPieces,
            sourceBoardRevision: sourceBoardRevision ?? maxTotalPieces,
            sourceTimestampTicks: Stopwatch.GetTimestamp(),
            observationInterpretationCount,
            knownEventAxisColumn);

    private static async Task WaitUntilAsync(Func<bool> predicate, TimeSpan timeout)
    {
        var started = Stopwatch.StartNew();
        while (!predicate())
        {
            if (started.Elapsed >= timeout)
            {
                throw new TimeoutException("Timed out waiting for the newest concurrent decision context.");
            }

            await Task.Delay(10);
        }
    }

    private static GoalDirectedTSpinSearchResult EmptyDecisionResult(int maxTotalPieces)
    {
        var frame = new PostSpinFrameResolution(
            PostSpinFrameResolutionStatus.ReferenceRowUnavailable,
            SelectedAxisColumn: 0,
            AxisSurfaceHeight: 0,
            Frame: null,
            Diagnostic: "fixture");
        return new GoalDirectedTSpinSearchResult(
            SearchCompleteness.CompleteAutoScope,
            new FirstMoveAggregationResult([]),
            [],
            maxTotalPieces,
            new DirectTerrainAssessment(frame, null, TerrainQuality.Unknown),
            new SameCurrentTSpinSearchResult([], 0, 0, 0),
            new PieceFlowAnalysis([], PieceFlowAnalysisStatus.Complete),
            "fixture");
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

        throw new InvalidOperationException($"Expected {typeof(TException).Name}.");
    }

    private sealed class BlockingDecisionSearch(
        ManualResetEventSlim firstStarted,
        ManualResetEventSlim releaseFirst,
        ManualResetEventSlim firstCancelled) : IGoalDirectedTSpinSearch
    {
        private readonly ConcurrentQueue<int> _visitedMaximums = new();
        private int _calls;

        public IReadOnlyList<int> VisitedMaximums => _visitedMaximums.ToArray();

        public GoalDirectedTSpinSearchResult Search(
            GoalDirectedSearchRequest request,
            CancellationToken cancellationToken = default)
        {
            var call = Interlocked.Increment(ref _calls);
            _visitedMaximums.Enqueue(request.SearchOptions.MaxTotalPieces);
            if (call == 1)
            {
                using var registration = cancellationToken.Register(firstCancelled.Set);
                firstStarted.Set();
                if (!releaseFirst.Wait(TimeSpan.FromSeconds(5)))
                {
                    throw new TimeoutException("The fixture did not release the first search.");
                }
            }

            return EmptyDecisionResult(request.SearchOptions.MaxTotalPieces);
        }
    }

    private sealed class AxisCapturingDecisionSearch : IGoalDirectedTSpinSearch
    {
        public ConcurrentQueue<int?> ObservedAxes { get; } = new();

        public GoalDirectedTSpinSearchResult Search(
            GoalDirectedSearchRequest request,
            CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ObservedAxes.Enqueue(request.KnownEventAxisColumn);
            return EmptyDecisionResult(request.SearchOptions.MaxTotalPieces);
        }
    }

    private sealed class RequestCapturingDecisionSearch : IGoalDirectedTSpinSearch
    {
        public ConcurrentQueue<GoalDirectedSearchRequest> Requests { get; } = new();

        public GoalDirectedTSpinSearchResult Search(
            GoalDirectedSearchRequest request,
            CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Requests.Enqueue(request);
            return EmptyDecisionResult(request.SearchOptions.MaxTotalPieces);
        }
    }
}
