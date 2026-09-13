using System.Collections.Concurrent;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Structural;

namespace TetrioParity.Realtime.Tests;

internal static partial class Program
{
    private static readonly TimeSpan PersistentCoordinatorTestTimeout =
        TimeSpan.FromSeconds(5);

    /// <summary>Persistent-coordinator registration point for the root-owned runner.</summary>
    private static async Task AssertPersistentCoordinatorAsync()
    {
        await AssertPersistentSlicesAndSameContextAsync();
        await AssertReviewUnlimitedKeepsItsCancellableSliceAsync();
        await AssertPersistentNewContextCancellationAsync();
        await AssertPersistentNextCancellationAsync();
        await AssertContinuationDoesNotBlockRootPublicationAsync();
        await AssertStaleContinuationCannotPublishAsync();
        Console.WriteLine("PASS persistent latest-only decision coordinator");
    }

    private static async Task AssertContinuationDoesNotBlockRootPublicationAsync()
    {
        var candidate = CreatePersistentCandidateResult();
        var ranker = new BlockingContinuationRanker();
        var rootPublication = NewCompletion<DecisionAnalysisTelemetry>();
        var continuationPublication = NewCompletion<DecisionAnalysisTelemetry>();
        await using var coordinator = new LatestDecisionAnalysisCoordinator(
            sessionFactory: (request, options) => new TerminalPersistentSession(
                options,
                PersistentSnapshot(candidate, 1, publicationChanged: true, canContinue: false)),
            continuationRanker: ranker,
            continuationCache: new ContinuationPatternCache());
        coordinator.Updated += (_, update) =>
        {
            if (update.Result?.ContinuationRanking is null)
                rootPublication.TrySetResult(update);
            else
                continuationPublication.TrySetResult(update);
        };

        var pending = coordinator.Submit(CreateDecisionRequest(
            new BoardSnapshot(), maxTotalPieces: 1, sourceBoardRevision: 801));
        var root = await rootPublication.Task.WaitAsync(PersistentCoordinatorTestTimeout);
        Assert(root.ContextId == pending.ContextId && root.Result is not null &&
               root.Result.ContinuationRanking is null,
            "Root recommendation was not published before continuation evidence completed.");
        Assert(ranker.Started.Wait(PersistentCoordinatorTestTimeout),
            "Continuation worker did not start after root publication.");
        Assert(!continuationPublication.Task.IsCompleted,
            "Continuation publication escaped while the evaluator was deliberately blocked.");

        ranker.Release.Set();
        var enriched = await continuationPublication.Task.WaitAsync(PersistentCoordinatorTestTimeout);
        Assert(enriched.ContextId == pending.ContextId && enriched.Result?.ContinuationRanking is not null,
            "Completed continuation evidence was not attached to the current root publication.");
        Assert(ranker.Calls == 1,
            "One root path set triggered duplicate continuation ranking work.");
    }

    private static async Task AssertStaleContinuationCannotPublishAsync()
    {
        var candidate = CreatePersistentCandidateResult();
        var ranker = new BlockingContinuationRanker();
        var publications = new ConcurrentQueue<DecisionAnalysisTelemetry>();
        var firstRoot = NewCompletion<DecisionAnalysisTelemetry>();
        var latestRoot = NewCompletion<DecisionAnalysisTelemetry>();
        var factoryCalls = 0;
        await using var coordinator = new LatestDecisionAnalysisCoordinator(
            sessionFactory: (request, options) =>
            {
                var call = Interlocked.Increment(ref factoryCalls);
                var result = call == 1
                    ? candidate
                    : EmptyDecisionResult(request.SearchOptions.MaxTotalPieces);
                return new TerminalPersistentSession(options,
                    PersistentSnapshot(result, 1, publicationChanged: true, canContinue: false));
            },
            continuationRanker: ranker,
            continuationCache: new ContinuationPatternCache());
        coordinator.Updated += (_, update) =>
        {
            publications.Enqueue(update);
            if (update.SourceBoardRevision == 811 && update.Result?.ContinuationRanking is null)
                firstRoot.TrySetResult(update);
            if (update.SourceBoardRevision == 812)
                latestRoot.TrySetResult(update);
        };

        var first = coordinator.Submit(CreateDecisionRequest(
            new BoardSnapshot(), maxTotalPieces: 1, sourceBoardRevision: 811));
        await firstRoot.Task.WaitAsync(PersistentCoordinatorTestTimeout);
        Assert(ranker.Started.Wait(PersistentCoordinatorTestTimeout),
            "Stale-continuation fixture did not enter its blocked ranker.");

        var latest = coordinator.Submit(CreateDecisionRequest(
            new BoardSnapshot().WithCell(0, 0, CellKind.Garbage),
            maxTotalPieces: 1,
            sourceBoardRevision: 812));
        Assert(latest.ContextId > first.ContextId,
            "Changed board did not establish a new continuation publication barrier.");
        Assert(ranker.CancellationObserved.Wait(PersistentCoordinatorTestTimeout),
            "New context did not cancel the active continuation evaluation.");
        var publishedLatest = await latestRoot.Task.WaitAsync(PersistentCoordinatorTestTimeout);
        Assert(publishedLatest.ContextId == latest.ContextId,
            "Replacement root publication did not belong to the latest context.");
        Assert(publications.All(update =>
                update.ContextId != first.ContextId || update.Result?.ContinuationRanking is null),
            "Continuation evidence from a stale context was published after cancellation.");
    }

    private static async Task AssertPersistentSlicesAndSameContextAsync()
    {
        var candidate = CreatePersistentCandidateResult();
        var created = NewCompletion<SequencedPersistentSession>();
        var publications = new ConcurrentQueue<DecisionAnalysisTelemetry>();
        var firstPublication = NewCompletion<DecisionAnalysisTelemetry>();
        var factoryCalls = 0;
        var coordinator = new LatestDecisionAnalysisCoordinator(
            sessionFactory: (_, options) =>
            {
                Interlocked.Increment(ref factoryCalls);
                var session = new SequencedPersistentSession(options, candidate);
                created.TrySetResult(session);
                return session;
            });
        coordinator.Updated += (_, update) =>
        {
            publications.Enqueue(update);
            firstPublication.TrySetResult(update);
        };

        SequencedPersistentSession? session = null;
        try
        {
            var request = CreateDecisionRequest(
                new BoardSnapshot(),
                maxTotalPieces: 1,
                observationInterpretationCount: 2,
                sourceBoardRevision: 501);
            var pending = coordinator.Submit(request);
            session = await created.Task.WaitAsync(PersistentCoordinatorTestTimeout);
            var first = await firstPublication.Task.WaitAsync(PersistentCoordinatorTestTimeout);
            Assert(session.ThirdAdvanceStarted.Wait(PersistentCoordinatorTestTimeout),
                "Persistent session did not resume through its third slice.");
            Assert(session.SecondAdvanceReturned.IsSet,
                "The unchanged second snapshot did not complete before the third slice.");

            Assert(ReferenceEquals(first.Result, candidate),
                "The candidate-bearing persistent snapshot was not published.");
            Assert(first.State == DecisionAnalysisState.Searching && first.HasRecommendation,
                "A candidate-bearing Searching snapshot lost HasRecommendation.");
            Assert(session.AdvanceCalls == 3,
                $"Expected three Advance calls on one session; got {session.AdvanceCalls}.");
            Assert(Volatile.Read(ref factoryCalls) == 1,
                "Multiple slices created more than one persistent session.");
            Assert(publications.Count == 1,
                "An unchanged persistent snapshot raised a duplicate notification.");

            var refreshed = coordinator.Submit(CreateDecisionRequest(
                request.Board,
                maxTotalPieces: 1,
                observationInterpretationCount: 9,
                sourceBoardRevision: 501));
            Assert(refreshed.ContextId == pending.ContextId &&
                   refreshed.State == DecisionAnalysisState.Searching &&
                   refreshed.HasRecommendation &&
                   refreshed.ObservationInterpretationCount == 9,
                "Equivalent submission did not preserve and refresh the active recommendation.");
            Assert(ReferenceEquals(refreshed.Result, candidate),
                "Equivalent submission replaced the retained persistent result.");
            Assert(Volatile.Read(ref factoryCalls) == 1 &&
                   !session.CancellationObserved.IsSet,
                "Equivalent submission restarted or cancelled persistent work.");
        }
        finally
        {
            await coordinator.DisposeAsync();
        }

        Assert(session is not null &&
               session.CancellationObserved.IsSet &&
               session.Disposed.IsSet,
            "Shutdown did not cancel and dispose the active persistent session.");
        Assert(publications.Count == 1,
            "A snapshot returned after shutdown escaped the stale-publication guard.");
    }

    private static async Task AssertPersistentNewContextCancellationAsync()
    {
        var firstCreated = NewCompletion<CancellationReturningSession>();
        var secondCreated = NewCompletion<TerminalPersistentSession>();
        var publication = NewCompletion<DecisionAnalysisTelemetry>();
        var publications = new ConcurrentQueue<DecisionAnalysisTelemetry>();
        var ordinal = 0;
        await using var coordinator = new LatestDecisionAnalysisCoordinator(
            sessionFactory: (request, options) =>
            {
                var next = Interlocked.Increment(ref ordinal);
                if (next == 1)
                {
                    var first = new CancellationReturningSession(
                        options,
                        PersistentSnapshot(
                            EmptyDecisionResult(request.SearchOptions.MaxTotalPieces),
                            sliceIndex: 1,
                            publicationChanged: true,
                            canContinue: true));
                    firstCreated.TrySetResult(first);
                    return first;
                }

                if (next == 2)
                {
                    var second = new TerminalPersistentSession(
                        options,
                        PersistentSnapshot(
                            EmptyDecisionResult(request.SearchOptions.MaxTotalPieces),
                            sliceIndex: 1,
                            publicationChanged: true,
                            canContinue: false));
                    secondCreated.TrySetResult(second);
                    return second;
                }

                throw new InvalidOperationException("Unexpected third persistent context.");
            });
        coordinator.Updated += (_, update) =>
        {
            publications.Enqueue(update);
            publication.TrySetResult(update);
        };

        var board = new BoardSnapshot();
        var stalePending = coordinator.Submit(CreateDecisionRequest(
            board,
            maxTotalPieces: 1,
            sourceBoardRevision: 601));
        var firstSession = await firstCreated.Task.WaitAsync(PersistentCoordinatorTestTimeout);
        Assert(firstSession.AdvanceStarted.Wait(PersistentCoordinatorTestTimeout),
            "First persistent context did not enter Advance.");

        var latestPending = coordinator.Submit(CreateDecisionRequest(
            board.WithCell(0, 0, CellKind.Garbage),
            maxTotalPieces: 2,
            sourceBoardRevision: 602));
        Assert(latestPending.ContextId > stalePending.ContextId,
            "A changed board did not create a fresh persistent context.");
        Assert(firstSession.CancellationObserved.Wait(PersistentCoordinatorTestTimeout),
            "Fresh context did not cancel the previous session token.");

        var secondSession = await secondCreated.Task.WaitAsync(PersistentCoordinatorTestTimeout);
        var published = await publication.Task.WaitAsync(PersistentCoordinatorTestTimeout);
        Assert(firstSession.Disposed.Wait(PersistentCoordinatorTestTimeout),
            "Cancelled stale session was not disposed before replacement.");
        Assert(secondSession.Disposed.Wait(PersistentCoordinatorTestTimeout),
            "Completed replacement session was not disposed.");
        Assert(published.ContextId == latestPending.ContextId &&
               published.State == DecisionAnalysisState.Completed,
            "Replacement persistent context did not publish completion.");
        Assert(publications.All(item => item.ContextId == latestPending.ContextId),
            "A snapshot returned after new-context cancellation was published stale.");
        Assert(Volatile.Read(ref ordinal) == 2,
            "Unexpected persistent session factory count for context replacement.");
    }

    private static async Task AssertReviewUnlimitedKeepsItsCancellableSliceAsync()
    {
        var profile = PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewUnlimited);
        var created = NewCompletion<TerminalPersistentSession>();
        await using var coordinator = new LatestDecisionAnalysisCoordinator(
            sessionFactory: (request, options) =>
            {
                var session = new TerminalPersistentSession(options,
                    PersistentSnapshot(EmptyDecisionResult(request.SearchOptions.MaxTotalPieces), 1,
                        publicationChanged: true, canContinue: false));
                created.TrySetResult(session);
                return session;
            });
        var request = new DecisionAnalysisRequest(new BoardSnapshot(), CellKind.T,
            [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S],
            DecisionHoldKnowledge.KnownEmpty, heldPiece: null, holdAvailable: true,
            maxTotalPieces: 1, sourceBoardRevision: 611, sourceTimestampTicks: 611,
            timeLimit: TimeSpan.FromTicks(1), structuralBudget: new SearchBudget(1, 1, 1),
            persistentSearchOptions: profile);
        coordinator.Submit(request);
        var session = await created.Task.WaitAsync(PersistentCoordinatorTestTimeout);
        Assert(session.Options.HasUnlimitedCumulativeWork && session.Options.Slice == profile.Slice,
            "ReviewUnlimited was replaced with the request's tiny one-shot budget instead of its cancellable profile slice.");
        Assert(session.Disposed.Wait(PersistentCoordinatorTestTimeout),
            "ReviewUnlimited terminal session was not disposed.");
    }

    private static async Task AssertPersistentNextCancellationAsync()
    {
        var created = NewCompletion<CancellationReturningSession>();
        var publications = new ConcurrentQueue<DecisionAnalysisTelemetry>();
        var factoryCalls = 0;
        await using var coordinator = new LatestDecisionAnalysisCoordinator(
            sessionFactory: (request, options) =>
            {
                Interlocked.Increment(ref factoryCalls);
                var session = new CancellationReturningSession(
                    options,
                    PersistentSnapshot(
                        EmptyDecisionResult(request.SearchOptions.MaxTotalPieces),
                        sliceIndex: 1,
                        publicationChanged: true,
                        canContinue: true));
                created.TrySetResult(session);
                return session;
            });
        coordinator.Updated += (_, update) => publications.Enqueue(update);

        Assert(coordinator.ObserveNext(CreatePersistentNext("IJLOS", 100)),
            "Initial NEXT observation was not accepted.");
        var pending = coordinator.Submit(CreateNextBoundDecisionRequest(
            sourceBoardRevision: 701,
            sourceTimestampTicks: 1_000,
            sourceNextTimestampTicks: 100));
        var session = await created.Task.WaitAsync(PersistentCoordinatorTestTimeout);
        Assert(session.AdvanceStarted.Wait(PersistentCoordinatorTestTimeout),
            "NEXT-bound persistent context did not enter Advance.");

        Assert(coordinator.ObserveNext(CreatePersistentNext("JLOST", 200)),
            "Fresh changed NEXT was not accepted.");
        Assert(coordinator.LatestContextId > pending.ContextId,
            "Fresh NEXT did not advance the latest-context barrier.");
        Assert(session.CancellationObserved.Wait(PersistentCoordinatorTestTimeout),
            "Fresh NEXT did not cancel the active persistent session.");
        Assert(session.Disposed.Wait(PersistentCoordinatorTestTimeout),
            "NEXT-cancelled persistent session was not disposed.");
        Assert(Volatile.Read(ref factoryCalls) == 1,
            "NEXT invalidation unexpectedly created another search session.");
        Assert(publications.IsEmpty,
            "A snapshot returned after fresh-NEXT cancellation was published stale.");
    }

    private static NextObservation CreatePersistentNext(string pieces, long timestampTicks) =>
        new(
            pieces.Select(letter => Enum.Parse<CellKind>(letter.ToString())).ToArray(),
            1,
            timestampTicks,
            "persistent-coordinator-fixture");

    private static DecisionAnalysisRequest CreateNextBoundDecisionRequest(
        long sourceBoardRevision,
        long sourceTimestampTicks,
        long sourceNextTimestampTicks) =>
        new(
            new BoardSnapshot(),
            CellKind.T,
            [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S],
            DecisionHoldKnowledge.KnownEmpty,
            heldPiece: null,
            holdAvailable: true,
            maxTotalPieces: 1,
            sourceBoardRevision,
            sourceTimestampTicks,
            sourceNextTimestampTicks: sourceNextTimestampTicks);

    private static GoalDirectedTSpinSearchResult CreatePersistentCandidateResult()
    {
        var board = SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows(
            "OOLIIII.JJ",
            "OOLLLZ...J",
            ".....ZZ..J",
            "......Z..."));
        var result = new GoalDirectedTSpinSearch().Search(new GoalDirectedSearchRequest(
            board,
            new PieceFlowInput(CellKind.T, []),
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus,
            new TSpinSearchOptions(MaxTotalPieces: 1)));
        Assert(result.TopCandidates.Count > 0,
            "Candidate fixture did not produce an immediate T-spin recommendation.");
        return result;
    }

    private static PersistentSearchSnapshot PersistentSnapshot(
        GoalDirectedTSpinSearchResult result,
        long sliceIndex,
        bool publicationChanged,
        bool canContinue)
    {
        var slice = new SearchSliceMetrics(
            SliceIndex: sliceIndex,
            Elapsed: TimeSpan.Zero,
            Cpu: TimeSpan.Zero,
            StructuralStates: 0,
            StructuralResults: 0,
            OrderedVerifications: 0,
            NewVerifiedPaths: 0,
            NewFirstMoves: 0,
            CandidateImprovements: 0,
            AllocatedBytes: 0,
            EstimatedResidentBytes: 1,
            ReachabilityHits: 0,
            ReachabilityMisses: 0,
            ReachabilityEvictions: 0);
        var metrics = new SearchSessionMetrics(
            SliceCount: sliceIndex,
            ActiveElapsed: TimeSpan.Zero,
            Cpu: TimeSpan.Zero,
            StructuralStates: 0,
            StructuralResults: 0,
            OrderedVerifications: 0,
            AllocatedBytes: 0,
            EstimatedResidentBytes: 1,
            PeakEstimatedResidentBytes: 1,
            ReachabilityHits: 0,
            ReachabilityMisses: 0,
            ReachabilityEvictions: 0,
            VerifiedPathsSeen: result.TotalTerminalPathCount,
            RecentSlices: [slice],
            Buckets: []);
        return new PersistentSearchSnapshot(result, metrics, publicationChanged, canContinue);
    }

    private static TaskCompletionSource<T> NewCompletion<T>() =>
        new(TaskCreationOptions.RunContinuationsAsynchronously);

    private sealed class SequencedPersistentSession : IPersistentTSpinSearchSession
    {
        private readonly GoalDirectedTSpinSearchResult _candidate;
        private int _advanceCalls;
        private int _disposed;

        public SequencedPersistentSession(
            PersistentSearchOptions options,
            GoalDirectedTSpinSearchResult candidate)
        {
            Options = options;
            _candidate = candidate;
        }

        public PersistentSearchOptions Options { get; }
        public bool CanContinue => Volatile.Read(ref _disposed) == 0;
        public int AdvanceCalls => Volatile.Read(ref _advanceCalls);
        public ManualResetEventSlim SecondAdvanceReturned { get; } = new();
        public ManualResetEventSlim ThirdAdvanceStarted { get; } = new();
        public ManualResetEventSlim CancellationObserved { get; } = new();
        public ManualResetEventSlim Disposed { get; } = new();

        public PersistentSearchSnapshot Advance(
            SearchSliceBudget budget,
            CancellationToken cancellationToken = default)
        {
            _ = budget;
            var call = Interlocked.Increment(ref _advanceCalls);
            if (call == 1)
            {
                return PersistentSnapshot(_candidate, call,
                    publicationChanged: true, canContinue: true);
            }

            if (call == 2)
            {
                SecondAdvanceReturned.Set();
                return PersistentSnapshot(_candidate, call,
                    publicationChanged: false, canContinue: true);
            }

            if (call != 3)
            {
                throw new InvalidOperationException($"Unexpected slice {call}.");
            }

            using var registration = cancellationToken.Register(CancellationObserved.Set);
            ThirdAdvanceStarted.Set();
            if (!cancellationToken.WaitHandle.WaitOne(PersistentCoordinatorTestTimeout))
            {
                throw new TimeoutException("Coordinator did not cancel blocked third slice.");
            }

            return PersistentSnapshot(_candidate, call,
                publicationChanged: true, canContinue: true);
        }

        public void Dispose()
        {
            Interlocked.Exchange(ref _disposed, 1);
            Disposed.Set();
        }
    }

    private sealed class CancellationReturningSession : IPersistentTSpinSearchSession
    {
        private readonly PersistentSearchSnapshot _staleSnapshot;
        private int _disposed;

        public CancellationReturningSession(
            PersistentSearchOptions options,
            PersistentSearchSnapshot staleSnapshot)
        {
            Options = options;
            _staleSnapshot = staleSnapshot;
        }

        public PersistentSearchOptions Options { get; }
        public bool CanContinue => Volatile.Read(ref _disposed) == 0;
        public ManualResetEventSlim AdvanceStarted { get; } = new();
        public ManualResetEventSlim CancellationObserved { get; } = new();
        public ManualResetEventSlim Disposed { get; } = new();

        public PersistentSearchSnapshot Advance(
            SearchSliceBudget budget,
            CancellationToken cancellationToken = default)
        {
            _ = budget;
            using var registration = cancellationToken.Register(CancellationObserved.Set);
            AdvanceStarted.Set();
            if (!cancellationToken.WaitHandle.WaitOne(PersistentCoordinatorTestTimeout))
            {
                throw new TimeoutException("Coordinator did not cancel blocked persistent slice.");
            }

            // Deliberately ignore cancellation and return a value. The coordinator,
            // not a cooperative fixture, must enforce the stale-publication barrier.
            return _staleSnapshot;
        }

        public void Dispose()
        {
            Interlocked.Exchange(ref _disposed, 1);
            Disposed.Set();
        }
    }

    private sealed class TerminalPersistentSession : IPersistentTSpinSearchSession
    {
        private readonly PersistentSearchSnapshot _snapshot;
        private int _canContinue = 1;

        public TerminalPersistentSession(
            PersistentSearchOptions options,
            PersistentSearchSnapshot snapshot)
        {
            Options = options;
            _snapshot = snapshot;
        }

        public PersistentSearchOptions Options { get; }
        public bool CanContinue => Volatile.Read(ref _canContinue) != 0;
        public ManualResetEventSlim Disposed { get; } = new();

        public PersistentSearchSnapshot Advance(
            SearchSliceBudget budget,
            CancellationToken cancellationToken = default)
        {
            _ = budget;
            cancellationToken.ThrowIfCancellationRequested();
            Interlocked.Exchange(ref _canContinue, 0);
            return _snapshot;
        }

        public void Dispose()
        {
            Interlocked.Exchange(ref _canContinue, 0);
            Disposed.Set();
        }
    }

    private sealed class BlockingContinuationRanker : ITSpinContinuationRanker
    {
        private int _calls;

        public int Calls => Volatile.Read(ref _calls);
        public ManualResetEventSlim Started { get; } = new();
        public ManualResetEventSlim Release { get; } = new();
        public ManualResetEventSlim CancellationObserved { get; } = new();

        public TSpinContinuationRankingResult Rank(
            GoalDirectedSearchRequest request,
            IEnumerable<RankedTerminalPath> paths,
            ContinuationPatternCache? cache = null,
            CancellationToken cancellationToken = default)
        {
            _ = request;
            _ = cache;
            Interlocked.Increment(ref _calls);
            Started.Set();
            var wait = WaitHandle.WaitAny(
                [Release.WaitHandle, cancellationToken.WaitHandle],
                PersistentCoordinatorTestTimeout);
            if (wait == 1)
            {
                CancellationObserved.Set();
                cancellationToken.ThrowIfCancellationRequested();
            }

            if (wait == WaitHandle.WaitTimeout)
                throw new TimeoutException("Continuation fixture was neither released nor cancelled.");

            var scored = paths.Select(path => new TSpinContinuationPathScore(
                path,
                new TSpinContinuationEvaluation(
                    true,
                    1,
                    1,
                    path.Rank,
                    SearchCompleteness.CompleteAutoScope,
                    SearchCoverageStatus.CompleteInScope,
                    true)));
            return TSpinContinuationRanker.Rank(scored);
        }
    }
}
