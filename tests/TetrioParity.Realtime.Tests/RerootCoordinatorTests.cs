using System.Collections.Concurrent;
using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Engine.Realtime;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

namespace TetrioParity.Realtime.Tests;

internal static partial class Program
{
    private static readonly TimeSpan RerootCoordinatorTimeout =
        TimeSpan.FromSeconds(30);

    /// <summary>Default-session reroot registration point for the root-owned runner.</summary>
    private static async Task AssertRerootCoordinatorAsync()
    {
        await AssertCoordinatorReusesExactSuccessorAsync();
        await AssertCoordinatorRejectsRerootAsync(
            "changed visual revision lineage",
            boundary => boundary with { ParentBoardRevision = 9 },
            expectedReason: "revision did not match");
        await AssertCoordinatorRejectsRerootAsync(
            "changed visual session lineage",
            boundary => boundary with { SessionId = 8 },
            expectedReason: "session lineage changed",
            successorSessionId: 8);
        await AssertCoordinatorRejectsRerootAsync(
            "missing authoritative boundary",
            _ => null,
            expectedReason: "No authoritative lock accompanied");
        await AssertCoordinatorRejectsRerootAsync(
            "low-confidence authoritative boundary",
            boundary => boundary with { Confidence = 0.69 },
            expectedReason: "did not match");
        await AssertExpiredPendingRerootAsync();
        Console.WriteLine("PASS default coordinator authoritative reroot and lineage guards");
    }

    private static async Task AssertCoordinatorReusesExactSuccessorAsync()
    {
        await using var coordinator = new LatestDecisionAnalysisCoordinator();
        var root = await CompleteCoordinatorRootAsync(coordinator);
        var afterBoundary = new ConcurrentQueue<DecisionAnalysisTelemetry>();
        var reused = NewCompletion<DecisionAnalysisTelemetry>();
        var captureAfterBoundary = 0;
        coordinator.Updated += (_, update) =>
        {
            if (Volatile.Read(ref captureAfterBoundary) == 0)
            {
                return;
            }

            afterBoundary.Enqueue(update);
            if (update.SessionMetrics?.Reuse is
                {
                    Status: SearchRerootStatus.ExactChild,
                    ReusedTerminalSuffixes: > 0,
                })
            {
                reused.TrySetResult(update);
            }
        };

        Volatile.Write(ref captureAfterBoundary, 1);
        Assert(coordinator.ObserveNext(CreateRerootNext("OSZJ", 200)),
            "Fresh NEXT did not create a pending reroot before the lock arrived.");
        var successorRequest = CreateSuccessorRequest(root);
        var pending = coordinator.Submit(successorRequest);
        var published = await reused.Task.WaitAsync(RerootCoordinatorTimeout);

        Assert(published.ContextId == pending.ContextId &&
               published.SourceBoardRevision == 11 &&
               published.RerootStatus == SearchRerootStatus.ExactChild,
            "The authoritative child did not publish under the newest context.");
        Assert(published.SessionMetrics!.Reuse.ExactRerootSuccesses > 0 &&
               published.SessionMetrics.Reuse.ReusedTerminalSuffixes > 0,
            "The exact child matched but no verified terminal suffix was rebound.");
        Assert(published.Result?.AllFirstMoves.Any(move =>
                   move.BestPath.Construction.ActualTotalPieceCount == 1 &&
                   move.Key.Piece == CellKind.T &&
                   move.Key.UsesHoldBeforePlacement) == true,
            "The consumed L prefix leaked into the successor recommendation.");
        Assert(!afterBoundary.IsEmpty &&
               afterBoundary.All(update => update.ContextId == pending.ContextId),
            "A pre-boundary or invalidated context emitted after authoritative reroot.");
    }

    private static async Task AssertCoordinatorRejectsRerootAsync(
        string scenario,
        Func<AuthoritativeSearchLock, AuthoritativeSearchLock?> changeBoundary,
        string expectedReason,
        long successorSessionId = 7)
    {
        await using var coordinator = new LatestDecisionAnalysisCoordinator();
        var root = await CompleteCoordinatorRootAsync(coordinator);
        var rejected = NewCompletion<DecisionAnalysisTelemetry>();
        coordinator.Updated += (_, update) =>
        {
            if (update.SourceBoardRevision == 11 &&
                update.SessionMetrics?.Reuse.Status == SearchRerootStatus.Rejected)
            {
                rejected.TrySetResult(update);
            }
        };

        Assert(coordinator.ObserveNext(CreateRerootNext("OSZJ", 200)),
            $"{scenario}: fresh NEXT did not establish pending reroot.");
        var request = CreateSuccessorRequest(
            root,
            changeBoundary(root.Boundary),
            successorSessionId);
        var pending = coordinator.Submit(request);
        var published = await rejected.Task.WaitAsync(RerootCoordinatorTimeout);
        var reuse = published.SessionMetrics!.Reuse;

        Assert(published.ContextId == pending.ContextId &&
               published.RerootStatus == SearchRerootStatus.Rejected,
            $"{scenario}: rejection was not published by the newest context.");
        Assert(reuse.ExactRerootAttempts > 0 &&
               reuse.ExactRerootSuccesses == 0 &&
               reuse.TranspositionRerootSuccesses == 0 &&
               reuse.ReusedTerminalSuffixes == 0,
            $"{scenario}: rejected lineage exposed retained suffixes.");
        Assert(reuse.Reason?.Contains(
                   expectedReason,
                   StringComparison.OrdinalIgnoreCase) == true,
            $"{scenario}: unexpected rejection reason '{reuse.Reason}'.");
    }

    private static async Task AssertExpiredPendingRerootAsync()
    {
        var clock = new ManualMonotonicTimeProvider();
        await using var coordinator = new LatestDecisionAnalysisCoordinator(clock: clock);
        var root = await CompleteCoordinatorRootAsync(coordinator);
        var rejected = NewCompletion<DecisionAnalysisTelemetry>();
        coordinator.Updated += (_, update) =>
        {
            if (update.SourceBoardRevision == 11 &&
                update.SessionMetrics?.Reuse.Status == SearchRerootStatus.Rejected)
            {
                rejected.TrySetResult(update);
            }
        };

        Assert(coordinator.ObserveNext(CreateRerootNext("OSZJ", 200)),
            "Expiry fixture did not enter pending reroot.");
        clock.Advance(TimeSpan.FromSeconds(6));
        var pending = coordinator.Submit(CreateSuccessorRequest(root));
        var published = await rejected.Task.WaitAsync(RerootCoordinatorTimeout);
        var reuse = published.SessionMetrics!.Reuse;

        Assert(published.ContextId == pending.ContextId &&
               reuse.Status == SearchRerootStatus.Rejected &&
               reuse.ReusedTerminalSuffixes == 0 &&
               reuse.Reason?.Contains("expired", StringComparison.OrdinalIgnoreCase) == true,
            $"Expired pending reroot was not rejected deterministically: {reuse.Reason}");
    }

    private static async Task<CoordinatorRerootFixture> CompleteCoordinatorRootAsync(
        LatestDecisionAnalysisCoordinator coordinator)
    {
        var completed = NewCompletion<DecisionAnalysisTelemetry>();
        EventHandler<DecisionAnalysisTelemetry>? handler = null;
        handler = (_, update) =>
        {
            if (update.SourceBoardRevision == 10 &&
                update.State == DecisionAnalysisState.Completed)
            {
                completed.TrySetResult(update);
            }
        };
        coordinator.Updated += handler;
        try
        {
            Assert(coordinator.ObserveNext(CreateRerootNext("IOSZ", 100)),
                "Initial NEXT was not accepted by the reroot fixture.");
            var initialBoard = BoardSnapshot.FromBottomRows(
                "####.#####",
                "####.#####",
                "####.#####");
            var request = new DecisionAnalysisRequest(
                initialBoard,
                CellKind.L,
                [CellKind.I, CellKind.O, CellKind.S, CellKind.Z],
                DecisionHoldKnowledge.KnownPiece,
                heldPiece: CellKind.T,
                holdAvailable: true,
                maxTotalPieces: 2,
                sourceBoardRevision: 10,
                sourceTimestampTicks: 100,
                sourceNextTimestampTicks: 100,
                persistentSearchOptions: CoordinatorRerootOptions,
                sourceSessionId: 7,
                structuralBudget: CoordinatorRerootBudget,
                timeLimit: TimeSpan.FromMilliseconds(100));
            var pending = coordinator.Submit(request);
            var publication = await completed.Task.WaitAsync(RerootCoordinatorTimeout);
            Assert(publication.ContextId == pending.ContextId &&
                   publication.Result is not null,
                "The initial real persistent search did not complete in its own context.");
            var path = publication.Result!.AllFirstMoves
                .Select(static move => move.BestPath)
                .FirstOrDefault(candidate =>
                    candidate.Construction.Steps.Count == 2 &&
                    candidate.Construction.Steps[0].Pose.Piece == CellKind.L &&
                    candidate.Construction.Steps[0].HoldAction == PieceFlowHoldAction.None)
                ?? throw new InvalidOperationException(
                    "The real thin-well search produced no two-piece no-HOLD L prefix.");
            var setup = path.Construction.Steps[0];
            var cells = SearchBitboard.Empty;
            foreach (var cell in setup.Pose.Cells)
            {
                cells = cells.WithCell(cell.X, cell.Y);
            }

            var before = SearchBoard.FromBoardSnapshot(initialBoard);
            var after = new SearchBoard(before.Occupancy | cells);
            var boundary = new AuthoritativeSearchLock(
                before,
                after,
                CellKind.L,
                cells,
                PieceFlowHoldAction.None,
                setup.Pose,
                SessionId: 7,
                ParentBoardRevision: 10,
                BoardRevision: 11,
                Generation: 3,
                TimestampTicks: 200,
                Confidence: 0.95);
            return new CoordinatorRerootFixture(after, boundary);
        }
        finally
        {
            coordinator.Updated -= handler;
        }
    }

    private static DecisionAnalysisRequest CreateSuccessorRequest(
        CoordinatorRerootFixture root) =>
        CreateSuccessorRequest(root, root.Boundary, sourceSessionId: 7);

    private static DecisionAnalysisRequest CreateSuccessorRequest(
        CoordinatorRerootFixture root,
        AuthoritativeSearchLock? boundary,
        long sourceSessionId = 7) =>
        new(
            root.AfterBoard.ToBoardSnapshot(),
            CellKind.I,
            [CellKind.O, CellKind.S, CellKind.Z, CellKind.J],
            DecisionHoldKnowledge.KnownPiece,
            heldPiece: CellKind.T,
            holdAvailable: true,
            maxTotalPieces: 2,
            sourceBoardRevision: 11,
            sourceTimestampTicks: 200,
            sourceNextTimestampTicks: 200,
            persistentSearchOptions: CoordinatorRerootOptions,
            authoritativeLock: boundary,
            sourceSessionId: sourceSessionId,
            structuralBudget: CoordinatorRerootBudget,
            timeLimit: TimeSpan.FromMilliseconds(100));

    private static NextObservation CreateRerootNext(
        string pieces,
        long timestampTicks) =>
        new(
            pieces.Select(letter => Enum.Parse<CellKind>(letter.ToString())).ToArray(),
            Confidence: 1,
            TimestampTicks: timestampTicks,
            ProfileId: "reroot-coordinator-fixture",
            SessionId: 7);

    private static PersistentSearchOptions CoordinatorRerootOptions =>
        PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewDeep) with
        {
            CumulativeCpuLimit = TimeSpan.FromMinutes(2),
            ConstructionPolicy = ConstructionPolicy.StrictRelevant,
            CumulativeStateLimit = 2_000_000,
            CumulativeOrderedLimit = 100_000,
            DutyCycle = 1,
        };

    private static SearchBudget CoordinatorRerootBudget => new(
        MaxVisitedStates: 10_000,
        MaxResults: 1_000,
        MaxMemoEntries: 10_000);

    private sealed record CoordinatorRerootFixture(
        SearchBoard AfterBoard,
        AuthoritativeSearchLock Boundary);

    private sealed class ManualMonotonicTimeProvider : TimeProvider
    {
        private long _timestamp = 1;

        public override long TimestampFrequency => TimeSpan.TicksPerSecond;

        public override long GetTimestamp() => Interlocked.Read(ref _timestamp);

        public void Advance(TimeSpan elapsed)
        {
            if (elapsed < TimeSpan.Zero)
            {
                throw new ArgumentOutOfRangeException(nameof(elapsed));
            }

            Interlocked.Add(ref _timestamp, elapsed.Ticks);
        }
    }
}
