using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;
using System.Reflection;

var tests = new (string Name, Action Body)[]
{
    ("Initial queue requires a shift and board resync", InitialSynchronization),
    ("NEXT and input histories reconcile independently of board pose", CausalPieceFlowHistoryTests.RunAll),
    ("HOLD migration baseline and bounded diagnostics", PieceFlowCharacterizationTests.RunAll),
    ("HOLD evidence transactions, source-time ordering and epoch boundaries", HoldTransactionTests.RunAll),
    ("Single public piece-flow authority and immutable projection", SingleAuthorityTests.RunAll),
    ("Recovery provenance distinguishes locks from empty hold", RecoveryProvenance),
    ("Pose-free hard drops advance CURRENT through confirmed NEXT", UnknownHoldExpiresAtHardDrop),
    ("Unknown held swap recovers CURRENT at the next lock", UnknownHeldSwapLockRecovery),
    ("A HOLD-driven NEXT shift preserves the unchanged locked board", UnknownCurrentHoldAttribution),
    ("Movement during unknown-current HOLD keeps only proven CURRENT kind", UnknownCurrentHoldMovementKeepsKindOnly),
    ("Unexpected NEXT cancels unknown-current HOLD authority", UnexpectedNextCancelsUnknownCurrentHold),
    ("Only Retry initializes HOLD as known empty", HoldKnowledgeInitialization),
    ("Recoverable board reseed preserves deterministic CURRENT lineage", DeterministicCurrentSurvivesBoardReseed),
    ("Board recovery never simulates input against stale terrain", BoardRecoverySuspendsInput),
    ("Initial unknown hold is resolved by its NEXT shift", InitialUnknownHold),
    ("Hard drop locks and promotes NEXT", HardDropLocks),
    ("Pre-drop board observation cannot roll back a hard drop", StaleBoardCannotRollbackHardDrop),
    ("Pre-drop NEXT observation cannot desynchronize a hard drop", StaleNextCannotDesynchronizeHardDrop),
    ("Delayed NEXT after movement uses NEXT causal freshness", DelayedNextAfterMovement),
    ("Delayed input cannot mutate a newer authoritative frame", StaleInputCannotMutateNewerBoard),
    ("Repeated key-down moves one cell per event", RepeatedKeyDown),
    ("All seven tetromino geometries rotate and lock", AllTetrominoes),
    ("SRS I quarter-turn kicks away from right wall", IWallKick),
    ("180 kick profile is injectable", HalfTurnProfile),
    ("T lock records only a final successful rotation", TSpinInputEvidence),
    ("Empty hold consumes NEXT and enforces one hold", EmptyHold),
    ("Occupied hold swaps without consuming NEXT", OccupiedHoldSwap),
    ("Full row is cleared and reported", LineClear),
    ("Soft drop does not infer lock delay", SoftDropDoesNotLock),
    ("Authoritative resync removes colliding active", ResyncCollision),
    ("Unexpected NEXT transition enters recovery", UnexpectedNext),
    ("Single NEXT shift recovers CURRENT after a missed lock input", NaturalQueueShiftRecoversCurrent),
    ("Skipped NEXT frames promote the last consumed piece, not the predecessor", SkippedNextRecoversCurrent),
    ("Unexpected NEXT cannot revive an old CURRENT on board reseed", UnexpectedNextCannotReviveCurrent),
    ("Queue lineage allows consumed suffixes only during acknowledgement", QueueAcknowledgementLineage),
    ("High-rate NEXT/input streams stay aligned through dropped notifications", HighRatePieceFlow),
    ("Retry resets all flow state", Retry),
    ("Retry hard reset bypasses stale timestamp", RetryBypassesStaleTimestamp),
    ("Non-tetromino NEXT is rejected", InvalidQueue),
    ("Identical event streams are deterministic", DeterministicReplay),
    ("Authoritative board commit gate scenarios", AuthoritativeBoardCommitGateTests.RunAll),
    ("Committed terrain transition analyzer scenarios", CommittedTerrainTransitionAnalyzerTests.RunAll),
};

var failed = 0;
foreach (var test in tests)
{
    try
    {
        test.Body();
        Console.WriteLine($"PASS {test.Name}");
    }
    catch (Exception exception)
    {
        failed++;
        Console.Error.WriteLine($"FAIL {test.Name}: {exception.Message}");
    }
}

Console.WriteLine($"{tests.Length - failed}/{tests.Length} tracking tests passed.");
return failed == 0 ? 0 : 1;

static void InitialSynchronization()
{
    var tracker = new DeterministicBoardTracker();
    var first = tracker.ApplyNext(Next([CellKind.T, CellKind.I, CellKind.J, CellKind.L, CellKind.O], 1));
    Equal(TrackingEventKind.QueueObserved, first.Kind);
    Null(first.Snapshot.ActivePiece);
    Null(first.Snapshot.CurrentPieceKind);

    var shifted = tracker.ApplyNext(Next([CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S], 2));
    Equal(TrackingEventKind.Synchronized, shifted.Kind);
    Equal(CellKind.T, shifted.Snapshot.ActivePiece!.Kind);
    Equal(TrackerSyncState.Recovering, shifted.Snapshot.SyncState);

    var seeded = tracker.SeedBoard(new BoardSnapshot(), 3);
    Equal(TrackerSyncState.Tracking, seeded.Snapshot.SyncState);
    True(seeded.Snapshot.HasAuthoritativeBoard);
}

static void RecoveryProvenance()
{
    var unattributed = Synchronized(CellKind.I);
    var ambiguousShift = unattributed.ApplyNext(Next(
        [CellKind.L, CellKind.O, CellKind.S, CellKind.Z, CellKind.T],
        10));
    Equal(
        TrackerRecoveryProvenance.BoardResyncAfterUnattributedCurrentShift,
        ambiguousShift.Snapshot.RecoveryProvenance);
    True(ambiguousShift.Snapshot.HoldContainsUnknownPiece);
    False(ambiguousShift.Snapshot.HoldAvailable);

    var proven = new DeterministicBoardTracker();
    proven.ResetForRetry(Down(GameAction.Retry, 1));
    proven.SeedBoard(new BoardSnapshot(), 2);
    proven.ApplyNext(Next(
        [CellKind.T, CellKind.I, CellKind.J, CellKind.L, CellKind.O],
        3));
    Equal(TrackingEventKind.Held, proven.ApplyInput(
        Down(GameAction.Hold, 4)).Kind);
    proven.ApplyNext(Next(
        [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S],
        5));
    var lockOnlyShift = proven.ApplyNext(Next(
        [CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z],
        6));
    Equal(
        TrackerRecoveryProvenance.BoardResyncAfterProvenLockShift,
        lockOnlyShift.Snapshot.RecoveryProvenance);
    False(lockOnlyShift.Snapshot.HasAuthoritativeBoard);
    Equal(CellKind.I, lockOnlyShift.Snapshot.CurrentPieceKind);
}

static void UnknownHoldExpiresAtHardDrop()
{
    var tracker = new DeterministicBoardTracker();
    tracker.ApplyNext(Next(
        [CellKind.T, CellKind.I, CellKind.J, CellKind.L, CellKind.O],
        1));
    tracker.SeedBoard(new BoardSnapshot(), 2);
    Equal(TrackingEventKind.Held, tracker.ApplyInput(
        Down(GameAction.Hold, 3)).Kind);
    var dropped = tracker.ApplyInput(Down(GameAction.HardDrop, 4));
    Equal(TrackingEventKind.Synchronized, dropped.Kind);
    Equal(CellKind.T, dropped.Snapshot.CurrentPieceKind);
    True(dropped.Snapshot.CurrentPieceIsDeterministic);

    var shifted = tracker.ApplyNext(Next(
        [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S],
        5));
    Equal(
        TrackerRecoveryProvenance.BoardResyncAfterProvenLockShift,
        shifted.Snapshot.RecoveryProvenance);
    False(shifted.Snapshot.HasAuthoritativeBoard);
    Equal(TrackerSyncState.Recovering, shifted.Snapshot.SyncState);
}

static void UnknownHeldSwapLockRecovery()
{
    var tracker = Synchronized(CellKind.T);
    MakeUnknownHoldAvailableForInputMechanics(tracker);
    var held = tracker.ApplyInput(Down(GameAction.Hold, 10));
    Equal(TrackingEventKind.Desynchronized, held.Kind);
    Equal(TrackerSyncState.Recovering, held.Snapshot.SyncState);
    Null(held.Snapshot.CurrentPieceKind);
    Equal(CellKind.T, held.Snapshot.HeldPiece);

    var dropped = tracker.ApplyInput(Down(GameAction.HardDrop, 11));
    Equal(TrackingEventKind.Synchronized, dropped.Kind);
    Equal(CellKind.J, dropped.Snapshot.CurrentPieceKind);
    True(dropped.Snapshot.CurrentPieceIsDeterministic);
    False(dropped.Snapshot.HasAuthoritativeBoard);
    False(dropped.Snapshot.HoldContainsUnknownPiece);

    var refreshed = tracker.ApplyNext(Next(
        [CellKind.L, CellKind.O, CellKind.S, CellKind.Z, CellKind.I],
        12));
    Equal(CellKind.J, refreshed.Snapshot.CurrentPieceKind);
    Equal(TrackerSyncState.Recovering, refreshed.Snapshot.SyncState);
}

static void UnknownCurrentHoldAttribution()
{
    var unknown = new DeterministicBoardTracker();
    unknown.ApplyNext(Next(
        [CellKind.T, CellKind.I, CellKind.J, CellKind.L, CellKind.O],
        1));
    unknown.SeedBoard(
        new BoardSnapshot().WithCell(0, 0, CellKind.Garbage),
        2);
    unknown.ApplyInput(Down(GameAction.Hold, 3));
    var unattributed = unknown.ApplyNext(Next(
        [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S],
        4));
    Equal(TrackerRecoveryProvenance.None, unattributed.Snapshot.RecoveryProvenance);
    True(unattributed.Snapshot.HasAuthoritativeBoard);
    Equal(CellKind.T, unattributed.Snapshot.CurrentPieceKind);

    var provenEmpty = new DeterministicBoardTracker();
    provenEmpty.ResetForRetry(Down(GameAction.Retry, 10));
    provenEmpty.SeedBoard(new BoardSnapshot(), 11);
    provenEmpty.ApplyNext(Next(
        [CellKind.T, CellKind.I, CellKind.J, CellKind.L, CellKind.O],
        12));
    Equal(TrackingEventKind.Held, provenEmpty.ApplyInput(
        Down(GameAction.Hold, 13)).Kind);
    var promoted = provenEmpty.ApplyNext(Next(
        [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S],
        14));
    Equal(CellKind.T, promoted.Snapshot.CurrentPieceKind);
    True(promoted.Snapshot.HasAuthoritativeBoard);
    Equal(TrackerSyncState.AwaitingNextShift, promoted.Snapshot.SyncState);
}

static void UnknownCurrentHoldMovementKeepsKindOnly()
{
    foreach (var action in new[]
             {
                 GameAction.MoveLeft,
                 GameAction.MoveRight,
                 GameAction.SoftDrop,
                 GameAction.RotateClockwise,
                 GameAction.RotateCounterClockwise,
                 GameAction.Rotate180,
             })
    {
        var tracker = new DeterministicBoardTracker();
        tracker.ResetForRetry(Down(GameAction.Retry, 1));
        tracker.SeedBoard(new BoardSnapshot(), 2);
        tracker.ApplyNext(Next(
            [CellKind.T, CellKind.I, CellKind.J, CellKind.L, CellKind.O],
            3));
        Equal(TrackingEventKind.Held, tracker.ApplyInput(
            Down(GameAction.Hold, 4)).Kind);
        Equal(TrackingEventKind.Ignored, tracker.ApplyInput(
            Down(action, 5)).Kind);

        var shifted = tracker.ApplyNext(Next(
            [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S],
            6));

        Equal(TrackingEventKind.QueueObserved, shifted.Kind);
        True(shifted.Snapshot.HasAuthoritativeBoard);
        Equal(TrackerSyncState.AwaitingNextShift, shifted.Snapshot.SyncState);
        Equal(CellKind.T, shifted.Snapshot.CurrentPieceKind);
        Null(shifted.Snapshot.ActivePiece);
        Equal(0, OccupiedCount(shifted.Snapshot.Board));
    }
}

static void UnexpectedNextCancelsUnknownCurrentHold()
{
    var tracker = new DeterministicBoardTracker();
    tracker.ResetForRetry(Down(GameAction.Retry, 1));
    tracker.SeedBoard(new BoardSnapshot(), 2);
    tracker.ApplyNext(Next(
        [CellKind.T, CellKind.I, CellKind.J, CellKind.L, CellKind.O],
        3));
    tracker.ApplyInput(Down(GameAction.Hold, 4));

    var unexpected = tracker.ApplyNext(Next(
        [CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z],
        5));
    Equal(TrackingEventKind.Synchronized, unexpected.Kind);
    Equal(CellKind.I, unexpected.Snapshot.CurrentPieceKind);
    False(unexpected.Snapshot.HasAuthoritativeBoard);
    Equal(TrackerSyncState.Recovering, unexpected.Snapshot.SyncState);

    var laterSingleShift = tracker.ApplyNext(Next(
        [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S],
        6));
    False(laterSingleShift.Snapshot.HasAuthoritativeBoard);
    Equal(TrackerSyncState.Recovering, laterSingleShift.Snapshot.SyncState);
}

static void HoldKnowledgeInitialization()
{
    var tracker = new DeterministicBoardTracker();
    True(tracker.Snapshot.HoldContainsUnknownPiece);
    False(tracker.Snapshot.HoldAvailable);

    var genericReset = tracker.SeedBoard(
        new BoardSnapshot(),
        1,
        new BoardResyncOptions(
            PreserveActivePiece: false,
            ResetPieceFlow: true));
    True(genericReset.Snapshot.HoldContainsUnknownPiece);
    False(genericReset.Snapshot.HoldAvailable);

    var retry = tracker.ResetForRetry(Down(GameAction.Retry, 2));
    False(retry.Snapshot.HoldContainsUnknownPiece);
    False(retry.Snapshot.HoldAvailable);
}

static void DeterministicCurrentSurvivesBoardReseed()
{
    var tracker = new DeterministicBoardTracker();
    tracker.ResetForRetry(Down(GameAction.Retry, 1));
    tracker.SeedBoard(new BoardSnapshot(), 2);
    tracker.ApplyNext(new NextObservation(
        [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S],
        1,
        3,
        "test",
        QueueEpoch: 20,
        SessionId: 9));
    tracker.ApplyInput(Down(GameAction.Hold, 4));
    tracker.ApplyNext(new NextObservation(
        [CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z],
        1,
        5,
        "test",
        QueueEpoch: 21,
        SessionId: 9));

    var reseeded = tracker.SeedBoard(
        new BoardSnapshot().WithCell(0, 0, CellKind.Garbage),
        6,
        new BoardResyncOptions(
            PreserveActivePiece: true,
            ResetPieceFlow: false));
    Equal(CellKind.I, reseeded.Snapshot.CurrentPieceKind);
    True(reseeded.Snapshot.CurrentPieceIsDeterministic);
    SequenceEqual(
        new[] { CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z },
        reseeded.Snapshot.NextQueue);

    var hardReset = tracker.SeedBoard(
        new BoardSnapshot(),
        7,
        new BoardResyncOptions(
            PreserveActivePiece: false,
            ResetPieceFlow: true));
    Null(hardReset.Snapshot.CurrentPieceKind);
    Equal(0, hardReset.Snapshot.NextQueue.Count);

    var newSession = tracker.ApplyNext(new NextObservation(
        [CellKind.Z, CellKind.S, CellKind.T, CellKind.L, CellKind.J],
        1,
        8,
        "test-new-session",
        QueueEpoch: 1,
        SessionId: 10));
    Equal(TrackingEventKind.QueueObserved, newSession.Kind);
    SequenceEqual(
        new[] { CellKind.Z, CellKind.S, CellKind.T, CellKind.L, CellKind.J },
        newSession.Snapshot.NextQueue);
}

static void BoardRecoverySuspendsInput()
{
    var retained = Synchronized(CellKind.I);
    var before = retained.Snapshot;
    var recovering = retained.BeginBoardRecovery(10, resetPieceFlow: false);
    False(recovering.Snapshot.HasAuthoritativeBoard);
    Equal(TrackerSyncState.Recovering, recovering.Snapshot.SyncState);
    Equal(CellKind.I, recovering.Snapshot.CurrentPieceKind);
    SequenceEqual(before.NextQueue, recovering.Snapshot.NextQueue);

    var moved = retained.ApplyInput(Down(GameAction.MoveLeft, 11));
    Equal(TrackingEventKind.Ignored, moved.Kind);
    False(moved.Snapshot.HasAuthoritativeBoard);
    Null(moved.Snapshot.ActivePiece);
    Equal(CellKind.I, moved.Snapshot.CurrentPieceKind);
    SequenceEqual(before.NextQueue, moved.Snapshot.NextQueue);
    Equal(0, OccupiedCount(moved.Snapshot.Board));

    var reseeded = retained.SeedBoard(
        new BoardSnapshot(),
        12,
        new BoardResyncOptions(
            PreserveActivePiece: true,
            ResetPieceFlow: false));
    True(reseeded.Snapshot.HasAuthoritativeBoard);
    Equal(TrackerSyncState.AwaitingNextShift, reseeded.Snapshot.SyncState);
    Equal(CellKind.I, reseeded.Snapshot.CurrentPieceKind);
    Null(reseeded.Snapshot.ActivePiece);

    var changed = Synchronized(CellKind.T);
    changed.BeginBoardRecovery(20, resetPieceFlow: false);
    var dropped = changed.ApplyInput(Down(GameAction.HardDrop, 21));
    Equal(TrackingEventKind.Synchronized, dropped.Kind);
    Equal(CellKind.J, dropped.Snapshot.CurrentPieceKind);
    Equal(4, dropped.Snapshot.NextQueue.Count);
    True(dropped.Snapshot.CurrentPieceIsDeterministic);
    False(dropped.Snapshot.HasAuthoritativeBoard);
    Equal(0, OccupiedCount(dropped.Snapshot.Board));
}

static void InitialUnknownHold()
{
    var tracker = new DeterministicBoardTracker();
    tracker.ApplyNext(Next([CellKind.T, CellKind.I, CellKind.J, CellKind.L, CellKind.O], 1));
    tracker.SeedBoard(new BoardSnapshot().WithCell(0, 0, CellKind.Garbage), 2);
    var held = tracker.ApplyInput(Down(GameAction.Hold, 3));
    Equal(TrackingEventKind.Held, held.Kind);
    True(held.Snapshot.HoldContainsUnknownPiece);

    var shifted = tracker.ApplyNext(Next([CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S], 4));
    Equal(CellKind.T, shifted.Snapshot.ActivePiece!.Kind);
    False(shifted.Snapshot.HoldAvailable);
    True(shifted.Snapshot.HoldContainsUnknownPiece);
    Equal(CellKind.Garbage, shifted.Snapshot.Board[0, 0]);
    True(shifted.Snapshot.HasAuthoritativeBoard);
    Equal(TrackerSyncState.Tracking, shifted.Snapshot.SyncState);
    Equal(TrackerRecoveryProvenance.None, shifted.Snapshot.RecoveryProvenance);
}
static void HardDropLocks()
{
    var tracker = Synchronized(CellKind.I);
    var result = tracker.ApplyInput(Down(GameAction.HardDrop, 10));

    Equal(TrackingEventKind.Locked, result.Kind);
    Equal(CellKind.I, result.Snapshot.LastLock!.Piece);
    Equal(CellKind.J, result.Snapshot.ActivePiece!.Kind);
    True(result.Snapshot.AwaitingQueueRefresh);
    for (var x = 3; x <= 6; x++)
    {
        Equal(CellKind.I, result.Snapshot.Board[x, 0]);
    }

    var refresh = tracker.ApplyNext(Next([CellKind.L, CellKind.O, CellKind.S, CellKind.Z, CellKind.T], 11));
    Equal(TrackingEventKind.QueueObserved, refresh.Kind);
    False(refresh.Snapshot.AwaitingQueueRefresh);
}

static void StaleBoardCannotRollbackHardDrop()
{
    var tracker = Synchronized(CellKind.I);
    var beforeDrop = tracker.Snapshot.Board;
    var locked = tracker.ApplyInput(Down(GameAction.HardDrop, 100));
    Equal(4, OccupiedCount(locked.Snapshot.Board));

    var stale = tracker.SeedBoard(beforeDrop, 99);

    Equal(TrackingEventKind.Ignored, stale.Kind);
    Equal(4, OccupiedCount(stale.Snapshot.Board));
    Equal(100L, stale.Snapshot.TimestampTicks);
}

static void StaleNextCannotDesynchronizeHardDrop()
{
    var tracker = Synchronized(CellKind.I);
    var previewBeforeDrop = tracker.Snapshot.NextQueue.ToArray();
    tracker.ApplyInput(Down(GameAction.HardDrop, 100));

    var stale = tracker.ApplyNext(Next(previewBeforeDrop, 99));

    Equal(TrackingEventKind.Ignored, stale.Kind);
    Equal(TrackerSyncState.Tracking, stale.Snapshot.SyncState);
    True(stale.Snapshot.AwaitingQueueRefresh);
    Equal(100L, stale.Snapshot.TimestampTicks);
    Equal(4, OccupiedCount(stale.Snapshot.Board));
}

static void DelayedNextAfterMovement()
{
    var tracker = Synchronized(CellKind.I);
    tracker.ApplyInput(Down(GameAction.MoveLeft, 20));

    var shifted = tracker.ApplyNext(Next(
        [CellKind.L, CellKind.O, CellKind.S, CellKind.Z, CellKind.T],
        10));

    Equal(TrackingEventKind.Synchronized, shifted.Kind);
    Equal(CellKind.J, shifted.Snapshot.CurrentPieceKind);
    Equal(TrackerSyncState.Recovering, shifted.Snapshot.SyncState);
    Equal(20L, shifted.Snapshot.TimestampTicks);

    var older = tracker.ApplyNext(Next(
        [CellKind.O, CellKind.S, CellKind.Z, CellKind.T, CellKind.I],
        9));
    Equal(TrackingEventKind.Ignored, older.Kind);
    Equal(CellKind.J, older.Snapshot.CurrentPieceKind);
}

static void StaleInputCannotMutateNewerBoard()
{
    var tracker = Synchronized(CellKind.I);
    tracker.SeedBoard(new BoardSnapshot(), 110);

    var stale = tracker.ApplyInput(Down(GameAction.HardDrop, 100));

    Equal(TrackingEventKind.Ignored, stale.Kind);
    Equal(0, OccupiedCount(stale.Snapshot.Board));
    Equal(110L, stale.Snapshot.TimestampTicks);
}
static void RepeatedKeyDown()
{
    var tracker = Synchronized(CellKind.T);
    var initialX = tracker.Snapshot.ActivePiece!.OriginX;
    tracker.ApplyInput(Down(GameAction.MoveLeft, 10));
    tracker.ApplyInput(Down(GameAction.MoveLeft, 11));
    tracker.ApplyInput(new InputSignal(GameAction.MoveLeft, KeyTransition.Up, 12));
    Equal(initialX - 2, tracker.Snapshot.ActivePiece!.OriginX);
}

static void AllTetrominoes()
{
    var pieces = new[]
    {
        CellKind.I,
        CellKind.J,
        CellKind.L,
        CellKind.O,
        CellKind.S,
        CellKind.T,
        CellKind.Z,
    };

    foreach (var piece in pieces)
    {
        var tracker = Synchronized(piece);
        var initial = tracker.Snapshot.ActivePiece!.Cells.OrderBy(CellText).ToArray();
        for (var turn = 0; turn < 4; turn++)
        {
            tracker.ApplyInput(Down(GameAction.RotateClockwise, 10 + turn));
        }

        SequenceEqual(initial, tracker.Snapshot.ActivePiece!.Cells.OrderBy(CellText));
        var locked = tracker.ApplyInput(Down(GameAction.HardDrop, 20));
        Equal(4, locked.Snapshot.LastLock!.LockedCells.Distinct().Count());
        Equal(4, OccupiedCount(locked.Snapshot.Board));
    }
}

static string CellText(GridPoint point) => $"{point.X:D2},{point.Y:D2}";
static void IWallKick()
{
    var tracker = Synchronized(CellKind.I);
    tracker.ApplyInput(Down(GameAction.RotateClockwise, 10));
    for (var index = 0; index < 4; index++)
    {
        tracker.ApplyInput(Down(GameAction.MoveRight, 11 + index));
    }

    Equal(7, tracker.Snapshot.ActivePiece!.OriginX);
    var rotation = tracker.ApplyInput(Down(GameAction.RotateClockwise, 20));
    Equal(TrackingEventKind.Rotated, rotation.Kind);
    Equal(RotationState.Reverse, rotation.Snapshot.ActivePiece!.Rotation);
    Equal(6, rotation.Snapshot.ActivePiece.OriginX);
}

static void HalfTurnProfile()
{
    var halfTurns = new Dictionary<RotationTransition, IReadOnlyList<KickOffset>>
    {
        [new(RotationState.Spawn, RotationState.Reverse)] =
            new[] { new KickOffset(2, 0) },
    };
    var tracker = Synchronized(CellKind.T, new SrsKickProvider(halfTurns));
    var before = tracker.Snapshot.ActivePiece!.OriginX;
    var result = tracker.ApplyInput(Down(GameAction.Rotate180, 10));
    Equal(RotationState.Reverse, result.Snapshot.ActivePiece!.Rotation);
    Equal(before + 2, result.Snapshot.ActivePiece.OriginX);
}

static void TSpinInputEvidence()
{
    var rotatedAtRest = Synchronized(CellKind.T);
    var timestamp = 10L;
    while (rotatedAtRest.ApplyInput(
               Down(GameAction.SoftDrop, timestamp++)).Kind ==
           TrackingEventKind.Moved)
    {
    }

    var rotation = rotatedAtRest.ApplyInput(
        Down(GameAction.RotateClockwise, timestamp++));
    Equal(TrackingEventKind.Rotated, rotation.Kind);
    var finalActive = rotation.Snapshot.ActivePiece!;
    var spunLock = rotatedAtRest.ApplyInput(
        Down(GameAction.HardDrop, timestamp));
    NotNull(spunLock.Snapshot.LastLock!.SpinEvidence);
    var spin = spunLock.Snapshot.LastLock.SpinEvidence!;
    True(spin.LastSuccessfulActionWasRotation);
    Equal((int)finalActive.Rotation, spin.FinalRotationQuarterTurns);
    Equal(
        new TetrioParity.Core.ParityTracking.GridPoint(
            finalActive.OriginX,
            finalActive.OriginY),
        spin.FinalOrigin);
    Equal(spin.FinalOrigin, spin.RotationEndOrigin);
    Equal<int?>((int)RotationState.Spawn, spin.FromRotationQuarterTurns);
    True(spin.KickIndex.HasValue);
    NotNull(spin.RotationKickOffset);
    Equal(
        TetrioParity.Core.Gameplay.SrsKickProvider.TetrioSrsPlusProfileId,
        spin.MovementRuleProfileId);
    NotNull(spin.FinalRotationKick);

    var rotatedInAir = Synchronized(CellKind.T);
    var highRotation = rotatedInAir.ApplyInput(
        Down(GameAction.RotateClockwise, 10));
    Equal(
        TrackingEventKind.Rotated,
        highRotation.Kind);
    var highRotationOrigin = new TetrioParity.Core.ParityTracking.GridPoint(
        highRotation.Snapshot.ActivePiece!.OriginX,
        highRotation.Snapshot.ActivePiece.OriginY);
    var ordinaryDrop = rotatedInAir.ApplyInput(
        Down(GameAction.HardDrop, 11));
    NotNull(ordinaryDrop.Snapshot.LastLock!.SpinEvidence);
    var preserved = ordinaryDrop.Snapshot.LastLock.SpinEvidence!;
    True(preserved.LastSuccessfulActionWasRotation);
    Equal(highRotationOrigin, preserved.RotationEndOrigin);
    False(Equals(preserved.FinalOrigin, preserved.RotationEndOrigin));
    NotNull(preserved.FinalRotationKick);

    var movedAfterRotation = Synchronized(CellKind.T);
    Equal(TrackingEventKind.Rotated, movedAfterRotation.ApplyInput(
        Down(GameAction.RotateClockwise, 10)).Kind);
    Equal(TrackingEventKind.Moved, movedAfterRotation.ApplyInput(
        Down(GameAction.MoveLeft, 11)).Kind);
    var movedLock = movedAfterRotation.ApplyInput(Down(GameAction.HardDrop, 12));
    NotNull(movedLock.Snapshot.LastLock!.SpinEvidence);
    var movedEvidence = movedLock.Snapshot.LastLock.SpinEvidence!;
    False(movedEvidence.LastSuccessfulActionWasRotation);
    True(movedEvidence.FinalRotationKick is null);

    var softDroppedAfterRotation = Synchronized(CellKind.T);
    Equal(TrackingEventKind.Rotated, softDroppedAfterRotation.ApplyInput(
        Down(GameAction.RotateClockwise, 10)).Kind);
    Equal(TrackingEventKind.Moved, softDroppedAfterRotation.ApplyInput(
        Down(GameAction.SoftDrop, 11)).Kind);
    var softDropLock = softDroppedAfterRotation.ApplyInput(
        Down(GameAction.HardDrop, 12));
    NotNull(softDropLock.Snapshot.LastLock!.SpinEvidence);
    var softDropEvidence = softDropLock.Snapshot.LastLock.SpinEvidence!;
    False(softDropEvidence.LastSuccessfulActionWasRotation);
    True(softDropEvidence.FinalRotationKick is null);
}

static void EmptyHold()
{
    var tracker = Synchronized(CellKind.T);
    MakeHoldKnownEmptyForInputMechanics(tracker);
    var held = tracker.ApplyInput(Down(GameAction.Hold, 10));
    Equal(TrackingEventKind.Held, held.Kind);
    Equal(CellKind.T, held.Snapshot.HeldPiece);
    Equal(CellKind.J, held.Snapshot.ActivePiece!.Kind);
    False(held.Snapshot.HoldAvailable);
    True(held.Snapshot.AwaitingQueueRefresh);

    var ignored = tracker.ApplyInput(Down(GameAction.Hold, 11));
    Equal(TrackingEventKind.Ignored, ignored.Kind);
}

static void OccupiedHoldSwap()
{
    var tracker = Synchronized(CellKind.T);
    MakeHoldKnownEmptyForInputMechanics(tracker);
    tracker.ApplyInput(Down(GameAction.Hold, 10));
    tracker.ApplyNext(Next([CellKind.L, CellKind.O, CellKind.S, CellKind.Z, CellKind.I], 11));
    tracker.ApplyInput(Down(GameAction.HardDrop, 12));
    var queueBefore = tracker.Snapshot.NextQueue.ToArray();

    var swapped = tracker.ApplyInput(Down(GameAction.Hold, 13));
    Equal(CellKind.T, swapped.Snapshot.ActivePiece!.Kind);
    Equal(CellKind.L, swapped.Snapshot.HeldPiece);
    SequenceEqual(queueBefore, swapped.Snapshot.NextQueue);
}

static void LineClear()
{
    var tracker = Synchronized(CellKind.I);
    var board = BoardSnapshot.FromBottomRows("###....###");
    tracker.SeedBoard(board, 9);

    var result = tracker.ApplyInput(Down(GameAction.HardDrop, 10));
    Equal(TrackingEventKind.LinesCleared, result.Kind);
    SequenceEqual(new[] { 0 }, result.Snapshot.LastLock!.ClearedRows);
    for (var x = 0; x < BoardSnapshot.StandardWidth; x++)
    {
        Equal(CellKind.Empty, result.Snapshot.Board[x, 0]);
    }
}

static void SoftDropDoesNotLock()
{
    var tracker = Synchronized(CellKind.O);
    for (var index = 0; index < 30; index++)
    {
        tracker.ApplyInput(Down(GameAction.SoftDrop, 10 + index));
    }

    NotNull(tracker.Snapshot.ActivePiece);
    Null(tracker.Snapshot.LastLock);
    var locked = tracker.ForceLock(50);
    Equal(TrackingEventKind.Locked, locked.Kind);
}

static void ResyncCollision()
{
    var tracker = Synchronized(CellKind.T);
    var activeCell = tracker.Snapshot.ActivePiece!.Cells[0];
    var board = new BoardSnapshot().WithCell(activeCell.X, activeCell.Y, CellKind.Garbage);
    var result = tracker.SeedBoard(board, 10);
    Null(result.Snapshot.ActivePiece);
    Equal(TrackerSyncState.AwaitingNextShift, result.Snapshot.SyncState);
}

static void UnexpectedNext()
{
    var tracker = Synchronized(CellKind.T);
    var result = tracker.ApplyNext(Next([CellKind.Z, CellKind.Z, CellKind.Z, CellKind.Z, CellKind.Z], 10));
    Equal(TrackingEventKind.Desynchronized, result.Kind);
    Equal(TrackerSyncState.Recovering, result.Snapshot.SyncState);
}

static void Retry()
{
    var tracker = Synchronized(CellKind.I);
    tracker.ApplyInput(Down(GameAction.HardDrop, 10));
    var result = tracker.ApplyInput(Down(GameAction.Retry, 11));
    Equal(TrackingEventKind.Retried, result.Kind);
    Null(result.Snapshot.ActivePiece);
    Null(result.Snapshot.HeldPiece);
    Equal(0, result.Snapshot.NextQueue.Count);
    Equal(TrackerSyncState.AwaitingBoardSeed, result.Snapshot.SyncState);
    Equal(0, OccupiedCount(result.Snapshot.Board));
}

static void RetryBypassesStaleTimestamp()
{
    var tracker = Synchronized(CellKind.I);
    tracker.ApplyNext(Next([CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z], 1_001));

    var result = tracker.ResetForRetry(Down(GameAction.Retry, 1_000));

    Equal(TrackingEventKind.Retried, result.Kind);
    Equal(1_000L, result.Snapshot.TimestampTicks);
    Null(result.Snapshot.ActivePiece);
    Null(result.Snapshot.HeldPiece);
    Equal(0, result.Snapshot.NextQueue.Count);
    Equal(0, OccupiedCount(result.Snapshot.Board));
    Equal(TrackerSyncState.AwaitingBoardSeed, result.Snapshot.SyncState);
}
static void InvalidQueue()
{
    var tracker = new DeterministicBoardTracker();
    Throws<ArgumentException>(() => tracker.ApplyNext(Next([CellKind.I, CellKind.Empty], 1)));
}

static void NaturalQueueShiftRecoversCurrent()
{
    var tracker = Synchronized(CellKind.I);
    var before = tracker.Snapshot;
    SequenceEqual(
        new[] { CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z },
        before.NextQueue);

    var shifted = tracker.ApplyNext(Next(
        [CellKind.L, CellKind.O, CellKind.S, CellKind.Z, CellKind.T],
        10));

    Equal(TrackingEventKind.Synchronized, shifted.Kind);
    Equal(CellKind.J, shifted.Snapshot.CurrentPieceKind);
    Equal(CellKind.J, shifted.Snapshot.ActivePiece!.Kind);
    Equal(TrackerSyncState.Recovering, shifted.Snapshot.SyncState);
    Equal(
        TrackerRecoveryProvenance.BoardResyncAfterUnattributedCurrentShift,
        shifted.Snapshot.RecoveryProvenance);
    False(shifted.Snapshot.HasAuthoritativeBoard);
    Equal(0, OccupiedCount(shifted.Snapshot.Board));

    var reseeded = tracker.SeedBoard(new BoardSnapshot(), 11);
    Equal(CellKind.J, reseeded.Snapshot.CurrentPieceKind);
    Equal(TrackerSyncState.Tracking, reseeded.Snapshot.SyncState);
    True(reseeded.Snapshot.HasAuthoritativeBoard);
}

static void SkippedNextRecoversCurrent()
{
    foreach (var predictFirstDrop in new[] { false, true })
    {
        var tracker = Synchronized(CellKind.I);
        if (predictFirstDrop) tracker.ApplyInput(Down(GameAction.HardDrop, 10));
        var shifted = tracker.ApplyNext(Next(
            [CellKind.O, CellKind.S, CellKind.Z, CellKind.T, CellKind.I], 20));
        Equal(CellKind.L, shifted.Snapshot.CurrentPieceKind);
        False(shifted.Snapshot.HasAuthoritativeBoard);
        False(shifted.Snapshot.AwaitingQueueRefresh);
        var seeded = tracker.SeedBoard(new BoardSnapshot(), 21);
        Equal(CellKind.L, seeded.Snapshot.CurrentPieceKind);
        Equal(TrackerSyncState.Tracking, seeded.Snapshot.SyncState);
        tracker.ApplyInput(Down(GameAction.HardDrop, 22));
        Equal(CellKind.O, tracker.Snapshot.CurrentPieceKind);
        tracker.ApplyNext(Next([CellKind.S, CellKind.Z, CellKind.T, CellKind.I, CellKind.J], 23));
        False(tracker.Snapshot.AwaitingQueueRefresh);
    }
}

static void UnexpectedNextCannotReviveCurrent()
{
    foreach (var predictFirstDrop in new[] { false, true })
    {
        var tracker = Synchronized(CellKind.O);
        if (predictFirstDrop) tracker.ApplyInput(Down(GameAction.HardDrop, 10));
        var invalid = tracker.ApplyNext(Next(
            [CellKind.Z, CellKind.I, CellKind.T, CellKind.J, CellKind.L], 20));
        Equal(TrackingEventKind.Desynchronized, invalid.Kind);
        Null(invalid.Snapshot.CurrentPieceKind);
        Null(invalid.Snapshot.ActivePiece);
        False(invalid.Snapshot.HasAuthoritativeBoard);
        Null(tracker.SeedBoard(new BoardSnapshot(), 21).Snapshot.CurrentPieceKind);
        var recovered = tracker.ApplyNext(Next(
            [CellKind.I, CellKind.T, CellKind.J, CellKind.L, CellKind.S], 22));
        Equal(CellKind.Z, recovered.Snapshot.CurrentPieceKind);
    }

    var ambiguous = new DeterministicBoardTracker();
    ambiguous.ApplyNext(Next([CellKind.T, CellKind.I, CellKind.J, CellKind.J, CellKind.J], 1));
    ambiguous.ApplyNext(Next([CellKind.J, CellKind.J, CellKind.J, CellKind.T, CellKind.Z], 2));
    Null(ambiguous.Snapshot.CurrentPieceKind);
}

static void QueueAcknowledgementLineage()
{
    var tracker = Synchronized(CellKind.T);
    var observed = tracker.Snapshot.NextQueue.ToArray();
    True(tracker.Snapshot.HasMatchingNextLineage(observed));
    False(tracker.Snapshot.HasMatchingNextLineage([CellKind.I, .. observed]));
    tracker.ApplyInput(Down(GameAction.HardDrop, 10));
    True(tracker.Snapshot.HasMatchingNextLineage(observed));
    False(tracker.Snapshot.HasMatchingNextLineage([CellKind.L, CellKind.O, CellKind.S, CellKind.Z, CellKind.T]));
    False(tracker.Snapshot.HasMatchingNextLineage([]));
    tracker.ApplyNext(Next([CellKind.L, CellKind.O, CellKind.S, CellKind.Z, CellKind.T], 11));
    False(tracker.Snapshot.HasMatchingNextLineage(observed));
    True(tracker.Snapshot.HasMatchingNextLineage(tracker.Snapshot.NextQueue));
}

static void HighRatePieceFlow()
{
    var random = new Random(20260905);
    var kinds = new[] { CellKind.I, CellKind.O, CellKind.T, CellKind.S, CellKind.Z, CellKind.J, CellKind.L };
    var stream = Enumerable.Range(0, 40).SelectMany(_ => kinds.OrderBy(_ => random.Next())).ToArray();
    foreach (var inputAvailable in new[] { false, true })
    foreach (var captureStride in new[] { 1, 3 })
    foreach (var pieceIntervalMs in new[] { 100, 250 })
    {
        var tracker = new DeterministicBoardTracker();
        tracker.ApplyNext(Next(stream.Take(5).ToArray(), 1));
        tracker.ApplyNext(Next(stream.Skip(1).Take(5).ToArray(), 2));
        tracker.SeedBoard(new BoardSnapshot(), 3);
        tracker.BeginBoardRecovery(4, resetPieceFlow: false);
        // Isolate piece-flow from unavailable terrain, like a line animation or
        // a replay without keyboard callbacks. No live active-piece pixels.
        for (var placement = 1; placement <= 240; placement++)
        {
            var at = 1_000L + placement * pieceIntervalMs;
            tracker.ApplyInput(Down(GameAction.MoveLeft, at - 3 * pieceIntervalMs / 4));
            tracker.ApplyInput(Down(GameAction.RotateClockwise, at - pieceIntervalMs / 2));
            tracker.ApplyInput(Down(GameAction.MoveRight, at - pieceIntervalMs / 4));
            if (inputAvailable)
            {
                tracker.ApplyInput(Down(GameAction.HardDrop, at));
                Equal(stream[placement], tracker.Snapshot.CurrentPieceKind);
            }
            if (placement % captureStride != 0) continue;
            var queue = stream.Skip(placement + 1).Take(5).ToArray();
            var before = string.Concat(tracker.Snapshot.NextQueue);
            var update = tracker.ApplyNext(Next(queue, at + 1));
            if (tracker.Snapshot.CurrentPieceKind != stream[placement])
                throw new InvalidOperationException($"input={inputAvailable} stride={captureStride} interval={pieceIntervalMs} placement={placement} expected={stream[placement]} actual={tracker.Snapshot.CurrentPieceKind} before={before} next={string.Concat(queue)}: {update.Detail}");
            Equal(stream[placement], tracker.Snapshot.CurrentPieceKind);
            SequenceEqual(queue, tracker.Snapshot.NextQueue);
            False(tracker.Snapshot.AwaitingQueueRefresh);
            False(tracker.Snapshot.HasAuthoritativeBoard);
            // Delivery reordering must not roll the proven stream backwards.
            tracker.ApplyNext(Next(stream.Skip(placement).Take(5).ToArray(), at - 1));
            Equal(stream[placement], tracker.Snapshot.CurrentPieceKind);
        }
    }
}

static void DeterministicReplay()
{
    var left = Synchronized(CellKind.L);
    var right = Synchronized(CellKind.L);
    var inputs = new[]
    {
        Down(GameAction.MoveLeft, 10),
        Down(GameAction.RotateClockwise, 11),
        Down(GameAction.SoftDrop, 12),
        Down(GameAction.HardDrop, 13),
    };

    foreach (var input in inputs)
    {
        left.ApplyInput(input);
        right.ApplyInput(input);
    }

    Equal(BoardText(left.Snapshot.Board), BoardText(right.Snapshot.Board));
    Equal(left.Snapshot.ActivePiece!.Kind, right.Snapshot.ActivePiece!.Kind);
    Equal(left.Snapshot.ActivePiece.Rotation, right.Snapshot.ActivePiece.Rotation);
    Equal(left.Snapshot.ActivePiece.OriginX, right.Snapshot.ActivePiece.OriginX);
    Equal(left.Snapshot.ActivePiece.OriginY, right.Snapshot.ActivePiece.OriginY);
    SequenceEqual(left.Snapshot.ActivePiece.Cells, right.Snapshot.ActivePiece.Cells);
    SequenceEqual(left.Snapshot.NextQueue, right.Snapshot.NextQueue);
}

static DeterministicBoardTracker Synchronized(CellKind active, IRotationKickProvider? kicks = null)
{
    var tracker = new DeterministicBoardTracker(kicks);
    tracker.ApplyNext(Next([active, CellKind.J, CellKind.L, CellKind.O, CellKind.S], 1));
    tracker.ApplyNext(Next([CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z], 2));
    tracker.SeedBoard(new BoardSnapshot(), 3);
    return tracker;
}

static void MakeHoldKnownEmptyForInputMechanics(DeterministicBoardTracker tracker)
{
    SetTrackerField("_holdContainsUnknown", false);
    SetTrackerField("_holdSlotDefinitelyOccupied", false);
    SetTrackerField("_holdAvailabilityKnown", true);
    SetTrackerField("_holdAvailable", true);
    return;

    void SetTrackerField(string name, object value)
    {
        var field = typeof(DeterministicBoardTracker).GetField(
            name,
            BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"Tracker field {name} was not found.");
        field.SetValue(tracker, value);
    }
}

static void MakeUnknownHoldAvailableForInputMechanics(
    DeterministicBoardTracker tracker)
{
    SetTrackerField("_holdContainsUnknown", true);
    SetTrackerField("_holdAvailabilityKnown", true);
    SetTrackerField("_holdAvailable", true);
    return;

    void SetTrackerField(string name, object value)
    {
        var field = typeof(DeterministicBoardTracker).GetField(
            name,
            BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"Tracker field {name} was not found.");
        field.SetValue(tracker, value);
    }
}

static NextObservation Next(IReadOnlyList<CellKind> queue, long ticks) =>
    new(queue, 1.0, ticks, "test");

static InputSignal Down(GameAction action, long ticks) => new(action, KeyTransition.Down, ticks);

static int OccupiedCount(BoardSnapshot board)
{
    var count = 0;
    for (var y = 0; y < board.Height; y++)
    {
        for (var x = 0; x < board.Width; x++)
        {
            count += board.IsOccupied(x, y) ? 1 : 0;
        }
    }

    return count;
}

static string BoardText(BoardSnapshot board)
{
    var cells = new char[board.Width * board.Height];
    for (var y = 0; y < board.Height; y++)
    {
        for (var x = 0; x < board.Width; x++)
        {
            cells[(y * board.Width) + x] = (char)('A' + (int)board[x, y]);
        }
    }

    return new string(cells);
}

static void True(bool value)
{
    if (!value)
    {
        throw new InvalidOperationException("Expected true.");
    }
}

static void False(bool value) => True(!value);

static void Null(object? value)
{
    if (value is not null)
    {
        throw new InvalidOperationException($"Expected null but got {value}.");
    }
}

static void NotNull(object? value)
{
    if (value is null)
    {
        throw new InvalidOperationException("Expected a non-null value.");
    }
}

static void Equal<T>(T expected, T actual)
{
    if (!EqualityComparer<T>.Default.Equals(expected, actual))
    {
        throw new InvalidOperationException($"Expected {expected}; actual {actual}.");
    }
}

static void SequenceEqual<T>(IEnumerable<T> expected, IEnumerable<T> actual)
{
    if (!expected.SequenceEqual(actual))
    {
        throw new InvalidOperationException(
            $"Expected [{string.Join(",", expected)}]; actual [{string.Join(",", actual)}].");
    }
}

static void Throws<TException>(Action action)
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
