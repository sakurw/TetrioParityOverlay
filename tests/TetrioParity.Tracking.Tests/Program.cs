using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;

var tests = new (string Name, Action Body)[]
{
    ("Initial queue requires a shift and board resync", InitialSynchronization),
    ("Initial unknown hold preserves the seeded board", InitialUnknownHold),
    ("Hard drop locks and promotes NEXT", HardDropLocks),
    ("Pre-drop board observation cannot roll back a hard drop", StaleBoardCannotRollbackHardDrop),
    ("Pre-drop NEXT observation cannot desynchronize a hard drop", StaleNextCannotDesynchronizeHardDrop),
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

    var shifted = tracker.ApplyNext(Next([CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S], 2));
    Equal(TrackingEventKind.Synchronized, shifted.Kind);
    Equal(CellKind.T, shifted.Snapshot.ActivePiece!.Kind);
    Equal(TrackerSyncState.Recovering, shifted.Snapshot.SyncState);

    var seeded = tracker.SeedBoard(new BoardSnapshot(), 3);
    Equal(TrackerSyncState.Tracking, seeded.Snapshot.SyncState);
    True(seeded.Snapshot.HasAuthoritativeBoard);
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
    Equal(TrackerSyncState.Tracking, shifted.Snapshot.SyncState);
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
