using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;
using TetrioParity.Tracking.PieceFlow;

internal static class CausalPieceFlowHistoryTests
{
    public static void RunAll()
    {
        LateDropAndHoldAreReplayed();
        RecoveryDoesNotEraseKnownHold();
        HighRateAndBoundedHistory();
        InitialUnknownsAreNotInvented();
        InitialVisualCurrentIsCanonical();
        FreshVisualCurrentConstrainsCausalAlternatives();
        EqualTimeVisualCurrentPrecedesInput();
        ForeignVisualCurrentIsRejected();
        VisualCurrentDoesNotResolveHoldIntentByItself();
        Console.WriteLine("PASS causal NEXT/HOLD journal: reordered inputs, skipped frames, bounded history");
    }

    private static void LateDropAndHoldAreReplayed()
    {
        var history = new CausalPieceFlowHistory();
        history.Reset(0, true, 1);
        Next(history, "TILJS", 10);
        Next(history, "ILJSO", 30);
        Assert(history.Snapshot.Current == CellKind.T, "NEXT overlap did not recover CURRENT.");
        history.ObserveInput(Down(GameAction.HardDrop, 20));
        Assert(history.Snapshot.Current == CellKind.T, "Late Hard Drop double-consumed NEXT.");
        history.ObserveInput(Down(GameAction.Hold, 40));
        Assert(history.Snapshot.UnresolvedHoldTransactions.Count == 1, "Input-only HOLD was accepted.");
        Hold(history, CellKind.T, 50);
        Assert(history.Snapshot.Current == CellKind.I && history.Snapshot.Held == CellKind.T, "Empty HOLD failed.");
        Next(history, "LJSOZ", 60);
        Assert(history.Snapshot.Current == CellKind.I && history.Snapshot.Held == CellKind.T, "HOLD acknowledgement changed CURRENT.");
        Next(history, "JSOZT", 90);
        history.ObserveInput(Down(GameAction.HardDrop, 80));
        Assert(history.Snapshot.Current == CellKind.L && history.Snapshot.Held == CellKind.T, "Dropped callback destroyed HOLD.");
        history.ObserveInput(Down(GameAction.Hold, 100));
        Hold(history, CellKind.L, 102);
        Assert(history.Snapshot.Current == CellKind.T && history.Snapshot.Held == CellKind.L, "Occupied HOLD consumed NEXT.");
        history.ObserveInput(new(GameAction.Hold, KeyTransition.Down, 103, 100, true));
        Assert(history.Snapshot.Current == CellKind.T, "Repeated HOLD swapped twice.");
        Next(history, "SOZTI", 130);
        history.ObserveInput(Down(GameAction.HardDrop, 120));
        Assert(history.Snapshot.Current == CellKind.J && history.Snapshot.Held == CellKind.L, "Late lock after swap drifted.");
    }

    private static void RecoveryDoesNotEraseKnownHold()
    {
        var history = new CausalPieceFlowHistory();
        history.Reset(0, true);
        Next(history, "TILJS", 1);
        history.ObserveInput(Down(GameAction.HardDrop, 2));
        Next(history, "ILJSO", 3);
        history.ObserveInput(Down(GameAction.Hold, 4));
        Hold(history, CellKind.T, 5);
        Next(history, "LJSOZ", 5);
        // No board event is required by this state machine. Several capture
        // frames/locks can be missed while keyboard and NEXT remain available.
        Next(history, "OZTIL", 9);
        Assert(history.Snapshot.Current == CellKind.S && history.Snapshot.Held == CellKind.T &&
            !history.Snapshot.HoldUnknown, "Skipped NEXT entries erased independent HOLD.");
        Next(history, "LJTOS", 10);
        Assert(history.Snapshot.Current is null && history.Snapshot.Held == CellKind.T,
            "Unaligned NEXT guessed CURRENT or erased HOLD.");
        Next(history, "JTOSI", 11);
        Assert(history.Snapshot.Current == CellKind.L, "Rebased NEXT did not recover on the next overlap.");
    }

    private static void HighRateAndBoundedHistory()
    {
        var history = new CausalPieceFlowHistory();
        history.Reset(0, true, 1);
        var stream = Enumerable.Range(0, 2500).Select(index =>
            new[] { CellKind.I, CellKind.T, CellKind.S, CellKind.Z, CellKind.J, CellKind.L, CellKind.O }[index % 7]).ToArray();
        var cursor = 0;
        CellKind? current = null, held = null;
        history.ObserveNext(new(stream.Take(5).ToArray(), 1, 1, "test", 1, 1));
        for (var turn = 0; turn < 700; turn++)
        {
            var time = 10L + turn * 100;
            if (turn % 3 == 1)
            {
                var outgoing = current;
                current = held ?? stream[cursor++];
                held = outgoing;
                history.ObserveInput(Down(GameAction.Hold, time));
                Hold(history, held, time + 10);
            }
            current = stream[cursor++];
            var image = new NextObservation(stream.Skip(cursor).Take(5).ToArray(), 1, time + 30, "test", turn + 2, 1);
            // Deliberately reverse callback arrival while preserving capture time.
            if (turn % 2 == 0) history.ObserveNext(image);
            history.ObserveInput(Down(GameAction.HardDrop, time + 20));
            if (turn % 2 != 0) history.ObserveNext(image);
            var snapshot = history.Snapshot;
            Assert(snapshot.Current == current && snapshot.Held == held && !snapshot.HoldUnknown,
                $"Causal flow drifted at turn {turn}.");
            Assert(snapshot.Next.SequenceEqual(stream.Skip(cursor).Take(5)), $"NEXT suffix drifted at turn {turn}.");
            Assert(snapshot.BufferedEvents <= 384, "History exceeded its capacity.");
            for (var refresh = 1; refresh <= 8; refresh++)
                history.ObserveNext(image with { TimestampTicks = time + 30 + refresh });
            var refreshed = history.Snapshot;
            Assert(refreshed.Current == current && refreshed.Held == held &&
                refreshed.Next.SequenceEqual(snapshot.Next) && refreshed.BufferedEvents <= 384,
                $"Unchanged NEXT refresh drifted after journal checkpoint at turn {turn}.");
        }
        var final = history.Snapshot;
        Assert(!history.ObserveInput(Down(GameAction.HardDrop, 2)), "Input older than checkpoint was accepted.");
        Assert(history.Snapshot.Current == final.Current, "Expired input mutated CURRENT.");
    }

    private static void InitialUnknownsAreNotInvented()
    {
        var history = new CausalPieceFlowHistory();
        Next(history, "TILJS", 1);
        Assert(history.Snapshot.Current is null && history.Snapshot.HoldUnknown, "Initial CURRENT/HOLD was invented.");
        Next(history, "ILJSO", 3);
        history.ObserveInput(Down(GameAction.Hold, 2));
        Assert(history.Snapshot.Current == CellKind.T && history.Snapshot.HoldUnknown,
            "Late unknown-current empty HOLD was not reconciled.");
        history.ObserveInput(Down(GameAction.HardDrop, 4));
        Next(history, "LJSOZ", 5);
        history.ObserveInput(Down(GameAction.Hold, 6));
        Assert(history.Snapshot.UnresolvedHoldTransactions.Count > 0, "Unknown HOLD was eagerly accepted.");
        Hold(history, CellKind.I, 7);
        Assert(history.Snapshot.Held == CellKind.I && !history.Snapshot.HoldUnknown,
            "Known outgoing CURRENT did not establish HOLD contents.");
        Assert(!history.ObserveNext(new([CellKind.O, CellKind.T], 1, 7, "wrong", 1, 99)),
            "Different session contaminated the journal.");
    }

    private static void InitialVisualCurrentIsCanonical()
    {
        var history = new CausalPieceFlowHistory();
        history.BeginEpoch(GameEpochReason.GameStart, 0, 1, 1);
        Assert(history.ConfirmInitialVisualState(10, 1, 1, CellKind.T),
            "Initial visual CURRENT was rejected.");
        var snapshot = history.Snapshot;
        Assert(snapshot.Current == CellKind.T && snapshot.EpochPhase == GameEpochPhase.Playing &&
            snapshot.Next.Count == 0 && snapshot.HoldUnknown && !snapshot.HoldAvailabilityKnown,
            "Initial visual CURRENT did not become canonical without inventing NEXT/HOLD facts.");
        Assert(history.ConfirmInitialVisualState(11, 1, 1, CellKind.I) &&
            history.Snapshot.Current == CellKind.T,
            "A later initial-state callback replaced the canonical initial CURRENT.");
    }

    private static void FreshVisualCurrentConstrainsCausalAlternatives()
    {
        var history = SeedVisualFlow();
        history.ObserveInput(Down(GameAction.HardDrop, 3));
        Assert(history.Snapshot.Current is null && history.Snapshot.AwaitingNext,
            "HardDrop intent alone proved the next CURRENT.");

        Assert(history.ObserveVisualCurrent(4, 1, 1, CellKind.I),
            "Fresh exact visual CURRENT was rejected.");
        Assert(history.Snapshot.Current == CellKind.I && history.Snapshot.AwaitingNext &&
            history.Snapshot.LastLockAtTicks == long.MinValue,
            "Visual CURRENT did not constrain the branch or incorrectly proved the lock.");
    }

    private static void EqualTimeVisualCurrentPrecedesInput()
    {
        var history = SeedVisualFlow();
        history.ObserveInput(Down(GameAction.HardDrop, 3));
        Assert(history.ObserveVisualCurrent(3, 1, 1, CellKind.T),
            "Equal-time visual CURRENT was rejected.");
        Assert(history.Snapshot.Current is null && history.Snapshot.AwaitingNext,
            "An equal-time capture was treated as post-input evidence.");
    }

    private static void ForeignVisualCurrentIsRejected()
    {
        var history = SeedVisualFlow();
        Assert(!history.ObserveVisualCurrent(3, 2, 1, CellKind.I) &&
            !history.ObserveVisualCurrent(3, 1, 2, CellKind.I) &&
            history.Snapshot.Current == CellKind.T,
            "Foreign session/layout visual CURRENT contaminated canonical flow.");
    }

    private static void VisualCurrentDoesNotResolveHoldIntentByItself()
    {
        var history = SeedVisualFlow();
        history.ObserveInput(Down(GameAction.Hold, 3));
        Assert(history.Snapshot.UnresolvedHoldTransactions.Count == 1,
            "HOLD intent fixture did not become pending.");
        Assert(history.ObserveVisualCurrent(4, 1, 1, CellKind.I),
            "Post-HOLD visual CURRENT was rejected.");
        Assert(history.Snapshot.Current == CellKind.I &&
            history.Snapshot.UnresolvedHoldTransactions.Count == 1 &&
            history.Snapshot.UnresolvedHoldTransactions[0].Status == HoldTransactionStatus.StillPending &&
            history.Snapshot.UnresolvedHoldTransactions[0].Evidence == HoldTransactionEvidence.None,
            "CURRENT pixels alone resolved a HOLD transaction.");
    }

    private static CausalPieceFlowHistory SeedVisualFlow()
    {
        var history = new CausalPieceFlowHistory();
        history.BeginEpoch(GameEpochReason.GameStart, 0, 1, 1, knownEmptyHold: true);
        history.ConfirmInitialVisualState(1, 1, 1, CellKind.T);
        history.ObserveNext(new([CellKind.I, CellKind.O, CellKind.J, CellKind.L, CellKind.S],
            1, 2, "visual-current", SessionId: 1, LayoutRevision: 1));
        Assert(history.Snapshot.Current == CellKind.T, "Visual CURRENT fixture did not establish T.");
        return history;
    }

    private static InputSignal Down(GameAction action, long time) => new(action, KeyTransition.Down, time, time);
    private static void Hold(CausalPieceFlowHistory history, CellKind? piece, long time) =>
        history.ObserveHold(new(piece is null ? HoldVisualState.Empty : HoldVisualState.Piece,
            piece, 1, time, "test", 0, 1));
    private static void Next(CausalPieceFlowHistory history, string queue, long time) =>
        history.ObserveNext(new(queue.Select(letter => Enum.Parse<CellKind>(letter.ToString())).ToArray(), 1, time, "test", 0, 1));
    private static void Assert(bool value, string message) { if (!value) throw new InvalidOperationException(message); }
}
