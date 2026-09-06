using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Tests.TemporalTrackerFixtures;

namespace TetrioParity.Tetrio.Tests;

internal static class TemporalHistoryRecoveryTests
{
    internal static void SixPendingLocksDoNotCommitShallowNoClearCandidate()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var raw = Empty();
        AddO(raw, 0);
        var boundaries = new[]
        {
            new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 101),
            new VisualBoundaryEvent(2, VisualBoundaryHint.Lock, 102),
            new VisualBoundaryEvent(3, VisualBoundaryHint.Lock, 103),
            new VisualBoundaryEvent(4, VisualBoundaryHint.Lock, 104),
            new VisualBoundaryEvent(5, VisualBoundaryHint.Lock, 105),
            new VisualBoundaryEvent(6, VisualBoundaryHint.Lock, 106),
        };

        var result = tracker.Observe(
            raw,
            [],
            0,
            boundaries,
            frameTimestampTicks: 200);

        Assert(result is null,
            "Six pending locks committed the shallow no-clear O candidate while a depth-six two-line-clear history remained possible.");
    }
    internal static void MissingBoundaryDivergenceEntersHistoryRecovery()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var unexplained = Empty();
        Set(unexplained, 2, 0, CellKind.L);
        Set(unexplained, 3, 0, CellKind.L);
        Set(unexplained, 4, 0, CellKind.L);
        Set(unexplained, 4, 1, CellKind.L);
        AddT(unexplained, 1, 10, CellKind.T);

        var start = Stopwatch.GetTimestamp();
        TemporalBoardResult? historyLost = null;
        for (var frame = 1; frame <= 8 && historyLost is null; frame++)
        {
            var result = tracker.Observe(
                unexplained,
                [],
                0,
                Array.Empty<VisualBoundaryEvent>(),
                frameTimestampTicks: start + ((Stopwatch.Frequency / 10) * frame));
            if (result?.Mode == "history-lost")
            {
                historyLost = result;
            }
            else
            {
                Assert(result is null,
                    "A board change without any causal boundary was committed.");
            }
        }

        Assert(historyLost is not null,
            "A definite board divergence with no boundary remained silently stale.");
        Assert(historyLost!.PlacementCandidates.Count == 0,
            "HistoryLost exposed stale placement provenance.");
    }
    internal static void AlternatingDivergenceFramesEnterHistoryRecovery()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var lockedOnly = Empty();
        Set(lockedOnly, 2, 0, CellKind.L);
        Set(lockedOnly, 3, 0, CellKind.L);
        Set(lockedOnly, 4, 0, CellKind.L);
        Set(lockedOnly, 4, 1, CellKind.L);
        var lockedAndGhost = (CellKind[])lockedOnly.Clone();
        AddT(lockedAndGhost, 1, 10, CellKind.T);

        var start = Stopwatch.GetTimestamp();
        TemporalBoardResult? historyLost = null;
        for (var frame = 1; frame <= 8 && historyLost is null; frame++)
        {
            var raw = frame % 2 == 1 ? lockedAndGhost : lockedOnly;
            var result = tracker.Observe(
                raw,
                [],
                0,
                Array.Empty<VisualBoundaryEvent>(),
                frameTimestampTicks: start + ((Stopwatch.Frequency / 10) * frame));
            if (result?.Mode == "history-lost")
            {
                historyLost = result;
            }
            else
            {
                Assert(result is null,
                    "Alternating unexplained pixels advanced the board lineage.");
            }
        }

        Assert(historyLost is not null,
            "Alternating locked-only and locked-plus-ghost frames reset recovery forever.");
        Assert(tracker.Observe(
            lockedOnly,
            [],
            0,
            [],
            start + (Stopwatch.Frequency * 9 / 10)) is null,
            "History recovery committed before three causal consensus frames.");
        CellKind[] WithMovingCurrent(int activeBottomY)
        {
            var frame = (CellKind[])lockedOnly.Clone();
            AddT(frame, 6, 0, CellKind.T);
            AddT(frame, 6, activeBottomY, CellKind.T);
            return frame;
        }

        Assert(tracker.Observe(
            WithMovingCurrent(10),
            [],
            0,
            [],
            start + Stopwatch.Frequency) is null,
            "History recovery accepted before active/ghost motion was proved.");
        Assert(tracker.Observe(
            WithMovingCurrent(9),
            [],
            0,
            [],
            start + (Stopwatch.Frequency * 11 / 10)) is null,
            "History recovery accepted with fewer than three coherent frames.");
        var reseeded = tracker.Observe(
            WithMovingCurrent(8),
            [],
            0,
            [],
            start + (Stopwatch.Frequency * 12 / 10));
        Assert(reseeded?.Mode == "history-resync-consensus" &&
               reseeded.PlacementCount == 0 &&
               reseeded.BoardRevision == 1,
            "Alternating divergence did not finish finite history recovery.");
        Assert(reseeded!.PlacementCandidates.Count == 0,
            "History resync consensus exposed placement provenance.");
        Same(lockedOnly, reseeded!.Cells,
            "Alternating divergence reseeded the wrong locked board.");
    }
    internal static void FourDelayedLocksWithFourthClearRecoverFromRawHistory()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var first = Empty();
        AddO(first, 0);
        var second = (CellKind[])first.Clone();
        AddO(second, 2);
        var third = (CellKind[])second.Clone();
        AddO(third, 4);
        var final = Empty();
        for (var x = 0; x < 6; x++)
        {
            Set(final, x, 0, CellKind.O);
        }

        // These samples model the lightweight capture-side ring: the full BGRA
        // frames were dropped while recognition was busy, but their 10x20 evidence
        // still reached Temporal history in causal order.
        tracker.RecordRawHistory(first, frameTimestampTicks: 100);
        tracker.RecordRawHistory(second, frameTimestampTicks: 200);
        tracker.RecordRawHistory(third, frameTimestampTicks: 300);
        tracker.RecordRawHistory(final, frameTimestampTicks: 400);

        var delayed = new[]
        {
            new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, 90),
            new VisualBoundaryEvent(2, VisualBoundaryHint.Lock, 190),
            new VisualBoundaryEvent(3, VisualBoundaryHint.Lock, 290),
            new VisualBoundaryEvent(4, VisualBoundaryHint.Lock, 390),
        };
        var results = new List<TemporalBoardResult>();
        var firstRecovery = tracker.Observe(
            final,
            [],
            0,
            delayed,
            frameTimestampTicks: 450);
        if (firstRecovery is not null)
        {
            results.Add(firstRecovery);
        }

        for (var frame = 0; frame < 6 &&
             (results.Count == 0 || results[^1].BoardRevision < 5); frame++)
        {
            var recovered = tracker.Observe(
                final,
                [],
                0,
                Array.Empty<VisualBoundaryEvent>(),
                frameTimestampTicks: 460 + frame);
            if (recovered is not null)
            {
                results.Add(recovered);
            }
        }

        Assert(results.Count > 0 && results[^1].BoardRevision == 5,
            "Four delayed locks with a fourth-placement clear remained permanently pending.");
        Assert(results.Sum(static result => result.PlacementCount) == 4,
            "Raw-history recovery lost or duplicated a placement boundary.");
        Assert(results.All(static result =>
                result.PlacementCount != 1 ||
                result.GarbageRowsAdded != 0 ||
                result.PlacementCandidates.Count > 0),
            "Raw-history recovery lost an isolated placement's provenance.");
        Same(final, results[^1].Cells,
            "Raw-history recovery produced the wrong post-clear board.");
    }

    internal static void UnrecoverableHistoryTransitionsToResyncConsensus()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var final = Empty();
        for (var x = 0; x < 6; x++)
        {
            Set(final, x, 0, CellKind.O);
        }

        var start = Stopwatch.GetTimestamp();
        var boundaries = new[]
        {
            new VisualBoundaryEvent(1, VisualBoundaryHint.Lock, start + 1),
            new VisualBoundaryEvent(2, VisualBoundaryHint.Lock, start + 2),
            new VisualBoundaryEvent(3, VisualBoundaryHint.Lock, start + 3),
            new VisualBoundaryEvent(4, VisualBoundaryHint.Lock, start + 4),
        };
        var first = tracker.Observe(
            final,
            [],
            0,
            boundaries,
            frameTimestampTicks: start + 10);
        Assert(first is null,
            "An information-poor four-lock final frame was committed immediately.");

        TemporalBoardResult? historyLost = null;
        var historyLostAt = 0L;
        for (var frame = 1; frame <= 4 && historyLost is null; frame++)
        {
            historyLostAt = start + ((Stopwatch.Frequency / 10) * frame);
            var result = tracker.Observe(
                final,
                [],
                0,
                Array.Empty<VisualBoundaryEvent>(),
                frameTimestampTicks: historyLostAt);
            if (result?.Mode == "history-lost")
            {
                historyLost = result;
            }
            else
            {
                Assert(result is null,
                    "Information-poor history emitted an unverified placement.");
            }
        }

        Assert(historyLost?.PlacementCount == 0,
            "Unrecoverable history did not leave the permanent-pending state.");
        Assert(tracker.Observe(
            final,
            [],
            0,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: historyLostAt + 1) is null,
            "History reseed accepted fewer than three chronological frames.");
        var changed = (CellKind[])final.Clone();
        Set(changed, 6, 0, CellKind.L);
        Set(changed, 7, 0, CellKind.L);
        Set(changed, 8, 0, CellKind.L);
        Set(changed, 8, 1, CellKind.L);
        Assert(tracker.Observe(
            changed,
            [],
            0,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: historyLostAt + 2) is null,
            "A,A,B reseeded the obsolete A intersection while B was visible.");
        Assert(tracker.Observe(
            changed,
            [],
            0,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: historyLostAt + 3) is null,
            "Changed history reseed accepted fewer than three B frames.");
        Assert(tracker.Observe(
            changed,
            [],
            0,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: historyLostAt + 4) is null,
            "A static tetromino-shaped B was guessed to be entirely structural.");

        CellKind[] WithMovingCurrent(int activeBottomY)
        {
            var frame = (CellKind[])changed.Clone();
            AddT(frame, 0, 1, CellKind.T);
            AddT(frame, 0, activeBottomY, CellKind.T);
            return frame;
        }

        Assert(tracker.Observe(
            WithMovingCurrent(10), [], 0, [], historyLostAt + 5) is null,
            "Changed history accepted a newly appearing rendered pair in one frame.");
        Assert(tracker.Observe(
            WithMovingCurrent(9), [], 0, [], historyLostAt + 6) is null,
            "Changed history accepted fewer than three coherent pair frames.");
        var reseeded = tracker.Observe(
            WithMovingCurrent(8), [], 0, [], historyLostAt + 7);
        Assert(reseeded?.Mode == "history-resync-consensus" &&
               reseeded.BoardRevision == 1 &&
               reseeded.PlacementCount == 0,
            "Stable visual consensus did not restart lineage after history loss.");
        Same(changed, reseeded!.Cells,
            "History reseed produced an obsolete or unstable board.");
    }
    internal static void MovingActiveAndFloorGhostHistoryResyncs()
    {
        var locked = Empty();
        for (var x = 1; x <= 6; x++)
        {
            Set(locked, x, 0, CellKind.Garbage);
            Set(locked, x, 1, CellKind.Garbage);
        }

        CellKind[] WithMovingO(int x)
        {
            var raw = (CellKind[])locked.Clone();
            Set(raw, x, 12, CellKind.O);
            Set(raw, x + 1, 12, CellKind.O);
            Set(raw, x, 13, CellKind.O);
            Set(raw, x + 1, 13, CellKind.O);
            Set(raw, x, 2, CellKind.O);
            Set(raw, x + 1, 2, CellKind.O);
            Set(raw, x, 3, CellKind.O);
            Set(raw, x + 1, 3, CellKind.O);
            return raw;
        }

        var tracker = new TemporalBoardTracker(
            startsInHistoryRebootstrap: true,
            historyRebootstrapSeed: WithMovingO(1));
        Assert(tracker.Observe(
            WithMovingO(3),
            [],
            0,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 10) is null,
            "History recovery committed before three normalized frames.");
        var recovered = tracker.Observe(
            WithMovingO(5),
            [],
            0,
            Array.Empty<VisualBoundaryEvent>(),
            frameTimestampTicks: 20);
        Assert(recovered?.Mode == "history-resync-consensus",
            "A moving active/ghost pair kept history recovery pending forever.");
        Same(locked, recovered!.Cells,
            "A floor/stack-connected ghost was seeded as locked board data.");

        var lockedO = Empty();
        AddO(lockedO, 4);
        CellKind[] WithSameColourActive(int activeBottomY)
        {
            var raw = (CellKind[])lockedO.Clone();
            AddO(raw, 4, bottomY: 2);
            AddO(raw, 4, activeBottomY);
            return raw;
        }

        var sameColourTracker = new TemporalBoardTracker(
            startsInHistoryRebootstrap: true,
            historyRebootstrapSeed: WithSameColourActive(12));
        Assert(sameColourTracker.Observe(WithSameColourActive(11), [], 0) is null,
            "Same-colour recovery committed before consensus.");
        var sameColourRecovered = sameColourTracker.Observe(
            WithSameColourActive(10),
            [],
            0);
        Assert(sameColourRecovered is not null,
            "Motion-proven same-colour active/ghost recovery did not converge.");
        Same(lockedO, sameColourRecovered!.Cells,
            "The locked same-colour support was removed instead of its nearer ghost.");
        var stacked = Empty();
        AddO(stacked, 4);
        Set(stacked, 4, 2, CellKind.O);
        Set(stacked, 5, 2, CellKind.O);
        Set(stacked, 4, 3, CellKind.O);
        Set(stacked, 5, 3, CellKind.O);
        var stackedTracker = new TemporalBoardTracker(
            startsInHistoryRebootstrap: true,
            historyRebootstrapSeed: stacked);
        Assert(stackedTracker.Observe(stacked, [], 0) is null,
            "Stacked locked pieces committed before consensus.");
        Assert(stackedTracker.Observe(stacked, [], 0) is null,
            "Stable stacked locked pieces were guessed to be active/ghost pixels.");
        Assert(stackedTracker.Observe(stacked, [], 0) is null,
            "Elapsed frames resolved an information-theoretically ambiguous stacked O.");
    }
    internal static void RecoveryBudgetExhaustionFailsClosed()
    {
        var tracker = new TemporalBoardTracker(startsFromKnownEmpty: true);
        var impossible = Empty();
        Set(impossible, 9, 19, CellKind.Garbage);
        var boundaries = new[]
        {
            VisualBoundaryHint.Lock,
            VisualBoundaryHint.Lock,
            VisualBoundaryHint.Lock,
        };

        Assert(tracker.Observe(impossible, [], 0, boundaries) is null,
            "An exhausted sequence search committed a truncated candidate set.");
        TemporalBoardResult? historyLost = null;
        for (var frame = 0; frame < 8 && historyLost is null; frame++)
        {
            var result = tracker.Observe(impossible, [], 0);
            if (result?.Mode == "history-lost")
            {
                historyLost = result;
            }
            else
            {
                Assert(result is null,
                    "Budget exhaustion emitted an unverified board transition.");
            }
        }

        Assert(historyLost is not null,
            "Budget exhaustion repeated forever instead of entering history recovery.");
    }
}
