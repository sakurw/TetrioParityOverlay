using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;

namespace TetrioParity.Tracking.PieceFlow;

/// <summary>Pure hypothesis transitions. Event storage and public consensus are separate concerns.</summary>
internal static class PieceFlowHypothesisReducer
{
    internal static ReplayState Apply(ReplayState state, Entry entry)
    {
        if (entry.Action is { } action)
        {
            var next = new List<Hypothesis>();
            foreach (var item in state.Hypotheses)
            {
                if (action == GameAction.HardDrop)
                    next.Add(Promote(item) with { HoldAvailable = true, LastLockAt = entry.Timestamp });
                else if (!item.HoldAvailable)
                    next.Add(item); // A second HOLD before lock is ignored.
                else if (item.HoldUnknown)
                {
                    next.Add(item with { Current = null, Held = item.Current,
                        HoldUnknown = item.Current is null, HoldAvailable = false });
                    next.Add(Promote(item) with { Held = item.Current,
                        HoldUnknown = item.Current is null, HoldAvailable = false });
                }
                else if (item.Held is { } held)
                    next.Add(item with { Current = held, Held = item.Current,
                        HoldUnknown = item.Current is null, HoldAvailable = false });
                else
                    next.Add(Promote(item) with { Held = item.Current,
                        HoldUnknown = item.Current is null, HoldAvailable = false });
            }
            return state with { Hypotheses = Unique(next) };
        }

        var incoming = entry.Next!;
        var isPreviousImage = state.ObservedNext is not null && incoming.SequenceEqual(state.ObservedNext);
        var exact = new List<Hypothesis>();
        var advanced = new List<Hypothesis>();
        foreach (var item in state.Hypotheses)
        {
            // Do not acknowledge a consumed prefix using the pre-drop image.
            if (isPreviousImage && item.PendingPromotions > 0)
            {
                exact.Add(item);
                continue;
            }
            if (StartsWith(incoming, item.Queue))
            {
                exact.Add(item with { Queue = incoming, PendingPromotions = 0 });
                continue;
            }
            for (var shift = 1; shift <= item.Queue.Length - 2; shift++)
            {
                if (!StartsWith(incoming, item.Queue.AsSpan(shift))) continue;
                advanced.Add(item with { Current = item.Queue[shift - 1], Queue = incoming,
                    PendingPromotions = 0, HoldAvailable = true, LastLockAt = entry.Timestamp });
            }
        }

        // Prefer an explanation by the observed inputs. Otherwise the NEXT
        // overlap proves unlogged locks (e.g. lock delay); later HOLD/Drop
        // callbacks are inserted before this image and replayed, not doubled.
        var supported = exact.Count > 0 ? exact : advanced;
        if (supported.Count == 0)
        {
            // A skipped/changed queue rebases CURRENT, not independently known
            // HOLD. A later valid shift can recover without board movement.
            supported.AddRange(state.Hypotheses.Select(item => item with
                { Current = null, Queue = incoming, PendingPromotions = 0,
                  LastLockAt = state.ObservedNext is null ? item.LastLockAt : entry.Timestamp }));
        }
        return new(Unique(supported), incoming, entry.Timestamp);
    }

    internal static Hypothesis Promote(Hypothesis item) => item with
    {
        Current = item.Queue.Length == 0 ? null : item.Queue[0],
        Queue = item.Queue.Length == 0 ? [] : item.Queue[1..],
        PendingPromotions = item.PendingPromotions + 1,
    };

    internal static bool StartsWith(ReadOnlySpan<CellKind> queue, ReadOnlySpan<CellKind> prefix) =>
        queue.Length >= prefix.Length && queue[..prefix.Length].SequenceEqual(prefix);

    internal static Hypothesis[] Unique(IEnumerable<Hypothesis> source)
    {
        var unique = source.DistinctBy(item =>
            (item.Current, item.Held, item.HoldUnknown, item.HoldAvailable,
                string.Concat(item.Queue), item.PendingPromotions, item.LastLockAt)).ToArray();
        // Branching occurs only for initially unknown HOLD and ambiguous
        // queue alignments. Bound it without choosing a speculative winner.
        if (unique.Length <= 32) return unique;
        var first = unique[0];
        var current = unique.All(item => item.Current == first.Current) ? first.Current : null;
        var holdKnown = unique.All(item => !item.HoldUnknown && item.Held == first.Held);
        return [new(current, holdKnown ? first.Held : null, !holdKnown, false, [], 0,
            unique.Max(item => item.LastLockAt))];
    }

    internal static ReplayState Initial(bool knownEmptyHold) =>
        new([new(null, null, !knownEmptyHold, true, [], 0, long.MinValue)], null, long.MinValue);
}
