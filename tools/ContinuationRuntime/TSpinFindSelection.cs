namespace TetrioParity.ContinuationRuntime;

/// <summary>From everything a core has told to the few ways the present view shows, in the present order (ContinuationRouteFinder.Select). A later view sorts the store itself.</summary>
public static class TSpinFindSelection
{
    private const int Scored = 32; // of one length and rank

    /// <summary>search: only orders ways that are equal otherwise, null = by lines. Every way still has to be checked by the rules of the app before it is shown.</summary>
    public static IReadOnlyList<ContinuationRoute> Shown(TSpinFindStore store, ContinuationRootRequest request, ContinuationQueueRootSearch? search, int minimumLines, CancellationToken token)
    {
        var groups = new Dictionary<(int Placements, int Rank), List<TSpinFind>>();
        foreach (var f in store.ToArray())
        {
            if (f.Lines < minimumLines) continue;
            var key = ((int)f.Placements, ContinuationRoute.Rank(f.Kind > 1, f.Lines));
            if (!groups.TryGetValue(key, out var list)) groups[key] = list = [];
            list.Add(f);
        }
        if (groups.Count == 0) return [];
        // the best groups are enough for three ways: first, a sooner one, others by the same order; the order within a group does not depend on the thread that was first
        var chosen = groups.OrderBy(g => g.Key, Comparer<(int Placements, int Rank)>.Create((a, b) => ContinuationRoute.Compare(a.Placements, a.Rank, b.Placements, b.Rank)))
            .Take(3).Append(groups.MinBy(g => g.Key.Placements)).DistinctBy(g => g.Key)
            .SelectMany(g => g.Value.OrderByDescending(f => f.Lines).ThenBy(f => System.Numerics.BitOperations.PopCount((uint)f.Facts)).ThenBy(f => f.Way.Low).ThenBy(f => f.Way.High).Take(Scored)).ToList();
        var played = chosen.Select(f => (Find: f, After: TSpinWays.Play(store.Root, f.Way, f.Placements))).Where(p => p.After is not null).ToList();
        var scores = search?.RouteScores(request, played.Select(p => (ContinuationStateKey.Make(p.After!.Rows, 0, 0), (int)p.After.Hold, Drawn(store.Root, p.Find))).ToList(), token);
        return ContinuationRouteFinder.Select(played.Select((p, i) => new ContinuationRouteEnd(p.Find.Placements, p.Find.Kind > 1 ? p.Find.Lines + 1 : 1, p.Find.Lines, (p.Find.Facts & TSpinFacts.SetupClear) != 0 ? 1 : 0,
            scores?[i] ?? 0, () => Route(store.Root, p.Find))).ToList());
    }

    /// <summary>Pieces drawn up to the T-spin: one more than placed when one went into an empty HOLD.</summary>
    private static int Drawn(TSpinRoot root, TSpinFind f) => f.Placements + (root.HoldKnown && root.Hold == 7 && (f.Facts & TSpinFacts.Hold) != 0 ? 1 : 0);

    /// <summary>Null when a step does not fit the board (never, for a right core).</summary>
    public static ContinuationRoute? Route(TSpinRoot root, TSpinFind f)
    {
        var steps = new List<ContinuationRouteStep>();
        var (rows, clears) = (root.Rows, 0);
        for (var i = 0; i < f.Placements; i++)
        {
            var (piece, rotation, x, y, usesHold, _) = f.Way[i];
            if (TSpinWays.Play(root, f.Way, i + 1) is not { } after) return null;
            static int Cells(ushort[] rows) => rows.Sum(r => System.Numerics.BitOperations.PopCount(r));
            var lines = (Cells(rows) + 4 - Cells(after.Rows)) / 10;
            if (lines > 0 && i < f.Placements - 1) clears++;
            steps.Add(new(piece, rotation, x, y, usesHold, ContinuationMoveGenerator.LocalCells(piece, rotation).Select(c => (c.X + x, c.Y + y)).ToArray()) { Lines = lines });
            rows = after.Rows;
        }
        return steps[^1].Lines == f.Lines ? new(steps, (byte)(f.Kind > 1 ? f.Lines + 1 : 1), f.Lines, Drawn(root, f)) { OrdinaryClears = clears } : null;
    }
}
