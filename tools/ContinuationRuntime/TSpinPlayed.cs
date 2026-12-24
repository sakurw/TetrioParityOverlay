namespace TetrioParity.ContinuationRuntime;

/// <summary>What the player did with a position, for the log: whether it was in the list, and where.</summary>
public enum TSpinPlayedAs
{
    /// <summary>The board changed in another way: garbage, several placements read at once, a new game.</summary>
    Unknown,
    /// <summary>A placement that no way begins with (of the ways found until then).</summary>
    Other,
    /// <summary>The first placement of a way, or the T-spin itself.</summary>
    Way,
}

/// <summary>
/// Rank: 1 = the first row of the whole list without minis, in the present order; 0 = in no row (then the first placement of a mini only, or Other). Rows: of that list. Placements,
/// Lines: of the best way that begins so (Mini: it is one). Spin: the placement was the T-spin itself.
/// </summary>
public readonly record struct TSpinPlayed(TSpinPlayedAs As, int Rank, int Rows, int Placements, int Lines, bool Mini, bool Spin, int CompleteTo, int Found)
{
    /// <summary>row, compare: identity and order of the rows of the list (the store does not know them). For a side thread: it looks at every find.</summary>
    public static TSpinPlayed Judge(TSpinFindStore store, TSpinRoot now, Func<TSpinFind, ulong> row, Comparison<TSpinFind> compare)
    {
        var (complete, finds, fits, doubtful) = (store.CompleteTo, store.ToArray(), new Dictionary<ulong, bool>(), false);
        var rows = new Dictionary<ulong, TSpinFind>();
        TSpinFind? best = null, bestMini = null, spin = null;
        foreach (var f in finds)
        {
            if (f.Kind > 1)
            {
                var key = row(f);
                if (!rows.TryGetValue(key, out var old) || compare(f, old) < 0) rows[key] = f;
            }
            var first = f.Way.Low & 0xFFFF;
            if (!fits.TryGetValue(first, out var fit))
            {
                var board = TSpinWays.Play(store.Root, f.Way, 1) is { } after && after.Rows.AsSpan().SequenceEqual(now.Rows) ? after : null;
                fits[first] = fit = board is not null && TSpinWays.Same(board, now);
                doubtful |= board is not null && !fit; // the board of a way, but the pieces are not known well enough (HOLD was lost from sight)
            }
            if (!fit) continue;
            if (f.Placements == 1 && (spin is not { } s || compare(f, s) < 0)) spin = f;
            if (f.Kind > 1) { if (best is not { } b || compare(f, b) < 0) best = f; }
            else if (bestMini is not { } m || compare(f, m) < 0) bestMini = f;
        }
        if ((best ?? bestMini) is { } way)
            return new(TSpinPlayedAs.Way, best is { } b ? 1 + rows.Values.Count(r => compare(r, b) < 0) : 0, rows.Count, way.Placements, way.Lines, way.Kind == 1, spin is not null, complete, finds.Length);
        return new(!doubtful && IsPlacement(store.Root, now) ? TSpinPlayedAs.Other : TSpinPlayedAs.Unknown, 0, rows.Count, 0, 0, false, false, complete, finds.Length);
    }

    /// <summary>Can one placement of the visible pieces make this board?</summary>
    private static bool IsPlacement(TSpinRoot root, TSpinRoot now)
    {
        const int empty = 7;
        var pieces = new HashSet<int> { root.Current };
        if (root.HoldKnown && !root.HoldUsed) pieces.Add(root.Hold != empty ? root.Hold : root.Next.Length > 0 ? root.Next[0] : root.Current);
        var after = ContinuationStateKey.Make(now.Rows, 0, 0);
        return pieces.Where(p => p < empty).Any(p => ContinuationRoutePoses.All(root.Rows, p).Any(q => q.After == after));
    }
}
