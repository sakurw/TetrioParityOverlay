// Bitboard spawn-to-lock BFS with the same semantics as Core ReachableLockEnumerator
// (moves: left, right, soft drop by one, CW, CCW, 180; first legal SRS+ test wins; locks are
// grounded visited poses) and Core TSpinRuleEvaluator for all-mini+ (three corners after a
// rotation, front corners decide Full/Mini, the qualified 5th-test kick upgrades Mini to Full,
// immobile T after a rotation is Mini). Tables are read from Core so they cannot drift.
// Equivalence with Core is checked by `EdgeVerify fast-check`.
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;

internal static class FastReach
{
    private const int W = 10, H = 40;
    private const int XOff = 4, YOff = 4, XSpan = 20, YSpan = 50;
    private static readonly CellKind[] Pieces =
        [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.T, CellKind.Z];
    public const int TIndex = 5;

    // Cells[p][r] = 4 local (dx, dy)
    private static readonly (int X, int Y)[][][] Cells;
    // Kicks[p][from][dir] = (to, offsets, upgradeAttemptMask): dir 0 = CW, 1 = CCW, 2 = 180
    private static readonly (int To, (int X, int Y)[] Offsets, int[] DirectExcluded)[][][] Kicks;
    // Upgrade[from, to] = required offset of the 5th test (direct-excluded index 3), or null
    private static readonly (int X, int Y)?[,] Upgrade = new (int, int)?[4, 4];

    static FastReach()
    {
        Cells = new (int, int)[7][][];
        Kicks = new (int, (int, int)[], int[])[7][][];
        var provider = new SrsKickProvider(SrsKickVariant.SrsPlus);
        for (var p = 0; p < 7; p++)
        {
            Cells[p] = new (int, int)[4][];
            Kicks[p] = new (int, (int, int)[], int[])[4][];
            for (var r = 0; r < 4; r++)
            {
                Cells[p][r] = TetrominoGeometry.GetLocalCells(Pieces[p], (RotationState)r).Select(c => (c.X, c.Y)).ToArray();
                Kicks[p][r] = new (int, (int, int)[], int[])[3];
                var dirs = new[] { 1, -1, 2 };
                for (var d = 0; d < 3; d++)
                {
                    var to = (r + dirs[d] + 4) % 4;
                    var attempts = provider.GetKickAttempts(Pieces[p], (RotationState)r, (RotationState)to);
                    Kicks[p][r][d] = (to, attempts.Select(a => (a.Offset.X, a.Offset.Y)).ToArray(),
                        attempts.Select(a => a.DirectExcludedIndex ?? -1).ToArray());
                }
            }
        }
        KicksCore = Kicks;
        KicksLegacy = BuildIKickLegacy(Kicks);
        IKickLegacy = Environment.GetEnvironmentVariable("EDGEVERIFY_IKICK_LEGACY") == "1";
        if (IKickLegacy && Environment.GetEnvironmentVariable("EDGEVERIFY_IKICK_FIX") == "1")
            throw new InvalidOperationException("EDGEVERIFY_IKICK_FIX=1 and EDGEVERIFY_IKICK_LEGACY=1 contradict each other");
        foreach (var rule in SpinRuleProfile.TetrioAllMiniPlus.UpgradeRules)
            if (rule.MovementProfileId == SrsKickProvider.TetrioSrsPlusProfileId && rule.DirectExcludedKickIndex == 3)
                Upgrade[(int)rule.Transition.From, (int)rule.Transition.To] = (rule.RequiredOffset.X, rule.RequiredOffset.Y);
    }

    // I-kick tables (docs/RULES_CHECK_20261214.md). Until 2026-12-22 Core's SrsPlusI had the L->0 and L->2 rows
    // swapped vs TETR.IO; Core is corrected now, so the default here = Core = TETR.IO. Results made before the fix
    // used the swapped rows: EDGEVERIFY_IKICK_LEGACY=1 (read once at startup) or IKickLegacy = true reproduces them.
    // EDGEVERIFY_IKICK_FIX=1 (the old switch for the corrected table) is accepted and changes nothing: it must not
    // swap the corrected rows back. A thread can force one table with ThreadTable (0 = follow IKickLegacy,
    // 1 = legacy = the "Core table" of IKickImpact.cs, 2 = corrected), so one process can compare both.
    private static readonly (int To, (int X, int Y)[] Offsets, int[] DirectExcluded)[][][] KicksCore;
    private static readonly (int To, (int X, int Y)[] Offsets, int[] DirectExcluded)[][][] KicksLegacy;
    public static bool IKickLegacy;
    [ThreadStatic] public static int ThreadTable;

    private static (int To, (int X, int Y)[] Offsets, int[] DirectExcluded)[][][] Table =>
        ThreadTable == 1 || (ThreadTable == 0 && IKickLegacy) ? KicksLegacy : KicksCore;

    private static (int, (int, int)[], int[])[][][] BuildIKickLegacy((int To, (int X, int Y)[] Offsets, int[] DirectExcluded)[][][] core)
    {
        // piece 0 = I, from 3 = Left; dir 0 = CW (L->0), dir 1 = CCW (L->2)
        var toSpawn = core[0][3][0];
        var toReverse = core[0][3][1];
        if (toSpawn.To != 0 || toReverse.To != 2 || !toSpawn.DirectExcluded.SequenceEqual(toReverse.DirectExcluded))
            throw new InvalidOperationException("unexpected I kick layout");
        // TETR.IO rows (y up): L->0 (1,0)(-2,0)(1,-2)(-2,1), L->2 (1,0)(-2,0)(1,2)(-2,-1)
        (int, int)[] l0 = [(0, 0), (1, 0), (-2, 0), (1, -2), (-2, 1)], l2 = [(0, 0), (1, 0), (-2, 0), (1, 2), (-2, -1)];
        if (!toSpawn.Offsets.SequenceEqual(l0) || !toReverse.Offsets.SequenceEqual(l2))
            throw new InvalidOperationException("Core's I kick rows do not match the TETR.IO rows (Core table changed?)");
        var copy = core.Select(pr => pr.Select(rr => rr.ToArray()).ToArray()).ToArray();
        copy[0][3][0] = (0, l2, toSpawn.DirectExcluded);
        copy[0][3][1] = (2, l0, toReverse.DirectExcluded);
        return copy;
    }

    [ThreadStatic] private static int[]? _stamp;
    [ThreadStatic] private static int _generation;
    [ThreadStatic] private static byte[]? _spin; // bit0 = reached by rotation, bit1 = upgrade edge
    [ThreadStatic] private static int[]? _queue;

    private static int Index(int r, int x, int y) => (r * XSpan + x + XOff) * YSpan + y + YOff;

    private static bool Legal(ushort[] rows, (int X, int Y)[] cells, int x, int y)
    {
        foreach (var (dx, dy) in cells)
        {
            var cx = x + dx;
            var cy = y + dy;
            if ((uint)cx >= W || (uint)cy >= H || (rows[cy] >> cx & 1) != 0) return false;
        }
        return true;
    }

    private static bool Occupied(ushort[] rows, int x, int y) =>
        (uint)x >= W || (uint)y >= H || (rows[y] >> x & 1) != 0;

    /// <summary>All grounded reachable poses (no line-clear filtering) with the raw spin class:
    /// 0 = no spin (or non-T), 1 = mini, 2 = full. Used to check whether reachability and spin
    /// classification depend on cells a state does not know.</summary>
    public static List<(int R, int X, int Y, int Spin)> Placements(ushort[] rows, int p)
    {
        var list = new List<(int, int, int, int)>();
        _stamp ??= new int[4 * XSpan * YSpan];
        _spin ??= new byte[4 * XSpan * YSpan];
        _queue ??= new int[4 * XSpan * YSpan];
        var gen = ++_generation;
        var stamp = _stamp; var spin = _spin; var queue = _queue;
        var cells = Cells[p];
        var kicks = Table;
        const int sx = 3, sy = 20;
        if (!Legal(rows, cells[0], sx, sy)) return list;
        var head = 0; var tail = 0;
        var start = Index(0, sx, sy);
        stamp[start] = gen; spin[start] = 0; queue[tail++] = start;
        var isT = p == TIndex;
        void Visit(int r, int x, int y)
        {
            if (!Legal(rows, cells[r], x, y)) return;
            var i = Index(r, x, y);
            if (stamp[i] == gen) return;
            stamp[i] = gen; spin[i] = 0; queue[tail++] = i;
        }
        while (head < tail)
        {
            var cur = queue[head++];
            var y = cur % YSpan - YOff;
            var x = cur / YSpan % XSpan - XOff;
            var r = cur / (YSpan * XSpan);
            Visit(r, x - 1, y); Visit(r, x + 1, y); Visit(r, x, y - 1);
            for (var d = 0; d < 3; d++)
            {
                var (to, offsets, excluded) = kicks[p][r][d];
                for (var a = 0; a < offsets.Length; a++)
                {
                    var tx = x + offsets[a].X;
                    var ty = y + offsets[a].Y;
                    if (!Legal(rows, cells[to], tx, ty)) continue;
                    var ti = Index(to, tx, ty);
                    if (stamp[ti] != gen) { stamp[ti] = gen; spin[ti] = 0; queue[tail++] = ti; }
                    if (isT)
                    {
                        spin[ti] |= 1;
                        if (excluded[a] == 3 && Upgrade[r, to] is { } u && u == offsets[a]) spin[ti] |= 2;
                    }
                    break;
                }
            }
        }
        for (var q = 0; q < tail; q++)
        {
            var i = queue[q];
            var y = i % YSpan - YOff;
            var x = i / YSpan % XSpan - XOff;
            var r = i / (YSpan * XSpan);
            if (Legal(rows, cells[r], x, y - 1)) continue;
            var cls = 0;
            if (isT && (spin[i] & 1) != 0)
            {
                var px = x + 1; var py = y + 1;
                var corners = (Occupied(rows, px - 1, py + 1) ? 1 : 0) + (Occupied(rows, px + 1, py + 1) ? 1 : 0)
                    + (Occupied(rows, px - 1, py - 1) ? 1 : 0) + (Occupied(rows, px + 1, py - 1) ? 1 : 0);
                bool f1, f2;
                switch (r)
                {
                    case 0: f1 = Occupied(rows, px - 1, py + 1); f2 = Occupied(rows, px + 1, py + 1); break;
                    case 1: f1 = Occupied(rows, px + 1, py + 1); f2 = Occupied(rows, px + 1, py - 1); break;
                    case 2: f1 = Occupied(rows, px - 1, py - 1); f2 = Occupied(rows, px + 1, py - 1); break;
                    default: f1 = Occupied(rows, px - 1, py + 1); f2 = Occupied(rows, px - 1, py - 1); break;
                }
                if (corners >= 3) cls = (f1 && f2) || (spin[i] & 2) != 0 ? 2 : 1;
                else if (!Legal(rows, cells[r], x - 1, y) && !Legal(rows, cells[r], x + 1, y) && !Legal(rows, cells[r], x, y + 1)) cls = 1;
            }
            list.Add((r, x, y, cls));
        }
        return list;
    }

    public static IEnumerable<(int X, int Y)> PoseCells(int p, int r, int x, int y) =>
        Cells[p][r].Select(c => (x + c.X, y + c.Y));

    /// <summary>Same output contract as Pilot.Moves.</summary>
    public static IEnumerable<Pilot.Move> Moves(ushort[] rows, int p)
    {
        _stamp ??= new int[4 * XSpan * YSpan];
        _spin ??= new byte[4 * XSpan * YSpan];
        _queue ??= new int[4 * XSpan * YSpan];
        var gen = ++_generation;
        var stamp = _stamp; var spin = _spin; var queue = _queue;
        var cells = Cells[p];
        var kicks = Table;
        const int sx = 3, sy = 20;
        if (!Legal(rows, cells[0], sx, sy)) yield break;
        var head = 0; var tail = 0;
        var start = Index(0, sx, sy);
        stamp[start] = gen; spin[start] = 0; queue[tail++] = start;
        var isT = p == TIndex;
        while (head < tail)
        {
            var cur = queue[head++];
            var y = cur % YSpan - YOff;
            var x = cur / YSpan % XSpan - XOff;
            var r = cur / (YSpan * XSpan);
            // translations
            Visit(r, x - 1, y); Visit(r, x + 1, y); Visit(r, x, y - 1);
            // rotations: first legal test wins
            for (var d = 0; d < 3; d++)
            {
                var (to, offsets, excluded) = kicks[p][r][d];
                for (var a = 0; a < offsets.Length; a++)
                {
                    var tx = x + offsets[a].X;
                    var ty = y + offsets[a].Y;
                    if (!Legal(rows, cells[to], tx, ty)) continue;
                    var ti = Index(to, tx, ty);
                    if (stamp[ti] != gen) { stamp[ti] = gen; spin[ti] = 0; queue[tail++] = ti; }
                    if (isT)
                    {
                        spin[ti] |= 1;
                        if (excluded[a] == 3 && Upgrade[r, to] is { } u && u == offsets[a]) spin[ti] |= 2;
                    }
                    break;
                }
            }
        }

        for (var q = 0; q < tail; q++)
        {
            var i = queue[q];
            var y = i % YSpan - YOff;
            var x = i / YSpan % XSpan - XOff;
            var r = i / (YSpan * XSpan);
            if (Legal(rows, cells[r], x, y - 1)) continue; // not grounded
            var after = (ushort[])rows.Clone();
            var maxY = 0;
            foreach (var (dx, dy) in cells[r])
            {
                after[y + dy] |= (ushort)(1 << (x + dx));
                maxY = Math.Max(maxY, y + dy);
            }
            var full = 0;
            for (var row = 0; row < H; row++) if (after[row] == 0x3FF) full++;
            byte kind = 0;
            if (!isT)
            {
                if (full > 0) continue;
            }
            else
            {
                if (full == 0 || (spin[i] & 1) == 0) continue;
                // pivot = origin + (1, 1)
                var px = x + 1; var py = y + 1;
                var corners = (Occupied(rows, px - 1, py + 1) ? 1 : 0) + (Occupied(rows, px + 1, py + 1) ? 1 : 0)
                    + (Occupied(rows, px - 1, py - 1) ? 1 : 0) + (Occupied(rows, px + 1, py - 1) ? 1 : 0);
                bool f1, f2;
                switch (r)
                {
                    case 0: f1 = Occupied(rows, px - 1, py + 1); f2 = Occupied(rows, px + 1, py + 1); break;
                    case 1: f1 = Occupied(rows, px + 1, py + 1); f2 = Occupied(rows, px + 1, py - 1); break;
                    case 2: f1 = Occupied(rows, px - 1, py - 1); f2 = Occupied(rows, px + 1, py - 1); break;
                    default: f1 = Occupied(rows, px - 1, py + 1); f2 = Occupied(rows, px - 1, py - 1); break;
                }
                bool isSpin, full2;
                if (corners >= 3)
                {
                    isSpin = true;
                    full2 = (f1 && f2) || (spin[i] & 2) != 0;
                }
                else
                {
                    var immobile = !Legal(rows, cells[r], x - 1, y) && !Legal(rows, cells[r], x + 1, y)
                        && !Legal(rows, cells[r], x, y + 1);
                    isSpin = immobile;
                    full2 = false;
                }
                if (!isSpin) continue;
                kind = full2 ? (byte)(1 + Math.Min(full, 3)) : (byte)1;
                var kept = new ushort[H];
                var k = 0;
                for (var row = 0; row < H; row++) if (after[row] != 0x3FF) kept[k++] = after[row];
                after = kept;
            }
            yield return new Pilot.Move(after, maxY, kind);
        }

        void Visit(int r, int x, int y)
        {
            if (!Legal(rows, cells[r], x, y)) return;
            var i = Index(r, x, y);
            if (stamp[i] == gen) return;
            stamp[i] = gen; spin[i] = 0; queue[tail++] = i;
        }
    }
}
