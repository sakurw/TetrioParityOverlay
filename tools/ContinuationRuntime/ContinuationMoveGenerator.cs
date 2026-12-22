// D1 runtime: research-rule move generator. Port of tools/EdgeVerify/FastReach.cs (Moves) and
// tools/EdgeVerify/FullBoard.cs (FullBoardMoves, FbKey). The tables are literals (copied from Core
// RotationRules.cs / TetrominoGeometry.cs / SpinRules.cs as of 2026-12-15) so that a later Core fix (D0) cannot
// silently change the moves the m5c2 net was trained with. The I rows L->0 / L->2 are pinned per ContinuationRulesTable.
namespace TetrioParity.ContinuationRuntime;

/// <summary>Which SRS+ I-kick table the generator uses. The net is tied to the table it was trained with.</summary>
public enum ContinuationRulesTable
{
    /// <summary>Core's SrsPlusI as of 2026-12-15 (L->0 and L->2 rows swapped vs TETR.IO). m5c2-seed0 was trained with it.</summary>
    AsTrainedM5c2,
    /// <summary>TETR.IO rows (docs/RULES_CHECK_20261214.md). For nets trained after D0.</summary>
    TetrioCorrected,
}

/// <summary>One child board of a placement. After has hold = 0 and bag = 0 in the key. Kind: 0 no spin, 1 mini, 2 / 3 / 4 full single / double / triple.
/// MaxY: highest row of the placed piece before the clear.</summary>
public readonly record struct ContinuationMove(ContinuationStateKey After, bool IsTSpin, byte Kind = 0, sbyte MaxY = 0);

/// <summary>
/// Research-rule moves of one piece on a full board:
/// spawn (3, 20), SRS+ with 180 rotation, first legal kick wins, all-mini+;
/// non-T: placements that clear a line are dropped; T: only T-spins (mini or full) that clear >= 1 line, cleared
/// rows removed; any placed cell at row index >= 20 is a dead end and is dropped.
/// Order = FastReach BFS queue order, then FullBoardMoves de-duplication by (after rows, kind, maxY) keeping the first.
/// Thread-safe (scratch buffers are thread-static).
/// </summary>
public sealed class ContinuationMoveGenerator
{
    private const int W = 10, H = ContinuationValueConstants.RowCount;
    private const int XOff = 4, YOff = 4, XSpan = 20, YSpan = 50;
    private const int TIndex = ContinuationValueConstants.TIndex;
    private const int Ceiling = ContinuationValueConstants.Ceiling;

    // Spawn shapes (Core TetrominoGeometry.SpawnShapes), order I J L O S T Z.
    private static readonly (int X, int Y)[][] SpawnShapes =
    [
        [(0, 2), (1, 2), (2, 2), (3, 2)],
        [(0, 2), (0, 1), (1, 1), (2, 1)],
        [(2, 2), (0, 1), (1, 1), (2, 1)],
        [(1, 2), (2, 2), (1, 1), (2, 1)],
        [(1, 2), (2, 2), (0, 1), (1, 1)],
        [(1, 2), (0, 1), (1, 1), (2, 1)],
        [(0, 2), (1, 2), (1, 1), (2, 1)],
    ];

    // Kick offsets without the direct test, keyed by (from, to); rotation states 0 = Spawn, 1 = Right, 2 = Reverse, 3 = Left.
    private static readonly Dictionary<(int, int), (int X, int Y)[]> Jlstz = new()
    {
        [(0, 1)] = [(-1, 0), (-1, 1), (0, -2), (-1, -2)],
        [(1, 0)] = [(1, 0), (1, -1), (0, 2), (1, 2)],
        [(1, 2)] = [(1, 0), (1, -1), (0, 2), (1, 2)],
        [(2, 1)] = [(-1, 0), (-1, 1), (0, -2), (-1, -2)],
        [(2, 3)] = [(1, 0), (1, 1), (0, -2), (1, -2)],
        [(3, 2)] = [(-1, 0), (-1, -1), (0, 2), (-1, 2)],
        [(3, 0)] = [(-1, 0), (-1, -1), (0, 2), (-1, 2)],
        [(0, 3)] = [(1, 0), (1, 1), (0, -2), (1, -2)],
        [(0, 2)] = [(0, 1), (1, 1), (-1, 1), (1, 0), (-1, 0)],
        [(1, 3)] = [(1, 0), (1, 2), (1, 1), (0, 2), (0, 1)],
        [(2, 0)] = [(0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0)],
        [(3, 1)] = [(-1, 0), (-1, 2), (-1, 1), (0, 2), (0, 1)],
    };

    /// <summary>Core SrsPlusI rows except L->0 / L->2 (those depend on the table).</summary>
    private static readonly Dictionary<(int, int), (int X, int Y)[]> SrsPlusICommon = new()
    {
        [(0, 1)] = [(1, 0), (-2, 0), (-2, -1), (1, 2)],
        [(1, 0)] = [(-1, 0), (2, 0), (-1, -2), (2, 1)],
        [(1, 2)] = [(-1, 0), (2, 0), (-1, 2), (2, -1)],
        [(2, 1)] = [(-2, 0), (1, 0), (-2, 1), (1, -2)],
        [(2, 3)] = [(2, 0), (-1, 0), (2, 1), (-1, -2)],
        [(0, 3)] = [(-1, 0), (2, 0), (2, -1), (-1, 2)],
        [(0, 2)] = [(0, 1)],
        [(1, 3)] = [(1, 0)],
        [(2, 0)] = [(0, -1)],
        [(3, 1)] = [(-1, 0)],
    };

    // Core 2026-12-15 has the TETR.IO L->0 row under L->2 and vice versa.
    private static readonly (int X, int Y)[] ILeftToReverse = [(1, 0), (-2, 0), (1, -2), (-2, 1)];
    /// <summary>I L->0 (from Left to Spawn) without the direct test, Core 2026-12-15 (as trained).</summary>
    public static readonly IReadOnlyList<(int X, int Y)> ILeftToSpawnAsTrained = [(1, 0), (-2, 0), (1, 2), (-2, -1)];
    /// <summary>I L->2 (from Left to Reverse) without the direct test, Core 2026-12-15 (as trained).</summary>
    public static readonly IReadOnlyList<(int X, int Y)> ILeftToReverseAsTrained = ILeftToReverse;
    /// <summary>TETR.IO I L->0 (docs/RULES_CHECK_20261214.md).</summary>
    public static readonly IReadOnlyList<(int X, int Y)> ILeftToSpawnTetrio = [(1, 0), (-2, 0), (1, -2), (-2, 1)];
    /// <summary>TETR.IO I L->2.</summary>
    public static readonly IReadOnlyList<(int X, int Y)> ILeftToReverseTetrio = [(1, 0), (-2, 0), (1, 2), (-2, -1)];

    // T-spin upgrade: required offset of the 5th test (direct-excluded index 3) per (from, to) (Core TetrioUpgradeRules).
    private static readonly (int X, int Y)?[,] Upgrade = BuildUpgrade();

    private readonly (int X, int Y)[][][] _cells;
    // _kicks[p][from][dir] = (to, offsets incl. direct, direct-excluded index per offset); dir 0 = CW, 1 = CCW, 2 = 180
    private readonly (int To, (int X, int Y)[] Offsets, int[] DirectExcluded)[][][] _kicks;

    [ThreadStatic] private static int[]? _stamp;
    [ThreadStatic] private static int _generation;
    [ThreadStatic] private static byte[]? _spin; // bit0 = reached by rotation, bit1 = upgrade edge
    [ThreadStatic] private static int[]? _queue;
    [ThreadStatic] private static HashSet<MoveKey>? _seen;

    public ContinuationMoveGenerator(ContinuationRulesTable table)
    {
        if (!Enum.IsDefined(table)) throw new ArgumentOutOfRangeException(nameof(table));
        Table = table;
        _cells = new (int, int)[7][][];
        _kicks = new (int, (int, int)[], int[])[7][][];
        for (var p = 0; p < 7; p++)
        {
            _cells[p] = new (int, int)[4][];
            _kicks[p] = new (int, (int, int)[], int[])[4][];
            for (var r = 0; r < 4; r++)
            {
                _cells[p][r] = LocalCells(p, r);
                _kicks[p][r] = new (int, (int, int)[], int[])[3];
                var dirs = new[] { 1, -1, 2 };
                for (var d = 0; d < 3; d++)
                {
                    var to = (r + dirs[d] + 4) % 4;
                    var offsets = KickOffsets(p, r, to, table);
                    var all = new (int, int)[offsets.Count + 1];
                    var excl = new int[offsets.Count + 1];
                    all[0] = (0, 0);
                    excl[0] = -1;
                    for (var i = 0; i < offsets.Count; i++) { all[i + 1] = offsets[i]; excl[i + 1] = i; }
                    _kicks[p][r][d] = (to, all, excl);
                }
            }
        }
    }

    public ContinuationRulesTable Table { get; }

    /// <summary>Compared with the model's RulesId before the first evaluation.</summary>
    public string RulesId => Table == ContinuationRulesTable.AsTrainedM5c2
        ? ContinuationValueConstants.RulesIdAsTrainedM5c2
        : ContinuationValueConstants.RulesIdTetrioCorrected;

    /// <summary>Local cells of piece p (0..6) in rotation r (0..3), Core TetrominoGeometry.GetLocalCells.</summary>
    public static (int X, int Y)[] LocalCells(int p, int r)
    {
        var spawn = SpawnShapes[p];
        if (p == 3 || r == 0) return ((int, int)[])spawn.Clone();
        var result = new (int, int)[spawn.Length];
        for (var i = 0; i < spawn.Length; i++)
        {
            var pt = spawn[i];
            for (var t = 0; t < r; t++) pt = p == 0 ? (pt.Y, 3 - pt.X) : (pt.Y, 2 - pt.X);
            result[i] = pt;
        }
        return result;
    }

    /// <summary>Kick offsets (without the direct test) of piece p from -> to under the given table.</summary>
    public static IReadOnlyList<(int X, int Y)> KickOffsets(int p, int from, int to, ContinuationRulesTable table)
    {
        if (p == 3 || from == to) return [];
        if (p != 0) return Jlstz.TryGetValue((from, to), out var j) ? j : [];
        if (from == 3 && to == 0) return table == ContinuationRulesTable.AsTrainedM5c2 ? ILeftToSpawnAsTrained : ILeftToSpawnTetrio;
        if (from == 3 && to == 2) return table == ContinuationRulesTable.AsTrainedM5c2 ? ILeftToReverseAsTrained : ILeftToReverseTetrio;
        return SrsPlusICommon.TryGetValue((from, to), out var i) ? i : [];
    }

    /// <summary>T-spin upgrade offset for (from, to) or null.</summary>
    public static (int X, int Y)? UpgradeOffset(int from, int to) => Upgrade[from, to];

    private static (int X, int Y)?[,] BuildUpgrade()
    {
        var u = new (int, int)?[4, 4];
        u[0, 1] = (-1, -2); u[1, 0] = (1, 2); u[1, 2] = (1, 2); u[2, 1] = (-1, -2);
        u[2, 3] = (1, -2); u[3, 2] = (-1, 2); u[3, 0] = (-1, 2); u[0, 3] = (1, -2);
        u[0, 2] = (1, 0); u[1, 3] = (0, 2); u[2, 0] = (-1, 0); u[3, 1] = (0, 2);
        return u;
    }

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

    private readonly record struct MoveKey(ContinuationStateKey Rows, byte Kind, sbyte MaxY);

    /// <summary>rows: 40 rows, row y bit x, y = 0 bottom, rows 20..39 empty. piece 0..6. Appends to destination (not cleared).</summary>
    public void Generate(ushort[] rows, int piece, List<ContinuationMove> destination)
    {
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(destination);
        if (rows.Length != H) throw new ArgumentException($"rows must have {H} entries", nameof(rows));
        if ((uint)piece >= 7) throw new ArgumentOutOfRangeException(nameof(piece));
        if (!RowsAbove20Empty(rows)) throw new ArgumentException("rows 20..39 must be empty (a cell above the ceiling is a dead end)", nameof(rows));
        _stamp ??= new int[4 * XSpan * YSpan];
        _spin ??= new byte[4 * XSpan * YSpan];
        _queue ??= new int[4 * XSpan * YSpan];
        var seen = _seen ??= new HashSet<MoveKey>();
        seen.Clear();
        var gen = ++_generation;
        var stamp = _stamp; var spin = _spin; var queue = _queue;
        var p = piece;
        var cells = _cells[p];
        var kicks = _kicks;
        const int sx = 3, sy = 20;
        if (!Legal(rows, cells[0], sx, sy)) return;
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

        Span<ushort> after = stackalloc ushort[H];
        Span<ushort> kept = stackalloc ushort[H];
        for (var q = 0; q < tail; q++)
        {
            var i = queue[q];
            var y = i % YSpan - YOff;
            var x = i / YSpan % XSpan - XOff;
            var r = i / (YSpan * XSpan);
            if (Legal(rows, cells[r], x, y - 1)) continue; // not grounded
            rows.CopyTo(after);
            var maxY = 0;
            foreach (var (dx, dy) in cells[r])
            {
                after[y + dy] |= (ushort)(1 << (x + dx));
                maxY = Math.Max(maxY, y + dy);
            }
            var full = 0;
            for (var row = 0; row < H; row++) if (after[row] == 0x3FF) full++;
            byte kind = 0;
            var result = after;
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
                kept.Clear();
                var k = 0;
                for (var row = 0; row < H; row++) if (after[row] != 0x3FF) kept[k++] = after[row];
                result = kept;
            }
            // FullBoardMoves: dead end above the ceiling, de-duplication by (after rows, kind, maxY).
            // A child below the ceiling has no cell at row >= 20 (the input key has none either), so the
            // 20-row key is equivalent to EdgeVerify's 40-row comparison.
            if (maxY >= Ceiling) continue;
            var key = ContinuationStateKey.Make(result, 0, 0);
            if (seen.Add(new MoveKey(key, kind, (sbyte)maxY))) destination.Add(new ContinuationMove(key, kind != 0, kind, (sbyte)maxY));
        }

        void Visit(int r, int x, int y)
        {
            if (!Legal(rows, cells[r], x, y)) return;
            var i = Index(r, x, y);
            if (stamp[i] == gen) return;
            stamp[i] = gen; spin[i] = 0; queue[tail++] = i;
        }
    }

    private static bool RowsAbove20Empty(ReadOnlySpan<ushort> rows)
    {
        for (var y = Ceiling; y < rows.Length; y++) if (rows[y] != 0) return false;
        return true;
    }
}
