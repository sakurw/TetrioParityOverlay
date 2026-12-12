// Feasibility probe for exhaustive state enumeration (research doc §9, "全列挙").
// State = full width, adjacent surface differences clipped to [-2, 2] plus a 1-row roof mask
// (cell directly under a column's surface cell is empty). Representative board: lowest column
// on the floor, everything under the surface filled except roof cells.
// Transition = one piece (Core spawn BFS, SRS+). Non-T locks that clear a line are forbidden;
// T locks are allowed only as T-spins (Mini/Full) clearing >= 1 line. Height is not part of the
// state here (only shape), so counts are shape-state counts.
using System.Collections.Concurrent;
using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;

internal static class StateEnumeration
{
    private const int Clip = 2;
    private static readonly CellKind[] Pieces =
        [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.T, CellKind.Z];

    public static void Run(int maxDepth, int frontierCap, int threads)
    {
        var movement = MovementRuleProfile.TetrioSrsPlus;
        var spin = SpinRuleProfile.TetrioAllMiniPlus;
        var seen = new ConcurrentDictionary<long, byte>();
        var start = Encode(new int[10], 0);
        seen[start] = 0;
        var frontier = new List<long> { start };
        var clock = Stopwatch.StartNew();
        long transitions = 0, tspins = 0, clearRejected = 0, tRejected = 0, enumerations = 0;
        for (var depth = 1; depth <= maxDepth && frontier.Count > 0; depth++)
        {
            var expanded = frontier.Count;
            var next = new ConcurrentBag<long>();
            var levelClock = Stopwatch.StartNew();
            Parallel.ForEach(frontier, new ParallelOptions { MaxDegreeOfParallelism = threads },
                () => (Enumerator: new ReachableLockEnumerator(reuseLocalGeometry: true), Evaluator: new TSpinRuleEvaluator()),
                (key, _, local) =>
                {
                    var rows = Representative(key);
                    var board = ToSnapshot(rows);
                    foreach (var piece in Pieces)
                    {
                        Interlocked.Increment(ref enumerations);
                        foreach (var lockPose in local.Enumerator.Enumerate(board, piece, movement).Locks)
                        {
                            var after = (ushort[])rows.Clone();
                            foreach (var cell in lockPose.Pose.Cells) after[cell.Y] |= (ushort)(1 << cell.X);
                            var full = after.Count(row => row == 0x3FF);
                            if (piece != CellKind.T)
                            {
                                if (full > 0) { Interlocked.Increment(ref clearRejected); continue; }
                            }
                            else
                            {
                                var isSpin = full > 0 && lockPose.CanEndWithRotation && lockPose.RotationEndEdges.Any(edge =>
                                    local.Evaluator.Evaluate(new TSpinEvaluationRequest(board, lockPose.Pose, true, spin, edge.KickEvidence))
                                        is { IsRuleSupported: true, IsSpin: true });
                                if (!isSpin) { Interlocked.Increment(ref tRejected); continue; }
                                Interlocked.Increment(ref tspins);
                                after = after.Where(row => row != 0x3FF).Concat(Enumerable.Repeat((ushort)0, full)).ToArray();
                            }
                            Interlocked.Increment(ref transitions);
                            var nextKey = Abstract(after);
                            if (seen.TryAdd(nextKey, (byte)depth)) next.Add(nextKey);
                        }
                    }
                    return local;
                }, _ => { });
            frontier = next.ToList();
            Console.WriteLine($"depth={depth} new={frontier.Count} total={seen.Count} transitions={transitions} tspins={tspins} " +
                $"clearRejected={clearRejected} tRejected={tRejected} enumerations={enumerations} " +
                $"levelSec={levelClock.Elapsed.TotalSeconds:F1} usPerStatePerThread={levelClock.Elapsed.TotalMicroseconds * threads / expanded:F0}");
            if (frontier.Count > frontierCap)
            {
                Console.WriteLine($"frontier {frontier.Count} exceeds cap {frontierCap}; stopping");
                break;
            }
        }
        Console.WriteLine($"done total={seen.Count} elapsed={clock.Elapsed.TotalSeconds:F0}s");
    }

    private static long Encode(int[] heights, int roof)
    {
        long index = 0;
        for (var x = 8; x >= 0; x--) index = index * 5 + Math.Clamp(heights[x + 1] - heights[x], -Clip, Clip) + Clip;
        return index << 10 | (uint)roof;
    }

    private static long Abstract(ushort[] rows)
    {
        var heights = new int[10];
        for (var x = 0; x < 10; x++)
            for (var y = rows.Length - 1; y >= 0; y--)
                if ((rows[y] >> x & 1) != 0) { heights[x] = y + 1; break; }
        var roof = 0;
        for (var x = 0; x < 10; x++)
            if (heights[x] >= 2 && (rows[heights[x] - 2] >> x & 1) == 0) roof |= 1 << x;
        return Encode(heights, roof);
    }

    private static ushort[] Representative(long key)
    {
        var roof = (int)(key & 0x3FF);
        var index = key >> 10;
        var heights = new int[10];
        for (var x = 0; x < 9; x++)
        {
            heights[x + 1] = heights[x] + (int)(index % 5) - Clip;
            index /= 5;
        }
        var min = heights.Min();
        var rows = new ushort[40];
        for (var x = 0; x < 10; x++)
        {
            heights[x] -= min;
            for (var y = 0; y < heights[x]; y++)
                if (!((roof >> x & 1) != 0 && y == heights[x] - 2)) rows[y] |= (ushort)(1 << x);
        }
        return rows;
    }

    private static BoardSnapshot ToSnapshot(ushort[] rows)
    {
        var board = new BoardSnapshot();
        for (var y = 0; y < rows.Length; y++)
            for (var x = 0; x < 10; x++)
                if ((rows[y] >> x & 1) != 0) board = board.WithCell(x, y, CellKind.Garbage);
        return board;
    }
}
