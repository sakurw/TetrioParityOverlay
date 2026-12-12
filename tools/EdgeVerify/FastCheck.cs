// Equivalence and speed check: FastReach vs Core (ReachableLockEnumerator + TSpinRuleEvaluator)
// on pilot representative boards and on real replay boards.
using System.Diagnostics;
using System.Text.Json.Nodes;
using TetrioParity.Core.Gameplay;

internal static class FastCheck
{
    public static void Run(string transPath, string boardsPath, int samples)
    {
        var boards = new List<ushort[]>();
        var rng = new Random(5);
        // replay boards (concrete, with holes and garbage)
        foreach (var line in File.ReadLines(boardsPath))
        {
            if (rng.Next(6) != 0) continue;
            var item = JsonNode.Parse(line)!;
            boards.Add(item["rows"]!.AsArray().Select(v => (ushort)v!.GetValue<int>()).Concat(Enumerable.Repeat((ushort)0, 40)).Take(40).ToArray());
            if (boards.Count >= samples) break;
        }
        // pilot representatives
        using (var reader = new BinaryReader(File.OpenRead(transPath)))
        {
            var count = reader.ReadInt32();
            var keys = new long[count];
            for (var i = 0; i < count; i++) keys[i] = reader.ReadInt64();
            for (var i = 0; i < samples; i++) boards.Add(Pilot.Representative(keys[rng.Next(count)], out _));
        }
        var enumerator = new ReachableLockEnumerator(reuseLocalGeometry: true, captureNonTRotationEndEdges: false, preallocateCollections: true);
        var evaluator = new TSpinRuleEvaluator();
        int same = 0, differ = 0;
        long coreMoves = 0, fastMoves = 0;
        var coreClock = new Stopwatch(); var fastClock = new Stopwatch();
        foreach (var rows in boards)
        {
            coreClock.Start();
            var board = Pilot.Snapshot(rows);
            var core = new List<string>[7];
            for (var p = 0; p < 7; p++)
                core[p] = Pilot.CoreMoves(rows, board, p, enumerator, evaluator).Select(Key).ToList();
            coreClock.Stop();
            fastClock.Start();
            var fast = new List<string>[7];
            for (var p = 0; p < 7; p++) fast[p] = FastReach.Moves(rows, p).Select(Key).ToList();
            fastClock.Stop();
            for (var p = 0; p < 7; p++)
            {
                coreMoves += core[p].Count; fastMoves += fast[p].Count;
                if (new HashSet<string>(core[p]).SetEquals(fast[p])) same++;
                else
                {
                    differ++;
                    if (differ <= 3) Console.WriteLine($"DIFF piece={p} coreOnly={string.Join(" ", core[p].Except(fast[p]).Take(3))} fastOnly={string.Join(" ", fast[p].Except(core[p]).Take(3))}");
                }
            }
        }
        Console.WriteLine($"boards={boards.Count} piece-sets same={same} differ={differ} moves core={coreMoves} fast={fastMoves}");
        Console.WriteLine($"core {coreClock.Elapsed.TotalMilliseconds / boards.Count:F3} ms/board(7 pieces)  fast {fastClock.Elapsed.TotalMilliseconds / boards.Count:F3} ms/board  speedup {coreClock.Elapsed / fastClock.Elapsed:F1}x");
    }

    private static string Key(Pilot.Move move) => string.Join(",", move.After.Take(24)) + $"|{move.MaxY}|{move.Kind}";
}
