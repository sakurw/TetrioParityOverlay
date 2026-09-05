using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

internal static class MitmStructuralBenchmark
{
    internal static void Run(BenchmarkOptions options)
    {
        for (var warmup = 0; warmup < options.WarmupIterations; warmup++)
        foreach (var count in new[] { 4,5,6 }) { _ = Measure(count, false, -1); _ = Measure(count, true, -1); }
        var samples = new List<object>();
        for (var sample = 0; sample < options.SamplesPerScenario; sample++)
        foreach (var count in new[] { 4,5,6 })
        {
            var firstMitm = sample % 2 != 0;
            var first = Measure(count, firstMitm, sample);
            var second = Measure(count, !firstMitm, sample);
            if (first.Keys.Count == 0 || !first.Keys.SetEquals(second.Keys)) throw new InvalidOperationException("Forced MITM/DFS exact structural sets differ.");
            samples.Add(first.Summary); samples.Add(second.Summary);
        }
        AnytimeBenchmarkOutput.Write(new
        {
            Schema = "tetrio-forced-mitm-structural-v1", Environment = AnytimeBenchmarkOutput.EnvironmentReceipt(options),
            Protocol = "Positive constrained four/five/six setup O-piece structures from the existing MITM differential tests. " +
                "Full exact indexed-DFS versus forced MITM, fresh cursors, 4-row envelope, state/result slices 512/100 and 10ms; complete set equality asserted. " +
                "These are structural backend microbenchmarks, not full SRS/parking/gameplay timings or evidence for automatic runtime selection. " +
                "20M states/250k results/1M memo ceiling and 30s safety timeout. Time/allocation includes cursor construction and collecting exact output keys. Set hashing occurs afterwards.",
            Samples = samples,
        }, options);
    }

    private static (object Summary, HashSet<string> Keys) Measure(int setup, bool mitm, int sample)
    {
        var request = Create(setup);
        var allocated = GC.GetAllocatedBytesForCurrentThread();
        var started = Stopwatch.GetTimestamp();
        IStructuralSearchCursor cursor = mitm ? new MeetInTheMiddleStructuralSolver().CreateCursor(request) : new ExactStructuralSearchCursor(request);
        var keys = new HashSet<string>(StringComparer.Ordinal);
        var slices = 0;
        while (!cursor.IsComplete && Stopwatch.GetElapsedTime(started) < TimeSpan.FromSeconds(30) &&
            cursor.Diagnostics.LineFillStates + cursor.Diagnostics.ScaffoldStates < 20_000_000 && keys.Count < 250_000)
        {
            var remainingStates = 20_000_000 - cursor.Diagnostics.LineFillStates - cursor.Diagnostics.ScaffoldStates;
            foreach (var construction in cursor.Advance(new(TimeSpan.FromMilliseconds(10), Math.Min(512, remainingStates),
                Math.Min(100, 250_000 - keys.Count), 1)).Constructions)
                keys.Add(string.Join('|', construction.Placements.Select(placement => placement.PlacementKey).Order(StringComparer.Ordinal)));
            slices++;
        }
        var elapsed = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        var bytes = GC.GetAllocatedBytesForCurrentThread() - allocated;
        if (!cursor.IsComplete) throw new InvalidOperationException("Constrained structural microbenchmark reached a time/state/result safety ceiling before completion.");
        var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(string.Join('\n', keys.Order(StringComparer.Ordinal)))));
        return (new
        {
            SetupPieces = setup, Backend = mitm ? "MITM" : "IndexedDFS", Sample = sample,
            ElapsedMs = elapsed, AllocatedBytes = bytes, Slices = slices, cursor.IsComplete, Structures = keys.Count,
            ExactSetSha256 = hash, cursor.Diagnostics, cursor.EstimatedMemoryBytes,
            Mitm = (cursor as MeetInTheMiddleStructuralCursor)?.MitmMetrics,
        }, keys);
    }

    private static StructuralSearchRequest Create(int setup)
    {
        var terminal = TetrominoGeometry.CreatePose(CellKind.T, RotationState.Spawn, 6, -1);
        var terminalMask = AnytimeBenchmarkCorpus.Mask(terminal.Cells);
        var board = SearchBoard.Empty.WithCell(9,0).WithCell(6,1);
        var line = SearchBitboard.Empty;
        foreach (var x in new[] { 0,1,2,3,4,5,9 }) line = line.WithCell(x,0);
        var required = line.WithCell(6,1);
        for (var x = 0; x < (setup - 3) * 2; x++) required = required.WithCell(x,3);
        var corners = SearchBitboard.Empty.WithCell(6,1).WithCell(8,1);
        var fullRow = line | AnytimeBenchmarkCorpus.Mask(terminal.Cells.Where(cell => cell.Y == 0));
        var core = new TSpinGoalCore(terminal, [0], line, required, terminalMask, corners, fullRow | terminalMask | corners | required);
        var plan = new PieceFlowPlan(Enumerable.Range(0,setup).Select(index => new PieceTurn(index,CellKind.O,PieceFlowHoldAction.None))
            .Append(new PieceTurn(setup,CellKind.T,PieceFlowHoldAction.None)), setup);
        return new(board, new TSpinGoal(core,new(0,10,0,4),plan,3,null),
            new SearchBudget(MaxVisitedStates:20_000_000,MaxResults:250_000,MaxMemoEntries:1_000_000));
    }
}
