using TetrioParity.ContinuationRuntime;

namespace TetrioParity.ContinuationRuntime.Tests;

/// <summary>
/// ITSpinCore by the slow pose list (ContinuationRoutePoses), one thread, written from the contract alone: what a fast core has to tell, and a stand-in for it in the tests of
/// the engine. Up to 3 placements in reasonable time.
/// </summary>
internal sealed class ReferenceCore : ITSpinCore
{
    private const int T = ContinuationValueConstants.TIndex, Empty = 7;

    private readonly record struct State(ContinuationStateKey Board, int Current, int Hold, bool Used, int Drawn, ushort First, TSpinFacts Facts);

    public long MaxBytes { get; set; } = 1L << 28;
    public void Trim(long bytes) { }
    public void Dispose() { }

    public int Run(TSpinRoot root, int most, ITSpinSink sink, ITSpinBudget budget, CancellationToken token)
    {
        most = Math.Min(most, TSpinWay.Most);
        // state -> one way to it; the first placement and the facts belong to the state, or a unit would be lost
        var layer = new Dictionary<State, TSpinWay> { [new(ContinuationStateKey.Make(root.Rows, 0, 0), root.Current, root.Hold, root.HoldUsed || !root.HoldKnown, 0, 0, TSpinFacts.None)] = default };
        var told = new HashSet<ulong>();
        var batch = new List<TSpinFind>();
        var poses = new Dictionary<(ContinuationStateKey, int), List<ContinuationPose>>();
        for (var k = 0; k < most; k++)
        {
            var next = new Dictionary<State, TSpinWay>();
            foreach (var (state, way) in layer)
            {
                if (token.IsCancellationRequested) return k;
                while (budget.Workers < 1 && !token.IsCancellationRequested) budget.WaitForChange(token);
                int Draw(int i) => i < root.Next.Length ? root.Next[i] : -1;
                if (state.Current is >= 0 and < Empty) Place(state.Current, state.Hold, state.Drawn, false);
                if (state.Used) continue;
                if (state.Hold != Empty) { if (state.Hold != state.Current) Place(state.Hold, state.Current, state.Drawn, true); }
                else if (Draw(state.Drawn) is >= 0 and var taken && taken != state.Current) Place(taken, state.Current, state.Drawn + 1, true);

                void Place(int piece, int hold, int drawn, bool usesHold)
                {
                    if (!poses.TryGetValue((state.Board, piece), out var list))
                    {
                        var rows = new ushort[ContinuationValueConstants.RowCount];
                        state.Board.Rows(rows);
                        list = ContinuationRoutePoses.All(rows, piece).GroupBy(p => string.Join(' ', ContinuationMoveGenerator.LocalCells(piece, p.Rotation).Select(c => (c.X + p.X, c.Y + p.Y)).Order()))
                            .Select(g => g.MinBy(p => p.Rotation)).ToList(); // one name for the same four cells
                        poses[(state.Board, piece)] = list;
                    }
                    foreach (var pose in list)
                    {
                        var after = way.With(k, piece, pose.Rotation, pose.X, pose.Y, usesHold, pose.Lines > 0);
                        var facts = state.Facts | (usesHold ? TSpinFacts.Hold : 0);
                        if (pose.Kind != 0)
                        {
                            var find = new TSpinFind(after, (byte)(k + 1), (byte)(pose.Kind > 1 ? 2 : 1), (byte)pose.Lines, facts);
                            if (told.Add(TSpinFindStore.Unit(find))) batch.Add(find);
                            continue; // a way ends at its first clearing T-spin
                        }
                        if (k + 1 == most) continue;
                        var s = new State(pose.After, Draw(drawn), hold, !root.HoldKnown, drawn + 1, k == 0 ? (ushort)(after.Low & 0xFFFF) : state.First,
                            TSpinWays.Facts(root, after, k + 2)); // the facts of k + 1 setups: the last placement of a way is not looked at
                        next.TryAdd(s, after);
                    }
                }
            }
            if (batch.Count > 0) sink.Found(batch.ToArray());
            batch.Clear();
            poses.Clear();
            sink.Complete(k + 1);
            layer = next;
        }
        return most;
    }
}
