// The display search tells its values, not its moves. This member runs the same beam without a time limit and returns both.
namespace TetrioParity.ContinuationRuntime;

public sealed partial class ContinuationQueueRootSearch
{
    /// <summary>One placement (or HOLD into an empty hold: Kind 0, Locked, the same board). Rows: 40 rows.</summary>
    public sealed record ChosenMove(ushort[] Rows, int Hold, bool Locked, int Kind);

    /// <summary>Values: as Evaluate(...).Mean without a budget. Moves[n - 1]: first move of the line behind P_n, null = no move.</summary>
    public sealed record Choice(float[] Values, ChosenMove?[] Moves, int RootMoves);

    public Choice Choose(ContinuationRootRequest request, ContinuationSearchOptions options) => Alone(CancellationToken.None, (engine, stop) =>
    {
        var (s, children) = RootChildren(engine, stop, request, options);
        var (total, choice) = (new float[1][] { new float[_outputs] }, new int[1][] { [-1, -1, -1, -1, -1] });
        if (children.Count > 0) SearchBeam(s, request, [.. request.Next], children, Math.Min(options.Depth, request.Next.Count), options, total, choice);
        Monotone(total[0], options.RootMonotone);
        return new Choice(total[0][..MaxN], Array.ConvertAll(choice[0], i => i < 0 ? null : Describe(s, children[i])), children.Count);
    });

    /// <summary>Every move the rules of the model allow at this root.</summary>
    public ChosenMove[] RootMoves(ContinuationRootRequest request, ContinuationSearchOptions options) => Alone(CancellationToken.None, (engine, stop) =>
    {
        var (s, children) = RootChildren(engine, stop, request, options);
        return children.Select(c => Describe(s, c)).ToArray();
    });

    // as at the start of Search
    private (Session, List<Child>) RootChildren(Engine engine, SearchStop stop, ContinuationRootRequest request, ContinuationSearchOptions options)
    {
        if (request.RemainingBagHypotheses.Count != 1 ) throw new ArgumentException("one bag");
        var s = Start(engine, stop, options, _model.HasInt8 && (options.Precision == ContinuationNetPrecision.Int8 || options.Precision == ContinuationNetPrecision.Auto && _model.Manifest.Arch != "mlp"));
        var children = new List<Child>();
        var root = s.Board(ContinuationStateKey.Make(request.Rows, 0, 0), -1);
        GenerateMoves(s, request.HoldUsed || request.Hold == Empty || request.Hold == request.Current
            ? [(root, request.Current)] : [(root, request.Current), (root, request.Hold)]);
        AddChildren(s, root, request.Hold, request.Current, !request.HoldUsed, children);
        return (s, children);
    }

    private static ChosenMove Describe(Session s, Child c)
    {
        var rows = new ushort[ContinuationValueConstants.RowCount];
        s.Boards[c.Board].Rows(rows);
        var locked = c.Hold > Empty;
        return new ChosenMove(rows, locked ? c.Hold - ContinuationQueueModel.HoldLocked : c.Hold, locked, c.Kind);
    }
}
