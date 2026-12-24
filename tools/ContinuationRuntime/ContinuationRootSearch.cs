// D1 runtime: E1 root value b{Beam}d{Depth}. Port of tools/EdgeVerify/M5cE1Root.cs (E1Query, E1Node, E1Stats counters),
// M5cRuntime.cs (Key) and M5cFast.cs (EvalKeys). Values are bit-identical with EdgeVerify for HoldUsed = false and one
// bag hypothesis. Additions (spec 3.3 / 4.4): HoldUsed at the root, several bag hypotheses averaged, cancellation.
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace TetrioParity.ContinuationRuntime;

/// <summary>Rows 0..19 (10 bits each) + hold + bag in 4 ulongs. Port of M5cRuntime.Key, unchanged bit layout.</summary>
public readonly record struct ContinuationStateKey(ulong A, ulong B, ulong C, ulong D)
{
    public int Hold => (int)(D >> 20 & 15);
    public int Bag => (int)(D >> 24 & 127);
    public ContinuationStateKey Board => this with { D = D & 0xFFFFF };
    public ContinuationStateKey With(int hold, int bag) =>
        this with { D = (D & 0xFFFFF) | (ulong)(uint)hold << 20 | (ulong)(uint)bag << 24 };

    public static ContinuationStateKey Make(ReadOnlySpan<ushort> rows, int hold, int bag)
    {
        ulong a = 0, b = 0, c = 0, d;
        for (var i = 0; i < 6; i++)
        {
            a |= (ulong)(rows[i] & 0x3FF) << 10 * i;
            b |= (ulong)(rows[6 + i] & 0x3FF) << 10 * i;
            c |= (ulong)(rows[12 + i] & 0x3FF) << 10 * i;
        }
        d = (ulong)(uint)(rows[18] & 0x3FF) | (ulong)(uint)(rows[19] & 0x3FF) << 10 | (ulong)(uint)hold << 20 | (ulong)(uint)bag << 24;
        return new ContinuationStateKey(a, b, c, d);
    }

    /// <summary>Writes rows 0..19 and clears the rest of the span.</summary>
    public void Rows(Span<ushort> rows)
    {
        rows.Clear();
        for (var i = 0; i < 6; i++)
        {
            rows[i] = (ushort)(A >> 10 * i & 0x3FF);
            rows[6 + i] = (ushort)(B >> 10 * i & 0x3FF);
            rows[12 + i] = (ushort)(C >> 10 * i & 0x3FF);
        }
        rows[18] = (ushort)(D & 0x3FF);
        rows[19] = (ushort)(D >> 10 & 0x3FF);
    }
}

public readonly record struct ContinuationProbabilities(float P1, float P2, float P3, float P4, float P5)
{
    /// <summary>n = 1..5.</summary>
    public float this[int n] => n switch
    {
        1 => P1, 2 => P2, 3 => P3, 4 => P4, 5 => P5,
        _ => throw new ArgumentOutOfRangeException(nameof(n)),
    };

    public static ContinuationProbabilities FromSpan(ReadOnlySpan<float> values) =>
        new(values[0], values[1], values[2], values[3], values[4]);

    public float[] ToArray() => [P1, P2, P3, P4, P5];
}

/// <summary>
/// One root in model terms. All pieces are indices 0..6 = I J L O S T Z; Hold is 0..6 or 7 (empty).
/// Rows: 40 rows, row y bit x, y = 0 bottom (the committed board, without the falling piece).
/// RemainingBagHypotheses: every possible set (bit p = piece p not yet dealt, 1..127) of the current 7-bag at the point
/// just before Next[0] is dealt, i.e. after every piece that has already been Current or Hold. 127 = Next[0] opens a
/// new bag. One entry = the bag is known. Each hypothesis must contain Next[0] and stay consistent along Next.
/// HoldUsed: hold was already pressed for this piece; the root may only place Current (no hold child at the root).
/// </summary>
public sealed record ContinuationRootRequest(
    ushort[] Rows,
    int Current,
    int Hold,
    bool HoldUsed,
    IReadOnlyList<int> Next,
    IReadOnlyList<int> RemainingBagHypotheses)
{
    /// <summary>E1 file convention -> this API: bag0 includes the current piece.</summary>
    public static int RemainingBagFromE1Bag0(int bag0, int current)
    {
        if ((bag0 >> current & 1) == 0) throw new ArgumentException("current piece not in bag0");
        var rest = bag0 & ~(1 << current);
        return rest == 0 ? ContinuationValueConstants.FullBag : rest;
    }

    /// <summary>
    /// Checks a model-term root (the product's TryCreate from SearchBoard / CellKind maps onto this, see spec 3.1).
    /// Returns false with a reason (Japanese, shown in the overlay) when the root cannot be evaluated: rows not 40,
    /// piece out of range, empty or too many hypotheses, a hypothesis inconsistent with Next. Next is truncated to 5.
    /// A board with a cell at row >= 20 is NOT rejected here: the search returns the dead-end result (all zero).
    /// </summary>
    public static bool TryCreate(
        ushort[] rows,
        int current,
        int hold,
        bool holdUsed,
        IReadOnlyList<int> next,
        IReadOnlyList<int> remainingBagHypotheses,
        int maxBagHypotheses,
        out ContinuationRootRequest? request,
        out string? reason)
    {
        request = null;
        reason = null;
        if (rows is null || rows.Length != ContinuationValueConstants.RowCount) { reason = "盤面が不正"; return false; }
        if ((uint)current >= 7 || (uint)hold > 7 || next is null || next.Any(p => (uint)p >= 7)) { reason = "ミノの種類が不正"; return false; }
        if (remainingBagHypotheses is null || remainingBagHypotheses.Count == 0 || remainingBagHypotheses.Count > maxBagHypotheses)
        {
            reason = "袋の位置を確認中";
            return false;
        }
        var nx = next.Take(5).ToArray();
        foreach (var h in remainingBagHypotheses)
            if (h is < 1 or > 127 || !IsConsistent(h, nx)) { reason = "袋の同期待ち"; return false; }
        request = new ContinuationRootRequest((ushort[])rows.Clone(), current, hold, holdUsed, nx, remainingBagHypotheses.Distinct().Order().ToArray());
        return true;
    }

    /// <summary>True when every piece of next is in the remaining bag when it is dealt (refilled to 127 when empty).</summary>
    public static bool IsConsistent(int remaining, IReadOnlyList<int> next)
    {
        var bag = remaining;
        foreach (var p in next)
        {
            if ((bag >> p & 1) == 0) return false;
            var rest = bag & ~(1 << p);
            bag = rest == 0 ? ContinuationValueConstants.FullBag : rest;
        }
        return true;
    }
}

/// <summary>How the root value treats a beam dead end (every kept line dies on a known piece before the last level).</summary>
public enum ContinuationRootValueDefinition
{
    /// <summary>
    /// Default (benchmarks/e1_rootfix.py "fixed", docs/REVIEW_E1_RUNTIME_20261215.md HIGH 1): backed-up value over the
    /// kept beam tree; a kept line with no child at a level k &lt; depth scores 0. Equivalent: the deepest-live-level value
    /// when the search reached the last level or hit the target, else 0.
    /// </summary>
    DeadEndIsZero = 0,

    /// <summary>
    /// Old E1 definition (e1_root_value_vs_mc.root_value, EdgeVerify m5c-e1root): max score at the deepest level that
    /// still has a live kept line, even when every kept line then dies. Kept for the EdgeVerify golden fixtures.
    /// </summary>
    DeepestLiveLevel = 1,
}

/// <summary>How P_1 >= P_2 >= ... >= P_5 is enforced (true for the real probabilities, not for a net or a beam).</summary>
public enum ContinuationMonotone
{
    /// <summary>P_n = max(P_n .. P_5): a line that reaches n + 1 T-spins also reaches n.</summary>
    Raise = 0,
    /// <summary>P_n = min(P_1 .. P_n).</summary>
    Lower,
    /// <summary>Least-squares non-increasing fit: neighbours in the wrong order are replaced by their mean.</summary>
    Average,
    /// <summary>Raw values (golden tests only).</summary>
    None,
}

public static class ContinuationMonotoneCorrection
{
    /// <summary>In place. Order-preserving in every value, so it keeps min &lt;= mean &lt;= max over bag hypotheses.</summary>
    public static void Apply(Span<float> p, ContinuationMonotone rule)
    {
        switch (rule)
        {
            case ContinuationMonotone.Raise:
                for (var n = p.Length - 2; n >= 0; n--) p[n] = Math.Max(p[n], p[n + 1]);
                break;
            case ContinuationMonotone.Lower:
                for (var n = 1; n < p.Length; n++) p[n] = Math.Min(p[n], p[n - 1]);
                break;
            case ContinuationMonotone.Average:
                var ordered = true;
                for (var n = 1; n < p.Length; n++) ordered &= p[n] <= p[n - 1];
                if (ordered) break;
                Span<double> sum = stackalloc double[p.Length];
                Span<int> size = stackalloc int[p.Length];
                var k = 0;
                foreach (var v in p)
                {
                    (sum[k], size[k]) = (v, 1);
                    k++;
                    while (k > 1 && sum[k - 1] * size[k - 2] > sum[k - 2] * size[k - 1])
                    {
                        sum[k - 2] += sum[k - 1];
                        size[k - 2] += size[k - 1];
                        k--;
                    }
                }
                for (int i = 0, at = 0; i < k; i++)
                    for (var j = 0; j < size[i]; j++) p[at++] = (float)(sum[i] / size[i]);
                break;
        }
    }
}

/// <summary>How ContinuationQueueRootSearch values a root; ContinuationRootSearch ignores it.</summary>
public enum ContinuationQueueMethod
{
    /// <summary>Exact backups over the unseen piece below the best children.</summary>
    Backup,
    /// <summary>
    /// A beam over the visible pieces for every P_n: plays the current piece and Depth of the NEXT pieces, keeps the Beam best
    /// positions after every piece; the value is the best net value after the last one (m6_common.pick_beam). The net must have
    /// been trained with hidden queue pieces.
    /// </summary>
    Beam,
}

/// <summary>
/// Depth = known NEXT pieces read below the current one. ContinuationRootSearch: beam over the queue.
/// ContinuationQueueRootSearch: exact backups below the best children, Beam per P_n at a time (0 = net value of the children);
/// InnerBeam = placements kept per revealed piece from the second backup on; Leaves: final positions of a beam, per P_n, that the large net
/// values when a small one ranks. RootMonotone acts on the values of each bag hypothesis.
/// BudgetMilliseconds (Beam method only; 0 = none): Evaluate returns after this time with the best result finished until then, whatever the
/// load of the PC. It searches in steps, see ContinuationQueueRootSearch.Steps, the last one WidestBeam wide (0 = Beam). A result is the
/// same every time unless it is cut (ContinuationRootResult.IsCut).
/// PairDepth (Beam method only; 0 = Depth): NEXT pieces for P_2. Its mean error grows with the depth, because the best of many lines is taken as
/// if every later piece were known when it is chosen.
/// Mix (Beam method only): ContinuationShownValue, when the model has one. False: the plain search maximum.
/// Routes (Beam method only): ContinuationRootResult.Routes. The values are the same without them, but they take time of the search: only where no TSpinCompleteCore can run.
/// </summary>
public sealed record ContinuationSearchOptions(
    int Beam = 8,
    int Depth = 1,
    int Threads = 4,
    ContinuationNetPrecision Precision = ContinuationNetPrecision.Auto,
    int MaxBagHypotheses = 8,
    ContinuationRootValueDefinition ValueDefinition = ContinuationRootValueDefinition.DeadEndIsZero,
    ContinuationMonotone RootMonotone = ContinuationMonotone.Raise,
    int InnerBeam = 3,
    ContinuationQueueMethod Method = ContinuationQueueMethod.Backup,
    int Leaves = 32,
    double BudgetMilliseconds = 0,
    int WidestBeam = 0,
    int PairDepth = 0,
    bool Mix = true,
    bool Routes = false);

/// <summary>Beam and DepthUsed: of the search that gave the values. BeamDeadEndTargets: (hypothesis, n) pairs that were beam dead ends (see ContinuationSearchCounters).</summary>
public sealed record ContinuationRootResult(
    ContinuationProbabilities Mean,
    ContinuationProbabilities Min,
    ContinuationProbabilities Max,
    int BagHypotheses,
    int DepthUsed,
    int Beam,
    ContinuationNetPrecision PrecisionUsed,
    bool IsDeadEnd,
    long NetEvaluations,
    long MoveCalls,
    long Children,
    TimeSpan Elapsed,
    string ModelId,
    string RulesId,
    long BeamDeadEndTargets = 0)
{
    /// <summary>Mean values of the net's further heads (for example "tsd"); empty for a net with P_1..P_5 only.</summary>
    public IReadOnlyDictionary<string, float[]> ExtraHeads { get; init; } = new Dictionary<string, float[]>();

    /// <summary>Other T-spin quantities under the play that aims at P_5; null without that net (ContinuationQueueRootSearch.Metrics).</summary>
    public ContinuationMetrics? Metrics { get; init; }

    /// <summary>The time was up before the last step of a search with BudgetMilliseconds: a rougher value (Beam, DepthUsed) that another run may refine.</summary>
    public bool IsCut { get; init; }

    /// <summary>
    /// Ways to a first T-spin inside the visible pieces, at most 3 (ContinuationQueueRootSearch.SelectRoutes): from every line of the first pieces and from what the
    /// beam of the last finished step has met. Empty: none was met.
    /// </summary>
    public IReadOnlyList<ContinuationRoute> Routes { get; init; } = [];

    /// <summary>Mean values of the finished steps of a search with BudgetMilliseconds, in their order (the last one = Mean before any proof); else empty.</summary>
    public IReadOnlyList<ContinuationSearchStep> Steps { get; init; } = [];
}

/// <summary>One step of ContinuationQueueRootSearch.Steps.</summary>
public readonly record struct ContinuationSearchStep(int Depth, int Beam, ContinuationProbabilities Mean);

/// <summary>Seam for the coordinator tests (fake evaluator).</summary>
public interface IContinuationRootEvaluator
{
    string ModelId { get; }
    string RulesId { get; }
    ContinuationRootResult Evaluate(ContinuationRootRequest request, ContinuationSearchOptions options, CancellationToken cancellationToken);
}

/// <summary>E1Stats without the timers (the caller measures elapsed time).</summary>
public sealed class ContinuationSearchCounters
{
    public long NetEvaluations;
    public long MoveCalls;
    public long Children;
    /// <summary>True when level 0 produced no child (for the last evaluated hypothesis).</summary>
    public bool RootDeadEnd;
    /// <summary>
    /// Targets n (summed over hypotheses and calls) where the root had a child but every kept line died before the last
    /// level without hitting the target (beam dead end). DeadEndIsZero sets these to 0; DeepestLiveLevel keeps the
    /// shallower value.
    /// </summary>
    public long BeamDeadEndTargets;
}

/// <summary>
/// E1 root value b{Beam}d{Depth} (benchmarks/e1_root_value_vs_mc.py root_value, C# m5c-e1root E1Query).
/// One instance = one caller at a time (the nets own scratch buffers).
/// </summary>
public sealed class ContinuationRootSearch : IContinuationRootEvaluator
{
    private const int MAXN = ContinuationValueConstants.MaxN, HOLD_EMPTY = ContinuationValueConstants.HoldEmpty;
    private const int NF = ContinuationValueConstants.FeatureCount;
    private readonly ContinuationValueModel _model;
    private readonly ContinuationMoveGenerator _moves;

    public ContinuationRootSearch(ContinuationValueModel model, ContinuationMoveGenerator moves)
    {
        _model = model ?? throw new ArgumentNullException(nameof(model));
        _moves = moves ?? throw new ArgumentNullException(nameof(moves));
        if (!string.Equals(model.RulesId, moves.RulesId, StringComparison.Ordinal))
            throw new InvalidOperationException($"model rules id '{model.RulesId}' does not match the move generator '{moves.RulesId}'");
    }

    public string ModelId => _model.ModelId;
    public string RulesId => _moves.RulesId;
    public ContinuationModelManifest Manifest => _model.Manifest;

    private readonly record struct Node(ContinuationStateKey Board, int Hold, int Rem);

    /// <summary>
    /// Depth used = min(options.Depth, request.Next.Count). Runs EvaluateSingleBag for every hypothesis (at most
    /// options.MaxBagHypotheses, else ArgumentException), sharing the move cache, and returns mean / min / max.
    /// Cancellation is observed between levels and between hypotheses (OperationCanceledException).
    /// </summary>
    public ContinuationRootResult Evaluate(ContinuationRootRequest request, ContinuationSearchOptions options, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(options);
        var sw = Stopwatch.StartNew();
        var hyps = request.RemainingBagHypotheses;
        if (hyps.Count == 0 || hyps.Count > options.MaxBagHypotheses) throw new ArgumentException($"bag hypotheses: {hyps.Count}");
        if (request.Rows.Length != ContinuationValueConstants.RowCount) throw new ArgumentException("rows must have 40 entries");
        if (options.Beam < 1) throw new ArgumentException("beam");
        var depth = Math.Max(0, Math.Min(options.Depth, request.Next.Count));
        var threads = Math.Clamp(options.Threads, 1, 8);
        var net = _model.Select(options.Precision, hyps.Count);
        var counters = new ContinuationSearchCounters();
        var mean = new double[MAXN];
        var min = Enumerable.Repeat(float.PositiveInfinity, MAXN).ToArray();
        var max = Enumerable.Repeat(float.NegativeInfinity, MAXN).ToArray();
        var deadEnd = false;
        var overCeiling = false;
        for (var y = ContinuationValueConstants.Ceiling; y < request.Rows.Length; y++) if (request.Rows[y] != 0) overCeiling = true;
        if (overCeiling)
        {
            var zero = new ContinuationProbabilities(0, 0, 0, 0, 0);
            return new ContinuationRootResult(zero, zero, zero, hyps.Count, depth, options.Beam, net.Precision, true, 0, 0, 0, sw.Elapsed, ModelId, RulesId);
        }
        var moveCache = new Dictionary<(ContinuationStateKey Board, int Piece), ContinuationMove[]>();
        foreach (var h in hyps)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var v = EvaluateSingleBag(net, request, h, depth, options.Beam, threads, moveCache, counters, cancellationToken, options.ValueDefinition);
            ContinuationMonotoneCorrection.Apply(v, options.RootMonotone);
            deadEnd = counters.RootDeadEnd;
            for (var n = 0; n < MAXN; n++)
            {
                mean[n] += v[n];
                min[n] = Math.Min(min[n], v[n]);
                max[n] = Math.Max(max[n], v[n]);
            }
        }
        var meanF = new float[MAXN];
        for (var n = 0; n < MAXN; n++) meanF[n] = hyps.Count == 1 ? min[n] : (float)(mean[n] / hyps.Count);
        return new ContinuationRootResult(
            ContinuationProbabilities.FromSpan(meanF), ContinuationProbabilities.FromSpan(min), ContinuationProbabilities.FromSpan(max),
            hyps.Count, depth, options.Beam, net.Precision, deadEnd,
            counters.NetEvaluations, counters.MoveCalls, counters.Children, sw.Elapsed, ModelId, RulesId, counters.BeamDeadEndTargets);
    }

    /// <summary>
    /// Port of E1Query for one bag hypothesis. win[0] = request.Current, win[k] = request.Next[k - 1];
    /// after[0] = remainingBag, after[k] = after[k - 1] minus win[k], refilled to 127 when empty.
    /// Level k children of a frontier node (board, hold, rem), piece p = win[k], in this order:
    ///   1. every move of p (hold unchanged);
    ///   2. if hold is empty: (same board, hold = p);  else if hold != p: every move of the held piece (hold = p).
    ///   With request.HoldUsed, level 0 has ONLY group 1 (not in E1Query; see spec 3.3).
    /// crem = rem - (T-spin ? 1 : 0); score = 1 if crem &lt;= 0 else net P_crem(child rows, child hold, after[k]).
    /// Root value for n = max score at the deepest level that has a child (no child at level 0 = 0); a level with a
    /// crem &lt;= 0 child ends the search for that n. Beam: stable sort by score descending, drop a child equal to the
    /// previous one in that order (same score, rows, hold, crem), keep the first Beam.
    /// definition = DeadEndIsZero (default): when the deepest level with a child is &lt; depth and no child hit the
    /// target (every kept line died on a known piece), the root value is 0 instead (e1_rootfix.py "fixed").
    /// Net values are cached by exact (rows, hold, bag) inside one call.
    /// </summary>
    internal float[] EvaluateSingleBag(
        IContinuationValueNet net,
        ContinuationRootRequest request,
        int remainingBag,
        int depth,
        int beam,
        int threads,
        Dictionary<(ContinuationStateKey Board, int Piece), ContinuationMove[]> moveCache,
        ContinuationSearchCounters counters,
        CancellationToken cancellationToken,
        ContinuationRootValueDefinition definition = ContinuationRootValueDefinition.DeadEndIsZero)
    {
        var win = new int[depth + 1];
        win[0] = request.Current;
        for (var k = 1; k <= depth; k++) win[k] = request.Next[k - 1];
        var after = new int[depth + 1];
        after[0] = remainingBag;
        for (var k = 1; k <= depth; k++)
        {
            var p = win[k];
            var b = after[k - 1];
            if ((b >> p & 1) == 0) throw new ArgumentException("bag hypothesis inconsistent with Next");
            var rest = b & ~(1 << p);
            after[k] = rest == 0 ? ContinuationValueConstants.FullBag : rest;
        }
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        var netv = new Dictionary<ContinuationStateKey, int>();
        var netVals = new List<float>();
        var val = new float[MAXN];
        var done = new bool[MAXN];
        var lvl = new int[MAXN];
        Array.Fill(lvl, -1);
        var front = new List<Node>[MAXN];
        var root = ContinuationStateKey.Make(request.Rows, 0, 0);
        for (var n = 0; n < MAXN; n++) front[n] = [new Node(root, request.Hold, n + 1)];
        var ch = new List<Node>[MAXN];
        for (var n = 0; n < MAXN; n++) ch[n] = new List<Node>();
        counters.RootDeadEnd = false;
        for (var k = 0; k <= depth; k++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var p = win[k];
            var holdChildren = !(k == 0 && request.HoldUsed);
            // move generation, shared over n
            var reqs = new List<(ContinuationStateKey, int)>();
            var reqSet = new HashSet<(ContinuationStateKey, int)>();
            for (var n = 0; n < MAXN; n++)
                foreach (var f in front[n])
                {
                    if (!moveCache.ContainsKey((f.Board, p)) && reqSet.Add((f.Board, p))) reqs.Add((f.Board, p));
                    if (holdChildren && f.Hold != HOLD_EMPTY && f.Hold != p && !moveCache.ContainsKey((f.Board, f.Hold)) && reqSet.Add((f.Board, f.Hold)))
                        reqs.Add((f.Board, f.Hold));
                }
            var res = new ContinuationMove[reqs.Count][];
            if (reqs.Count > 0)
                Parallel.For(0, reqs.Count, po, () => (Rows: new ushort[ContinuationValueConstants.RowCount], List: new List<ContinuationMove>()), (i, _, s) =>
                {
                    reqs[i].Item1.Rows(s.Rows);
                    s.List.Clear();
                    _moves.Generate(s.Rows, reqs[i].Item2, s.List);
                    res[i] = s.List.ToArray();
                    return s;
                }, _ => { });
            for (var i = 0; i < reqs.Count; i++) moveCache[reqs[i]] = res[i];
            counters.MoveCalls += reqs.Count;
            // children (Pilot.Expand order for the single drawn piece p)
            for (var n = 0; n < MAXN; n++)
            {
                var c = ch[n];
                c.Clear();
                foreach (var f in front[n])
                {
                    foreach (var m in moveCache[(f.Board, p)]) c.Add(new Node(m.After, f.Hold, f.Rem - (m.IsTSpin ? 1 : 0)));
                    if (!holdChildren) continue;
                    if (f.Hold == HOLD_EMPTY) c.Add(new Node(f.Board, p, f.Rem));
                    else if (f.Hold != p)
                        foreach (var m in moveCache[(f.Board, f.Hold)]) c.Add(new Node(m.After, p, f.Rem - (m.IsTSpin ? 1 : 0)));
                }
                counters.Children += c.Count;
            }
            if (k == 0 && ch[0].Count == 0) counters.RootDeadEnd = true;
            // net values of the children that need one (crem > 0), one batch over all n
            var miss = new List<ContinuationStateKey>();
            for (var n = 0; n < MAXN; n++)
                foreach (var c in ch[n])
                {
                    if (c.Rem <= 0) continue;
                    var key = c.Board.With(c.Hold, after[k]);
                    ref var id = ref CollectionsMarshal.GetValueRefOrAddDefault(netv, key, out var exists);
                    if (!exists) { id = netVals.Count / MAXN; netVals.AddRange(new float[MAXN]); miss.Add(key); }
                }
            if (miss.Count > 0)
            {
                var outv = new float[miss.Count * MAXN];
                EvaluateKeys(net, miss, outv, threads);
                var b0 = netVals.Count - miss.Count * MAXN;
                for (var i = 0; i < outv.Length; i++) netVals[b0 + i] = outv[i];
                counters.NetEvaluations += miss.Count;
            }
            // per n: value, stop, beam
            for (var n = 0; n < MAXN; n++)
            {
                if (done[n]) { front[n] = []; continue; }
                var c = ch[n];
                if (c.Count == 0) { front[n] = []; continue; }
                var score = new float[c.Count];
                var best = float.NegativeInfinity;
                var hit = false;
                for (var i = 0; i < c.Count; i++)
                {
                    if (c[i].Rem <= 0) { score[i] = 1f; hit = true; }
                    else score[i] = netVals[netv[c[i].Board.With(c[i].Hold, after[k])] * MAXN + c[i].Rem - 1];
                    if (score[i] > best) best = score[i];
                }
                val[n] = best;
                lvl[n] = k;
                if (hit) done[n] = true;
                if (k == depth || done[n]) { front[n] = []; continue; }
                var idx = new int[c.Count];
                for (var i = 0; i < idx.Length; i++) idx[i] = i;
                Array.Sort(idx, (a, b) => score[a] != score[b] ? score[b].CompareTo(score[a]) : a.CompareTo(b));
                var next = new List<Node>(beam);
                for (var r = 0; r < idx.Length && next.Count < beam; r++)
                {
                    var i = idx[r];
                    if (r > 0)
                    {
                        var j = idx[r - 1];
                        if (score[i] == score[j] && c[i] == c[j]) continue;
                    }
                    next.Add(c[i]);
                }
                front[n] = next;
            }
        }
        // beam dead end: the root had a child, but every kept line died before level depth without hitting the target
        for (var n = 0; n < MAXN; n++)
        {
            if (done[n] || lvl[n] < 0 || lvl[n] >= depth) continue;
            counters.BeamDeadEndTargets++;
            if (definition == ContinuationRootValueDefinition.DeadEndIsZero) val[n] = 0f;
        }
        return val;
    }

    /// <summary>Features + net for a list of keys. Port of M5cFast.EvalKeys.</summary>
    internal static void EvaluateKeys(IContinuationValueNet net, IReadOnlyList<ContinuationStateKey> keys, float[] output, int threads)
    {
        var nl = keys.Count;
        if (nl == 0) return;
        const int chunk = 16384;
        var cs = Math.Min(chunk, nl);
        var xc = new float[cs * NF];
        var yc = new float[cs * MAXN];
        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        for (var c0 = 0; c0 < nl; c0 += chunk)
        {
            var m = Math.Min(chunk, nl - c0);
            var start = c0;
            Parallel.For(0, (m + 255) / 256, po, () => new ushort[ContinuationValueConstants.RowCount], (c, _, rows) =>
            {
                for (var i = c * 256; i < Math.Min(m, (c + 1) * 256); i++)
                {
                    keys[start + i].Rows(rows);
                    ContinuationFeatureEncoder.Encode(rows, keys[start + i].Hold, keys[start + i].Bag, xc.AsSpan(i * NF, NF));
                }
                return rows;
            }, _ => { });
            net.Evaluate(xc, m, yc, threads);
            Array.Copy(yc, 0, output, (long)c0 * MAXN, (long)m * MAXN);
        }
    }
}
