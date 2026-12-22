// Certified bounds lo_n <= P_n <= hi_n of a real position within a time budget: the best player who always sees 5 NEXT pieces
// (docs/RUNTIME_PROVER_20261222.md). No net value is used; the optional net only orders the moves.
using System.Diagnostics;

namespace TetrioParity.ContinuationRuntime;

/// <summary>Proven bounds of one probability.</summary>
public readonly record struct ContinuationBounds(double Lo, double Hi)
{
    /// <summary>Largest difference of the bounds of a solved value.</summary>
    public const double ExactTolerance = 1e-4;

    public static ContinuationBounds Unknown => new(0, 1);
    public bool IsOne => Lo >= 1;
    public bool IsZero => Hi <= 0;
    public bool IsExact => Hi - Lo <= ExactTolerance;
    public double Clamp(double v) => Math.Clamp(v, Lo, Hi);
}

/// <summary>BudgetMilliseconds: wall time of one call. MaxN: P_1..P_MaxN are searched; higher ones only get what follows from the others.</summary>
public sealed record ContinuationProofOptions(double BudgetMilliseconds = 60, int Threads = 4, int MaxN = ContinuationValueConstants.MaxN);

/// <summary>
/// Bounds[n - 1] is the mean over the bag hypotheses, as ContinuationRootResult.Mean; Min / Max: bounds of the smallest and the
/// largest value over the hypotheses. Complete: every value is exact.
/// </summary>
public sealed record ContinuationProof(
    IReadOnlyList<ContinuationBounds> Bounds,
    IReadOnlyList<ContinuationBounds> Min,
    IReadOnlyList<ContinuationBounds> Max,
    long Nodes,
    TimeSpan Elapsed)
{
    public bool Complete => Bounds.All(b => b.IsExact);

    /// <summary>
    /// P_n is known whichever bag hypothesis is true. An exact mean is not enough: only one hypothesis is real, and the mean of 1 and
    /// 0.98 is the value of neither.
    /// </summary>
    public bool IsCertified(int n) => Max[n - 1].Hi - Min[n - 1].Lo <= ContinuationBounds.ExactTolerance;

    /// <summary>
    /// A net or search value moved into the proven bounds and made non-increasing in n. The bounds themselves never increase in n,
    /// so the result stays inside them.
    /// </summary>
    public ContinuationProbabilities Clamp(ContinuationProbabilities value) => Clamp(value, Bounds);

    internal static ContinuationProbabilities Clamp(ContinuationProbabilities value, IReadOnlyList<ContinuationBounds> bounds)
    {
        Span<float> v = value.ToArray();
        for (var i = 0; i < v.Length; i++) v[i] = (float)bounds[i].Clamp(float.IsNaN(v[i]) ? 0 : v[i]);
        ContinuationMonotoneCorrection.Apply(v, ContinuationMonotone.Average);
        // a mean of neighbours can leave the bounds of one of them
        for (var i = 0; i < v.Length; i++) v[i] = (float)bounds[i].Clamp(v[i]);
        return ContinuationProbabilities.FromSpan(v);
    }
}

/// <summary>
/// Keeps its table between calls: what was proven for a position is reused after the next move, and Ponder fills it while the player
/// thinks. One call at a time (a second caller waits). Needs AVX2 and BMI2.
/// </summary>
public sealed class ContinuationProver : IDisposable
{
    public const int MaxThreads = 16;

    private sealed class Case
    {
        public required ProverState State;
        public required int Hypothesis;
        public required double Weight;
        public readonly double[] Lo = new double[ContinuationValueConstants.MaxN], Hi = [1, 1, 1, 1, 1];

        /// <summary>False: the bounds stay as they are.</summary>
        public bool Searchable = true;

        public bool Open(int n) => Searchable && Hi[n - 1] - Lo[n - 1] > ProverWorker.Tolerance * 2;

        /// <summary>Adds bounds of P_n; P_1 >= P_2 >= ... carries them to the other layers.</summary>
        public void Add(int n, double lo, double hi)
        {
            for (var i = 0; i < n; i++) Lo[i] = Math.Max(Lo[i], lo);
            for (var i = n - 1; i < Hi.Length; i++) Hi[i] = Math.Min(Hi[i], hi);
        }
    }

    private sealed class Job
    {
        public required Case Case;
        public required int N;
        public ProverStop? Stop;
    }

    private readonly ProverTable _table;
    private readonly ContinuationProverOrderNet? _net;
    private readonly List<ProverWorker> _workers = [];
    private readonly Lock _call = new();
    private readonly List<Helper> _helpers = [];
    private bool _disposed;

    /// <summary>tableMegabytes: memory of the table; the threads add up to about 60 MB each.</summary>
    public ContinuationProver(ContinuationProverOrderNet? orderNet = null, int tableMegabytes = 256)
    {
        if (!IsSupported) throw new PlatformNotSupportedException("the prover needs AVX2 and BMI2");
        _table = new ProverTable(tableMegabytes);
        _net = orderNet;
    }

    public static bool IsSupported => ProverMoves.IsSupported;

    /// <summary>The rules the bounds hold for.</summary>
    public static string RulesId => ContinuationValueConstants.RulesIdTetrioCorrected;

    /// <summary>
    /// Builds the constant tables, starts the threads and gets the code compiled. Call it once in the background after creation: the
    /// first proofs would otherwise be up to a few hundred milliseconds late.
    /// </summary>
    public void WarmUp(int threads = 4)
    {
        // an ordinary board whose P_1..P_5 are not all solved in this time
        ushort[] rows = [1007, 1007, 975, 967, 455, 387, 3, 1];
        var request = new ContinuationRootRequest([.. rows, .. new ushort[ContinuationValueConstants.RowCount - rows.Length]], 0, 1, false, [2, 3, 4, 6, 5], [0b1111100]);
        for (var i = 0; i < 6; i++) Prove(request, new ContinuationProofOptions(60, threads), CancellationToken.None);
    }

    internal ProverTable Table => _table;

    /// <summary>Forgets everything (measurements only; the entries never become wrong).</summary>
    public void Clear()
    {
        lock (_call) _table.Clear();
    }

    /// <summary>
    /// Bounds of P_1..P_5 after at most options.BudgetMilliseconds. Several bag hypotheses and missing NEXT pieces are averaged as in
    /// ContinuationQueueRootSearch; the time is shared between them. Throws OperationCanceledException when cancelled.
    /// </summary>
    public ContinuationProof Prove(ContinuationRootRequest request, ContinuationProofOptions options, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (!(options.BudgetMilliseconds > 0)) throw new ArgumentException("budget");
        if (options.Threads is < 1 or > MaxThreads) throw new ArgumentException("threads");
        var start = Stopwatch.GetTimestamp();
        var cases = Cases(request);
        lock (_call)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var nodes = Run(cases, options, start, cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
            return Summary(cases, request.RemainingBagHypotheses.Count, nodes, Stopwatch.GetElapsedTime(start));
        }
    }

    private static ContinuationProof Summary(List<Case> cases, int hypotheses, long nodes, TimeSpan elapsed)
    {
        const int max = ContinuationValueConstants.MaxN;
        var (mean, min, high) = (new ContinuationBounds[max], new ContinuationBounds[max], new ContinuationBounds[max]);
        Span<double> lo = stackalloc double[hypotheses], hi = stackalloc double[hypotheses];
        for (var i = 0; i < max; i++)
        {
            lo.Clear();
            hi.Clear();
            foreach (var c in cases)
            {
                lo[c.Hypothesis] += c.Weight * c.Lo[i];
                hi[c.Hypothesis] += c.Weight * c.Hi[i];
            }
            double lows = 0, highs = 0, minLo = 1, minHi = 1, maxLo = 0, maxHi = 0;
            for (var h = 0; h < hypotheses; h++)
            {
                // the weights of a hypothesis sum to 1 up to rounding (7 x 1/7 is a little less); the same for both, or Lo > Hi
                var (l, u) = (lo[h] > 1 - 1e-12 ? 1 : lo[h], hi[h] > 1 - 1e-12 ? 1 : hi[h]);
                lows += l;
                highs += u;
                (minLo, minHi, maxLo, maxHi) = (Math.Min(minLo, l), Math.Min(minHi, u), Math.Max(maxLo, l), Math.Max(maxHi, u));
            }
            mean[i] = new ContinuationBounds(lows / hypotheses, highs / hypotheses);
            min[i] = new ContinuationBounds(minLo, minHi);
            high[i] = new ContinuationBounds(maxLo, maxHi);
        }
        return new ContinuationProof(mean, min, high, nodes, elapsed);
    }

    /// <summary>One position per bag hypothesis and completion of a short NEXT list.</summary>
    private static List<Case> Cases(ContinuationRootRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        const int max = ContinuationValueConstants.MaxN;
        var next = request.Next.Take(max).ToArray();
        if (request.Rows.Length != ContinuationValueConstants.RowCount) throw new ArgumentException("rows must have 40 entries");
        if ((uint)request.Current > 6 || (uint)request.Hold > 7 || next.Any(p => (uint)p > 6)) throw new ArgumentException("piece");
        if (next.Length < max - ContinuationQueueRootSearch.MaxMissingNext) throw new ArgumentException($"{next.Length} NEXT pieces");
        if (request.RemainingBagHypotheses.Count == 0) throw new ArgumentException("no bag hypothesis");
        var cases = new List<Case>();
        var dead = request.Rows.AsSpan(ContinuationValueConstants.Ceiling).IndexOfAnyExcept((ushort)0) >= 0;
        // Only a wrongly read board (for example during a clear) has a full row. The prunings do not hold for it, so nothing is claimed.
        var broken = request.Rows.Contains((ushort)0x3FF);
        var state = new ProverState { Board = ProverBoard.FromRows(request.Rows), Hold = request.Hold + (request.HoldUsed ? 8 : 0) };
        for (var h = 0; h < request.RemainingBagHypotheses.Count; h++)
        {
            var bag = request.RemainingBagHypotheses[h];
            if (bag is < 1 or > 127 || !ContinuationRootRequest.IsConsistent(bag, next)) throw new ArgumentException("bag hypothesis inconsistent with Next");
            var (window, left) = ((uint)request.Current, bag);
            for (var i = 0; i < next.Length; i++)
            {
                window |= (uint)next[i] << 4 * (i + 1);
                left = ContinuationQueueModel.BagAfter(left, next[i]);
            }
            Complete(h, next.Length, window, left, 1.0);
        }
        return cases;

        void Complete(int hypothesis, int known, uint window, int bag, double weight)
        {
            if (known == max)
            {
                var c = new Case { State = state with { Window = window, Bag = bag }, Hypothesis = hypothesis, Weight = weight, Searchable = !broken };
                // a cell above the ceiling is a dead end
                if (dead) c.Add(1, 0, 0);
                cases.Add(c);
                return;
            }
            for (var p = 0; p < 7; p++)
                if ((bag >> p & 1) != 0)
                    Complete(hypothesis, known + 1, window | (uint)p << 4 * (known + 1), ContinuationQueueModel.BagAfter(bag, p), weight / int.PopCount(bag));
        }
    }

    /// <summary>
    /// Uses the time until the position changes: goes on with the open bounds of the position, then with the positions after its most
    /// promising placements, until `cancellationToken` is cancelled or nothing is left (returns normally in both cases). The next
    /// Prove finds the results in the table. Prove waits while this runs, so cancel it first; it stops within about a millisecond.
    /// </summary>
    public void Ponder(ContinuationRootRequest request, int threads, CancellationToken cancellationToken)
    {
        if (threads is < 1 or > MaxThreads) throw new ArgumentException("threads");
        const int nextMoves = 6, nextLayers = 3;
        var cases = Cases(request);
        lock (_call)
        {
            if (cancellationToken.IsCancellationRequested) return;
            Run(cases, new ContinuationProofOptions(100, threads), Stopwatch.GetTimestamp(), cancellationToken); // also starts the workers
            var next = cases.Where(c => c.Searchable).SelectMany(c => _workers[0].Next(c.State, nextMoves))
                .Select(s => new Case { State = s, Hypothesis = 0, Weight = 1 }).ToList();
            for (var slice = 10.0; slice < 20_000 && !cancellationToken.IsCancellationRequested; slice *= 2)
            {
                foreach (var c in cases)
                    if (Enumerable.Range(1, nextLayers).Any(c.Open)) Run([c], new ContinuationProofOptions(slice * 10 / cases.Count, threads, nextLayers), Stopwatch.GetTimestamp(), cancellationToken);
                foreach (var c in next)
                {
                    if (cancellationToken.IsCancellationRequested) return;
                    if (Enumerable.Range(1, nextLayers).Any(c.Open)) Run([c], new ContinuationProofOptions(slice, threads, nextLayers), Stopwatch.GetTimestamp(), cancellationToken);
                }
            }
        }
    }

    private long Run(List<Case> cases, ContinuationProofOptions options, long start, CancellationToken token)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _table.NextAge();
        while (_workers.Count < options.Threads) _workers.Add(new ProverWorker(_table, _net, _workers.Count));
        var budget = options.BudgetMilliseconds >= int.MaxValue ? long.MaxValue / 4 : (long)(options.BudgetMilliseconds / 1000 * Stopwatch.Frequency);
        var end = start + budget;
        // the last part of the budget is kept for reading the bounds of unfinished searches from the table
        var searchEnd = end - Math.Min(budget / 20, Stopwatch.Frequency / 500);
        var nodes = _workers.Sum(w => w.Nodes);
        var jobs = Schedule(cases, options.MaxN).ToList();
        var at = new Lock();
        Parallel(options.Threads, w =>
        {
            for (var j = 0; j < jobs.Count; j++)
            {
                var job = jobs[j];
                ProverStop stop;
                lock (at)
                {
                    if (!job.Case.Open(job.N) || Stopwatch.GetTimestamp() >= searchEnd || token.IsCancellationRequested) continue;
                    if (job.Stop is null)
                    {
                        var now = Stopwatch.GetTimestamp();
                        job.Stop = new ProverStop(now + (long)((searchEnd - now) * Share(jobs, j)), token, options.Threads);
                    }
                    stop = job.Stop;
                }
                if (stop.Expired) continue;
                var (lo, hi) = w.Solve(job.Case.State, job.N, stop);
                lock (at)
                {
                    job.Case.Add(job.N, lo, hi);
                    if (hi - lo <= ProverWorker.Tolerance * 2) stop.Done = true;
                }
            }
        });
        var rest = new ProverStop(end, token);
        foreach (var c in cases)
            for (var n = 1; n <= options.MaxN; n++)
                if (c.Open(n))
                {
                    var (lo, hi) = _workers[0].Collect(c.State, n, 1, rest);
                    c.Add(n, lo, hi);
                }
        return _workers.Sum(w => w.Nodes) - nodes;
    }

    /// <summary>Every layer once from P_1 up, then whatever is open again with the time that is left.</summary>
    private static IEnumerable<Job> Schedule(List<Case> cases, int maxN)
    {
        for (var round = 0; round < 2; round++)
            for (var n = 1; n <= maxN; n++)
                foreach (var c in cases) yield return new Job { Case = c, N = n };
    }

    /// <summary>
    /// Part of the remaining time a job may use. While a lower P_n is open, a higher one is rarely proven to be 1, so it only gets the
    /// little time that shows a value of 0.
    /// </summary>
    private static double Share(List<Job> jobs, int index)
    {
        var job = jobs[index];
        var same = 0;
        for (var i = index; i < jobs.Count && jobs[i].N == job.N; i++) if (jobs[i].Case.Open(job.N)) same++;
        if (job.N > 1 && job.Case.Open(job.N - 1)) return 0.05 / Math.Max(same, 1);
        var later = false;
        for (var i = index + 1; i < jobs.Count && !later; i++) later = jobs[i].N != job.N && jobs[i].Case.Open(jobs[i].N);
        return (later ? 0.75 : 1.0) / Math.Max(same, 1);
    }

    // ------------------------------------------------------------------ threads

    /// <summary>
    /// A waiting thread per worker: starting pool threads takes too long for a budget of 20 ms. Below normal priority, as every other
    /// search thread of the app: the recognition and the game go first.
    /// </summary>
    private sealed class Helper
    {
        public readonly SemaphoreSlim Start = new(0), Finished = new(0);
        public Action? Work;
        public Exception? Error;

        public Helper(int id)
        {
            var thread = new Thread(() =>
            {
                while (true)
                {
                    Start.Wait();
                    if (Work is null) return;
                    try { Work(); } catch (Exception e) { Error = e; }
                    Finished.Release();
                }
            }, 16 << 20) { IsBackground = true, Name = $"prover-{id}", Priority = ThreadPriority.BelowNormal };
            thread.Start();
        }
    }

    private void Parallel(int threads, Action<ProverWorker> body)
    {
        while (_helpers.Count < threads) _helpers.Add(new Helper(_helpers.Count));
        for (var i = 0; i < threads; i++)
        {
            var worker = _workers[i];
            _helpers[i].Work = () => body(worker);
            _helpers[i].Start.Release();
        }
        Exception? error = null;
        for (var i = 0; i < threads; i++)
        {
            _helpers[i].Finished.Wait();
            error ??= _helpers[i].Error;
            _helpers[i].Error = null;
        }
        if (error is not null) throw new InvalidOperationException("prover thread failed", error);
    }

    public void Dispose()
    {
        lock (_call)
        {
            if (_disposed) return;
            _disposed = true;
            foreach (var h in _helpers)
            {
                h.Work = null;
                h.Start.Release();
            }
        }
    }
}
