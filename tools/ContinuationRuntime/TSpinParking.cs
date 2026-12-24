// Places for the pieces that a shown T-spin does not need: essential placements stay fixed, the free piece to be placed NOW gets a
// place chosen with the next T-spin in view, and later free pieces get no shown place yet (only a verified witness completion so the
// T-spin still holds by the full rules). After the first T-spin one next T-spin is told: concrete only when its T is visible, else a
// ready full T slot that survives the remaining visible pieces and waits for an unseen T.
//
// Order for the place (strictly lexicographic, no combined score):
//   1. next full T-spin with the remaining known pieces (double / triple before single, then fewer pieces);
//   2. a ready full T slot waiting for an unseen T (double / triple before single);
//   3. fewer holes, lower (peak height, then sum of squared column heights), and flatter (sum of adjacent height steps).
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace TetrioParity.ContinuationRuntime;

/// <summary>What is known about the T-spin after the first one.</summary>
public enum NextTSpinKind : byte
{
    None = 0,
    /// <summary>No T is visible after the first T-spin, and a full T-spin slot on After survives the remaining visible pieces.</summary>
    WaitingSlot = 1,
    /// <summary>A T is visible after the first T-spin, and ConcreteFind reaches a full T-spin with the remaining known pieces.</summary>
    Concrete = 2,
}

/// <summary>One T-spin slot on a board: T rotation 0..3, box origin (X, Y), Kind (1 mini, 2 full), Lines (1..3).</summary>
public readonly record struct TSpinSlot(int Rotation, int X, int Y, byte Kind, byte Lines);

/// <summary>The T-spin after the first one: ConcreteFind when its T is visible, Slot when waiting for an unseen T, or None.</summary>
public sealed record NextTSpin(NextTSpinKind Kind, TSpinFind? ConcreteFind, TSpinSlot? Slot)
{
    public static readonly NextTSpin None = new(NextTSpinKind.None, null, null);

    public static NextTSpin FromConcrete(in TSpinFind find)
    {
        var t = find.Way[find.Placements - 1];
        return new(NextTSpinKind.Concrete, find, new TSpinSlot(t.Rotation, t.X, t.Y, find.Kind, find.Lines));
    }

    public static NextTSpin FromWaiting(TSpinSlot slot) => new(NextTSpinKind.WaitingSlot, null, slot);
}

/// <summary>How spin-1 candidates are ranked across turns or within Select.</summary>
public enum ParkingPairRankMode : byte
{
    /// <summary>Full (spin #1, spin #2) pair ranking (default for TSpinParking).</summary>
    On = 0,
    /// <summary>Single-spin ranking using spin-#1 kind, SetupT, SetupClear, and post-spin-1 hygiene without spin-#2 lookahead.</summary>
    Single = 1,
    /// <summary>App TSpinFindSelection.Shown order without pair ranking.</summary>
    Off = 2,
}

/// <summary>How free pieces inside the first T-spin are placed.</summary>
public enum ParkingPlacesMode : byte
{
    /// <summary>Re-park free pieces using post-spin hygiene and next-T-spin lookahead (default for TSpinParking).</summary>
    On = 0,
    /// <summary>Re-park free pieces using only post-spin board hygiene without next-T-spin lookahead.</summary>
    Hygiene = 1,
    /// <summary>Keep the witness free-piece placement without re-parking.</summary>
    Off = 2,
}

/// <summary>Ablation switches controlling plan keeping, spin-pair ranking, and free-piece parking.</summary>
public readonly record struct ParkingAblationOptions(
    bool KeepPlan = true,
    ParkingPairRankMode PairRank = ParkingPairRankMode.On,
    ParkingPlacesMode ParkPlaces = ParkingPlacesMode.On)
{
    public static readonly ParkingAblationOptions Default = new();
}

/// <summary>
/// The numbers that ordered the chosen place, compared lexicographically (CompareTo &lt; 0 means this place is better; no overall score):
/// (1) NextFullRank (2 = concrete double/triple, 1 = concrete single, 0 = none), fewer NextPlacements, fewer NextPiecesDrawn, more NextLines;
/// (2) ReadySlotRank (2 = ready waiting double/triple slot, 1 = ready waiting single slot, 0 = none), more ReadySlotLines;
/// (3) fewer Holes, lower MaxHeight, lower HeightSquaredSum, lower Roughness.
/// </summary>
public readonly record struct ParkingReasons(
    int NextFullRank,
    int NextPlacements,
    int NextPiecesDrawn,
    int NextLines,
    int ReadySlotRank,
    int ReadySlotLines,
    int Holes,
    int MaxHeight,
    int HeightSquaredSum,
    int Roughness) : IComparable<ParkingReasons>
{
    public int CompareTo(ParkingReasons other)
    {
        if (NextFullRank != other.NextFullRank) return other.NextFullRank.CompareTo(NextFullRank);
        if (NextFullRank > 0)
        {
            if (NextPlacements != other.NextPlacements) return NextPlacements.CompareTo(other.NextPlacements);
            if (NextPiecesDrawn != other.NextPiecesDrawn) return NextPiecesDrawn.CompareTo(other.NextPiecesDrawn);
            if (NextLines != other.NextLines) return other.NextLines.CompareTo(NextLines);
        }
        if (ReadySlotRank != other.ReadySlotRank) return other.ReadySlotRank.CompareTo(ReadySlotRank);
        if (ReadySlotRank > 0 && ReadySlotLines != other.ReadySlotLines) return other.ReadySlotLines.CompareTo(ReadySlotLines);
        if (Holes != other.Holes) return Holes.CompareTo(other.Holes);
        if (MaxHeight != other.MaxHeight) return MaxHeight.CompareTo(other.MaxHeight);
        if (HeightSquaredSum != other.HeightSquaredSum) return HeightSquaredSum.CompareTo(other.HeightSquaredSum);
        return Roughness.CompareTo(other.Roughness);
    }

    public bool IsBetterThan(ParkingReasons other) => CompareTo(other) < 0;

    /// <summary>Holes, peak column height, sum of squared column heights, and sum of adjacent height differences on rows 0..19.</summary>
    public static (int Holes, int MaxHeight, int HeightSquaredSum, int Roughness) Hygiene(ReadOnlySpan<ushort> rows)
    {
        Span<int> heights = stackalloc int[10];
        Span<int> cells = stackalloc int[10];
        heights.Clear();
        cells.Clear();
        var limit = Math.Min(rows.Length, 20);
        for (var y = 0; y < limit; y++)
        {
            var r = rows[y];
            if (r == 0) continue;
            for (var m = (uint)(r & 0x3FF); m != 0; m &= m - 1)
            {
                var x = BitOperations.TrailingZeroCount(m);
                heights[x] = y + 1;
                cells[x]++;
            }
        }
        int holes = 0, maxH = 0, sq = 0, rough = 0;
        for (var x = 0; x < 10; x++)
        {
            var h = heights[x];
            holes += h - cells[x];
            if (h > maxH) maxH = h;
            sq += h * h;
            if (x > 0) rough += Math.Abs(h - heights[x - 1]);
        }
        return (holes, maxH, sq, rough);
    }
}

/// <summary>
/// One re-parked T-spin plan. Find holds the full verified witness way (step 0 has its chosen place; essential steps stay fixed;
/// later free steps carry a legal completion so Find replays to After). LaterFree has bit i set for free steps i &gt; 0, which get no
/// shown place yet. IsCut is true when the time budget or token stopped the search early.
/// </summary>
public sealed record ParkedTSpin(
    TSpinFind Find,
    byte Essential,
    byte LaterFree,
    TSpinRoot After,
    NextTSpin Next,
    ParkingReasons Reasons,
    bool IsCut)
{
    public TSpinWay Way => Find.Way;
    public bool PresentIsFree => (Essential & 1) == 0;
    public (int Piece, int Rotation, int X, int Y, bool UsesHold, bool Clears) PresentPlace => Find.Way[0];
    /// <summary>Steps with a place to show now: step 0 and every essential step; later free steps are left out.</summary>
    public byte ShownMask => (byte)(Essential | 1);
}

/// <summary>
/// Chooses the place of the present free piece of a T-spin and finds the T-spin after it. One instance is reused across turns (not
/// called concurrently on the same instance); every per-run buffer is cleared at the start of each run.
/// </summary>
public sealed class TSpinParking
{
    private const int T = 5, O = 3, Empty = 7, Unseen = 8;
    private const int MaxStep0 = 80, PerStep0Cap = 3, BeamCap = 64, MaxFinalists = 64;
    private const int NextBeamCap = 48, FreeChoicesPerNode = 8, WaitBeamCap = 4;
    private const int MaxSelectPlans = 4;

    private readonly int _threads;
    private readonly TSpinPatternSearch _describe = new();
    private readonly Planes _mainSetup = new(), _mainSpin = new();
    private readonly WorkerScratch[] _workers;
    private readonly ParallelOptions _parallelOptions;
    private readonly (bool Done, NextTSpin Next, ParkingReasons Reasons, bool Cut)[] _results = new (bool, NextTSpin, ParkingReasons, bool)[MaxFinalists];
    private readonly List<BeamNode> _beamCur = [], _beamNext = [];
    private readonly HashSet<(Board, uint)> _beamSeen = [];
    private readonly Dictionary<int, int> _perGroup = [];
    private readonly Dictionary<(Board, byte, bool, byte), Finalist> _uniqueAfter = [];
    private readonly List<Finalist> _finalists = [];
    private readonly List<TSpinFind> _rawFinds = [], _allFinds = [], _pool = [], _orderedFinds = [];
    private readonly Dictionary<(TSpinSlot, byte, TSpinFacts), TSpinFind> _bySlotFacts = [];
    private readonly HashSet<(TSpinSlot, uint)> _seenGroups = [];
    private readonly List<(TSpinFind Find, byte Essential, TSpinSlot Slot, int EssAddedHoles)> _uniqueShortlist = [];
    private readonly List<(TSpinFind Find, byte Essential)> _shortlistResult = new(MaxSelectPlans);
    private SavedPlan? _savedPlan;
    private int _minAfterHoles;
    private bool _preferSlotHintInPreOrder = true;

    private sealed record SavedPlan(TSpinRoot Root, ParkedTSpin Plan);

    public TSpinParking(int threads = 1)
    {
        _threads = Math.Clamp(threads, 1, 64);
        _workers = Enumerable.Range(0, _threads).Select(_ => new WorkerScratch()).ToArray();
        _parallelOptions = new ParallelOptions { MaxDegreeOfParallelism = _threads };
    }

    public int Threads => _threads;

    /// <summary>Clears any plan remembered across consecutive Select calls when starting an independent game.</summary>
    public void ResetPlan() => _savedPlan = null;

    /// <summary>Counters of the last run: forward beam nodes, unique post-boards, concrete T2 searches, waiting-slot checks, full replays.</summary>
    public (long BeamNodes, long Finalists, long ConcreteSearches, long WaitingChecks, long Replays) LastRun { get; private set; }

    /// <summary>True when a T is visible among root.Current, root.Hold (if HoldKnown), or root.Next.</summary>
    public static bool HasVisibleT(TSpinRoot root)
    {
        ArgumentNullException.ThrowIfNull(root);
        if (root.Current == T || root.HoldKnown && root.Hold == T) return true;
        for (var i = 0; i < root.Next.Length; i++) if (root.Next[i] == T) return true;
        return false;
    }

    public ParkedTSpin? Park(TSpinRoot root, in TSpinPattern pattern, TimeSpan budget, CancellationToken token = default) =>
        Park(root, new TSpinFind(pattern.Way, pattern.Placements, pattern.Kind, pattern.Lines, pattern.Facts), pattern.Essential, budget, token);

    public ParkedTSpin? Park(TSpinRoot root, in TSpinFind find, TimeSpan budget, CancellationToken token = default) =>
        Park(root, find, budget, ParkingPlacesMode.On, token);

    /// <summary>Parks an explicit T-spin find with the requested free-piece parking mode (used by Selection + Park ablations).</summary>
    public ParkedTSpin? Park(TSpinRoot root, in TSpinFind find, TimeSpan budget, ParkingPlacesMode parkPlaces, CancellationToken token = default)
    {
        ArgumentNullException.ThrowIfNull(root);
        ResetRunState();
        if (token.IsCancellationRequested || !ValidRoot(root) || find.Placements is < 1 or > TSpinWay.Most) return null;
        var f = find;
        var (essential, _) = _describe.Describe(root, f);
        return ParkCore(
            root,
            f,
            essential,
            DeadlineFrom(budget),
            token,
            preferredNextSlot: null,
            allowRepark: parkPlaces != ParkingPlacesMode.Off,
            evaluateNext: parkPlaces == ParkingPlacesMode.On);
    }

    public ParkedTSpin? Park(TSpinRoot root, in TSpinFind find, byte essential, TimeSpan budget, CancellationToken token = default, TSpinSlot? preferredNextSlot = null)
    {
        ArgumentNullException.ThrowIfNull(root);
        ResetRunState();
        if (token.IsCancellationRequested) return null;
        return ParkCore(root, find, essential, DeadlineFrom(budget), token, preferredNextSlot);
    }

    /// <summary>Re-evaluates After and NextTSpin for an already-chosen way without moving its free-piece placements.</summary>
    public ParkedTSpin? RefreshNext(TSpinRoot root, in TSpinFind find, byte essential, TSpinSlot? preferredNextSlot, TimeSpan budget, CancellationToken token = default)
    {
        ArgumentNullException.ThrowIfNull(root);
        ResetRunState();
        if (token.IsCancellationRequested) return null;
        return ParkCore(root, find, essential, DeadlineFrom(budget), token, preferredNextSlot, allowRepark: false, evaluateNext: true);
    }

    /// <summary>Compares two parked plans on root (&lt; 0 when candidate is substantively better than current, 0 when tied in quality, &gt; 0 when worse).</summary>
    public static int ComparePlans(TSpinRoot root, ParkedTSpin candidate, ParkedTSpin current, TSpinSlot? promotedSlot = null)
    {
        ArgumentNullException.ThrowIfNull(root);
        ArgumentNullException.ThrowIfNull(candidate);
        ArgumentNullException.ThrowIfNull(current);
        var rootHoles = BoardHolesOfRows(root.Rows);
        var candKey = MakePlanRankKey(rootHoles, promotedSlot, candidate);
        var curKey = MakePlanRankKey(rootHoles, promotedSlot, current);
        return candKey.CompareQuality(curKey);
    }

    /// <summary>
    /// Chooses and parks the best T-spin plan from the store: keeps the previously chosen plan (first T-spin and next-spin parking target)
    /// across turns unless a clearly better kind appears without adding holes; among equal T-spins prefers the pair (this T-spin, next T-spin)
    /// with more doubles and triples; avoids creating holes; and treats HOLD without penalty as a parking place.
    /// </summary>
    public ParkedTSpin? Select(TSpinFindStore store, TimeSpan budget, CancellationToken token = default, int minimumLines = 0, TSpinSlot? promotedSlot = null) =>
        SelectCore(store, budget, ParkingAblationOptions.Default, token, minimumLines, minKindTier: 0, promotedSlot);

    /// <summary>Selects and parks the best clean plan strictly above minKindTier directly from store without building an intermediate store.</summary>
    public ParkedTSpin? SelectBetterKind(TSpinFindStore store, int minKindTier, TimeSpan budget, CancellationToken token = default, int minimumLines = 0) =>
        SelectCore(store, budget, ParkingAblationOptions.Default, token, minimumLines, minKindTier);

    /// <summary>Select with explicit ablation controls for plan keeping, spin-pair ranking, and free-piece parking.</summary>
    public ParkedTSpin? Select(TSpinFindStore store, TimeSpan budget, ParkingAblationOptions ablation, CancellationToken token = default, int minimumLines = 0) =>
        SelectCore(store, budget, ablation, token, minimumLines, minKindTier: 0);

    private ParkedTSpin? SelectCore(TSpinFindStore store, TimeSpan budget, ParkingAblationOptions ablation, CancellationToken token, int minimumLines, int minKindTier, TSpinSlot? promotedSlotHint = null)
    {
        ArgumentNullException.ThrowIfNull(store);
        if (ablation.PairRank == ParkingPairRankMode.Off)
            throw new ArgumentOutOfRangeException(nameof(ablation), "ParkingPairRankMode.Off uses TSpinFindSelection order rather than TSpinParking.Select.");

        ResetRunState();
        if (!ablation.KeepPlan) _savedPlan = null;
        if (token.IsCancellationRequested || !ValidRoot(store.Root)) return null;
        var root = store.Root;
        var deadline = DeadlineFrom(budget);
        var usePairInRank = ablation.PairRank == ParkingPairRankMode.On;
        var allowRepark = ablation.ParkPlaces != ParkingPlacesMode.Off;
        var evaluateNext = ablation.ParkPlaces == ParkingPlacesMode.On || (ablation.ParkPlaces == ParkingPlacesMode.Off && usePairInRank);
        var evaluateWinnerNext = ablation.ParkPlaces == ParkingPlacesMode.Hygiene && usePairInRank;

        var read = 0;
        store.Since(ref read, _rawFinds);
        var all = _allFinds;
        for (var i = 0; i < _rawFinds.Count; i++)
        {
            var f = _rawFinds[i];
            if (f.Lines >= minimumLines && f.Placements is >= 1 and <= TSpinWay.Most &&
                (minKindTier <= 0 || ((f.Facts & TSpinFacts.SetupT) == 0 && KindTier(f.Kind, f.Lines) > minKindTier)))
                all.Add(f);
        }
        if (all.Count == 0)
        {
            _savedPlan = null;
            return null;
        }

        var rootHoles = BoardHolesOfRows(root.Rows);

        TSpinFind? keptSpin1 = null;
        byte keptEss = 0;
        TSpinSlot? preferredNextSlot = null;
        TSpinSlot? promotedSlot = promotedSlotHint;
        TSpinFind? promotedConcrete = null;

        if (ablation.KeepPlan && _savedPlan is { } prev)
        {
            var expectedNow = TSpinWays.Play(prev.Root, prev.Plan.Way, 1);
            if (expectedNow is not null && TSpinWays.Same(expectedNow, root))
            {
                if (prev.Plan.Find.Placements >= 2 && prev.Plan.Find.Kind >= 2 && prev.Plan.Find.Lines >= minimumLines)
                {
                    if (TryShiftPlan(root, prev.Plan, out var shiftedFind, out var shiftedEss))
                    {
                        var targetSlot = TargetSlotOf(shiftedFind);
                        var bestShorter = shiftedFind;
                        var foundShorter = false;
                        foreach (var f in all)
                        {
                            if (f.Placements < shiftedFind.Placements
                                && (f.Facts & TSpinFacts.SetupT) == 0
                                && TargetSlotOf(f) == targetSlot
                                && (!foundShorter || BetterShorterSameSlot(f, bestShorter))
                                && TSpinWays.Play(root, f.Way, f.Placements) is not null)
                            {
                                bestShorter = f;
                                foundShorter = true;
                            }
                        }
                        if (foundShorter)
                        {
                            shiftedFind = bestShorter;
                            (shiftedEss, _) = _describe.Describe(root, bestShorter);
                        }
                        keptSpin1 = shiftedFind;
                        keptEss = shiftedEss;
                        preferredNextSlot = evaluateNext ? prev.Plan.Next.Slot : null;
                    }
                }
                else if (usePairInRank && prev.Plan.Find.Placements == 1 && prev.Plan.Next.Slot is { Kind: 2 } pSlot && pSlot.Lines >= minimumLines)
                {
                    promotedSlot = pSlot;
                    if (prev.Plan.Next.Kind == NextTSpinKind.Concrete && prev.Plan.Next.ConcreteFind is { } cf
                        && cf.Lines >= minimumLines
                        && TryAdjustForHoldUsed(root, cf, out var adjCf)
                        && TSpinWays.Play(root, adjCf.Way, adjCf.Placements) is not null)
                    {
                        promotedConcrete = adjCf;
                    }
                }
            }
            else
            {
                _savedPlan = null;
            }
        }

        long totalBeam = 0, totalFin = 0, totalConcrete = 0, totalWait = 0, totalReplays = 0;
        ParkedTSpin? RunCandidate(in TSpinFind f, byte ess, long subDeadline, TSpinSlot? prefNext)
        {
            ResetCoreBuffers();
            foreach (var w in _workers) w.Reset();
            var res = ParkCore(root, f, ess, subDeadline, token, prefNext, allowRepark, evaluateNext, evaluateWinnerNext);
            totalBeam += LastRun.BeamNodes;
            totalFin += LastRun.Finalists;
            totalConcrete += LastRun.ConcreteSearches;
            totalWait += LastRun.WaitingChecks;
            totalReplays += LastRun.Replays;
            LastRun = (totalBeam, totalFin, totalConcrete, totalWait, totalReplays);
            return res;
        }

        ParkedTSpin? SaveIfEnabled(ParkedTSpin? p)
        {
            _savedPlan = ablation.KeepPlan && p is not null ? new SavedPlan(CloneRoot(root), p) : null;
            return p;
        }

        ParkedTSpin? keptParked = null;
        if (keptSpin1 is { } kFind)
        {
            var keptTier = KindTier(kFind.Kind, kFind.Lines);
            var hasClearlyBetterKind = false;
            foreach (var f in all)
            {
                if ((f.Facts & TSpinFacts.SetupT) == 0 && KindTier(f.Kind, f.Lines) > keptTier)
                {
                    hasClearlyBetterKind = true;
                    break;
                }
            }

            var now0 = Stopwatch.GetTimestamp();
            var firstDeadline = hasClearlyBetterKind && deadline < long.MaxValue
                ? now0 + Math.Max(1, (deadline - now0) / 2)
                : deadline;
            keptParked = RunCandidate(kFind, keptEss, firstDeadline, preferredNextSlot);
            if (!hasClearlyBetterKind && keptParked is not null)
                return SaveIfEnabled(keptParked);
        }

        var shortlist = BuildSelectShortlist(root, rootHoles, all, keptParked?.Find, promotedSlot, promotedConcrete, token);
        if (shortlist.Count == 0)
            return SaveIfEnabled(keptParked);

        ParkedTSpin? best = keptParked;
        PlanRankKey bestKey = best is not null ? MakePlanRankKey(rootHoles, promotedSlot, best, usePairInRank) : default;
        var keptNewHoles = keptParked is not null ? bestKey.NewHoles : int.MaxValue;
        var keptKindTier = keptParked is not null ? KindTier(keptParked.Find.Kind, keptParked.Find.Lines) : 0;

        for (var i = 0; i < shortlist.Count; i++)
        {
            if (token.IsCancellationRequested) return best;
            var nowTicks = Stopwatch.GetTimestamp();
            if (best is not null && nowTicks >= deadline) break;
            var remPlans = shortlist.Count - i;
            var subDeadline = deadline == long.MaxValue ? long.MaxValue : nowTicks + Math.Max(1, (deadline - nowTicks) / remPlans);
            var (candFind, candEss) = shortlist[i];
            var prefNext = evaluateNext && promotedSlot is { } ps && TargetSlotOf(candFind) == ps ? preferredNextSlot : null;
            var parked = RunCandidate(candFind, candEss, subDeadline, prefNext);
            if (parked is null) continue;

            var candKey = MakePlanRankKey(rootHoles, promotedSlot, parked, usePairInRank);
            if (keptParked is not null)
            {
                var candTier = KindTier(parked.Find.Kind, parked.Find.Lines);
                if (candTier <= keptKindTier || candKey.NewHoles > keptNewHoles || (parked.Find.Facts & TSpinFacts.SetupT) != 0)
                    continue;
                if (ReferenceEquals(best, keptParked) || candKey.IsBetterThan(bestKey))
                {
                    best = parked;
                    bestKey = candKey;
                }
                continue;
            }

            if (best is null || candKey.IsBetterThan(bestKey))
            {
                best = parked;
                bestKey = candKey;
            }
        }

        if (!token.IsCancellationRequested)
            return SaveIfEnabled(best);
        return best;
    }

    private List<(TSpinFind Find, byte Essential)> BuildSelectShortlist(
        TSpinRoot root,
        int rootHoles,
        List<TSpinFind> all,
        TSpinFind? activeKept,
        TSpinSlot? promotedSlot,
        TSpinFind? promotedConcrete,
        CancellationToken token)
    {
        var pool = _pool;
        pool.Clear();
        if (activeKept is { } kf)
        {
            var minTier = KindTier(kf.Kind, kf.Lines);
            foreach (var f in all)
                if ((f.Facts & TSpinFacts.SetupT) == 0 && KindTier(f.Kind, f.Lines) > minTier)
                    pool.Add(f);
            if (pool.Count == 0) { _shortlistResult.Clear(); return _shortlistResult; }
        }
        else
        {
            bool hasFull = false, hasCleanFull = false;
            foreach (var f in all)
                if (f.Kind >= 2)
                {
                    hasFull = true;
                    if ((f.Facts & TSpinFacts.SetupT) == 0) hasCleanFull = true;
                }

            if (hasFull)
            {
                foreach (var f in all)
                    if (f.Kind >= 2 && (!hasCleanFull || (f.Facts & TSpinFacts.SetupT) == 0))
                        pool.Add(f);
                if (promotedConcrete is { Kind: >= 2 } pc && (!hasCleanFull || (pc.Facts & TSpinFacts.SetupT) == 0))
                    pool.Add(pc);
            }
            else
            {
                // Only minis exist: prefer ways whose present placement does not spend T (e.g. parks T in HOLD).
                var hasNonTFirst = false;
                foreach (var f in all)
                    if (f.Way[0].Piece != T) { hasNonTFirst = true; break; }
                foreach (var f in all)
                    if (!hasNonTFirst || f.Way[0].Piece != T)
                        pool.Add(f);
            }
        }

        var bySlotFacts = _bySlotFacts;
        bySlotFacts.Clear();
        foreach (var f in pool)
        {
            var key = (TargetSlotOf(f), f.Placements, f.Facts);
            if (!bySlotFacts.TryGetValue(key, out var cur)
                || (f.Way.Low != cur.Way.Low ? f.Way.Low < cur.Way.Low : f.Way.High < cur.Way.High))
            {
                bySlotFacts[key] = f;
            }
        }

        var ordered = _orderedFinds;
        ordered.Clear();
        ordered.AddRange(bySlotFacts.Values);
        ordered.Sort((a, b) =>
        {
            var ta = KindTier(a.Kind, a.Lines);
            var tb = KindTier(b.Kind, b.Lines);
            if (ta != tb) return tb.CompareTo(ta);
            var sta = (a.Facts & TSpinFacts.SetupT) != 0 ? 1 : 0;
            var stb = (b.Facts & TSpinFacts.SetupT) != 0 ? 1 : 0;
            if (sta != stb) return sta.CompareTo(stb);
            if (promotedSlot is { } ps)
            {
                var pa = TargetSlotOf(a) == ps ? 0 : 1;
                var pb = TargetSlotOf(b) == ps ? 0 : 1;
                if (pa != pb) return pa.CompareTo(pb);
            }
            if (a.Placements != b.Placements) return a.Placements.CompareTo(b.Placements);
            var sca = (a.Facts & TSpinFacts.SetupClear) != 0 ? 1 : 0;
            var scb = (b.Facts & TSpinFacts.SetupClear) != 0 ? 1 : 0;
            if (sca != scb) return sca.CompareTo(scb);
            var tka = (a.Facts & TSpinFacts.Tuck) != 0 ? 1 : 0;
            var tkb = (b.Facts & TSpinFacts.Tuck) != 0 ? 1 : 0;
            if (tka != tkb) return tka.CompareTo(tkb);
            return a.Way.Low != b.Way.Low ? a.Way.Low.CompareTo(b.Way.Low) : a.Way.High.CompareTo(b.Way.High);
        });

        var seenGroups = _seenGroups;
        seenGroups.Clear();
        Span<int> perTierTried = stackalloc int[5];
        perTierTried.Clear();
        var unique = _uniqueShortlist;
        unique.Clear();
        foreach (var f in ordered)
        {
            if (token.IsCancellationRequested) break;
            var tier = KindTier(f.Kind, f.Lines);
            var slot = TargetSlotOf(f);
            var isPromoted = promotedSlot is { } ps && slot == ps;
            if (!isPromoted && perTierTried[tier] >= 16) continue;
            if (TSpinWays.Play(root, f.Way, f.Placements) is not { } wAfter) continue;
            perTierTried[tier]++;
            var (ess, grp) = _describe.Describe(root, f);
            if (!seenGroups.Add((slot, grp))) continue;
            var maskAll = (1 << f.Placements) - 1;
            var essNorm = (byte)((ess | (1 << (f.Placements - 1))) & maskAll);
            var essAddedHoles = essNorm == maskAll ? Math.Max(0, BoardHolesOfRows(wAfter.Rows) - rootHoles) : 0;
            unique.Add((f, essNorm, slot, essAddedHoles));
        }

        unique.Sort((a, b) =>
        {
            var ha0 = a.EssAddedHoles == 0 ? 0 : 1;
            var hb0 = b.EssAddedHoles == 0 ? 0 : 1;
            if (ha0 != hb0) return ha0.CompareTo(hb0);
            if (a.EssAddedHoles != b.EssAddedHoles) return a.EssAddedHoles.CompareTo(b.EssAddedHoles);
            var ta = KindTier(a.Find.Kind, a.Find.Lines);
            var tb = KindTier(b.Find.Kind, b.Find.Lines);
            if (ta != tb) return tb.CompareTo(ta);
            if (promotedSlot is { } ps)
            {
                var pa = a.Slot == ps ? 0 : 1;
                var pb = b.Slot == ps ? 0 : 1;
                if (pa != pb) return pa.CompareTo(pb);
            }
            if (a.Find.Placements != b.Find.Placements) return a.Find.Placements.CompareTo(b.Find.Placements);
            var sca = (a.Find.Facts & TSpinFacts.SetupClear) != 0 ? 1 : 0;
            var scb = (b.Find.Facts & TSpinFacts.SetupClear) != 0 ? 1 : 0;
            if (sca != scb) return sca.CompareTo(scb);
            return a.Find.Way.Low != b.Find.Way.Low ? a.Find.Way.Low.CompareTo(b.Find.Way.Low) : a.Find.Way.High.CompareTo(b.Find.Way.High);
        });

        var result = _shortlistResult;
        result.Clear();
        for (var i = 0; i < Math.Min(3, unique.Count); i++)
            result.Add((unique[i].Find, unique[i].Essential));

        if (unique.Count > 3 && result.Count < MaxSelectPlans)
        {
            var addedSpecial = false;
            if (promotedSlot is { } ps && !result.Any(r => TargetSlotOf(r.Find) == ps))
            {
                var idx = unique.FindIndex(3, u => u.Slot == ps);
                if (idx >= 3) { result.Add((unique[idx].Find, unique[idx].Essential)); addedSpecial = true; }
            }
            if (!addedSpecial && result.All(r => r.Find.Lines >= 2 && r.Find.Placements >= 3))
            {
                var idx = unique.FindIndex(3, u => u.Find.Kind >= 2 && u.Find.Lines == 1 && u.Find.Placements <= 2 && u.EssAddedHoles == 0);
                if (idx >= 3) { result.Add((unique[idx].Find, unique[idx].Essential)); addedSpecial = true; }
            }
            if (!addedSpecial)
                result.Add((unique[3].Find, unique[3].Essential));
        }

        if (result.Count == 0 && activeKept is null && !token.IsCancellationRequested)
        {
            ordered.Clear();
            ordered.AddRange(all);
            ordered.Sort(static (a, b) => a.Placements != b.Placements ? a.Placements.CompareTo(b.Placements)
                : a.Way.Low != b.Way.Low ? a.Way.Low.CompareTo(b.Way.Low) : a.Way.High.CompareTo(b.Way.High));
            foreach (var f in ordered)
            {
                if (TSpinWays.Play(root, f.Way, f.Placements) is null) continue;
                var (ess, _) = _describe.Describe(root, f);
                result.Add((f, ess));
                break;
            }
        }
        return result;
    }

    private static TSpinRoot CloneRoot(TSpinRoot root) =>
        new((ushort[])root.Rows.Clone(), root.Current, root.Hold, root.HoldUsed, root.HoldKnown, (byte[])root.Next.Clone());

    private static TSpinSlot TargetSlotOf(in TSpinFind find)
    {
        var t = find.Way[find.Placements - 1];
        return new TSpinSlot(t.Rotation, t.X, t.Y, find.Kind, find.Lines);
    }

    private static int KindTier(byte kind, byte lines) =>
        kind < 2 ? 1 : 1 + Math.Clamp((int)lines, 1, 3);

    private static bool BetterShorterSameSlot(in TSpinFind a, in TSpinFind b)
    {
        if (a.Placements != b.Placements) return a.Placements < b.Placements;
        var sca = (a.Facts & TSpinFacts.SetupClear) != 0 ? 1 : 0;
        var scb = (b.Facts & TSpinFacts.SetupClear) != 0 ? 1 : 0;
        if (sca != scb) return sca < scb;
        var tka = (a.Facts & TSpinFacts.Tuck) != 0 ? 1 : 0;
        var tkb = (b.Facts & TSpinFacts.Tuck) != 0 ? 1 : 0;
        if (tka != tkb) return tka < tkb;
        return a.Way.Low != b.Way.Low ? a.Way.Low < b.Way.Low : a.Way.High < b.Way.High;
    }

    private static int BoardHolesOfRows(ReadOnlySpan<ushort> rows)
    {
        Span<uint> cols = stackalloc uint[10];
        RowsToCols(rows, cols);
        return HygieneCols(cols).Holes;
    }

    private static bool TryShiftPlan(TSpinRoot now, ParkedTSpin prevPlan, out TSpinFind shifted, out byte shiftedEss)
    {
        shifted = default;
        shiftedEss = 0;
        var rem = prevPlan.Find.Placements - 1;
        if (rem < 1) return false;
        var way = new TSpinWay(prevPlan.Way.Low >> 16 | prevPlan.Way.High << 48, prevPlan.Way.High >> 16);
        if (now.HoldUsed)
        {
            if (!way[0].UsesHold) return false;
            way = way with { Low = way.Low & ~(1UL << 14) };
        }
        if (TSpinWays.Play(now, way, rem) is null) return false;
        var facts = TSpinWays.Facts(now, way, rem);
        shifted = new TSpinFind(way, (byte)rem, prevPlan.Find.Kind, prevPlan.Find.Lines, facts);
        shiftedEss = (byte)(prevPlan.Essential >> 1);
        return true;
    }

    private static bool TryAdjustForHoldUsed(TSpinRoot now, in TSpinFind find, out TSpinFind adjusted)
    {
        adjusted = find;
        if (!now.HoldUsed) return true;
        if (!find.Way[0].UsesHold) return false;
        var way = find.Way with { Low = find.Way.Low & ~(1UL << 14) };
        adjusted = new TSpinFind(way, find.Placements, find.Kind, find.Lines, TSpinWays.Facts(now, way, find.Placements));
        return true;
    }

    private static int ComputeNewHoles(int rootHoles, ParkedTSpin p)
    {
        var after1Holes = p.Reasons.Holes;
        int resolvedHoles;
        if (p.Next.Kind == NextTSpinKind.Concrete && p.Next.ConcreteFind is { } cf)
        {
            var after2 = TSpinWays.Play(p.After, cf.Way, cf.Placements);
            resolvedHoles = after2 is not null ? BoardHolesOfRows(after2.Rows) : after1Holes;
        }
        else if (p.Next.Kind == NextTSpinKind.WaitingSlot && p.Next.Slot is { } ws)
        {
            Span<uint> c1 = stackalloc uint[10], c2 = stackalloc uint[10];
            RowsToCols(p.After.Rows, c1);
            Planes.Apply(c1, T, ws.Rotation, ws.X, ws.Y, c2);
            resolvedHoles = HygieneCols(c2).Holes;
        }
        else
        {
            resolvedHoles = after1Holes;
        }

        var permNew = Math.Max(0, resolvedHoles - rootHoles);
        var readyNext = (p.Reasons.NextFullRank > 0 && p.Reasons.NextPlacements == 1) || p.Reasons.ReadySlotRank > 0;
        var immNew = readyNext && permNew == 0 ? 0 : Math.Max(0, after1Holes - rootHoles);
        return Math.Max(permNew, immNew);
    }

    private readonly record struct PlanRankKey(
        int Full,
        int DeferMiniT,
        int NoSetupT,
        int NewHoles,
        int PairDT,
        int ConcreteDT,
        int ConcreteSpins,
        int ThisDT,
        int Spin1Lines,
        int IsPromoted,
        int PairLines,
        int Placements,
        ParkingReasons Reasons,
        int SavedHoldT,
        int NoSetupClear,
        ulong WayLow,
        ulong WayHigh)
    {
        public int CompareQuality(in PlanRankKey other)
        {
            if (Full != other.Full) return other.Full.CompareTo(Full);
            if (DeferMiniT != other.DeferMiniT) return other.DeferMiniT.CompareTo(DeferMiniT);
            if (NoSetupT != other.NoSetupT) return other.NoSetupT.CompareTo(NoSetupT);
            var zA = NewHoles == 0 ? 1 : 0;
            var zB = other.NewHoles == 0 ? 1 : 0;
            if (zA != zB) return zB.CompareTo(zA);
            if (NewHoles != other.NewHoles) return NewHoles.CompareTo(other.NewHoles);
            if (PairDT != other.PairDT) return other.PairDT.CompareTo(PairDT);
            if (ConcreteDT != other.ConcreteDT) return other.ConcreteDT.CompareTo(ConcreteDT);
            if (ConcreteSpins != other.ConcreteSpins) return other.ConcreteSpins.CompareTo(ConcreteSpins);
            if (ThisDT != other.ThisDT) return other.ThisDT.CompareTo(ThisDT);
            if (Spin1Lines != other.Spin1Lines) return other.Spin1Lines.CompareTo(Spin1Lines);
            if (IsPromoted != other.IsPromoted) return other.IsPromoted.CompareTo(IsPromoted);
            if (PairLines != other.PairLines) return other.PairLines.CompareTo(PairLines);
            if (Placements != other.Placements) return Placements.CompareTo(other.Placements);
            var rc = Reasons.CompareTo(other.Reasons);
            if (rc != 0) return rc;
            if (SavedHoldT != other.SavedHoldT) return other.SavedHoldT.CompareTo(SavedHoldT);
            return other.NoSetupClear.CompareTo(NoSetupClear);
        }

        public bool IsBetterThan(in PlanRankKey other)
        {
            var c = CompareQuality(other);
            if (c != 0) return c < 0;
            return WayLow != other.WayLow ? WayLow < other.WayLow : WayHigh < other.WayHigh;
        }
    }

    private static PlanRankKey MakePlanRankKey(int rootHoles, TSpinSlot? promotedSlot, ParkedTSpin p, bool usePairRank = true)
    {
        var full = p.Find.Kind >= 2 ? 1 : 0;
        var deferMiniT = full == 0 && p.PresentPlace.Piece != T ? 1 : 0;
        var noSetupT = (p.Find.Facts & TSpinFacts.SetupT) == 0 ? 1 : 0;
        var newHoles = usePairRank ? ComputeNewHoles(rootHoles, p) : Math.Max(0, p.Reasons.Holes - rootHoles);
        var thisDT = full > 0 && p.Find.Lines >= 2 ? 1 : 0;
        var nextConcreteFull = usePairRank && p.Reasons.NextFullRank > 0 ? 1 : 0;
        var nextConcreteDT = usePairRank && p.Reasons.NextFullRank >= 2 ? 1 : 0;
        var nextReadyDT = usePairRank && p.Reasons.ReadySlotRank >= 2 ? 1 : 0;
        var pairDT = thisDT + nextConcreteDT + nextReadyDT;
        var concreteDT = thisDT + nextConcreteDT;
        var concreteSpins = full + nextConcreteFull;
        var nextLines = !usePairRank ? 0 : p.Reasons.NextFullRank > 0 ? p.Reasons.NextLines : p.Reasons.ReadySlotRank > 0 ? p.Reasons.ReadySlotLines : 0;
        var isPromoted = usePairRank && promotedSlot is { } ps && TargetSlotOf(p.Find) == ps ? 1 : 0;
        var reasons = usePairRank
            ? p.Reasons
            : p.Reasons with { NextFullRank = 0, NextPlacements = 0, NextPiecesDrawn = 0, NextLines = 0, ReadySlotRank = 0, ReadySlotLines = 0 };
        var savedHoldT = p.After.HoldKnown && p.After.Hold == T ? 1 : 0;
        var noSetupClear = (p.Find.Facts & TSpinFacts.SetupClear) == 0 ? 1 : 0;
        return new PlanRankKey(
            full,
            deferMiniT,
            noSetupT,
            newHoles,
            pairDT,
            concreteDT,
            concreteSpins,
            thisDT,
            p.Find.Lines,
            isPromoted,
            p.Find.Lines + nextLines,
            p.Find.Placements,
            reasons,
            savedHoldT,
            noSetupClear,
            p.Find.Way.Low,
            p.Find.Way.High);
    }

    private void ResetRunState()
    {
        LastRun = default;
        _rawFinds.Clear();
        _allFinds.Clear();
        _pool.Clear();
        _bySlotFacts.Clear();
        _orderedFinds.Clear();
        _seenGroups.Clear();
        _uniqueShortlist.Clear();
        _shortlistResult.Clear();
        ResetCoreBuffers();
        foreach (var w in _workers) w.Reset();
    }

    private void ResetCoreBuffers()
    {
        _beamCur.Clear();
        _beamNext.Clear();
        _beamSeen.Clear();
        _perGroup.Clear();
        _uniqueAfter.Clear();
        _finalists.Clear();
        _mainSetup.Reset();
        _mainSpin.Reset();
    }

    private static long DeadlineFrom(TimeSpan budget)
    {
        var now = Stopwatch.GetTimestamp();
        if (budget <= TimeSpan.Zero) return now;
        if (budget >= TimeSpan.FromHours(1)) return long.MaxValue;
        return now + (long)(budget.TotalSeconds * Stopwatch.Frequency);
    }

    private static bool ValidRoot(TSpinRoot root)
    {
        if (root.Rows is null || root.Rows.Length < 20 || root.Next is null) return false;
        if (root.Current > Empty || root.Hold > Empty) return false;
        for (var i = 0; i < root.Next.Length; i++) if (root.Next[i] >= Empty) return false;
        for (var y = 0; y < 20; y++) if (root.Rows[y] == 0x3FF) return false;
        for (var y = 20; y < root.Rows.Length; y++) if (root.Rows[y] != 0) return false;
        return true;
    }

    private ParkedTSpin? ParkCore(
        TSpinRoot root,
        TSpinFind find,
        byte essential,
        long deadline,
        CancellationToken token,
        TSpinSlot? preferredNextSlot = null,
        bool allowRepark = true,
        bool evaluateNext = true,
        bool evaluateWinnerNext = false)
    {
        if (!ValidRoot(root) || find.Placements is < 1 or > TSpinWay.Most || find.Kind is < 1 or > 2 || find.Lines is < 1 or > 3)
            return null;

        var n = (int)find.Placements;
        var maskAll = (1 << n) - 1;
        essential = (byte)((essential | (1 << (n - 1))) & maskAll);
        var laterFree = (byte)(~essential & maskAll & ~1);
        var slotStep = find.Way[n - 1];
        if (slotStep.Piece != T) return null;
        var targetSlot = new TSpinSlot(slotStep.Rotation, slotStep.X, slotStep.Y, find.Kind, find.Lines);

        long beamNodes = 0, replays = 0, concreteSearches = 0, waitingChecks = 0;
        var isCut = false;

        Span<uint> startCols = stackalloc uint[10];
        RowsToCols(root.Rows, startCols);
        Span<byte> reqPieces = stackalloc byte[TSpinWay.Most];
        for (var i = 0; i < n; i++) reqPieces[i] = (byte)find.Way[i].Piece;

        // 1. Verify the input witness first so an immediate budget cut still has a legal fallback if the input itself is legal.
        replays++;
        if (ReplayFull(root, find.Way, n, targetSlot, essential, find.Way, _mainSetup, _mainSpin, out var seedFacts, out var seedAfter, out var seedBoard))
        {
            var drawn = DrawnCount(root, find.Way, n);
            _uniqueAfter[(seedBoard, seedAfter!.Hold, seedAfter.HoldKnown, (byte)drawn)] =
                new Finalist(new TSpinFind(find.Way, (byte)n, find.Kind, find.Lines, seedFacts), seedAfter, seedBoard, drawn, IsSeed: true, HygieneCols(seedBoard));
        }

        if (token.IsCancellationRequested)
            return null;

        // 2. When free-piece parking is enabled and at least one setup step is free, run a bounded forward beam with fixed essential placements and exact HOLD order.
        if (allowRepark && essential != maskAll)
        {
            if (Stopwatch.GetTimestamp() < deadline)
                BuildParkingBeam(root, find, n, essential, targetSlot, startCols, reqPieces, deadline, token, ref beamNodes, ref replays, ref isCut);
            else
                isCut = true;
        }

        if (_uniqueAfter.Count == 0)
        {
            LastRun = (beamNodes, 0, 0, 0, replays);
            return null;
        }

        // 3. Order unique post-T-spin states deterministically and cap to MaxFinalists (keeping all single-free-piece step-0 moves).
        var minAfterHoles = int.MaxValue;
        foreach (var u in _uniqueAfter.Values)
            if (u.Hygiene.Holes < minAfterHoles) minAfterHoles = u.Hygiene.Holes;
        _minAfterHoles = minAfterHoles;
        _preferSlotHintInPreOrder = evaluateNext;
        var computeHint = evaluateNext && _uniqueAfter.Count > 1;
        Span<uint> hintCols = stackalloc uint[10];
        foreach (var u in _uniqueAfter.Values)
        {
            var hint = 0;
            if (computeHint)
            {
                u.Board.Unpack(hintCols);
                hint = QuickSlotHint(hintCols, _mainSpin);
            }
            _finalists.Add(hint == 0 ? u : u with { SlotHint = hint });
        }
        if (_finalists.Count > 1) _finalists.Sort(CompareFinalistPreOrder);
        if (_finalists.Count > MaxFinalists) _finalists.RemoveRange(MaxFinalists, _finalists.Count - MaxFinalists);
        var finCount = _finalists.Count;

        var results = _results;
        Array.Clear(results, 0, finCount);
        if (!evaluateNext)
        {
            if (token.IsCancellationRequested)
            {
                LastRun = (beamNodes, finCount, concreteSearches, waitingChecks, replays);
                return null;
            }
        }
        else if (_threads == 1 || finCount <= 1)
        {
            var w = _workers[0];
            w.Reset();
            for (var i = 0; i < finCount; i++)
            {
                if (token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline) { isCut = true; break; }
                var localCut = false;
                var (next, reasons) = EvaluateFinalist(_finalists[i], minAfterHoles, w, deadline, token, ref localCut);
                results[i] = (true, next, reasons, localCut);
                if (localCut) { isCut = true; if (token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline) break; }
            }
            concreteSearches += w.ConcreteSearches;
            waitingChecks += w.WaitingChecks;
            replays += w.Replays;
        }
        else if (token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline)
        {
            isCut = true;
        }
        else
        {
            var workerCount = Math.Min(_threads, finCount);
            for (var wIdx = 0; wIdx < workerCount; wIdx++) _workers[wIdx].Reset();
            var nextIdx = -1;
            var cutFlag = 0;
            Parallel.For(0, workerCount, _parallelOptions, wIdx =>
            {
                var w = _workers[wIdx];
                while (true)
                {
                    if (token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline)
                    {
                        Volatile.Write(ref cutFlag, 1);
                        break;
                    }
                    var i = Interlocked.Increment(ref nextIdx);
                    if (i >= finCount) break;
                    var localCut = false;
                    var (next, reasons) = EvaluateFinalist(_finalists[i], minAfterHoles, w, deadline, token, ref localCut);
                    results[i] = (true, next, reasons, localCut);
                    if (localCut) Volatile.Write(ref cutFlag, 1);
                }
            });
            if (cutFlag != 0) isCut = true;
            for (var wIdx = 0; wIdx < workerCount; wIdx++)
            {
                concreteSearches += _workers[wIdx].ConcreteSearches;
                waitingChecks += _workers[wIdx].WaitingChecks;
                replays += _workers[wIdx].Replays;
            }
        }

        if (token.IsCancellationRequested && evaluateNext && !results[0].Done)
        {
            LastRun = (beamNodes, finCount, concreteSearches, waitingChecks, replays);
            return null;
        }

        // 4. Deterministic reduction across evaluated finalists; fill hygiene-only when NextTSpin evaluation is skipped or budget expired.
        var bestIdx = -1;
        NextTSpin bestNext = NextTSpin.None;
        ParkingReasons bestReasons = default;
        for (var i = 0; i < finCount; i++)
        {
            NextTSpin next;
            ParkingReasons reasons;
            if (results[i].Done)
            {
                (next, reasons) = (results[i].Next, results[i].Reasons);
            }
            else
            {
                if (evaluateNext) isCut = true;
                var h = _finalists[i].Hygiene;
                next = NextTSpin.None;
                reasons = new ParkingReasons(0, 0, 0, 0, 0, 0, h.Holes, h.MaxHeight, h.HeightSquaredSum, h.Roughness);
            }
            if (bestIdx < 0 || IsBetterCandidate(reasons, _finalists[i], next, bestReasons, _finalists[bestIdx], bestNext, evaluateNext ? preferredNextSlot : null))
            {
                bestIdx = i;
                bestNext = next;
                bestReasons = reasons;
            }
        }

        var chosen = _finalists[bestIdx];
        if (!evaluateNext && evaluateWinnerNext && !token.IsCancellationRequested && Stopwatch.GetTimestamp() < deadline)
        {
            var w0 = _workers[0];
            w0.Reset();
            var localCut = false;
            (bestNext, bestReasons) = EvaluateFinalist(chosen, minAfterHoles, w0, deadline, token, ref localCut);
            if (localCut) isCut = true;
            concreteSearches += w0.ConcreteSearches;
            waitingChecks += w0.WaitingChecks;
            replays += w0.Replays;
        }
        // Final full-rules replay guard on both the returned way and any concrete NextTSpin.
        replays++;
        if (!ReplayFull(root, chosen.Find.Way, n, targetSlot, essential, find.Way, _mainSetup, _mainSpin, out var finalFacts, out var finalAfter, out _))
        {
            LastRun = (beamNodes, finCount, concreteSearches, waitingChecks, replays);
            return null;
        }
        if (bestNext.Kind == NextTSpinKind.Concrete && bestNext.ConcreteFind is { } cf)
        {
            replays++;
            var t2 = cf.Way[cf.Placements - 1];
            var slot2 = new TSpinSlot(t2.Rotation, t2.X, t2.Y, cf.Kind, cf.Lines);
            if (!HasVisibleT(finalAfter!) || !ReplayFull(finalAfter!, cf.Way, cf.Placements, slot2, 0, default, _mainSetup, _mainSpin, out var cfFacts, out _, out _))
            {
                var h = ParkingReasons.Hygiene(finalAfter!.Rows);
                bestNext = NextTSpin.None;
                bestReasons = new ParkingReasons(0, 0, 0, 0, 0, 0, h.Holes, h.MaxHeight, h.HeightSquaredSum, h.Roughness);
            }
            else
            {
                bestNext = NextTSpin.FromConcrete(cf with { Facts = cfFacts });
            }
        }

        LastRun = (beamNodes, finCount, concreteSearches, waitingChecks, replays);
        var finalFind = new TSpinFind(chosen.Find.Way, (byte)n, find.Kind, find.Lines, finalFacts);
        return new ParkedTSpin(finalFind, essential, laterFree, finalAfter!, bestNext, bestReasons, isCut);
    }

    private static bool IsBetterCandidate(
        in ParkingReasons a,
        Finalist fa,
        NextTSpin na,
        in ParkingReasons b,
        Finalist fb,
        NextTSpin nb,
        TSpinSlot? preferredNextSlot)
    {
        var c = a.CompareTo(b);
        if (c != 0) return c < 0;
        var sta = (fa.Find.Facts & TSpinFacts.SetupT) != 0 ? 1 : 0;
        var stb = (fb.Find.Facts & TSpinFacts.SetupT) != 0 ? 1 : 0;
        if (sta != stb) return sta < stb;
        if (preferredNextSlot is { } ps)
        {
            var pa = na.Slot == ps ? 1 : 0;
            var pb = nb.Slot == ps ? 1 : 0;
            if (pa != pb) return pa > pb;
        }
        var hta = fa.After.HoldKnown && fa.After.Hold == T ? 1 : 0;
        var htb = fb.After.HoldKnown && fb.After.Hold == T ? 1 : 0;
        if (hta != htb) return hta > htb;
        c = BitOperations.PopCount((uint)(fa.Find.Facts & ~TSpinFacts.Hold))
            .CompareTo(BitOperations.PopCount((uint)(fb.Find.Facts & ~TSpinFacts.Hold)));
        if (c != 0) return c < 0;
        c = fa.Find.Way.Low.CompareTo(fb.Find.Way.Low);
        return c != 0 ? c < 0 : fa.Find.Way.High < fb.Find.Way.High;
    }

    private int CompareFinalistPreOrder(Finalist a, Finalist b)
    {
        // Keep clean 0-added-hole boards and single-overhang ready-slot builders ahead of multi-hole finalists.
        var ha = a.Hygiene;
        var hb = b.Hygiene;
        var sa = _preferSlotHintInPreOrder ? a.SlotHint : 0;
        var sb = _preferSlotHintInPreOrder ? b.SlotHint : 0;
        var cleanA = ha.Holes == _minAfterHoles || (ha.Holes == _minAfterHoles + 1 && sa > 0) ? 1 : 0;
        var cleanB = hb.Holes == _minAfterHoles || (hb.Holes == _minAfterHoles + 1 && sb > 0) ? 1 : 0;
        if (cleanA != cleanB) return cleanB.CompareTo(cleanA);
        if (sa != sb) return sb.CompareTo(sa);
        if (ha.Holes != hb.Holes) return ha.Holes.CompareTo(hb.Holes);
        if (ha.MaxHeight != hb.MaxHeight) return ha.MaxHeight.CompareTo(hb.MaxHeight);
        if (ha.HeightSquaredSum != hb.HeightSquaredSum) return ha.HeightSquaredSum.CompareTo(hb.HeightSquaredSum);
        if (ha.Roughness != hb.Roughness) return ha.Roughness.CompareTo(hb.Roughness);
        var sta = (a.Find.Facts & TSpinFacts.SetupT) != 0 ? 1 : 0;
        var stb = (b.Find.Facts & TSpinFacts.SetupT) != 0 ? 1 : 0;
        if (sta != stb) return sta.CompareTo(stb);
        var fa = BitOperations.PopCount((uint)(a.Find.Facts & ~TSpinFacts.Hold));
        var fb = BitOperations.PopCount((uint)(b.Find.Facts & ~TSpinFacts.Hold));
        if (fa != fb) return fa.CompareTo(fb);
        var c = a.Find.Way.Low.CompareTo(b.Find.Way.Low);
        return c != 0 ? c : a.Find.Way.High.CompareTo(b.Find.Way.High);
    }

    private static int QuickSlotHint(ReadOnlySpan<uint> cols, Planes spin)
    {
        if (!spin.TSlots(cols) || !spin.KeepArrivable()) return 0;
        var best = 0;
        for (var r = 0; r < 4; r++)
            for (var xi = 0; xi < 13; xi++)
            {
                var g = Planes.At(spin._cand, r, xi);
                while (g != 0)
                {
                    var b = BitOperations.TrailingZeroCount(g);
                    g &= g - 1;
                    if (spin.TStatic(cols, r, xi, b) == 0) continue;
                    best = Math.Max(best, spin.TLines(r, xi, b) >= 2 ? 2 : 1);
                }
            }
        return best;
    }

    private void BuildParkingBeam(
        TSpinRoot root,
        in TSpinFind source,
        int n,
        byte essential,
        TSpinSlot targetSlot,
        ReadOnlySpan<uint> startCols,
        ReadOnlySpan<byte> reqPieces,
        long deadline,
        CancellationToken token,
        ref long beamNodes,
        ref long replays,
        ref bool isCut)
    {
        _beamCur.Clear();
        _beamCur.Add(new BeamNode(Board.Pack(startCols), Flow.FromRoot(root), default, TSpinFacts.None, 0, -1));
        Span<uint> cols = stackalloc uint[10], child = stackalloc uint[10];
        Span<uint> need = stackalloc uint[10], near = stackalloc uint[10];
        Span<(int Cost, int R, int Xi, int B, int NameR, int NameX, int NameY, bool Tuck, int Lines)> choices =
            stackalloc (int, int, int, int, int, int, int, bool, int)[256];

        for (var d = 0; d < n - 1; d++)
        {
            _beamNext.Clear();
            _beamSeen.Clear();
            var isEssential = (essential >> d & 1) != 0;

            // cells needed by remaining fixed placements up to the next line-clearing setup (coordinates after a clear belong to the shifted board)
            need.Clear();
            for (var later = d + 1; later < n; later++)
            {
                var ls = source.Way[later];
                if ((essential >> later & 1) != 0)
                    foreach (var (dx, dy) in Planes.LocalCells(ls.Piece, ls.Rotation))
                        if ((uint)(ls.X + dx) < 10 && (uint)(ls.Y + dy) < 32) need[ls.X + dx] |= 1u << (ls.Y + dy);
                if (later < n - 1 && (essential >> later & 1) != 0 && ls.Clears) break;
            }
            for (var col = 0; col < 10; col++)
                near[col] = need[col] | need[col] << 1 | need[col] >> 1 | (col > 0 ? need[col - 1] : 0) | (col < 9 ? need[col + 1] : 0);

            var step0Id = 0;
            for (var ni = 0; ni < _beamCur.Count; ni++)
            {
                if (token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline) { isCut = true; return; }
                var node = _beamCur[ni];
                beamNodes++;
                node.Board.Unpack(cols);
                var opts = node.Flow.GetOptions(root.Next, root.HoldKnown);
                for (var oi = 0; oi < opts.Count; oi++)
                {
                    var (p, afterFlow, held) = opts[oi];
                    if (isEssential && p != reqPieces[d]) continue;
                    if (!FlowCanFinish(afterFlow, d + 1, n, essential, reqPieces, root.Next, root.HoldKnown)) continue;

                    _mainSetup.Prepare(cols, p);
                    if (!_mainSetup.Flood(cols, p)) continue;
                    _mainSetup.Ground(p);

                    if (isEssential)
                    {
                        var req = source.Way[d];
                        if (!_mainSetup.OwnRests(p, req.Rotation, req.X, req.Y)) continue;
                        var lines = Planes.Apply(cols, p, req.Rotation, req.X, req.Y, child);
                        if (lines > 0 && p == T && _mainSetup.SpinKind(cols, req.Rotation, req.X + 2, req.Y + 3) != 0) continue;
                        if ((lines > 0) != req.Clears) continue;
                        var tuck = !_mainSetup.Straight(req.Rotation, req.X + 2, req.Y + 3);
                        var facts = node.Facts | (held ? TSpinFacts.Hold : 0) | (lines > 0 ? TSpinFacts.SetupClear : 0)
                            | (p == T ? TSpinFacts.SetupT : 0) | (tuck ? TSpinFacts.Tuck : 0);
                        var packed = Board.Pack(child);
                        if (!_beamSeen.Add((packed, afterFlow.Code))) continue;
                        var way = node.Way.With(d, p, req.Rotation, req.X, req.Y, held, lines > 0);
                        var s0 = d == 0 ? step0Id++ : node.Step0Group;
                        _beamNext.Add(new BeamNode(packed, afterFlow, way, facts, NodeCost(child, near), s0));
                        continue;
                    }

                    // Free step: at d == 0 keep every legal placement so no T-spin #2 overhang setup is pruned blindly;
                    // at d > 0 keep the best FreeChoicesPerNode placements away from upcoming essential cells and without adding holes.
                    var parentHoles = HygieneCols(cols).Holes;
                    var choiceCount = 0;
                    var nr = p == O ? 1 : 4;
                    for (var r = 0; r < nr; r++)
                        for (var xi = 0; xi < 13; xi++)
                        {
                            var g = Planes.At(_mainSetup._ground, r, xi);
                            while (g != 0)
                            {
                                var b = BitOperations.TrailingZeroCount(g);
                                g &= g - 1;
                                var (nameR, nameX, nameY) = _mainSetup.Name(p, r, xi, b);
                                var lines = Planes.Apply(cols, p, nameR, nameX, nameY, child);
                                if (lines > 0 && p == T && _mainSetup.SpinKind(cols, nameR, nameX + 2, nameY + 3) != 0) continue;
                                var (hit, close) = (false, 0);
                                foreach (var (dx, dy) in Planes.LocalCells(p, nameR))
                                {
                                    var (cx, cy) = (nameX + dx, nameY + dy);
                                    hit |= (need[cx] >> cy & 1) != 0;
                                    close += (int)(near[cx] >> cy & 1);
                                }
                                if (d > 0 && hit && lines == 0) continue;
                                var h = HygieneCols(child);
                                var addedHoles = Math.Max(0, h.Holes - parentHoles);
                                var setupTPenalty = p == T ? 2000 : 0;
                                var cost = (hit ? 4000 : 0) + setupTPenalty + addedHoles * 120 + close * 16 + h.Holes * 32 + h.MaxHeight * 4 + h.Roughness * 2;
                                var tuck = !_mainSetup.Straight(nameR, nameX + 2, nameY + 3);
                                if (choiceCount < choices.Length)
                                    choices[choiceCount++] = (cost, r, xi, b, nameR, nameX, nameY, tuck, lines);
                            }
                        }

                    // Partial insertion sort of choices by Cost ascending
                    for (var a = 1; a < choiceCount; a++)
                    {
                        var cur = choices[a];
                        var k = a - 1;
                        while (k >= 0 && choices[k].Cost > cur.Cost) { choices[k + 1] = choices[k]; k--; }
                        choices[k + 1] = cur;
                    }

                    var take = d == 0 ? Math.Min(choiceCount, MaxStep0) : Math.Min(choiceCount, FreeChoicesPerNode);
                    for (var j = 0; j < take; j++)
                    {
                        var ch = choices[j];
                        Planes.Apply(cols, p, ch.NameR, ch.NameX, ch.NameY, child);
                        var packed = Board.Pack(child);
                        if (!_beamSeen.Add((packed, afterFlow.Code))) continue;
                        var facts = node.Facts | (held ? TSpinFacts.Hold : 0) | (ch.Lines > 0 ? TSpinFacts.SetupClear : 0)
                            | (p == T ? TSpinFacts.SetupT : 0) | (ch.Tuck ? TSpinFacts.Tuck : 0);
                        var way = node.Way.With(d, p, ch.NameR, ch.NameX, ch.NameY, held, ch.Lines > 0);
                        var s0 = d == 0 ? step0Id++ : node.Step0Group;
                        _beamNext.Add(new BeamNode(packed, afterFlow, way, facts, ch.Cost, s0));
                    }
                }
            }

            if (_beamNext.Count == 0) return;

            // At d == 0 keep all legal step-0 choices (<= MaxStep0); at later depths diversify by Step0Group and cap to BeamCap.
            if (d > 0 && _beamNext.Count > BeamCap)
            {
                _beamNext.Sort(static (a, b) => a.Cost != b.Cost ? a.Cost.CompareTo(b.Cost) : a.Way.Low.CompareTo(b.Way.Low));
                _perGroup.Clear();
                _beamCur.Clear();
                foreach (var item in _beamNext)
                {
                    var used = _perGroup.GetValueOrDefault(item.Step0Group);
                    if (used >= PerStep0Cap) continue;
                    _perGroup[item.Step0Group] = used + 1;
                    _beamCur.Add(item);
                    if (_beamCur.Count >= BeamCap) break;
                }
            }
            else
            {
                _beamCur.Clear();
                _beamCur.AddRange(_beamNext);
            }
        }

        // Final step n - 1: verify the exact T-spin (slot, kind, lines) on each surviving board.
        var (tXi, tB) = (targetSlot.X + 2, targetSlot.Y + 3);
        if ((uint)tXi >= 13 || (uint)tB >= 31) return;
        for (var ni = 0; ni < _beamCur.Count; ni++)
        {
            if (token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline) { isCut = true; return; }
            var node = _beamCur[ni];
            var opts = node.Flow.GetOptions(root.Next, root.HoldKnown);
            for (var oi = 0; oi < opts.Count; oi++)
            {
                var (p, afterFlow, heldT) = opts[oi];
                if (p != T) continue;
                node.Board.Unpack(cols);
                if (!_mainSpin.TSlots(cols) || !_mainSpin.Flood(cols, T)) continue;
                if (((Planes.At(_mainSpin._cand, targetSlot.Rotation, tXi)
                    & Planes.At(_mainSpin._reach, targetSlot.Rotation, tXi)
                    & Planes.At(_mainSpin._spin, targetSlot.Rotation, tXi)) >> tB & 1) == 0) continue;
                if (_mainSpin.SpinKind(cols, targetSlot.Rotation, tXi, tB) != targetSlot.Kind
                    || _mainSpin.TLines(targetSlot.Rotation, tXi, tB) != targetSlot.Lines) continue;

                var fullWay = node.Way.With(n - 1, T, targetSlot.Rotation, targetSlot.X, targetSlot.Y, heldT, true);
                var facts = TSpinWays.Facts(root, fullWay, n);
                Planes.Apply(cols, T, targetSlot.Rotation, targetSlot.X, targetSlot.Y, child);
                var afterBoard = Board.Pack(child);
                var drawn = DrawnCount(root, fullWay, n);
                var candFind = new TSpinFind(fullWay, (byte)n, targetSlot.Kind, targetSlot.Lines, facts);
                if (afterFlow.Hold < Unseen && _uniqueAfter.TryGetValue((afterBoard, afterFlow.Hold, true, (byte)drawn), out var prev) && !BetterWitness(candFind, prev.Find))
                    continue;
                if (TSpinWays.Play(root, fullWay, n) is not { } afterRoot) continue;
                var key = (afterBoard, afterRoot.Hold, afterRoot.HoldKnown, (byte)drawn);
                replays++;
                if (!_uniqueAfter.TryGetValue(key, out var existing) || BetterWitness(candFind, existing.Find))
                    _uniqueAfter[key] = new Finalist(candFind, afterRoot, afterBoard, drawn, IsSeed: false, HygieneCols(child));
            }
        }

        static bool BetterWitness(in TSpinFind a, in TSpinFind b)
        {
            var sta = (a.Facts & TSpinFacts.SetupT) != 0 ? 1 : 0;
            var stb = (b.Facts & TSpinFacts.SetupT) != 0 ? 1 : 0;
            if (sta != stb) return sta < stb;
            var c = BitOperations.PopCount((uint)(a.Facts & ~TSpinFacts.Hold))
                .CompareTo(BitOperations.PopCount((uint)(b.Facts & ~TSpinFacts.Hold)));
            if (c != 0) return c < 0;
            c = a.Way.Low.CompareTo(b.Way.Low);
            return c != 0 ? c < 0 : a.Way.High < b.Way.High;
        }
    }

    private static int NodeCost(ReadOnlySpan<uint> cols, ReadOnlySpan<uint> near)
    {
        var h = HygieneCols(cols);
        var close = 0;
        for (var c = 0; c < 10; c++) close += BitOperations.PopCount(cols[c] & near[c]);
        return close * 8 + h.Holes * 48 + h.MaxHeight * 4 + h.Roughness * 2;
    }

    private static (NextTSpin Next, ParkingReasons Reasons) EvaluateFinalist(
        Finalist finalist,
        int minAfterHoles,
        WorkerScratch worker,
        long deadline,
        CancellationToken token,
        ref bool isCut)
    {
        Span<uint> cols = stackalloc uint[10];
        finalist.Board.Unpack(cols);
        var h = finalist.Hygiene;
        var after = finalist.After;
        var addedAfterHoles = h.Holes - minAfterHoles;

        if (HasVisibleT(after))
        {
            worker.ConcreteSearches++;
            var maxDepth = addedAfterHoles > 0 ? 1 : 5;
            var requireMaxPostHoles = addedAfterHoles > 0 ? minAfterHoles : int.MaxValue;
            var concrete = FindConcreteNextTSpin(after, cols, h.Holes, maxDepth, requireMaxPostHoles, worker, deadline, token, ref isCut);
            if (concrete is { } cf)
            {
                var rank = cf.Lines >= 2 ? 2 : 1;
                var drawn2 = DrawnCount(after, cf.Way, cf.Placements);
                var reasons = new ParkingReasons(rank, cf.Placements, drawn2, cf.Lines, 0, 0, h.Holes, h.MaxHeight, h.HeightSquaredSum, h.Roughness);
                return (NextTSpin.FromConcrete(cf), reasons);
            }
            return (NextTSpin.None, new ParkingReasons(0, 0, 0, 0, 0, 0, h.Holes, h.MaxHeight, h.HeightSquaredSum, h.Roughness));
        }

        worker.WaitingChecks++;
        var reqWaitPostHoles = addedAfterHoles > 0 ? minAfterHoles : int.MaxValue;
        var waiting = FindWaitingSlot(after, cols, reqWaitPostHoles, worker, deadline, token, ref isCut);
        if (waiting is { } slot)
        {
            var sRank = slot.Lines >= 2 ? 2 : 1;
            var reasons = new ParkingReasons(0, 0, 0, 0, sRank, slot.Lines, h.Holes, h.MaxHeight, h.HeightSquaredSum, h.Roughness);
            return (NextTSpin.FromWaiting(slot), reasons);
        }
        return (NextTSpin.None, new ParkingReasons(0, 0, 0, 0, 0, 0, h.Holes, h.MaxHeight, h.HeightSquaredSum, h.Roughness));
    }

    private static TSpinFind? FindConcreteNextTSpin(
        TSpinRoot after,
        ReadOnlySpan<uint> startCols,
        int startHoles,
        int maxDepth,
        int requireMaxPostHoles,
        WorkerScratch worker,
        long deadline,
        CancellationToken token,
        ref bool isCut)
    {
        var visibleCount = (after.Current < Empty ? 1 : 0) + (after.HoldKnown && after.Hold < Empty ? 1 : 0) + after.Next.Length;
        var most = Math.Min(maxDepth, Math.Min(TSpinWay.Most, visibleCount));
        if (most < 1) return null;
        var startFlow = Flow.FromRoot(after);
        if (startFlow.UntilT(after.Next, after.HoldKnown) > most) return null;

        worker.Layer2.Clear();
        worker.Layer2.Add(new NextNode(Board.Pack(startCols), startFlow, default, 0));

        TSpinFind? best = null;
        (int Rank, int NoNewHoles, int Placements, int Drawn, int Lines, int Holes, int MaxH, int Sq, int Rough, int FactsPop) bestKey = default;
        Span<uint> cols = stackalloc uint[10], child = stackalloc uint[10];

        for (var d = 0; d < most; d++)
        {
            if (token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline) { isCut = true; break; }

            // 1. Check all full T-spins at placement count d + 1.
            for (var ni = 0; ni < worker.Layer2.Count; ni++)
            {
                if ((ni & 7) == 7 && (token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline)) { isCut = true; break; }
                var node = worker.Layer2[ni];
                var opts = node.Flow.GetOptions(after.Next, after.HoldKnown);
                for (var oi = 0; oi < opts.Count; oi++)
                {
                    var (p, _, heldT) = opts[oi];
                    if (p != T) continue;
                    node.Board.Unpack(cols);
                    if (!worker.Spin.TSlots(cols) || !worker.Spin.KeepArrivable() || !worker.Spin.Flood(cols, T)) continue;
                    for (var r = 0; r < 4; r++)
                        for (var xi = 0; xi < 13; xi++)
                        {
                            var g = Planes.At(worker.Spin._cand, r, xi) & Planes.At(worker.Spin._reach, r, xi) & Planes.At(worker.Spin._spin, r, xi);
                            while (g != 0)
                            {
                                var b = BitOperations.TrailingZeroCount(g);
                                g &= g - 1;
                                var kind = worker.Spin.SpinKind(cols, r, xi, b);
                                if (kind < 2) continue; // Rule (1): full T-spins only
                                var lines = worker.Spin.TLines(r, xi, b);
                                if (lines <= 0) continue;
                                Planes.Apply(cols, T, r, xi - 2, b - 3, child);
                                var h2 = HygieneCols(child);
                                if (h2.Holes > requireMaxPostHoles) continue;
                                var way = node.Way.With(d, T, r, xi - 2, b - 3, heldT, true);
                                var facts = TSpinWays.Facts(after, way, d + 1);
                                var cand = new TSpinFind(way, (byte)(d + 1), 2, (byte)lines, facts);
                                var drawn = DrawnCount(after, way, d + 1);
                                var noNewHoles = h2.Holes <= startHoles ? 1 : 0;
                                var key = (lines >= 2 ? 2 : 1, noNewHoles, d + 1, drawn, lines, h2.Holes, h2.MaxHeight, h2.HeightSquaredSum, h2.Roughness,
                                    BitOperations.PopCount((uint)(facts & ~TSpinFacts.Hold)));
                                if (best is null || BetterConcrete(key, cand.Way, bestKey, best.Value.Way))
                                {
                                    best = cand;
                                    bestKey = key;
                                }
                            }
                        }
                }
            }

            // A hole-free double/triple at depth d + 1 cannot be beaten by any deeper placement count.
            if (isCut || (best is { Lines: >= 2 } && bestKey.NoNewHoles == 1) || d + 1 >= most) break;

            // 2. Expand setup placements to depth d + 1.
            worker.Next2.Clear();
            worker.Seen2.Clear();
            for (var ni = 0; ni < worker.Layer2.Count; ni++)
            {
                if ((ni & 7) == 7 && (token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline)) { isCut = true; break; }
                var node = worker.Layer2[ni];
                node.Board.Unpack(cols);
                var nodeHoles = HygieneCols(cols).Holes;
                var opts = node.Flow.GetOptions(after.Next, after.HoldKnown);
                for (var oi = 0; oi < opts.Count; oi++)
                {
                    var (p, afterFlow, held) = opts[oi];
                    if (afterFlow.UntilT(after.Next, after.HoldKnown) > most - (d + 1)) continue;
                    worker.Setup.Prepare(cols, p);
                    if (!worker.Setup.Flood(cols, p)) continue;
                    worker.Setup.Ground(p);
                    var nr = p == O ? 1 : 4;
                    var setupTPen = p == T ? 1000 : 0;
                    for (var r = 0; r < nr; r++)
                        for (var xi = 0; xi < 13; xi++)
                        {
                            var g = Planes.At(worker.Setup._ground, r, xi);
                            while (g != 0)
                            {
                                var b = BitOperations.TrailingZeroCount(g);
                                g &= g - 1;
                                var (nameR, nameX, nameY) = worker.Setup.Name(p, r, xi, b);
                                var lines = Planes.Apply(cols, p, nameR, nameX, nameY, child);
                                if (lines > 0 && p == T && worker.Setup.SpinKind(cols, nameR, nameX + 2, nameY + 3) != 0) continue;
                                var packed = Board.Pack(child);
                                if (!worker.Seen2.Add((packed, afterFlow.Code))) continue;
                                var h = HygieneCols(child);
                                var added = Math.Max(0, h.Holes - nodeHoles);
                                var slotBonus = QuickSlotHint(child, worker.Spin) * 48;
                                var cost = setupTPen + added * 96 + h.Holes * 24 + h.MaxHeight * 4 + h.Roughness * 2 - slotBonus;
                                worker.Next2.Add(new NextNode(packed, afterFlow, node.Way.With(d, p, nameR, nameX, nameY, held, lines > 0), cost));
                            }
                        }
                }
            }

            if (isCut || worker.Next2.Count == 0) break;
            if (worker.Next2.Count > NextBeamCap)
            {
                worker.Next2.Sort(static (a, b) => a.Cost != b.Cost ? a.Cost.CompareTo(b.Cost) : a.Way.Low.CompareTo(b.Way.Low));
                worker.Next2.RemoveRange(NextBeamCap, worker.Next2.Count - NextBeamCap);
            }
            worker.Layer2.Clear();
            worker.Layer2.AddRange(worker.Next2);
        }

        if (best is not { } found) return null;
        worker.Replays++;
        var tStep = found.Way[found.Placements - 1];
        var slot = new TSpinSlot(tStep.Rotation, tStep.X, tStep.Y, found.Kind, found.Lines);
        return ReplayFull(after, found.Way, found.Placements, slot, 0, default, worker.Setup, worker.Spin, out var verifiedFacts, out _, out _)
            ? found with { Facts = verifiedFacts }
            : null;

        static bool BetterConcrete(
            (int Rank, int NoNewHoles, int Placements, int Drawn, int Lines, int Holes, int MaxH, int Sq, int Rough, int FactsPop) a,
            in TSpinWay wa,
            (int Rank, int NoNewHoles, int Placements, int Drawn, int Lines, int Holes, int MaxH, int Sq, int Rough, int FactsPop) b,
            in TSpinWay wb)
        {
            if (a.Rank != b.Rank) return a.Rank > b.Rank;
            if (a.NoNewHoles != b.NoNewHoles) return a.NoNewHoles > b.NoNewHoles;
            if (a.Placements != b.Placements) return a.Placements < b.Placements;
            if (a.Drawn != b.Drawn) return a.Drawn < b.Drawn;
            if (a.Lines != b.Lines) return a.Lines > b.Lines;
            if (a.Holes != b.Holes) return a.Holes < b.Holes;
            if (a.MaxH != b.MaxH) return a.MaxH < b.MaxH;
            if (a.Sq != b.Sq) return a.Sq < b.Sq;
            if (a.Rough != b.Rough) return a.Rough < b.Rough;
            if (a.FactsPop != b.FactsPop) return a.FactsPop < b.FactsPop;
            return wa.Low != wb.Low ? wa.Low < wb.Low : wa.High < wb.High;
        }
    }

    private static TSpinSlot? FindWaitingSlot(
        TSpinRoot after,
        ReadOnlySpan<uint> cols,
        int requireMaxPostHoles,
        WorkerScratch worker,
        long deadline,
        CancellationToken token,
        ref bool isCut)
    {
        if (token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline) { isCut = true; return null; }
        if (!worker.Spin.TSlots(cols) || !worker.Spin.KeepArrivable() || !worker.Spin.Flood(cols, T)) return null;

        Span<(TSpinSlot Slot, bool BothFront)> cands = stackalloc (TSpinSlot, bool)[32];
        Span<uint> afterSlot = stackalloc uint[10];
        var count = 0;
        for (var r = 0; r < 4; r++)
            for (var xi = 0; xi < 13; xi++)
            {
                var g = Planes.At(worker.Spin._cand, r, xi) & Planes.At(worker.Spin._reach, r, xi) & Planes.At(worker.Spin._spin, r, xi);
                while (g != 0)
                {
                    var b = BitOperations.TrailingZeroCount(g);
                    g &= g - 1;
                    if (worker.Spin.SpinKind(cols, r, xi, b) < 2) continue; // full waiting slots only
                    var lines = worker.Spin.TLines(r, xi, b);
                    if (lines <= 0) continue;
                    if (requireMaxPostHoles < int.MaxValue)
                    {
                        Planes.Apply(cols, T, r, xi - 2, b - 3, afterSlot);
                        if (HygieneCols(afterSlot).Holes > requireMaxPostHoles) continue;
                    }
                    if (count < cands.Length)
                        cands[count++] = (new TSpinSlot(r, xi - 2, b - 3, 2, (byte)lines), worker.Spin.TStatic(cols, r, xi, b) == 2);
                }
            }
        if (count == 0) return null;

        // Sort best slots first: double/triple > single, more lines, both front corners > upgrade-only, lower Y.
        for (var i = 1; i < count; i++)
        {
            var cur = cands[i];
            var j = i - 1;
            while (j >= 0 && BetterSlot(cur, cands[j])) { cands[j + 1] = cands[j]; j--; }
            cands[j + 1] = cur;
        }

        for (var i = 0; i < count; i++)
        {
            if (token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline) { isCut = true; return null; }
            if (SlotSurvivesVisible(after, cols, cands[i].Slot, worker, deadline, token, ref isCut)) return cands[i].Slot;
            if (isCut) return null;
        }
        return null;

        static bool BetterSlot((TSpinSlot S, bool Front) a, (TSpinSlot S, bool Front) b)
        {
            var ra = a.S.Lines >= 2 ? 2 : 1;
            var rb = b.S.Lines >= 2 ? 2 : 1;
            if (ra != rb) return ra > rb;
            if (a.S.Lines != b.S.Lines) return a.S.Lines > b.S.Lines;
            if (a.Front != b.Front) return a.Front;
            if (a.S.Y != b.S.Y) return a.S.Y < b.S.Y;
            return a.S.Rotation != b.S.Rotation ? a.S.Rotation < b.S.Rotation : a.S.X < b.S.X;
        }
    }

    /// <summary>
    /// Every visible piece in `after` must be dealt before any unseen T can arrive (at most one piece can go into an empty HOLD
    /// without touching the board). Checks via a small width-4 beam that at least one legal play of those visible pieces leaves `slot`
    /// intact as a reachable full T-spin clearing `slot.Lines` rows.
    /// </summary>
    private static bool SlotSurvivesVisible(
        TSpinRoot after,
        ReadOnlySpan<uint> startCols,
        TSpinSlot slot,
        WorkerScratch worker,
        long deadline,
        CancellationToken token,
        ref bool isCut)
    {
        var queueDraws = (after.Current < Empty ? 1 : 0) + after.Next.Length;
        var mustPlace = Math.Max(0, queueDraws - (after.HoldKnown && after.Hold == Empty ? 1 : 0));
        if (mustPlace == 0) return true;
        if (token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline) { isCut = true; return false; }

        Span<uint> slotCells = stackalloc uint[10], nearSlot = stackalloc uint[10];
        slotCells.Clear();
        foreach (var (dx, dy) in Planes.LocalCells(T, slot.Rotation))
            if ((uint)(slot.X + dx) < 10 && (uint)(slot.Y + dy) < 32) slotCells[slot.X + dx] |= 1u << (slot.Y + dy);
        for (var c = 0; c < 10; c++)
            nearSlot[c] = slotCells[c] | slotCells[c] << 1 | slotCells[c] >> 1 | (c > 0 ? slotCells[c - 1] : 0) | (c < 9 ? slotCells[c + 1] : 0);

        worker.WaitCur.Clear();
        worker.WaitCur.Add((Board.Pack(startCols), Flow.FromRoot(after), 0));
        Span<uint> cols = stackalloc uint[10], child = stackalloc uint[10];
        var (sXi, sB) = (slot.X + 2, slot.Y + 3);

        for (var d = 0; d < mustPlace; d++)
        {
            if (token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline) { isCut = true; return false; }
            worker.WaitNext.Clear();
            for (var ni = 0; ni < worker.WaitCur.Count; ni++)
            {
                if (token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline) { isCut = true; return false; }
                var (board, flow, _) = worker.WaitCur[ni];
                board.Unpack(cols);
                var nodeHoles = HygieneCols(cols).Holes;
                var opts = flow.GetOptions(after.Next, after.HoldKnown);
                for (var oi = 0; oi < opts.Count; oi++)
                {
                    var (p, afterFlow, _) = opts[oi];
                    worker.Setup.Prepare(cols, p);
                    if (!worker.Setup.Flood(cols, p)) continue;
                    worker.Setup.Ground(p);
                    var nr = p == O ? 1 : 4;
                    for (var r = 0; r < nr; r++)
                        for (var xi = 0; xi < 13; xi++)
                        {
                            var g = Planes.At(worker.Setup._ground, r, xi);
                            while (g != 0)
                            {
                                var b = BitOperations.TrailingZeroCount(g);
                                g &= g - 1;
                                var (nameR, nameX, nameY) = worker.Setup.Name(p, r, xi, b);
                                var (hit, close) = (false, 0);
                                foreach (var (dx, dy) in Planes.LocalCells(p, nameR))
                                {
                                    var (cx, cy) = (nameX + dx, nameY + dy);
                                    hit |= (slotCells[cx] >> cy & 1) != 0;
                                    close += (int)(nearSlot[cx] >> cy & 1);
                                }
                                if (hit) continue;
                                if (Planes.Apply(cols, p, nameR, nameX, nameY, child) > 0) continue; // row clear shifts or destroys the static slot
                                var h = HygieneCols(child);
                                var added = Math.Max(0, h.Holes - nodeHoles);
                                var cost = added * 96 + close * 50 + h.Holes * 24 + h.MaxHeight * 4 + h.Roughness;
                                worker.WaitNext.Add((Board.Pack(child), afterFlow, cost));
                            }
                        }
                }
            }
            if (worker.WaitNext.Count == 0) return false;
            worker.WaitNext.Sort(static (a, b) => a.Cost.CompareTo(b.Cost));
            worker.WaitCur.Clear();
            for (var i = 0; i < worker.WaitNext.Count && worker.WaitCur.Count < WaitBeamCap; i++)
            {
                if (i > 0 && worker.WaitNext[i].Board == worker.WaitNext[i - 1].Board && worker.WaitNext[i].Flow.Code == worker.WaitNext[i - 1].Flow.Code)
                    continue;
                worker.WaitCur.Add(worker.WaitNext[i]);
            }
        }

        for (var i = 0; i < worker.WaitCur.Count; i++)
        {
            if (token.IsCancellationRequested || Stopwatch.GetTimestamp() >= deadline) { isCut = true; return false; }
            worker.WaitCur[i].Board.Unpack(cols);
            if (!worker.Spin.TSlots(cols) || !worker.Spin.Flood(cols, T)) continue;
            if (((Planes.At(worker.Spin._cand, slot.Rotation, sXi)
                & Planes.At(worker.Spin._reach, slot.Rotation, sXi)
                & Planes.At(worker.Spin._spin, slot.Rotation, sXi)) >> sB & 1) == 0) continue;
            if (worker.Spin.SpinKind(cols, slot.Rotation, sXi, sB) == slot.Kind && worker.Spin.TLines(slot.Rotation, sXi, sB) == slot.Lines)
                return true;
        }
        return false;
    }

    private static bool ReplayFull(
        TSpinRoot root,
        TSpinWay way,
        int count,
        TSpinSlot targetSlot,
        byte essential,
        TSpinWay essentialSource,
        Planes setup,
        Planes spin,
        out TSpinFacts facts,
        out TSpinRoot? after,
        out Board afterBoard)
    {
        facts = TSpinFacts.None;
        after = null;
        afterBoard = default;
        if (count < 1 || count > TSpinWay.Most || !ValidRoot(root)) return false;

        Span<uint> cols = stackalloc uint[10], nextCols = stackalloc uint[10];
        RowsToCols(root.Rows, cols);
        var current = root.Current < Empty ? (int)root.Current : -1;
        var hold = root.HoldKnown ? (int)root.Hold : -1;
        var used = root.HoldUsed || !root.HoldKnown;
        var drawn = 0;
        int Draw() => drawn < root.Next.Length ? root.Next[drawn++] : -1;

        for (var i = 0; i < count; i++)
        {
            var (piece, rot, x, y, usesHold, clears) = way[i];
            if ((essential >> i & 1) != 0)
            {
                var req = essentialSource[i];
                if (piece != req.Piece || rot != req.Rotation || x != req.X || y != req.Y) return false;
            }
            if (usesHold)
            {
                if (used || hold < 0) return false;
                if (hold == Empty)
                {
                    if (current < 0) return false;
                    (current, hold) = (Draw(), current);
                }
                else
                {
                    (current, hold) = (hold, current);
                }
            }
            if (current != piece || (uint)piece >= Empty) return false;

            if (i < count - 1)
            {
                setup.Prepare(cols, piece);
                if (!setup.Flood(cols, piece)) return false;
                setup.Ground(piece);
                if (!setup.OwnRests(piece, rot, x, y)) return false;
                var lines = Planes.Apply(cols, piece, rot, x, y, nextCols);
                if ((lines > 0) != clears) return false;
                if (lines > 0 && piece == T && setup.SpinKind(cols, rot, x + 2, y + 3) != 0) return false;
                nextCols.CopyTo(cols);
            }
            else
            {
                if (piece != T || rot != targetSlot.Rotation || x != targetSlot.X || y != targetSlot.Y || !clears) return false;
                var (xi, b) = (x + 2, y + 3);
                if ((uint)xi >= 13 || (uint)b >= 31 || !spin.TSlots(cols) || !spin.Flood(cols, T)) return false;
                if (((Planes.At(spin._cand, rot, xi) & Planes.At(spin._reach, rot, xi) & Planes.At(spin._spin, rot, xi)) >> b & 1) == 0) return false;
                if (spin.SpinKind(cols, rot, xi, b) != targetSlot.Kind || spin.TLines(rot, xi, b) != targetSlot.Lines) return false;
                if (Planes.Apply(cols, T, rot, x, y, nextCols) != targetSlot.Lines) return false;
                nextCols.CopyTo(cols);
            }

            used = !root.HoldKnown;
            current = i + 1 < count || drawn < root.Next.Length ? Draw() : -1;
        }

        after = TSpinWays.Play(root, way, count);
        if (after is null) return false;
        facts = TSpinWays.Facts(root, way, count);
        afterBoard = Board.Pack(cols);
        return true;
    }

    private static int DrawnCount(TSpinRoot root, TSpinWay way, int count)
    {
        var emptyHoldUsed = false;
        if (root.HoldKnown && root.Hold == Empty)
            for (var i = 0; i < count; i++) if (way[i].UsesHold) { emptyHoldUsed = true; break; }
        return count + (emptyHoldUsed ? 1 : 0);
    }

    private static bool FlowCanFinish(Flow flow, int step, int n, byte essential, ReadOnlySpan<byte> reqPieces, byte[] next, bool holdKnown)
    {
        if (step >= n) return true;
        var opts = flow.GetOptions(next, holdKnown);
        var mustMatch = (essential >> step & 1) != 0;
        for (var i = 0; i < opts.Count; i++)
        {
            var (p, after, _) = opts[i];
            if (mustMatch && p != reqPieces[step]) continue;
            if (FlowCanFinish(after, step + 1, n, essential, reqPieces, next, holdKnown)) return true;
        }
        return false;
    }

    private static void RowsToCols(ReadOnlySpan<ushort> rows, Span<uint> cols)
    {
        cols.Clear();
        for (var y = 0; y < 20; y++)
        {
            var r = rows[y];
            for (var c = 0; c < 10; c++) cols[c] |= (uint)(r >> c & 1) << y;
        }
    }

    private static (int Holes, int MaxHeight, int HeightSquaredSum, int Roughness) HygieneCols( in Board board)
    {
        Span<uint> cols = stackalloc uint[10];
        board.Unpack(cols);
        return HygieneCols(cols);
    }

    private static (int Holes, int MaxHeight, int HeightSquaredSum, int Roughness) HygieneCols(ReadOnlySpan<uint> cols)
    {
        int holes = 0, maxH = 0, sq = 0, rough = 0, prev = 0;
        for (var x = 0; x < 10; x++)
        {
            var c = cols[x] & 0xFFFFFu;
            var h = c == 0 ? 0 : 32 - BitOperations.LeadingZeroCount(c);
            holes += h - BitOperations.PopCount(c);
            if (h > maxH) maxH = h;
            sq += h * h;
            if (x > 0) rough += Math.Abs(h - prev);
            prev = h;
        }
        return (holes, maxH, sq, rough);
    }

    // ------------------------------------------------------------------ value structs & per-worker scratch

    private readonly record struct Board(ulong A, ulong B, ulong C, ulong D)
    {
        public static Board Pack(ReadOnlySpan<uint> c) =>
            new(c[0] | (ulong)c[1] << 20 | (ulong)c[2] << 40,
                c[3] | (ulong)c[4] << 20 | (ulong)c[5] << 40,
                c[6] | (ulong)c[7] << 20 | (ulong)c[8] << 40,
                c[9]);

        public void Unpack(Span<uint> c)
        {
            c[0] = (uint)A & 0xFFFFF; c[1] = (uint)(A >> 20) & 0xFFFFF; c[2] = (uint)(A >> 40) & 0xFFFFF;
            c[3] = (uint)B & 0xFFFFF; c[4] = (uint)(B >> 20) & 0xFFFFF; c[5] = (uint)(B >> 40) & 0xFFFFF;
            c[6] = (uint)C & 0xFFFFF; c[7] = (uint)(C >> 20) & 0xFFFFF; c[8] = (uint)(C >> 40) & 0xFFFFF;
            c[9] = (uint)D & 0xFFFFF;
        }
    }

    private readonly record struct OptionPair(
        (byte Piece, Flow After, bool Held) First,
        (byte Piece, Flow After, bool Held) Second,
        int Count)
    {
        public (byte Piece, Flow After, bool Held) this[int i] => i == 0 ? First : Second;
    }

    private readonly record struct Flow(byte Cur, byte Hold, byte Qi, bool Can)
    {
        public static Flow FromRoot(TSpinRoot root) =>
            new(root.Current < Empty ? root.Current : (byte)Unseen,
                root.HoldKnown ? root.Hold : (byte)Unseen,
                0,
                root.HoldKnown && !root.HoldUsed);

        public OptionPair GetOptions(byte[] next, bool holdKnown)
        {
            byte At(int i) => i < next.Length ? next[i] : (byte)Unseen;
            (byte, Flow, bool) a = default, b = default;
            var n = 0;
            if (Cur < Empty)
                a = (Cur, new Flow(At(Qi), Hold, (byte)Math.Min(Qi + 1, 15), true), false);
            if (Cur < Empty) n = 1;

            if (Can && holdKnown)
            {
                if (Hold < Empty)
                {
                    if (Hold != Cur)
                    {
                        var item = (Hold, new Flow(At(Qi), Cur, (byte)Math.Min(Qi + 1, 15), true), true);
                        if (n == 0) a = item; else b = item;
                        n++;
                    }
                }
                else if (Hold == Empty && Cur < Empty && At(Qi) < Empty && At(Qi) != Cur)
                {
                    var item = (At(Qi), new Flow(At(Qi + 1), Cur, (byte)Math.Min(Qi + 2, 15), true), true);
                    if (n == 0) a = item; else b = item;
                    n++;
                }
            }
            return new OptionPair(a, b, n);
        }

        public int UntilT(byte[] next, bool holdKnown)
        {
            if (Cur == T) return 1;
            if (holdKnown && Hold == T) return Can ? 1 : (Cur < Empty ? 2 : 99);
            if (Cur >= Empty) return 99;
            for (var i = Qi; i < next.Length; i++)
                if (next[i] == T)
                {
                    var ahead = i - Qi;
                    return holdKnown && Hold == Empty && Can ? Math.Max(1, ahead + 1) : ahead + 2;
                }
            return 99;
        }

        public uint Code => (uint)(Cur | Hold << 4 | Qi << 8 | (Can ? 1 << 12 : 0));
    }

    private readonly record struct BeamNode(Board Board, Flow Flow, TSpinWay Way, TSpinFacts Facts, int Cost, int Step0Group);

    private readonly record struct NextNode(Board Board, Flow Flow, TSpinWay Way, int Cost);

    private readonly record struct Finalist(
        TSpinFind Find,
        TSpinRoot After,
        Board Board,
        int Drawn,
        bool IsSeed,
        (int Holes, int MaxHeight, int HeightSquaredSum, int Roughness) Hygiene,
        int SlotHint = 0);

    private sealed class WorkerScratch
    {
        public readonly Planes Setup = new(), Spin = new();
        public readonly List<NextNode> Layer2 = [], Next2 = [];
        public readonly HashSet<(Board, uint)> Seen2 = [];
        public readonly List<(Board Board, Flow Flow, int Cost)> WaitCur = [], WaitNext = [];
        public long ConcreteSearches, WaitingChecks, Replays;

        public void Reset()
        {
            Setup.Reset();
            Spin.Reset();
            Layer2.Clear();
            Next2.Clear();
            Seen2.Clear();
            WaitCur.Clear();
            WaitNext.Clear();
            ConcreteSearches = WaitingChecks = Replays = 0;
        }
    }

    // ------------------------------------------------------------------ self-contained TetrioCorrected bitboard planes

    private sealed class Planes
    {
        public const int Ceil = 20, Stride = 24, Pad = 4;
        private static readonly (int X, int Y)[][][] Cells = Enumerable.Range(0, 7)
            .Select(p => Enumerable.Range(0, 4).Select(r => ContinuationMoveGenerator.LocalCells(p, r)).ToArray()).ToArray();
        private static readonly (int To, (int X, int Y)[] Offsets, int Upgrade)[][][] Kicks = Enumerable.Range(0, 7)
            .Select(p => Enumerable.Range(0, 4).Select(r => new[] { 1, 3, 2 }.Select(d =>
            {
                var to = (r + d) % 4;
                var off = new[] { (0, 0) }.Concat(p == O ? [] : ContinuationMoveGenerator.KickOffsets(p, r, to, ContinuationRulesTable.TetrioCorrected)).ToArray();
                var up = off.Length > 4 && ContinuationMoveGenerator.UpgradeOffset(r, to) is { } u && u == off[4] ? 4 : 99;
                return (to, off, up);
            }).ToArray()).ToArray()).ToArray();
        private static readonly int[][] MaxDy = Cells.Select(p => p.Select(r => r.Max(c => c.Y)).ToArray()).ToArray();
        private static readonly (int R, int Ox, int Oy)[][] Canon = MakeCanon();
        private static readonly (int Dy, int Min, int W)[][] TRows = Enumerable.Range(0, 4).Select(r => Enumerable.Range(0, 3)
            .Select(dy => (dy, Cells[T][r].Where(c => c.Y == dy).Select(c => c.X).DefaultIfEmpty(0).Min(), Cells[T][r].Count(c => c.Y == dy)))
            .Where(t => t.Item3 > 0).ToArray()).ToArray();
        private static readonly (int From, int X, int Y)[][] UpgradeInto = Enumerable.Range(0, 4).Select(to => Enumerable.Range(0, 4)
            .Where(from => ContinuationMoveGenerator.UpgradeOffset(from, to) is not null)
            .Select(from => (from, ContinuationMoveGenerator.UpgradeOffset(from, to)!.Value.X, ContinuationMoveGenerator.UpgradeOffset(from, to)!.Value.Y)).ToArray()).ToArray();
        private static readonly (int From, (int X, int Y)[] Tests)[][] TurnsInto = Enumerable.Range(0, 4).Select(to => Enumerable.Range(0, 4)
            .SelectMany(from => Kicks[T][from].Where(k => k.To == to).Select(k => (from, k.Offsets))).ToArray()).ToArray();
        private static readonly uint[] TKeep = Enumerable.Range(0, 4).Select(r => (1u << (Ceil + 3 - MaxDy[T][r])) - 1).ToArray();
        private static readonly Vector256<uint> HighLanes = Vector256.Create(~0u, ~0u, ~0u, ~0u, ~0u, 0u, 0u, 0u);

        private static (int, int, int)[][] MakeCanon()
        {
            var canon = new (int, int, int)[7][];
            for (var p = 0; p < 7; p++)
            {
                canon[p] = new (int, int, int)[4];
                for (var r = 0; r < 4; r++)
                {
                    canon[p][r] = (r, 0, 0);
                    var a = Cells[p][r].OrderBy(c => c).ToArray();
                    for (var c = 0; c < r; c++)
                    {
                        var b = Cells[p][c].OrderBy(x => x).ToArray();
                        var (ox, oy) = (a[0].X - b[0].X, a[0].Y - b[0].Y);
                        if (Enumerable.Range(0, 4).All(i => a[i].X - b[i].X == ox && a[i].Y - b[i].Y == oy)) { canon[p][r] = (c, ox, oy); break; }
                    }
                }
            }
            return canon;
        }

        public static ReadOnlySpan<(int X, int Y)> LocalCells(int p, int r) => Cells[p][r];

        public readonly uint[] _free = new uint[4 * Stride], _reach = new uint[4 * Stride], _spin = new uint[4 * Stride], _upg = new uint[4 * Stride],
            _ground = new uint[4 * Stride], _cand = new uint[4 * Stride], _pend = new uint[4 * Stride], _own = new uint[4 * Stride],
            _n = new uint[Stride], _c = new uint[Stride], _land = new uint[Stride];
        private readonly uint[] _m = new uint[64];

        public void Reset()
        {
            Array.Clear(_free); Array.Clear(_reach); Array.Clear(_spin); Array.Clear(_upg);
            Array.Clear(_ground); Array.Clear(_cand); Array.Clear(_pend); Array.Clear(_own);
            Array.Clear(_n); Array.Clear(_c); Array.Clear(_land); Array.Clear(_m);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static ref uint At(uint[] a, int r, int lane) => ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(a), r * Stride + Pad + lane);
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<uint> Lo(uint[] a, int r, int shift = 0) => Vector256.LoadUnsafe(ref At(a, r, -shift));
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<uint> Hi(uint[] a, int r, int shift = 0) => Vector256.LoadUnsafe(ref At(a, r, 8 - shift));
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Store(uint[] a, int r, Vector256<uint> lo, Vector256<uint> hi) { lo.StoreUnsafe(ref At(a, r, 0)); hi.StoreUnsafe(ref At(a, r, 8)); }
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<uint> Shift(Vector256<uint> v, int s) => s >= 0 ? Vector256.ShiftLeft(v, s) : Vector256.ShiftRightLogical(v, -s);

        public (int Rotation, int X, int Y) Name(int p, int r, int xi, int b)
        {
            if ((At(_own, r, xi) >> b & 1) != 0) return (r, xi - 2, b - 3);
            for (var other = r + 1; other < 4; other++)
            {
                var (cr, ox, oy) = Canon[p][other];
                if (cr != r || other == r) continue;
                var (lane, bit) = (xi - ox, b - oy);
                if ((uint)lane < 13 && (uint)bit < 32 && (At(_own, other, lane) >> bit & 1) != 0) return (other, lane - 2, bit - 3);
            }
            throw new InvalidOperationException("merged placement without an owning pose");
        }

        public bool OwnRests(int p, int r, int x, int y)
        {
            if (p == O && r != 0) return false;
            var (lane, bit) = (x + 2, y + 3);
            return (uint)r < 4 && (uint)lane < 13 && (uint)bit < 32 && (At(_own, r, lane) >> bit & 1) != 0;
        }

        public bool Straight(int r, int xi, int b) => (~At(_free, r, xi) >> b & ((1u << (24 - b)) - 1)) == 0;

        public void Prepare(ReadOnlySpan<uint> cols, int p)
        {
            Span<uint> pad = stackalloc uint[24];
            pad.Clear();
            for (var c = 0; c < 10; c++) pad[c + 6] = ~cols[c] & 0x0FFFFFFF;
            ref var first = ref MemoryMarshal.GetReference(pad);
            var nr = p == O ? 1 : 4;
            for (var r = 0; r < nr; r++)
            {
                var lo = Vector256.Create(0x7FFFFFFFu);
                var hi = lo;
                foreach (var (dx, dy) in Cells[p][r])
                {
                    lo &= Vector256.ShiftLeft(Vector256.LoadUnsafe(ref first, (nuint)(4 + dx)), 3 - dy);
                    hi &= Vector256.ShiftLeft(Vector256.LoadUnsafe(ref first, (nuint)(12 + dx)), 3 - dy);
                }
                Store(_free, r, lo, hi & HighLanes);
            }
        }

        public bool Flood(ReadOnlySpan<uint> cols, int p)
        {
            var nr = p == O ? 1 : 4;
            if ((At(_free, 0, 5) >> 23 & 1) == 0) return false;
            Array.Clear(_reach);
            Array.Clear(_pend);
            var isT = p == T;
            if (isT) { Array.Clear(_spin); Array.Clear(_upg); }
            uint any = 0;
            for (var c = 0; c < 10; c++) any |= cols[c];
            var top = 32 - BitOperations.LeadingZeroCount(any);
            if (top >= 20) { At(_reach, 0, 5) = 1u << 23; At(_pend, 0, 5) = 1u << 23; }
            else
            {
                var sky = ((1u << 24) - 1) & ~((1u << (top + 3)) - 1);
                for (var r = 0; r < nr; r++)
                    for (var i = 0; i < 13; i++) At(_reach, r, i) = At(_pend, r, i) = At(_free, r, i) & sky;
            }
            while (true)
            {
                var work = false;
                for (var r = 0; r < nr; r++)
                {
                    var (nLo, nHi) = (Lo(_pend, r), Hi(_pend, r));
                    if ((nLo | nHi) == Vector256<uint>.Zero) continue;
                    work = true;
                    Store(_pend, r, Vector256<uint>.Zero, Vector256<uint>.Zero);
                    var (fLo, fHi) = (Lo(_free, r), Hi(_free, r));
                    var (rLo, rHi) = (Lo(_reach, r), Hi(_reach, r));
                    while (true)
                    {
                        var dLo = Vector256.ShiftRightLogical(nLo, 1) & fLo & ~rLo;
                        var dHi = Vector256.ShiftRightLogical(nHi, 1) & fHi & ~rHi;
                        rLo |= dLo; rHi |= dHi; nLo |= dLo; nHi |= dHi;
                        var grew = dLo | dHi;
                        Store(_n, 0, nLo, nHi);
                        for (var k = -1; k <= 1; k += 2)
                        {
                            dLo = Lo(_n, 0, k) & fLo & ~rLo;
                            dHi = Hi(_n, 0, k) & fHi & ~rHi;
                            rLo |= dLo; rHi |= dHi; nLo |= dLo; nHi |= dHi;
                            grew |= dLo | dHi;
                        }
                        if (grew == Vector256<uint>.Zero) break;
                    }
                    Store(_reach, r, rLo, rHi);
                    if (p == O) continue;
                    Store(_n, 0, nLo, nHi);
                    for (var d = 0; d < 3; d++)
                    {
                        var (to, offsets, up) = Kicks[p][r][d];
                        var (cLo, cHi) = (nLo, nHi);
                        Store(_c, 0, cLo, cHi);
                        for (var a = 0; a < offsets.Length; a++)
                        {
                            var (kx, ky) = offsets[a];
                            var lLo = Shift(Lo(_c, 0, kx), ky) & Lo(_free, to);
                            var lHi = Shift(Hi(_c, 0, kx), ky) & Hi(_free, to);
                            if ((lLo | lHi) == Vector256<uint>.Zero) continue;
                            if (isT)
                            {
                                Store(_spin, to, Lo(_spin, to) | lLo, Hi(_spin, to) | lHi);
                                if (a == up) Store(_upg, to, Lo(_upg, to) | lLo, Hi(_upg, to) | lHi);
                            }
                            var (tLo, tHi) = (Lo(_reach, to), Hi(_reach, to));
                            Store(_pend, to, Lo(_pend, to) | (lLo & ~tLo), Hi(_pend, to) | (lHi & ~tHi));
                            Store(_reach, to, tLo | lLo, tHi | lHi);
                            Store(_land, 0, lLo, lHi);
                            cLo &= ~Shift(Lo(_land, 0, -kx), -ky);
                            cHi &= ~Shift(Hi(_land, 0, -kx), -ky);
                            if ((cLo | cHi) == Vector256<uint>.Zero) break;
                            Store(_c, 0, cLo, cHi);
                        }
                    }
                }
                if (!work) break;
            }
            return true;
        }

        public void Ground(int p)
        {
            var nr = p == O ? 1 : 4;
            Array.Clear(_own);
            Array.Clear(_ground);
            for (var r = 0; r < nr; r++)
            {
                var keep = (1u << (Ceil + 3 - MaxDy[p][r])) - 1;
                for (var i = 0; i < 13; i++) At(_ground, r, i) = At(_own, r, i) = At(_reach, r, i) & ~(At(_free, r, i) << 1) & keep;
            }
            for (var r = 0; r < nr; r++)
            {
                var (cr, ox, oy) = Canon[p][r];
                if (cr == r) continue;
                for (var i = 0; i < 13; i++)
                {
                    var g = At(_ground, r, i);
                    if (g == 0) continue;
                    At(_ground, cr, i + ox) |= oy >= 0 ? g << oy : g >> -oy;
                    At(_ground, r, i) = 0;
                }
            }
        }

        public int TLines(int r, int xi, int b)
        {
            var n = 0;
            foreach (var (dy, min, w) in TRows[r]) n += (int)(_m[16 * (w - 1) + xi + min] >> (b - 3 + dy) & 1);
            return n;
        }

        public int TStatic(ReadOnlySpan<uint> cols, int r, int xi, int b)
        {
            var (px, py) = (xi - 1, b - 2);
            int a = Occ(cols, px - 1, py + 1), bb = Occ(cols, px + 1, py + 1), c = Occ(cols, px - 1, py - 1), d = Occ(cols, px + 1, py - 1);
            if (a + bb + c + d < 3) return 0;
            if ((r switch { 0 => a + bb, 1 => bb + d, 2 => c + d, _ => a + c }) == 2) return 2;
            foreach (var (from, ox, oy) in UpgradeInto[r])
            {
                var (lane, bit) = (xi - ox, b - oy);
                if ((uint)lane < 13 && (uint)bit < 31 && (At(_free, from, lane) >> bit & 1) != 0) return 1;
            }
            return 0;
        }

        public bool CanArrive(int r, int xi, int b)
        {
            foreach (var (from, tests) in TurnsInto[r])
                for (var a = 0; a < tests.Length; a++)
                {
                    var (lane, bit) = (xi - tests[a].X, b - tests[a].Y);
                    if ((uint)lane >= 13 || (uint)bit >= 31 || (At(_free, from, lane) >> bit & 1) == 0) continue;
                    var first = true;
                    for (var e = 0; e < a && first; e++)
                    {
                        var (l2, b2) = (lane + tests[e].X, bit + tests[e].Y);
                        if ((uint)l2 < 13 && (uint)b2 < 31 && (At(_free, r, l2) >> b2 & 1) != 0) first = false;
                    }
                    if (first) return true;
                }
            return false;
        }

        public bool KeepArrivable()
        {
            uint any = 0;
            for (var r = 0; r < 4; r++)
                for (var xi = 0; xi < 13; xi++)
                {
                    var c = At(_cand, r, xi);
                    if (c == 0) continue;
                    var g = c;
                    while (g != 0)
                    {
                        var b = BitOperations.TrailingZeroCount(g);
                        g &= g - 1;
                        if (!CanArrive(r, xi, b)) c &= ~(1u << b);
                    }
                    At(_cand, r, xi) = c;
                    any |= c;
                }
            return any != 0;
        }

        public bool TSlots(ReadOnlySpan<uint> cols)
        {
            Span<uint> pre = stackalloc uint[11], suf = stackalloc uint[11];
            var m = _m.AsSpan();
            pre[0] = 0xFFFFF; suf[10] = 0xFFFFF;
            for (var c = 0; c < 10; c++) pre[c + 1] = pre[c] & cols[c];
            for (var c = 9; c >= 0; c--) suf[c] = suf[c + 1] & cols[c];
            m.Clear();
            for (var x = 0; x < 10; x++)
            {
                var e0 = ~cols[x];
                m[x + 2] = pre[x] & e0 & suf[x + 1];
                if (x < 9)
                {
                    var e1 = e0 & ~cols[x + 1];
                    m[16 + x + 2] = pre[x] & e1 & suf[x + 2];
                    if (x < 8) m[32 + x + 2] = pre[x] & e1 & ~cols[x + 2] & suf[x + 3];
                }
            }
            uint rowsAny = 0;
            for (var x = 2; x < 12; x++) rowsAny |= m[x] | m[16 + x] | m[32 + x];
            if (rowsAny == 0) return false;

            Prepare(cols, T);
            Span<uint> occ = stackalloc uint[24];
            occ.Fill(~0u);
            for (var c = 0; c < 10; c++) occ[c + 6] = cols[c];
            ref var o0 = ref MemoryMarshal.GetReference(occ);
            var low = Vector256.Create(7u);
            var (three0, three1) = (Vector256<uint>.Zero, Vector256<uint>.Zero);
            for (var half = 0; half < 2; half++)
            {
                var left = Vector256.LoadUnsafe(ref o0, (nuint)(4 + 8 * half));
                var right = Vector256.LoadUnsafe(ref o0, (nuint)(6 + 8 * half));
                var (tl, tr, bl, br) = (Vector256.ShiftLeft(left, 1), Vector256.ShiftLeft(right, 1),
                    Vector256.ShiftLeft(left, 3) | low, Vector256.ShiftLeft(right, 3) | low);
                var three = (tl & tr & (bl | br)) | (bl & br & (tl | tr));
                if (half == 0) three0 = three; else three1 = three;
            }
            ref var m0 = ref MemoryMarshal.GetArrayDataReference(_m);
            var some = Vector256<uint>.Zero;
            for (var r = 0; r < 4; r++)
            {
                var (lo, hi) = (Vector256<uint>.Zero, Vector256<uint>.Zero);
                foreach (var (dy, min, w) in TRows[r])
                {
                    var at = (nuint)(16 * (w - 1) + min);
                    lo |= Vector256.ShiftLeft(Vector256.LoadUnsafe(ref m0, at), 3 - dy);
                    hi |= Vector256.ShiftLeft(Vector256.LoadUnsafe(ref m0, at + 8), 3 - dy);
                }
                var (fLo, fHi) = (Lo(_free, r), Hi(_free, r));
                var keep = Vector256.Create(TKeep[r]);
                var stuckLo = ~(Lo(_free, r, 1) | Lo(_free, r, -1) | Vector256.ShiftRightLogical(fLo, 1));
                var stuckHi = ~(Hi(_free, r, 1) | Hi(_free, r, -1) | Vector256.ShiftRightLogical(fHi, 1));
                lo &= fLo & ~Vector256.ShiftLeft(fLo, 1) & keep & (three0 | stuckLo);
                hi &= fHi & ~Vector256.ShiftLeft(fHi, 1) & keep & (three1 | stuckHi);
                Store(_cand, r, lo, hi);
                some |= lo | hi;
            }
            return some != Vector256<uint>.Zero;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int Occ(ReadOnlySpan<uint> cols, int x, int y) => (uint)x >= 10 || y < 0 || (cols[x] >> y & 1) != 0 ? 1 : 0;

        public int SpinKind(ReadOnlySpan<uint> cols, int r, int xi, int b)
        {
            if ((At(_spin, r, xi) >> b & 1) == 0) return 0;
            var (px, py) = (xi - 1, b - 2);
            int a = Occ(cols, px - 1, py + 1), bb = Occ(cols, px + 1, py + 1), c = Occ(cols, px - 1, py - 1), d = Occ(cols, px + 1, py - 1);
            if (a + bb + c + d >= 3)
            {
                var front = r switch { 0 => a + bb, 1 => bb + d, 2 => c + d, _ => a + c };
                return front == 2 || (At(_upg, r, xi) >> b & 1) != 0 ? 2 : 1;
            }
            return (At(_free, r, xi - 1) >> b & 1) == 0 && (At(_free, r, xi + 1) >> b & 1) == 0 && (At(_free, r, xi) >> (b + 1) & 1) == 0 ? 1 : 0;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int Apply(ReadOnlySpan<uint> cols, int p, int r, int x, int y, Span<uint> o)
        {
            cols.CopyTo(o);
            foreach (var (dx, dy) in Cells[p][r]) o[x + dx] |= 1u << (y + dy);
            var full = o[0] & o[1] & o[2] & o[3] & o[4] & o[5] & o[6] & o[7] & o[8] & o[9];
            if (full == 0) return 0;
            if (Bmi2.IsSupported)
                for (var c = 0; c < 10; c++) o[c] = Bmi2.ParallelBitExtract(o[c], ~full);
            else
                for (var c = 0; c < 10; c++) o[c] = ExtractScalar(o[c], ~full);
            return BitOperations.PopCount(full);
        }

        private static uint ExtractScalar(uint v, uint mask)
        {
            uint r = 0;
            var k = 0;
            for (var y = 0; y < 20; y++)
                if ((mask >> y & 1) != 0) r |= (v >> y & 1u) << k++;
            return r;
        }
    }
}
