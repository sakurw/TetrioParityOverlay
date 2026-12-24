// ParkingSim: paired 7-bag game simulation without garbage comparing
//   (a) today's selection (TSpinFindSelection.Shown order, re-rooted plan keeping via TSpinFindStore.After + ContinuationRoute.IsBetterThan, net score left out) against
//   (b) TSpinParking (same net-free Spin-1 tier, present free piece parked with NextTSpin in view).
// Also runs ParkingTests via: ParkingSim test [states.tsv]
//
// Simulation usage:
//   ParkingSim <states.tsv | empty | -> [games = 200] [threads = 4] [seed = 1] [ablation flags]
//   Ablation flags (see new/ablation):
//     --old-keep-plan on|off     --old-pair-rank off|on|single     --old-park-places off|on|hygiene
//     --new-keep-plan on|off     --new-pair-rank on|off|single     --new-park-places on|off|hygiene
using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using TetrioParity.ContinuationRuntime;
using TetrioParity.ContinuationRuntime.Tests;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

if (args.Length > 0 && string.Equals(args[0], "test", StringComparison.OrdinalIgnoreCase))
{
    ParkingTests.All(args.Length > 1 ? args[1] : null);
    Console.WriteLine("PASS    ParkingTests.All");
    return 0;
}

var (statesArg, games, threads, seed, oldOpts, newOpts) = SimArgs.Parse(args);
if (games < 1) throw new ArgumentOutOfRangeException(nameof(games), "games must be >= 1");
threads = Math.Clamp(threads, 1, 64);

var startEntries = SimStates.Load(statesArg);
Console.WriteLine($"ParkingSim: states={(startEntries.Count > 0 ? $"{statesArg} ({startEntries.Count} positions)" : "(empty boards only)")}, games={games}, threads={threads}, seed={seed}");
Console.WriteLine($"  old: {FormatMode(oldOpts)}");
Console.WriteLine($"  new: {FormatMode(newOpts)}");

var parkBudget = TimeSpan.FromMilliseconds(25);
var workerCount = Math.Min(threads, games);
var innerThreads = Math.Max(1, threads / workerCount);

var suites = new List<(string Name, bool FromFile, int Pieces)>();
if (startEntries.Count > 0)
{
    suites.Add(("states-30", true, 30));
    suites.Add(("states-60", true, 60));
}
suites.Add(("empty-30", false, 30));
suites.Add(("empty-60", false, 60));

var allToday = new List<GameRecord>();
var allParked = new List<GameRecord>();
var allParkMs = new List<double>();

var workers = new SimWorker[workerCount];
for (var w = 0; w < workerCount; w++) workers[w] = new SimWorker(innerThreads);
try
{
    foreach (var (name, fromFile, horizon) in suites)
    {
        var todayArr = new GameRecord[games];
        var parkedArr = new GameRecord[games];
        var parkMsArr = new List<double>[games];
        var nextGame = -1;

        Parallel.For(0, workerCount, new ParallelOptions { MaxDegreeOfParallelism = workerCount }, wIdx =>
        {
            var worker = workers[wIdx];
            while (true)
            {
                var g = Interlocked.Increment(ref nextGame);
                if (g >= games) break;

                var gameSeed = HashSeed(seed, fromFile ? 1 : 2, horizon, g);
                var (startRoot, tail) = BuildEpisode(fromFile ? startEntries[g % startEntries.Count] : null, horizon, gameSeed);
                var localMs = new List<double>(horizon);

                todayArr[g] = PlayGame(startRoot, tail, horizon, oldOpts, isRightArm: false, worker.Core, worker.Budget, worker.Parking, worker.Describe, parkBudget, null);
                parkedArr[g] = PlayGame(startRoot, tail, horizon, newOpts, isRightArm: true, worker.Core, worker.Budget, worker.Parking, worker.Describe, parkBudget, localMs);
                parkMsArr[g] = localMs;
            }
        });

        var todayGames = todayArr.ToList();
        var parkedGames = parkedArr.ToList();
        var suiteParkMs = new List<double>(games * horizon);
        for (var g = 0; g < games; g++) suiteParkMs.AddRange(parkMsArr[g]);

        ReportSuite(name, horizon, todayGames, parkedGames, suiteParkMs);
        allToday.AddRange(todayGames);
        allParked.AddRange(parkedGames);
        allParkMs.AddRange(suiteParkMs);
    }
}
finally
{
    foreach (var worker in workers) worker.Dispose();
}

if (suites.Count > 1)
    ReportOverall(allToday, allParked, allParkMs, threads);

return 0;

static int HashSeed(int seed, int kind, int horizon, int game)
{
    unchecked
    {
        var h = (uint)seed * 0x9E3779B1u;
        h = (h ^ (uint)kind) * 0x85EBCA6Bu;
        h = (h ^ (uint)horizon) * 0xC2B2AE35u;
        h = (h ^ (uint)game) * 0x27D4EB2Fu;
        return (int)(h & 0x7FFFFFFFu);
    }
}

static (TSpinRoot Start, byte[] Tail) BuildEpisode(StartState? state, int horizon, int gameSeed)
{
    var rng = new Random(gameSeed);
    var neededTail = horizon * 2 + 16;

    if (state is null)
    {
        var stream = new List<byte>(neededTail + 6);
        while (stream.Count < neededTail + 6) AppendBag(127, rng, stream);
        var root = new TSpinRoot(new ushort[40], stream[0], 7, false, true, stream.GetRange(1, 5).ToArray());
        return (root, stream.Skip(6).ToArray());
    }

    var nextInts = state.Next.Select(b => (int)b).ToArray();
    int bagBeforeNext;
    if (state.Bag is >= 1 and <= 127 && ContinuationRootRequest.IsConsistent(state.Bag, nextInts))
    {
        bagBeforeNext = state.Bag;
    }
    else
    {
        var valid = Enumerable.Range(1, 127).Where(b => ContinuationRootRequest.IsConsistent(b, nextInts)).ToList();
        var withCur = !state.HoldUsed
            ? valid.Where(b => b == 127 || (b >> state.Current & 1) == 0).ToList()
            : [];
        var pool = withCur.Count > 0 ? withCur : valid;
        bagBeforeNext = pool.Count > 0 ? pool[rng.Next(pool.Count)] : 127;
    }

    var bagAfterNext = bagBeforeNext;
    foreach (var p in nextInts)
    {
        var rest = bagAfterNext & ~(1 << p);
        bagAfterNext = rest == 0 ? 127 : rest;
    }

    var tail = new List<byte>(neededTail + 7);
    AppendBag(bagAfterNext, rng, tail);
    while (tail.Count < neededTail) AppendBag(127, rng, tail);

    // Ensure Next has 5 visible pieces as in standard play if the file had fewer.
    var initNext = state.Next.ToList();
    var tailAt = 0;
    while (initNext.Count < 5) initNext.Add(tail[tailAt++]);

    var start = new TSpinRoot((ushort[])state.Rows.Clone(), state.Current, state.Hold, state.HoldUsed, true, initNext.ToArray());
    return (start, tail.Skip(tailAt).ToArray());

    static void AppendBag(int mask, Random rng, List<byte> dst)
    {
        Span<byte> buf = stackalloc byte[7];
        var n = 0;
        for (byte p = 0; p < 7; p++) if ((mask >> p & 1) != 0) buf[n++] = p;
        for (var i = n - 1; i > 0; i--)
        {
            var j = rng.Next(i + 1);
            (buf[i], buf[j]) = (buf[j], buf[i]);
        }
        for (var i = 0; i < n; i++) dst.Add(buf[i]);
    }
}

static string FormatMode(ParkingAblationOptions o) =>
    $"keep-plan={(o.KeepPlan ? "on" : "off")}, pair-rank={o.PairRank.ToString().ToLowerInvariant()}, park-places={o.ParkPlaces.ToString().ToLowerInvariant()}";

static GameRecord PlayGame(
    TSpinRoot start,
    byte[] tail,
    int horizon,
    ParkingAblationOptions mode,
    bool isRightArm,
    ITSpinCore core,
    ITSpinBudget budget,
    TSpinParking parking,
    TSpinPatternSearch describe,
    TimeSpan parkBudget,
    List<double>? parkMs)
{
    const int TPiece = 5, Empty = 7, Most = 5;
    if (mode.PairRank != ParkingPairRankMode.Off) parking.ResetPlan();
    TSpinFindStore? savedSelectionStore = null;

    var rows = (ushort[])start.Rows.Clone();
    var current = start.Current;
    var hold = start.Hold;
    var holdUsed = start.HoldUsed;
    var queue = new Queue<byte>(start.Next);
    var tailIdx = 0;

    byte DrawNext()
    {
        while (queue.Count < 5 && tailIdx < tail.Length) queue.Enqueue(tail[tailIdx++]);
        var nextPiece = queue.Dequeue();
        if (tailIdx < tail.Length) queue.Enqueue(tail[tailIdx++]);
        return nextPiece;
    }

    int fullSpins = 0, doubleTriple = 0, placed = 0, attackLines = 0;
    int freePresentTurns = 0, diffChoiceTurns = 0, givenUpTurns = 0;
    int tPlaced = 0, tFull = 0, tDoubleTriple = 0, tWasted = 0;
    int postSpinHolesSum = 0, postSpinMaxHSum = 0, postSpinBumpSum = 0;
    var spinTurns = new List<int>();
    var nextSlotReadyPieces = new List<int>();
    var waitingNextSlot = false;
    var piecesSinceSpin = 0;
    TSpinSlot? pendingSlot = null;
    var deadEnd = false;

    for (var turn = 0; turn < horizon; turn++)
    {
        while (queue.Count < 5 && tailIdx < tail.Length) queue.Enqueue(tail[tailIdx++]);
        var nextArr = queue.Take(5).ToArray();
        var root = new TSpinRoot((ushort[])rows.Clone(), current, hold, holdUsed, true, nextArr);

        var store = new TSpinFindStore(root);
        core.Run(root, Most, store, budget, CancellationToken.None);

        var fallbackNext0 = (byte)(queue.Count > 0 ? queue.Peek() : Empty);
        SimChoice? move = null;
        var presentIsFree = false;
        TSpinSlot? shownSlot = null;
        var shownPlacements = 0;
        var diffChoice = false;

        if (mode.PairRank == ParkingPairRankMode.Off)
        {
            move = PickSelectionMove(
                root,
                store,
                fallbackNext0,
                describe,
                ref savedSelectionStore,
                mode.KeepPlan,
                mode.ParkPlaces,
                parking,
                parkBudget,
                parkMs,
                out presentIsFree,
                out shownSlot,
                out shownPlacements);
        }
        else
        {
            savedSelectionStore = null;
            if (store.Count > 0)
            {
                var sw = Stopwatch.StartNew();
                var parked = parking.Select(store, parkBudget, mode, CancellationToken.None);
                var ms = sw.Elapsed.TotalMilliseconds;
                parkMs?.Add(ms);
                if (parked is not null)
                {
                    var p0 = parked.PresentPlace;
                    move = new SimChoice(p0.Piece, p0.Rotation, p0.X, p0.Y, p0.UsesHold);
                    presentIsFree = parked.PresentIsFree;
                    var tStep = parked.Way[parked.Find.Placements - 1];
                    shownSlot = new TSpinSlot(tStep.Rotation, tStep.X, tStep.Y, parked.Find.Kind, parked.Find.Lines);
                    shownPlacements = parked.Find.Placements;
                }
            }
            move ??= SimpleFallback.Choose(rows, current, hold, holdUsed, fallbackNext0);
        }

        if (isRightArm)
        {
            TSpinFindStore? statelessStore = null;
            var todayMove = PickSelectionMove(
                root,
                store,
                fallbackNext0,
                describe: null,
                ref statelessStore,
                keepPlan: false,
                ParkingPlacesMode.Off,
                parking: null,
                parkBudget,
                parkMs: null,
                out _,
                out _,
                out _);
            diffChoice = !SameChoice(move, todayMove);
        }

        if (move is not { } chosen)
        {
            deadEnd = true;
            break;
        }

        // Apply HOLD transition if requested.
        int activePiece = current;
        if (chosen.UsesHold)
        {
            if (holdUsed) { deadEnd = true; break; }
            if (hold == Empty)
            {
                hold = current;
                activePiece = DrawNext();
            }
            else
            {
                (activePiece, hold) = (hold, current);
            }
        }

        if (activePiece != chosen.Piece || !SimRules.TryApply(rows, activePiece, chosen.Rotation, chosen.X, chosen.Y, out var kind, out var lines))
        {
            deadEnd = true;
            break;
        }

        placed++;
        if (presentIsFree) freePresentTurns++;
        if (diffChoice) diffChoiceTurns++;

        if (pendingSlot is { } prevSlot)
        {
            var completedPrev = activePiece == TPiece && kind > 0
                && chosen.Rotation == prevSlot.Rotation && chosen.X == prevSlot.X && chosen.Y == prevSlot.Y
                && (kind >= 2 ? 2 : 1) == prevSlot.Kind && lines == prevSlot.Lines;
            var keptPrev = shownSlot is { } curSlot && curSlot == prevSlot;
            if (!completedPrev && !keptPrev)
                givenUpTurns++;
        }
        pendingSlot = shownSlot is { } nextShown && shownPlacements >= 2 && !(activePiece == TPiece && kind > 0)
            ? nextShown
            : null;

        attackLines += AttackFor(kind, lines);

        if (activePiece == TPiece)
        {
            tPlaced++;
            if (kind >= 2)
            {
                tFull++;
                if (lines >= 2) tDoubleTriple++;
            }
            else
            {
                tWasted++;
            }
        }

        if (kind >= 2)
        {
            fullSpins++;
            if (lines >= 2) doubleTriple++;
            spinTurns.Add(placed);

            var postH = ParkingReasons.Hygiene(rows);
            postSpinHolesSum += postH.Holes;
            postSpinMaxHSum += postH.MaxHeight;
            postSpinBumpSum += postH.Roughness;

            piecesSinceSpin = 0;
            if (HasReadyFullTSlot(rows))
            {
                nextSlotReadyPieces.Add(0);
                waitingNextSlot = false;
            }
            else
            {
                waitingNextSlot = true;
            }
        }
        else if (waitingNextSlot)
        {
            piecesSinceSpin++;
            if (HasReadyFullTSlot(rows))
            {
                nextSlotReadyPieces.Add(piecesSinceSpin);
                waitingNextSlot = false;
            }
        }

        current = DrawNext();
        holdUsed = false;
    }

    // Observed consecutive non-spin gaps, plus censored game mean gap (horizon - fullSpins) / (fullSpins + 1.0) defined for every game.
    var pairGaps = new List<int>();
    for (var i = 1; i < spinTurns.Count; i++) pairGaps.Add(spinTurns[i] - spinTurns[i - 1] - 1);
    var censoredGap = (horizon - fullSpins) / (fullSpins + 1.0);

    return new GameRecord(
        horizon,
        placed,
        fullSpins,
        doubleTriple,
        deadEnd ? 1 : 0,
        attackLines,
        freePresentTurns,
        diffChoiceTurns,
        givenUpTurns,
        tPlaced,
        tFull,
        tDoubleTriple,
        tWasted,
        postSpinHolesSum,
        postSpinMaxHSum,
        postSpinBumpSum,
        censoredGap,
        pairGaps,
        nextSlotReadyPieces);
}

static SimChoice? PickSelectionMove(
    TSpinRoot root,
    TSpinFindStore store,
    byte fallbackNext0,
    TSpinPatternSearch? describe,
    ref TSpinFindStore? savedStore,
    bool keepPlan,
    ParkingPlacesMode parkPlaces,
    TSpinParking? parking,
    TimeSpan parkBudget,
    List<double>? parkMs,
    out bool presentIsFree,
    out TSpinSlot? shownSlot,
    out int shownPlacements)
{
    presentIsFree = false;
    shownSlot = null;
    shownPlacements = 0;

    if (store.Count > 0 || (keepPlan && savedStore is not null))
    {
        var nextInts = new int[root.Next.Length];
        for (var i = 0; i < root.Next.Length; i++) nextInts[i] = root.Next[i];
        var dummyReq = new ContinuationRootRequest(root.Rows, root.Current, root.Hold, root.HoldUsed, nextInts, [127]);

        TSpinFind? keptFind = null;
        ContinuationRoute? keptRoute = null;
        if (keepPlan && savedStore is not null)
        {
            // Re-root the previously shown way onto the current board via TSpinFindStore.After, matching TSpinSuggestionCoordinator.
            var rerooted = savedStore.After(root);
            if (rerooted.Count > 0)
            {
                var rerootedShown = TSpinFindSelection.Shown(rerooted, dummyReq, search: null, minimumLines: 0, CancellationToken.None);
                if (rerootedShown.Count > 0 && rerootedShown[0].Steps.Count > 0)
                {
                    keptRoute = rerootedShown[0];
                    keptFind = RouteToFind(root, keptRoute);
                }
            }
        }

        IReadOnlyList<ContinuationRoute> freshShown = store.Count > 0
            ? TSpinFindSelection.Shown(store, dummyReq, search: null, minimumLines: 0, CancellationToken.None)
            : [];

        TSpinFind chosenFind = default;
        var hasChosen = false;
        // ContinuationRoute.Compare == 0 ("neither is better, what is shown stays"): keep the re-rooted route unless freshShown[0].IsBetterThan(keptRoute).
        if (keptRoute is not null && (freshShown.Count == 0 || !freshShown[0].IsBetterThan(keptRoute)))
        {
            chosenFind = keptFind!.Value;
            hasChosen = true;
        }
        else if (freshShown.Count > 0 && freshShown[0].Steps.Count > 0)
        {
            chosenFind = RouteToFind(root, freshShown[0]);
            hasChosen = true;
        }

        if (hasChosen)
        {
            var playedFind = chosenFind;
            if (parkPlaces != ParkingPlacesMode.Off && parking is not null)
            {
                var sw = Stopwatch.StartNew();
                var parked = parking.Park(root, chosenFind, parkBudget, parkPlaces, CancellationToken.None);
                parkMs?.Add(sw.Elapsed.TotalMilliseconds);
                if (parked is not null)
                {
                    playedFind = parked.Find;
                    presentIsFree = parked.PresentIsFree;
                }
                else if (describe is not null)
                {
                    var (ess, _) = describe.Describe(root, playedFind);
                    presentIsFree = (ess & 1) == 0;
                }
            }
            else if (describe is not null)
            {
                var (ess, _) = describe.Describe(root, playedFind);
                presentIsFree = (ess & 1) == 0;
            }

            if (keepPlan && playedFind.Placements >= 2)
            {
                var nextSaved = new TSpinFindStore(root);
                nextSaved.Found([playedFind]);
                savedStore = nextSaved;
            }
            else
            {
                savedStore = null;
            }

            var count = playedFind.Placements;
            var s0 = playedFind.Way[0];
            var tStep = playedFind.Way[count - 1];
            shownSlot = new TSpinSlot(tStep.Rotation, tStep.X, tStep.Y, playedFind.Kind, playedFind.Lines);
            shownPlacements = count;
            return new SimChoice(s0.Piece, s0.Rotation, s0.X, s0.Y, s0.UsesHold);
        }
    }

    savedStore = null;
    return SimpleFallback.Choose(root.Rows, root.Current, root.Hold, root.HoldUsed, fallbackNext0);
}

static TSpinFind RouteToFind(TSpinRoot root, ContinuationRoute route)
{
    var count = route.Steps.Count;
    var way = default(TSpinWay);
    for (var si = 0; si < count; si++)
    {
        var st = route.Steps[si];
        way = way.With(si, st.Piece, st.Rotation, st.X, st.Y, st.UsesHold, st.Lines > 0);
    }
    var findKind = (byte)(route.IsProper ? 2 : 1);
    var findLines = (byte)route.Lines;
    return new TSpinFind(way, (byte)count, findKind, findLines, TSpinWays.Facts(root, way, count));
}

static bool SameChoice(SimChoice? a, SimChoice? b)
{
    if (a is not { } ca || b is not { } cb) return a is null && b is null;
    if (ca.Piece != cb.Piece || ca.UsesHold != cb.UsesHold) return false;
    if (ca.Rotation == cb.Rotation && ca.X == cb.X && ca.Y == cb.Y) return true;
    Span<int> cellsA = stackalloc int[4], cellsB = stackalloc int[4];
    var la = ContinuationMoveGenerator.LocalCells(ca.Piece, ca.Rotation);
    var lb = ContinuationMoveGenerator.LocalCells(cb.Piece, cb.Rotation);
    for (var i = 0; i < 4; i++)
    {
        cellsA[i] = (ca.Y + la[i].Y) * 16 + (ca.X + la[i].X + 3);
        cellsB[i] = (cb.Y + lb[i].Y) * 16 + (cb.X + lb[i].X + 3);
    }
    cellsA.Sort();
    cellsB.Sort();
    return cellsA.SequenceEqual(cellsB);
}

static int AttackFor(byte kind, int lines) =>
    kind >= 2
        ? lines switch { 1 => 2, 2 => 4, 3 => 6, _ => 0 }
        : lines switch { 2 => 1, 3 => 2, 4 => 4, _ => 0 };

static bool HasReadyFullTSlot(ushort[] rows)
{
    var canClear = false;
    for (var y = 0; y < 20; y++)
        if (BitOperations.PopCount((uint)rows[y]) >= 7) { canClear = true; break; }
    if (!canClear) return false;
    foreach (var pose in SimRules.All(rows, 5))
        if (pose.Kind >= 2) return true;
    return false;
}

static void ReportSuite(string name, int horizon, List<GameRecord> today, List<GameRecord> parked, List<double> parkMs)
{
    Console.WriteLine();
    Console.WriteLine($"=== {name} ({today.Count} paired games x {horizon} pieces) ===");
    PrintComparison(today, parked, parkMs, checkThreshold: false, threads: 0);
}

static void ReportOverall(List<GameRecord> today, List<GameRecord> parked, List<double> parkMs, int threads)
{
    Console.WriteLine();
    Console.WriteLine($"=== OVERALL ({today.Count} paired games across all suites) ===");
    PrintComparison(today, parked, parkMs, checkThreshold: true, threads: threads);
}

static void PrintComparison(List<GameRecord> today, List<GameRecord> parked, List<double> parkMs, bool checkThreshold, int threads)
{
    var n = today.Count;
    double Mean(Func<GameRecord, double> f, List<GameRecord> src) => src.Average(f);
    (double Diff, double Se) Paired(Func<GameRecord, double> f)
    {
        var diffs = new double[n];
        for (var i = 0; i < n; i++) diffs[i] = f(parked[i]) - f(today[i]);
        var mean = diffs.Average();
        if (n <= 1) return (mean, 0.0);
        double sq = 0;
        for (var i = 0; i < n; i++) { var d = diffs[i] - mean; sq += d * d; }
        return (mean, Math.Sqrt(sq / ((double)n * (n - 1))));
    }

    (double TodayMean, double ParkMean, double Diff, double Se, int Pairs) PairedWhere(
        Func<GameRecord, bool> ok,
        Func<GameRecord, double> f)
    {
        double tSum = 0, pSum = 0;
        int tCnt = 0, pCnt = 0;
        var diffs = new List<double>(n);
        for (var i = 0; i < n; i++)
        {
            var tOk = ok(today[i]);
            var pOk = ok(parked[i]);
            if (tOk) { tSum += f(today[i]); tCnt++; }
            if (pOk) { pSum += f(parked[i]); pCnt++; }
            if (tOk && pOk) diffs.Add(f(parked[i]) - f(today[i]));
        }
        var tMean = tCnt > 0 ? tSum / tCnt : 0.0;
        var pMean = pCnt > 0 ? pSum / pCnt : 0.0;
        if (diffs.Count == 0) return (tMean, pMean, pMean - tMean, 0.0, 0);
        var dMean = diffs.Average();
        if (diffs.Count <= 1) return (tMean, pMean, dMean, 0.0, diffs.Count);
        double sq = 0;
        for (var i = 0; i < diffs.Count; i++) { var d = diffs[i] - dMean; sq += d * d; }
        return (tMean, pMean, dMean, Math.Sqrt(sq / ((double)diffs.Count * (diffs.Count - 1))), diffs.Count);
    }

    static double ObservedGap(List<GameRecord> src)
    {
        long sum = 0, cnt = 0;
        foreach (var g in src) foreach (var v in g.ObservedGaps) { sum += v; cnt++; }
        return cnt > 0 ? (double)sum / cnt : src.Average(g => g.CensoredGap);
    }

    static double ObservedReadyPieces(List<GameRecord> src)
    {
        long sum = 0, cnt = 0;
        foreach (var g in src) foreach (var v in g.NextSlotReadyPieces) { sum += v; cnt++; }
        return cnt > 0 ? (double)sum / cnt : 0.0;
    }

    var tFull = Mean(g => g.FullPerPiece, today);
    var pFull = Mean(g => g.FullPerPiece, parked);
    var (dFull, seFull) = Paired(g => g.FullPerPiece);
    var relFull = tFull > 0 ? dFull / tFull * 100.0 : (pFull > 0 ? 100.0 : 0.0);

    var tDt = Mean(g => g.DoubleTriplePerPiece, today);
    var pDt = Mean(g => g.DoubleTriplePerPiece, parked);
    var (dDt, seDt) = Paired(g => g.DoubleTriplePerPiece);
    var relDt = tDt > 0 ? dDt / tDt * 100.0 : (pDt > 0 ? 100.0 : 0.0);

    var tAtk = Mean(g => g.AttackPerPiece, today);
    var pAtk = Mean(g => g.AttackPerPiece, parked);
    var (dAtk, seAtk) = Paired(g => g.AttackPerPiece);

    var tFree = Mean(g => g.FreePresentShare, today);
    var pFree = Mean(g => g.FreePresentShare, parked);
    var (dFree, seFree) = Paired(g => g.FreePresentShare);

    var tDiff = Mean(g => g.DiffChoiceShare, today);
    var pDiff = Mean(g => g.DiffChoiceShare, parked);
    var (dDiff, seDiff) = Paired(g => g.DiffChoiceShare);

    var tGive = Mean(g => g.GivenUpShare, today);
    var pGive = Mean(g => g.GivenUpShare, parked);
    var (dGive, seGive) = Paired(g => g.GivenUpShare);
    var tGiveCnt = today.Sum(g => g.GivenUpTurns);
    var pGiveCnt = parked.Sum(g => g.GivenUpTurns);

    var (tTFull, pTFull, dTFull, seTFull, _) = PairedWhere(g => g.TPlaced > 0, g => g.TFullShare);
    var (tTDt, pTDt, dTDt, seTDt, _) = PairedWhere(g => g.TPlaced > 0, g => g.TDoubleTripleShare);
    var (tTWaste, pTWaste, dTWaste, seTWaste, _) = PairedWhere(g => g.TPlaced > 0, g => g.TWastedShare);
    int tTSum = today.Sum(g => g.TPlaced), pTSum = parked.Sum(g => g.TPlaced);

    var (tPostHoles, pPostHoles, dPostHoles, sePostHoles, holePairs) = PairedWhere(g => g.FullSpins > 0, g => g.PostSpinHoles);
    var (tPostMaxH, pPostMaxH, dPostMaxH, sePostMaxH, _) = PairedWhere(g => g.FullSpins > 0, g => g.PostSpinMaxH);
    var (tPostBump, pPostBump, dPostBump, sePostBump, _) = PairedWhere(g => g.FullSpins > 0, g => g.PostSpinBump);

    var (tReady, pReady, dReady, seReady, _) = PairedWhere(g => g.NextSlotReadyPieces.Count > 0, g => g.NextSlotReadyMean);
    var tObsReady = ObservedReadyPieces(today);
    var pObsReady = ObservedReadyPieces(parked);

    var tObsGap = ObservedGap(today);
    var pObsGap = ObservedGap(parked);
    var tGap = Mean(g => g.CensoredGap, today);
    var pGap = Mean(g => g.CensoredGap, parked);
    var (dGap, seGap) = Paired(g => g.CensoredGap);

    var tDead = Mean(g => g.DeadEnd, today);
    var pDead = Mean(g => g.DeadEnd, parked);
    var (dDead, seDead) = Paired(g => g.DeadEnd);

    var sortedMs = parkMs.ToList();
    sortedMs.Sort();
    var meanMs = sortedMs.Count > 0 ? sortedMs.Average() : 0.0;
    var p95Ms = sortedMs.Count > 0 ? sortedMs[Math.Min(sortedMs.Count - 1, (int)Math.Ceiling(0.95 * sortedMs.Count) - 1)] : 0.0;

    Console.WriteLine($"  metric                         today        parking      paired diff (parking - today)");
    Console.WriteLine($"  full T-spins / piece         {tFull,8:F4}     {pFull,8:F4}     {dFull,+8:F4} +- {seFull:F4} ({relFull:+0.0;-0.0;0.0}%, {ZStr(dFull, seFull)} SE)");
    Console.WriteLine($"  doubles+triples / piece      {tDt,8:F4}     {pDt,8:F4}     {dDt,+8:F4} +- {seDt:F4} ({relDt:+0.0;-0.0;0.0}%, {ZStr(dDt, seDt)} SE)");
    Console.WriteLine($"  attack lines / piece         {tAtk,8:F4}     {pAtk,8:F4}     {dAtk,+8:F4} +- {seAtk:F4} ({ZStr(dAtk, seAtk)} SE)");
    Console.WriteLine($"  free present piece / turn    {tFree,8:F4}     {pFree,8:F4}     {dFree,+8:F4} +- {seFree:F4} ({ZStr(dFree, seFree)} SE)");
    Console.WriteLine($"  different choice / turn      {tDiff,8:F4}     {pDiff,8:F4}     {dDiff,+8:F4} +- {seDiff:F4} ({ZStr(dDiff, seDiff)} SE)");
    Console.WriteLine($"  shown T-spin given up / turn {tGive,8:F4}     {pGive,8:F4}     {dGive,+8:F4} +- {seGive:F4} (turns: {tGiveCnt} -> {pGiveCnt})");
    Console.WriteLine($"  T -> full T-spin / T         {tTFull,8:F4}     {pTFull,8:F4}     {dTFull,+8:F4} +- {seTFull:F4} (totals: {today.Sum(g => g.TFull)}/{tTSum} -> {parked.Sum(g => g.TFull)}/{pTSum})");
    Console.WriteLine($"  T -> double+triple / T       {tTDt,8:F4}     {pTDt,8:F4}     {dTDt,+8:F4} +- {seTDt:F4} (totals: {today.Sum(g => g.TDoubleTriple)}/{tTSum} -> {parked.Sum(g => g.TDoubleTriple)}/{pTSum})");
    Console.WriteLine($"  T wasted / T                 {tTWaste,8:F4}     {pTWaste,8:F4}     {dTWaste,+8:F4} +- {seTWaste:F4} (totals: {today.Sum(g => g.TWasted)}/{tTSum} -> {parked.Sum(g => g.TWasted)}/{pTSum})");
    Console.WriteLine($"  after-spin holes             {tPostHoles,8:F2}     {pPostHoles,8:F2}     {dPostHoles,+8:F2} +- {sePostHoles:F2} ({ZStr(dPostHoles, sePostHoles)} SE)");
    Console.WriteLine($"  after-spin highest           {tPostMaxH,8:F2}     {pPostMaxH,8:F2}     {dPostMaxH,+8:F2} +- {sePostMaxH:F2} ({ZStr(dPostMaxH, sePostMaxH)} SE)");
    Console.WriteLine($"  after-spin bumpiness         {tPostBump,8:F2}     {pPostBump,8:F2}     {dPostBump,+8:F2} +- {sePostBump:F2} ({ZStr(dPostBump, sePostBump)} SE)");
    Console.WriteLine($"  pieces until next slot ready {tReady,8:F2}     {pReady,8:F2}     {dReady,+8:F2} +- {seReady:F2} (observed: {tObsReady:F2} -> {pObsReady:F2})");
    Console.WriteLine($"  pieces between full T-spins  {tGap,8:F2}     {pGap,8:F2}     {dGap,+8:F2} +- {seGap:F2} (observed consecutive: {tObsGap:F2} -> {pObsGap:F2})");
    Console.WriteLine($"  dead ends                    {today.Sum(g => g.DeadEnd),4}/{n,-4} ({tDead,5:P1})   {parked.Sum(g => g.DeadEnd),4}/{n,-4} ({pDead,5:P1})   {dDead,+8:F4} +- {seDead:F4} ({ZStr(dDead, seDead)} SE)");
    Console.WriteLine($"  parking step time (ms)              -     mean {meanMs:F2}, 95% {p95Ms:F2} (n={sortedMs.Count} turns)");

    if (!checkThreshold) return;
    var passDt = tDt > 0 && dDt / tDt >= 0.08 && dDt > 2.0 * seDt;
    var passFull = dFull >= -1.0 * seFull;
    var passHoles = holePairs > 0 ? dPostHoles <= 1e-12 : pPostHoles <= tPostHoles + 1e-12;
    var passDead = dDead <= 2.0 * seDead;
    var passTime = p95Ms < 30.0;
    var adopt = passDt && passFull && passHoles && passDead && passTime;
    Console.WriteLine();
    Console.WriteLine($"  pre-fixed adoption threshold (threads={threads}):");
    Console.WriteLine($"    1. doubles+triples/piece >= +8% and > 2 SE   : {(passDt ? "PASS" : "FAIL")} ({relDt:+0.0;-0.0;0.0}%, diff={dDt:+0.0000;-0.0000;0.0000}, 2*SE={2 * seDt:F4})");
    Console.WriteLine($"    2. full T-spins/piece fall <= 1 SE           : {(passFull ? "PASS" : "FAIL")} (diff={dFull:+0.0000;-0.0000;0.0000}, -1*SE={-seFull:F4})");
    Console.WriteLine($"    3. holes right after full T-spin <= 0        : {(passHoles ? "PASS" : "FAIL")} (diff={dPostHoles:+0.00;-0.00;0.00}, SE={sePostHoles:F2})");
    Console.WriteLine($"    4. dead ends rise <= 2 SE                    : {(passDead ? "PASS" : "FAIL")} (diff={dDead:+0.0000;-0.0000;0.0000}, 2*SE={2 * seDead:F4})");
    Console.WriteLine($"    5. parking step 95% < 30 ms                  : {(passTime ? "PASS" : "FAIL")} (95%={p95Ms:F2} ms)");
    Console.WriteLine($"  verdict: {(adopt ? "ADOPT" : "DO NOT ADOPT")}");

    static string ZStr(double diff, double se) => se > 1e-12 ? $"{diff / se:+0.00;-0.00;0.00}" : "0.00";
}

internal sealed class SimWorker : IDisposable
{
    private readonly TSpinCompleteCoreA1? _hwCore;
    public readonly ITSpinCore Core;
    public readonly SimBudget Budget;
    public readonly TSpinParking Parking;
    public readonly TSpinPatternSearch Describe = new();

    public SimWorker(int innerThreads)
    {
        _hwCore = TSpinCompleteCoreA1.IsSupported ? new TSpinCompleteCoreA1(innerThreads) : null;
        Core = _hwCore is not null ? _hwCore : new PortableCore();
        Budget = new SimBudget(innerThreads);
        Parking = new TSpinParking(innerThreads);
    }

    public void Dispose() => _hwCore?.Dispose();
}

internal sealed record StartState(ushort[] Rows, byte Current, byte Hold, bool HoldUsed, byte[] Next, int Bag);

internal readonly record struct SimChoice(int Piece, int Rotation, int X, int Y, bool UsesHold);

internal sealed record GameRecord(
    int Horizon,
    int Placed,
    int FullSpins,
    int DoubleTriples,
    int DeadEnd,
    int AttackLines,
    int FreePresentTurns,
    int DiffChoiceTurns,
    int GivenUpTurns,
    int TPlaced,
    int TFull,
    int TDoubleTriple,
    int TWasted,
    int PostSpinHolesSum,
    int PostSpinMaxHSum,
    int PostSpinBumpSum,
    double CensoredGap,
    List<int> ObservedGaps,
    List<int> NextSlotReadyPieces)
{
    public double FullPerPiece => (double)FullSpins / Horizon;
    public double DoubleTriplePerPiece => (double)DoubleTriples / Horizon;
    public double AttackPerPiece => (double)AttackLines / Horizon;
    public double FreePresentShare => Placed > 0 ? (double)FreePresentTurns / Placed : 0.0;
    public double DiffChoiceShare => Placed > 0 ? (double)DiffChoiceTurns / Placed : 0.0;
    public double GivenUpShare => Placed > 0 ? (double)GivenUpTurns / Placed : 0.0;
    public double TFullShare => TPlaced > 0 ? (double)TFull / TPlaced : 0.0;
    public double TDoubleTripleShare => TPlaced > 0 ? (double)TDoubleTriple / TPlaced : 0.0;
    public double TWastedShare => TPlaced > 0 ? (double)TWasted / TPlaced : 0.0;
    public double PostSpinHoles => (double)PostSpinHolesSum / FullSpins;
    public double PostSpinMaxH => (double)PostSpinMaxHSum / FullSpins;
    public double PostSpinBump => (double)PostSpinBumpSum / FullSpins;
    public double NextSlotReadyMean => NextSlotReadyPieces.Average();
}

internal sealed class SimBudget(int workers) : ITSpinBudget
{
    public int Workers => workers;
    public void WaitForChange(CancellationToken token) => token.WaitHandle.WaitOne(1);
}

internal static class SimArgs
{
    public static (string States, int Games, int Threads, int Seed, ParkingAblationOptions Old, ParkingAblationOptions New) Parse(string[] args)
    {
        var states = "empty";
        var games = 200;
        var threads = 4;
        var seed = 1;
        var oldKeep = true;
        var oldPair = ParkingPairRankMode.Off;
        var oldPark = ParkingPlacesMode.Off;
        var newKeep = true;
        var newPair = ParkingPairRankMode.On;
        var newPark = ParkingPlacesMode.On;

        var pos = 0;
        for (var i = 0; i < args.Length; i++)
        {
            var arg = args[i];
            if (arg.StartsWith("--", StringComparison.Ordinal))
            {
                string key, val;
                var eq = arg.IndexOf('=');
                if (eq >= 0)
                {
                    key = arg[2..eq];
                    val = arg[(eq + 1)..];
                }
                else
                {
                    key = arg[2..];
                    if (i + 1 >= args.Length)
                        throw new ArgumentException($"Missing value for '--{key}'.");
                    val = args[++i];
                }

                switch (key.ToLowerInvariant())
                {
                    case "states": states = val; break;
                    case "games": games = int.Parse(val); break;
                    case "threads": threads = int.Parse(val); break;
                    case "seed": seed = int.Parse(val); break;
                    case "old-keep-plan": oldKeep = ParseOnOff(val, key); break;
                    case "new-keep-plan": newKeep = ParseOnOff(val, key); break;
                    case "old-pair-rank": oldPair = ParsePairRank(val, key); break;
                    case "new-pair-rank": newPair = ParsePairRank(val, key); break;
                    case "old-park-places": oldPark = ParseParkPlaces(val, key); break;
                    case "new-park-places": newPark = ParseParkPlaces(val, key); break;
                    default: throw new ArgumentException($"Unknown option '--{key}'.");
                }
            }
            else
            {
                switch (pos++)
                {
                    case 0: states = arg; break;
                    case 1: games = int.Parse(arg); break;
                    case 2: threads = int.Parse(arg); break;
                    case 3: seed = int.Parse(arg); break;
                    default: throw new ArgumentException($"Unexpected positional argument '{arg}'.");
                }
            }
        }

        return (
            states,
            games,
            threads,
            seed,
            new ParkingAblationOptions(oldKeep, oldPair, oldPark),
            new ParkingAblationOptions(newKeep, newPair, newPark));
    }

    private static bool ParseOnOff(string val, string flag) =>
        val.ToLowerInvariant() switch
        {
            "on" or "true" or "1" => true,
            "off" or "false" or "0" => false,
            _ => throw new ArgumentException($"Invalid value '{val}' for --{flag}; expected on|off."),
        };

    private static ParkingPairRankMode ParsePairRank(string val, string flag) =>
        val.ToLowerInvariant() switch
        {
            "on" => ParkingPairRankMode.On,
            "single" => ParkingPairRankMode.Single,
            "off" => ParkingPairRankMode.Off,
            _ => throw new ArgumentException($"Invalid value '{val}' for --{flag}; expected on|single|off."),
        };

    private static ParkingPlacesMode ParseParkPlaces(string val, string flag) =>
        val.ToLowerInvariant() switch
        {
            "on" => ParkingPlacesMode.On,
            "hygiene" => ParkingPlacesMode.Hygiene,
            "off" => ParkingPlacesMode.Off,
            _ => throw new ArgumentException($"Invalid value '{val}' for --{flag}; expected on|hygiene|off."),
        };
}

internal static class SimStates
{
    public static List<StartState> Load(string path)
    {
        var list = new List<StartState>();
        if (string.IsNullOrWhiteSpace(path) || path is "-" or "empty" or "none") return list;
        if (!File.Exists(path)) throw new FileNotFoundException($"states file not found: {path}", path);

        foreach (var line in File.ReadLines(path))
        {
            if (line.Length == 0 || line[0] == '#') continue;
            var f = line.Split('\t');
            var offset = f.Length >= 9 && f[1].All(char.IsDigit) && f[4].Contains(',') ? 3 : 0;
            if (f.Length < offset + 6) continue;
            var rows = new ushort[40];
            var r = f[offset + 1].Split(',', StringSplitOptions.RemoveEmptyEntries);
            var broken = false;
            for (var y = 0; y < Math.Min(r.Length, 20); y++)
            {
                rows[y] = ushort.Parse(r[y]);
                if (rows[y] == 0x3FF) broken = true;
            }
            for (var y = 20; y < r.Length; y++) if (ushort.Parse(r[y]) != 0) broken = true;
            if (broken) continue;
            var cur = byte.Parse(f[offset + 2]);
            var hold = byte.Parse(f[offset + 3]);
            var used = f[offset + 4] != "0";
            var next = string.IsNullOrWhiteSpace(f[offset + 5]) ? [] : f[offset + 5].Split(',').Select(byte.Parse).ToArray();
            if (cur >= 7 || hold > 7 || next.Any(p => p >= 7)) continue;
            var bag = f.Length > offset + 6 && int.TryParse(f[offset + 6], out var b) ? b : 0;
            list.Add(new StartState(rows, cur, hold, used, next, bag));
        }
        return list;
    }
}

/// <summary>Full TetrioCorrected pose rules for applying one move in the simulator and for the shared no-route fallback.</summary>
internal static class SimRules
{
    private const int W = 10, Ceil = 20, Off = 3, XSpan = W + 2 * Off, YSpan = 32, O = 3, T = 5;
    private static readonly (int X, int Y)[][][] Cells = Enumerable.Range(0, 7)
        .Select(p => Enumerable.Range(0, 4).Select(r => ContinuationMoveGenerator.LocalCells(p, r)).ToArray()).ToArray();
    private static readonly (int X, int Y)[][][][] Kicks = Enumerable.Range(0, 7).Select(p => Enumerable.Range(0, 4).Select(r =>
        Enumerable.Range(1, 3).Select(d => p == O ? [] : ((int X, int Y)[])[(0, 0),
            .. ContinuationMoveGenerator.KickOffsets(p, r, (r + d) & 3, ContinuationRulesTable.TetrioCorrected)]).ToArray()).ToArray()).ToArray();

    public readonly record struct Pose(int Rotation, int X, int Y, byte Kind, int Lines, ushort[] AfterRows);

    public static List<Pose> All(ushort[] rows, int piece)
    {
        var list = new List<Pose>();
        var spin = new sbyte[4 * XSpan * YSpan];
        Array.Fill(spin, (sbyte)-1);
        var queue = new List<int>();
        bool Free(int r, int x, int y)
        {
            foreach (var (dx, dy) in Cells[piece][r])
            {
                var (cx, cy) = (x + dx, y + dy);
                if ((uint)cx >= W || (uint)cy >= rows.Length || (rows[cy] >> cx & 1) != 0) return false;
            }
            return true;
        }
        static int Index(int r, int x, int y) => (r * XSpan + x + Off) * YSpan + y + Off;
        void Reach(int r, int x, int y, sbyte mark)
        {
            var idx = Index(r, x, y);
            if (spin[idx] < 0) { spin[idx] = 0; queue.Add(idx); }
            spin[idx] |= mark;
        }
        if (!Free(0, 3, 20)) return list;
        Reach(0, 3, 20, 0);
        for (var q = 0; q < queue.Count; q++)
        {
            var (r, x, y) = (queue[q] / YSpan / XSpan, queue[q] / YSpan % XSpan - Off, queue[q] % YSpan - Off);
            if (Free(r, x - 1, y)) Reach(r, x - 1, y, 0);
            if (Free(r, x + 1, y)) Reach(r, x + 1, y, 0);
            if (Free(r, x, y - 1)) Reach(r, x, y - 1, 0);
            for (var d = 0; d < 3; d++)
            {
                var (to, tests) = ((r + d + 1) & 3, Kicks[piece][r][d]);
                for (var k = 0; k < tests.Length; k++)
                {
                    if (!Free(to, x + tests[k].X, y + tests[k].Y)) continue;
                    var up = k == 4 && ContinuationMoveGenerator.UpgradeOffset(r, to) is { } u && u == tests[k];
                    Reach(to, x + tests[k].X, y + tests[k].Y, (sbyte)(up ? 3 : 1));
                    break;
                }
            }
        }
        foreach (var idx in queue)
        {
            var (r, x, y) = (idx / YSpan / XSpan, idx / YSpan % XSpan - Off, idx % YSpan - Off);
            if (Free(r, x, y - 1) || Cells[piece][r].Max(c => c.Y) + y >= Ceil) continue;
            var after = (ushort[])rows.Clone();
            foreach (var (dx, dy) in Cells[piece][r]) after[y + dy] |= (ushort)(1 << (x + dx));
            var kept = 0;
            for (var row = 0; row < after.Length; row++) if (after[row] != 0x3FF) after[kept++] = after[row];
            var lines = after.Length - kept;
            Array.Clear(after, kept, lines);
            byte kind = 0;
            if (piece == T && lines > 0 && (spin[idx] & 1) != 0)
            {
                bool Filled(int cx, int cy) => (uint)cx >= W || cy < 0 || (rows[cy] >> cx & 1) != 0;
                var (px, py) = (x + 1, y + 1);
                var (tl, tr, bl, br) = (Filled(px - 1, py + 1), Filled(px + 1, py + 1), Filled(px - 1, py - 1), Filled(px + 1, py - 1));
                var front = r switch { 0 => tl && tr, 1 => tr && br, 2 => bl && br, _ => tl && bl };
                var corners = (tl ? 1 : 0) + (tr ? 1 : 0) + (bl ? 1 : 0) + (br ? 1 : 0);
                if (corners >= 3) kind = front || (spin[idx] & 2) != 0 ? (byte)(1 + Math.Min(lines, 3)) : (byte)1;
                else if (!Free(r, x - 1, y) && !Free(r, x + 1, y) && !Free(r, x, y + 1)) kind = 1;
            }
            list.Add(new Pose(r, x, y, kind, lines, after));
        }
        return list;
    }

    public static bool TryApply(ushort[] rows, int piece, int rotation, int x, int y, out byte kind, out int lines)
    {
        foreach (var p in All(rows, piece))
        {
            if (p.Rotation != rotation || p.X != x || p.Y != y) continue;
            p.AfterRows.AsSpan().CopyTo(rows);
            kind = p.Kind;
            lines = p.Lines;
            return true;
        }
        kind = 0;
        lines = 0;
        return false;
    }
}

/// <summary>Shared deterministic rule used by both sides whenever no T-spin way is known.</summary>
internal static class SimpleFallback
{
    private const int T = 5, Empty = 7;

    public static SimChoice? Choose(ushort[] rows, byte current, byte hold, bool holdUsed, byte next0)
    {
        SimChoice? best = null;
        (int WastesT, int Holes, int MaxH, int Sq, int Rough) bestKey = default;

        void Consider(int piece, bool usesHold)
        {
            if (piece >= Empty) return;
            foreach (var pose in SimRules.All(rows, piece))
            {
                var h = ParkingReasons.Hygiene(pose.AfterRows);
                var wastesT = piece == T && pose.Kind == 0 ? 1 : 0;
                var key = (wastesT, h.Holes, h.MaxHeight, h.HeightSquaredSum, h.Roughness);
                if (best is null || key.CompareTo(bestKey) < 0)
                {
                    best = new SimChoice(piece, pose.Rotation, pose.X, pose.Y, usesHold);
                    bestKey = key;
                }
            }
        }

        Consider(current, usesHold: false);
        if (!holdUsed)
        {
            if (hold < Empty && hold != current) Consider(hold, usesHold: true);
            else if (hold == Empty && next0 < Empty && next0 != current) Consider(next0, usesHold: true);
        }
        return best;
    }
}

/// <summary>Portable fallback ITSpinCore (up to 4 placements) used only if AVX2/BMI2 is unavailable on the host CPU.</summary>
internal sealed class PortableCore : ITSpinCore
{
    private const int Empty = 7;
    private readonly record struct State(ContinuationStateKey Board, int Current, int Hold, bool Used, int Drawn, ushort First, TSpinFacts Facts);

    public long MaxBytes { get; set; } = 1L << 28;
    public void Trim(long bytes) { }
    public void Dispose() { }

    public int Run(TSpinRoot root, int most, ITSpinSink sink, ITSpinBudget budget, CancellationToken token)
    {
        most = Math.Min(most, 4);
        var layer = new Dictionary<State, TSpinWay>
        {
            [new(ContinuationStateKey.Make(root.Rows, 0, 0), root.Current, root.Hold, root.HoldUsed || !root.HoldKnown, 0, 0, TSpinFacts.None)] = default,
        };
        var told = new HashSet<ulong>();
        var batch = new List<TSpinFind>();
        var rowsBuf = new ushort[40];
        for (var k = 0; k < most; k++)
        {
            var next = new Dictionary<State, TSpinWay>();
            foreach (var (state, way) in layer)
            {
                if (token.IsCancellationRequested) return k;
                int Draw(int i) => i < root.Next.Length ? root.Next[i] : -1;
                if (state.Current is >= 0 and < Empty) Place(state.Current, state.Hold, state.Drawn, false);
                if (state.Used) continue;
                if (state.Hold is >= 0 and < Empty) { if (state.Hold != state.Current) Place(state.Hold, state.Current < 0 ? Empty : state.Current, state.Drawn, true); }
                else if (state.Hold == Empty && state.Current is >= 0 and < Empty && Draw(state.Drawn) is >= 0 and var taken && taken != state.Current) Place(taken, state.Current, state.Drawn + 1, true);

                void Place(int piece, int hold, int drawn, bool usesHold)
                {
                    state.Board.Rows(rowsBuf);
                    var poses = SimRules.All(rowsBuf, piece)
                        .GroupBy(p => string.Join(' ', ContinuationMoveGenerator.LocalCells(piece, p.Rotation).Select(c => (c.X + p.X, c.Y + p.Y)).Order()))
                        .Select(g => g.MinBy(p => p.Rotation));
                    foreach (var pose in poses)
                    {
                        var after = way.With(k, piece, pose.Rotation, pose.X, pose.Y, usesHold, pose.Lines > 0);
                        var facts = state.Facts | (usesHold ? TSpinFacts.Hold : 0);
                        if (pose.Kind != 0)
                        {
                            var find = new TSpinFind(after, (byte)(k + 1), (byte)(pose.Kind > 1 ? 2 : 1), (byte)pose.Lines, facts);
                            if (told.Add(TSpinFindStore.Unit(find))) batch.Add(find);
                            continue;
                        }
                        if (k + 1 == most) continue;
                        var afterKey = ContinuationStateKey.Make(pose.AfterRows, 0, 0);
                        var s = new State(afterKey, Draw(drawn), hold, !root.HoldKnown || hold == Empty && state.Current < 0, drawn + 1,
                            k == 0 ? (ushort)(after.Low & 0xFFFF) : state.First, TSpinWays.Facts(root, after, k + 2));
                        next.TryAdd(s, after);
                    }
                }
            }
            if (batch.Count > 0) sink.Found(batch.ToArray());
            batch.Clear();
            sink.Complete(k + 1);
            layer = next;
        }
        return most;
    }
}
