using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Structural;

internal static class SafeFeasibilityTests
{
    internal static void Register(Action<string, Action> run)
    {
        run("safe capacity matches exhaustive assignment and never prunes a Cartesian witness", CapacityExhaustive);
        run("safe capacity detects a Hall bottleneck and counts repeated occurrences separately", CapacityBottleneck);
        run("safe capacity deliberately accepts correlated or overlapping false positives", CapacityOverApproximation);
        run("support subset DP matches every tiny placement permutation", SupportExhaustive);
        run("support DP rejects floating sets but retains high and repeated-piece support orders", SupportCounterexamples);
        run("piece-flow subset DP and shared transitions match independent HOLD replay", FlowExhaustive);
        run("piece-flow feasibility preserves empty HOLD consumption and per-lock availability", HoldCounterexamples);
        run("safe feasibility never invents unknown flow or complete candidate domains", UnknownInputs);
        run("forced intermediate rows match a full-grid oracle and never reject nine cells", FullRows);
        run("every incomplete feasibility budget fails open", Budgets);
        run("feasibility cancellation is explicit, including mid-domain enumeration", Cancellation);
    }

    private static void CapacityExhaustive()
    {
        var catalogO = new[] { At(0, CellKind.O, 0, 0).Mask, At(0, CellKind.O, 1, 0).Mask, At(0, CellKind.O, 3, 0).Mask };
        var catalogI = new[] { At(1, CellKind.I, 0, 2).Mask, At(1, CellKind.I, 2, 2).Mask, At(1, CellKind.I, 4, 2).Mask };
        var targets = new[] { (0, 0), (1, 1), (3, 0), (0, 2), (3, 2), (7, 2) };
        var witnesses = 0;
        var prunes = 0;
        var cases = 0;
        foreach (var occupied in new[] { SearchBitboard.Empty, SearchBitboard.Empty.WithCell(0, 0) })
        for (var o = 0; o < 8; o++)
        for (var i = 0; i < 8; i++)
        {
            PieceCoverageDomain[] domains =
            [
                new(new(0, CellKind.O), catalogO.Where((_, index) => (o & (1 << index)) != 0).ToArray(), true),
                new(new(1, CellKind.I), catalogI.Where((_, index) => (i & (1 << index)) != 0).ToArray(), true),
            ];
            for (var target = 0; target < 64; target++)
            {
                var required = SearchBitboard.Empty;
                for (var index = 0; index < targets.Length; index++)
                    if ((target & (1 << index)) != 0) required = required.WithCell(targets[index].Item1, targets[index].Item2);
                var result = RequiredCellCapacityFeasibility.Check(required, occupied, domains);
                var relaxed = SafeFeasibilityOracle.RelaxedCoverage(required, occupied, domains);
                Require(result.IsComplete && result.CanPrune == !relaxed,
                    $"Max-flow disagreed with complete cell assignments: {o}, {i}, {target}.");
                if (SafeFeasibilityOracle.ExactCoverage(required, occupied, domains))
                {
                    witnesses++;
                    Require(!result.CanPrune, "An actual non-overlapping exact cover was pruned.");
                }
                if (result.CanPrune) prunes++;
                cases++;
            }
        }
        Require(cases == 8192 && witnesses > 0 && prunes > 0, "The finite capacity corpus lost positive or negative cases.");
    }

    private static void CapacityBottleneck()
    {
        var (required, domains) = HallFixture();
        var union = domains.SelectMany(domain => domain.CandidateMasks).Aggregate(SearchBitboard.Empty, (left, right) => left | right);
        var scalarCapacity = domains.Sum(domain => domain.CandidateMasks.Max(mask => (mask & required).OccupiedCount));
        Require(union.ContainsAll(required) && scalarCapacity >= required.OccupiedCount,
            "The Hall fixture was only a trivial cell-count or union failure.");
        Require(RequiredCellCapacityFeasibility.Check(required, SearchBitboard.Empty, domains).CanPrune,
            "Three I-only cells exceeded the sole I occurrence capacity but escaped matching.");

        var left = At(0, CellKind.O, 0, 0).Mask;
        var right = At(1, CellKind.O, 3, 0).Mask;
        var sharedMasks = new[] { left, right };
        PieceCoverageDomain[] repeated = [new(new(0, CellKind.O), sharedMasks, true), new(new(1, CellKind.O), sharedMasks, true)];
        Require(!RequiredCellCapacityFeasibility.Check(left | right, SearchBitboard.Empty, repeated).CanPrune &&
            SafeFeasibilityOracle.ExactCoverage(left | right, SearchBitboard.Empty, repeated),
            "Two physical O occurrences were merged into a single capacity-four source.");
        Require(RequiredCellCapacityFeasibility.Check(left | right, SearchBitboard.Empty, repeated.Take(1).ToArray()).CanPrune,
            "A single O occurrence claimed the capacity of two placements.");
    }

    private static void CapacityOverApproximation()
    {
        var mask = At(0, CellKind.O, 0, 0).Mask;
        PieceCoverageDomain[] domains = [new(new(0, CellKind.O), [mask], true), new(new(1, CellKind.O), [mask], true)];
        Require(!SafeFeasibilityOracle.ExactCoverage(mask, SearchBitboard.Empty, domains),
            "The overlap fixture accidentally admitted both physical placements.");
        Require(RequiredCellCapacityFeasibility.Check(mask, SearchBitboard.Empty, domains).Status == SafeFeasibilityStatus.Possible,
            "The capacity relaxation improperly promised collision-aware exactness.");
    }

    private static void SupportExhaustive()
    {
        var pool = new[] { (0, 2), (0, 4), (0, 6), (4, 2), (4, 4), (4, 6) }
            .Select((point, index) => At(index, CellKind.O, point.Item1, point.Item2).Mask).ToArray();
        var seeds = new[] { (0, 1), (4, 1), (0, 3), (4, 3) };
        var witnesses = 0;
        var prunes = 0;
        for (var boardBits = 0; boardBits < 16; boardBits++)
        {
            var initial = SearchBoard.Empty;
            for (var index = 0; index < seeds.Length; index++)
                if ((boardBits & (1 << index)) != 0) initial = initial.WithCell(seeds[index].Item1, seeds[index].Item2);
            for (var subset = 0; subset < 64; subset++)
            {
                var masks = pool.Where((_, index) => (subset & (1 << index)) != 0).Reverse().ToArray();
                var expected = SafeFeasibilityOracle.SupportOrder(initial, masks);
                var actual = SetupOrderFeasibility.CheckSupport(initial, masks);
                Require(actual.IsComplete && actual.CanPrune == !expected,
                    $"Support DP differed from every permutation: board={boardBits}, subset={subset}.");
                if (expected) witnesses++; else prunes++;
            }
        }
        Require(witnesses > 0 && prunes > 0, "The support corpus lost either realizable or unsupported sets.");
    }

    private static void SupportCounterexamples()
    {
        var floating = At(0, CellKind.O, 1, 12);
        Require(SetupOrderFeasibility.CheckSupport(SearchBoard.Empty, [floating.Mask]).CanPrune,
            "A floating island was treated as grounded against its own cells.");
        var high = At(0, CellKind.O, 1, 38);
        Require(!SetupOrderFeasibility.CheckSupport(SearchBoard.Empty.WithCell(1, 37), [high.Mask]).CanPrune,
            "Support outside a low envelope or at the top board edge was discarded.");
        var reversed = Enumerable.Range(0, 6).Select(index => At(5 - index, CellKind.O, 0, index * 2)).Reverse().ToArray();
        var repeatedPlan = Plan([CellKind.O, CellKind.O, CellKind.O, CellKind.O, CellKind.O, CellKind.O, CellKind.T]);
        Require(!SetupOrderFeasibility.CheckPlanSupport(SearchBoard.Empty, reversed, repeatedPlan).CanPrune,
            "An occurrence index was confused with its required lock turn.");
        var (placements, ordered, reversedPlan) = OrderedFixture();
        Require(!SetupOrderFeasibility.CheckSupport(SearchBoard.Empty, placements.Select(placement => placement.Mask).ToArray()).CanPrune &&
            !SetupOrderFeasibility.CheckPlanSupport(SearchBoard.Empty, placements, ordered).CanPrune &&
            SetupOrderFeasibility.CheckPlanSupport(SearchBoard.Empty, placements, reversedPlan).CanPrune,
            "Piece multiset feasibility concealed an impossible support order.");
    }

    private static void FlowExhaustive()
    {
        var (placements, _, _) = OrderedFixture();
        var masks = placements.Select(placement => placement.Mask).ToArray();
        var pieces = placements.Select(placement => placement.Piece).ToArray();
        var alphabet = new[] { CellKind.O, CellKind.I, CellKind.T };
        var all = new[] { CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.T, CellKind.Z };
        var cases = 0;
        var witnesses = 0;
        var prunes = 0;
        foreach (var current in all)
        foreach (var held in all.Prepend(CellKind.Empty))
        foreach (var available in new[] { false, true })
        for (var encoded = 0; encoded < 27; encoded++)
        {
            var queue = new[] { alphabet[encoded % 3], alphabet[(encoded / 3) % 3], alphabet[encoded / 9] };
            var input = new PieceFlowInput(current, queue,
                held == CellKind.Empty ? HoldKnowledge.KnownEmpty : HoldKnowledge.KnownPiece,
                held == CellKind.Empty ? null : held, available);
            var expectedPlans = SafeFeasibilityOracle.KnownPlans(input, 3);
            var analyzed = new PieceFlowAnalyzer().Analyze(input, 3);
            Require(analyzed.Status != PieceFlowAnalysisStatus.Incomplete &&
                expectedPlans.Select(SafeFeasibilityOracle.PlanKey).ToHashSet().SetEquals(analyzed.Plans
                    .Where(plan => plan.TotalPieceCount == 3).Select(SafeFeasibilityOracle.PlanKey)),
                "Shared transition extraction changed a fully known CURRENT/NEXT/HOLD plan.");
            var expected = expectedPlans.Any(plan => SafeFeasibilityOracle.SupportOrder(SearchBoard.Empty, masks, pieces, plan.Turns));
            var actual = SetupOrderFeasibility.CheckPieceFlow(SearchBoard.Empty, placements, input);
            Require(actual.IsComplete && actual.CanPrune == !expected,
                $"Flow DP disagreed with literal HOLD replay: {current}, held={held}, available={available}, queue={encoded}.");
            foreach (var plan in expectedPlans)
            {
                var planExpected = SafeFeasibilityOracle.SupportOrder(SearchBoard.Empty, masks, pieces, plan.Turns);
                var support = SetupOrderFeasibility.CheckPlanSupport(SearchBoard.Empty, placements, plan);
                var flow = SetupOrderFeasibility.CheckPieceFlow(SearchBoard.Empty, placements, input, plan);
                Require(support.IsComplete && flow.IsComplete && support.CanPrune == !planExpected && flow.CanPrune == !planExpected,
                    "An exact HOLD action lineage or same-kind assignment was lost before SRS.");
            }
            if (expected) witnesses++; else prunes++;
            cases++;
        }
        Require(cases == 3024 && witnesses > 0 && prunes > 0, "The finite HOLD corpus lost required cases.");
    }

    private static void HoldCounterexamples()
    {
        var (placements, _, _) = OrderedFixture();
        var queue = new[] { CellKind.O, CellKind.T, CellKind.I, CellKind.J };
        var available = new PieceFlowInput(CellKind.I, queue);
        var unavailable = new PieceFlowInput(CellKind.I, queue, holdAvailable: false);
        Require(!SetupOrderFeasibility.CheckPieceFlow(SearchBoard.Empty, placements, available).CanPrune &&
            SetupOrderFeasibility.CheckPieceFlow(SearchBoard.Empty, placements, unavailable).CanPrune,
            "Initial HOLD availability did not constrain the I-before-O dead end.");
        var emptyHoldRoute = new PieceFlowPlan([
            new(0, CellKind.O, PieceFlowHoldAction.StoreCurrentAndTakeNext),
            new(1, CellKind.I, PieceFlowHoldAction.SwapKnownPiece),
            new(2, CellKind.T, PieceFlowHoldAction.SwapKnownPiece)], 2);
        Require(!SetupOrderFeasibility.CheckPieceFlow(SearchBoard.Empty, placements, available, emptyHoldRoute).CanPrune,
            "Empty HOLD and the subsequent spawn advanced NEXT by the wrong amount.");

        PlacedPieceTemplate[] repeated = [At(0, CellKind.O, 0, 0), At(1, CellKind.O, 0, 2)];
        var resetAfterLock = new PieceFlowInput(CellKind.O, [CellKind.I, CellKind.T, CellKind.J],
            HoldKnowledge.KnownPiece, CellKind.O, holdAvailable: false);
        Require(!SetupOrderFeasibility.CheckPieceFlow(SearchBoard.Empty, repeated, resetAfterLock).CanPrune,
            "HOLD failed to become available after the first lock or repeated O sources were merged.");
        var illegalSwap = new PieceFlowPlan([
            new(0, CellKind.O, PieceFlowHoldAction.SwapKnownPiece),
            new(1, CellKind.I, PieceFlowHoldAction.None),
            new(2, CellKind.T, PieceFlowHoldAction.None)], 2);
        Require(SetupOrderFeasibility.CheckPieceFlow(SearchBoard.Empty, placements,
            new PieceFlowInput(CellKind.O, [CellKind.I, CellKind.T, CellKind.J]), illegalSwap).CanPrune,
            "A syntactically valid plan fabricated a known-piece swap from empty HOLD.");
    }

    private static void UnknownInputs()
    {
        var mask = At(0, CellKind.O, 0, 0).Mask;
        PieceCoverageDomain[] incomplete = [new(new(0, CellKind.O), [], false)];
        Require(RequiredCellCapacityFeasibility.Check(mask, SearchBitboard.Empty, incomplete).Status == SafeFeasibilityStatus.Inconclusive,
            "A truncated empty placement domain was treated as a proof of impossibility.");
        PieceCoverageDomain[] duplicate = [new(new(0, CellKind.O), [mask], true), new(new(0, CellKind.O), [mask], true)];
        Require(!RequiredCellCapacityFeasibility.Check(mask, SearchBitboard.Empty, duplicate).IsComplete,
            "Ambiguous physical occurrence identities were silently accepted as complete.");
        PlacedPieceTemplate[] placements = [At(0, CellKind.O, 0, 0)];
        foreach (var input in new[]
        {
            new PieceFlowInput(null, [CellKind.O, CellKind.T, CellKind.J]),
            new PieceFlowInput(CellKind.I, [CellKind.J, CellKind.L, CellKind.Z], HoldKnowledge.Unknown),
            new PieceFlowInput(CellKind.O, [], holdAvailable: false),
        })
            Require(SetupOrderFeasibility.CheckPieceFlow(SearchBoard.Empty, placements, input).Status == SafeFeasibilityStatus.Inconclusive,
                "Unknown CURRENT/HOLD/NEXT was invented or hard-pruned as a complete negative.");
        Require(SetupOrderFeasibility.CheckPieceFlow(SearchBoard.Empty, [],
            new PieceFlowInput(CellKind.T, [], HoldKnowledge.Unknown)).Status == SafeFeasibilityStatus.Possible,
            "An unknown alternative suppressed a known terminal action.");
        Require(!default(SafeFeasibilityResult).CanPrune, "A default/uninitialized result authorized a hard prune.");
    }

    private static void FullRows()
    {
        foreach (var row in new[] { 0, 6, 39 })
        for (var bits = 0; bits < 1024; bits++)
        {
            var complement = 1023 ^ bits;
            var initial = Row(bits, row);
            foreach (var forcedBits in new[] { 0, complement, complement & (complement - 1), 1 << (bits % 10) })
            {
                var forced = Row(forcedBits, row);
                Require(SetupOrderFeasibility.HasForcedIntermediateFullRow(initial, forced) ==
                    SafeFeasibilityOracle.AnyFullRow(initial, forced), "A forced row disagreed with the literal grid oracle.");
            }
        }
        var nine = Row(511, 0);
        Require(!SetupOrderFeasibility.HasForcedIntermediateFullRow(nine, SearchBitboard.Empty),
            "Nine occupied cells were incorrectly called an unavoidable clear.");
        var forcedI = At(0, CellKind.I, 9, 0, RotationState.Right).Mask;
        Require(SetupOrderFeasibility.HasForcedIntermediateFullRow(nine, forcedI),
            "A mandatory setup completing the tenth cell escaped the no-intermediate-clear proof.");
    }

    private static void Budgets()
    {
        var (required, domains) = HallFixture();
        var complete = RequiredCellCapacityFeasibility.Check(required, SearchBitboard.Empty, domains);
        for (var budget = 0L; budget < complete.VisitedStates; budget++)
            Require(RequiredCellCapacityFeasibility.Check(required, SearchBitboard.Empty, domains, maxWork: budget).Status ==
                SafeFeasibilityStatus.Inconclusive, "A partially searched flow network authorized a prune.");
        var (placements, plan, _) = OrderedFixture();
        var masks = placements.Select(placement => placement.Mask).ToArray();
        var support = SetupOrderFeasibility.CheckSupport(SearchBoard.Empty, masks);
        for (var budget = 0L; budget < support.VisitedStates; budget++)
        {
            Require(SetupOrderFeasibility.CheckSupport(SearchBoard.Empty, masks, maxStates: budget).Status == SafeFeasibilityStatus.Inconclusive,
                "A partial support frontier was mistaken for no support order.");
            Require(SetupOrderFeasibility.CheckPlanSupport(SearchBoard.Empty, placements, plan, maxStates: budget).Status ==
                SafeFeasibilityStatus.Inconclusive, "A partial planned support frontier authorized a prune.");
        }
        var input = new PieceFlowInput(CellKind.O, [CellKind.I, CellKind.T, CellKind.J]);
        var flow = SetupOrderFeasibility.CheckPieceFlow(SearchBoard.Empty, placements, input);
        for (var budget = 0L; budget < flow.VisitedStates; budget++)
            Require(SetupOrderFeasibility.CheckPieceFlow(SearchBoard.Empty, placements, input, maxStates: budget).Status ==
                SafeFeasibilityStatus.Inconclusive, "An incomplete HOLD DP was reported as impossible.");
    }

    private static void Cancellation()
    {
        var (placements, plan, _) = OrderedFixture();
        var (required, domains) = HallFixture();
        using var source = new CancellationTokenSource();
        source.Cancel();
        ThrowsCancellation(() => RequiredCellCapacityFeasibility.Check(required, SearchBitboard.Empty, domains, source.Token));
        ThrowsCancellation(() => SetupOrderFeasibility.CheckSupport(SearchBoard.Empty,
            placements.Select(placement => placement.Mask).ToArray(), source.Token));
        ThrowsCancellation(() => SetupOrderFeasibility.CheckPlanSupport(SearchBoard.Empty, placements, plan, source.Token));
        ThrowsCancellation(() => SetupOrderFeasibility.CheckPieceFlow(SearchBoard.Empty, placements,
            new PieceFlowInput(CellKind.O, [CellKind.I, CellKind.T, CellKind.J]), cancellationToken: source.Token));
        using var during = new CancellationTokenSource();
        var mask = placements[0].Mask;
        PieceCoverageDomain[] interrupted = [new(new(0, CellKind.O), new CancellingMasks(mask, during), true)];
        ThrowsCancellation(() => RequiredCellCapacityFeasibility.Check(mask, SearchBitboard.Empty, interrupted, during.Token));
    }

    private static (SearchBitboard Required, PieceCoverageDomain[] Domains) HallFixture()
    {
        var a = SearchBitboard.Empty.WithCell(0, 0).WithCell(2, 0).WithCell(4, 0);
        var b = At(1, CellKind.O, 6, 0).Mask;
        return (a | b,
        [
            new(new(0, CellKind.I), [At(0, CellKind.I, 0, 0).Mask, At(0, CellKind.I, 1, 0).Mask], true),
            new(new(1, CellKind.O), [b], true), new(new(2, CellKind.O), [b], true),
        ]);
    }

    private static (PlacedPieceTemplate[] Placements, PieceFlowPlan Ordered, PieceFlowPlan Reversed) OrderedFixture() =>
        ([At(0, CellKind.O, 0, 0), At(1, CellKind.I, 0, 2)], Plan([CellKind.O, CellKind.I, CellKind.T]),
            Plan([CellKind.I, CellKind.O, CellKind.T]));

    private static PieceFlowPlan Plan(CellKind[] pieces) => new(pieces.Select((piece, index) =>
        new PieceTurn(index, piece, PieceFlowHoldAction.None)), pieces.Length - 1);

    private static PlacedPieceTemplate At(int index, CellKind piece, int left, int bottom,
        RotationState rotation = RotationState.Spawn)
    {
        var relative = TetrominoGeometry.GetAbsoluteCells(piece, rotation, 0, 0);
        return new(new PieceOccurrence(index, piece), rotation,
            left - relative.Min(cell => cell.X), bottom - relative.Min(cell => cell.Y));
    }

    private static SearchBitboard Row(int bits, int row)
    {
        var result = SearchBitboard.Empty;
        for (var x = 0; x < SearchBitboard.Width; x++) if ((bits & (1 << x)) != 0) result = result.WithCell(x, row);
        return result;
    }

    private sealed class CancellingMasks(SearchBitboard mask, CancellationTokenSource source) : IReadOnlyList<SearchBitboard>
    {
        public int Count => 1;
        public SearchBitboard this[int index] => index == 0 ? mask : throw new ArgumentOutOfRangeException(nameof(index));
        public IEnumerator<SearchBitboard> GetEnumerator() { source.Cancel(); yield return mask; }
        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }

    private static void ThrowsCancellation(Action action)
    {
        try { action(); }
        catch (OperationCanceledException) { return; }
        throw new InvalidOperationException("Cancellation did not throw and could be mistaken for a feasibility result.");
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}
