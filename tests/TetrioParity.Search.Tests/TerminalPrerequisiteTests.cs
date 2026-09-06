using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.PieceFlow;

internal static class TerminalPrerequisiteTests
{
    private const PieceFlowTerminalPrerequisite Guard = PieceFlowTerminalPrerequisite.UnknownFreshSpawnThenKnownHeldT;
    private static readonly CellKind[] Kinds =
        [CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.T, CellKind.Z];

    internal static void Register(Action<string, Action> run)
    {
        run("known held T extends live CURRENT plus NEXT5 only through an explicit guarded terminal", LiveKnownHeldTerminal);
        run("guarded terminal never invents initial CURRENT held T extra locks or disabled HOLD", NoInventedFlow);
        run("terminal prerequisite validates immutable plan shape and exact newly known flow", PlanShapeAndRebinding);
        run("queue-end terminal boundary checks the actual last action without changing normal advance", QueueEndIntegrity);
        run("unknown fresh spawn guard matches all seven Core spawns including the I-only blocker", UniversalSpawnGuard);
    }

    private static void LiveKnownHeldTerminal()
    {
        foreach (var available in new[] { true, false })
        {
            var input = LiveInput(available);
            var analysis = new PieceFlowAnalyzer().Analyze(input, 7);
            var guarded = analysis.Plans.Where(plan => plan.TerminalPrerequisite == Guard).ToArray();
            Require(guarded.Length == 1 && guarded[0].TotalPieceCount == 7 &&
                guarded[0].TerminalTurnIndex == 6 &&
                guarded[0].Turns.Take(6).Select(turn => turn.Piece).SequenceEqual(
                    new[] { CellKind.I, CellKind.I, CellKind.I, CellKind.L, CellKind.Z, CellKind.J }) &&
                guarded[0].Turns.Take(6).All(turn => turn.HoldAction == PieceFlowHoldAction.None) &&
                guarded[0].Turns[^1] == new PieceTurn(6, CellKind.T, PieceFlowHoldAction.SwapKnownPiece),
                "The live boundary fabricated an unseen setup or lost the held terminal T.");
            Require(analysis.Status == PieceFlowAnalysisStatus.Incomplete &&
                analysis.IncompleteReasons.Contains(PieceFlowCompleteness.UnknownQueueSuffix),
                "One universally guarded terminal incorrectly certified unknown queue alternatives.");
            Require(analysis.Plans.All(plan => TerminalPrerequisiteRules.ValidatePlan(input, plan)) &&
                analysis.Plans.Select(plan => plan.TotalPieceCount).SequenceEqual(
                    analysis.Plans.Select(plan => plan.TotalPieceCount).Order()),
                "Generated plans lost exact known flow or stable increasing-depth ordering.");
        }
        var ordinary = new PieceFlowAnalyzer().Analyze(LiveInput(), 6);
        Require(ordinary.Plans.All(plan => plan.TotalPieceCount <= 6 &&
            plan.TerminalPrerequisite == PieceFlowTerminalPrerequisite.None),
            "A seven-lock guarded terminal crossed maxTotalPieces=6.");
    }

    private static void NoInventedFlow()
    {
        var next = LiveInput().NextQueue;
        foreach (var input in new PieceFlowInput[]
        {
            new(CellKind.I, next, HoldKnowledge.KnownPiece, CellKind.O),
            new(CellKind.I, next, HoldKnowledge.Unknown),
            new(CellKind.I, next, HoldKnowledge.KnownEmpty),
        })
        {
            var analysis = new PieceFlowAnalyzer().Analyze(input, 7);
            Require(analysis.Plans.Count == 0 && analysis.Status == PieceFlowAnalysisStatus.Incomplete,
                "Unknown, empty or non-T HOLD supplied a fabricated T.");
        }
        var unknown = new PieceFlowAnalyzer().Analyze(new(null, next, HoldKnowledge.KnownPiece, CellKind.T), 7);
        Require(unknown.Plans.Count == 0 && unknown.IncompleteReasons.Contains(PieceFlowCompleteness.UnknownCurrentPiece),
            "Initial unknown CURRENT was confused with the guarded post-lock boundary.");
        var shorter = new PieceFlowInput(CellKind.I, next.Take(4), HoldKnowledge.KnownPiece, CellKind.T);
        var shortAnalysis = new PieceFlowAnalyzer().Analyze(shorter, 7);
        Require(shortAnalysis.Plans.All(plan => plan.TotalPieceCount <= 6) &&
            shortAnalysis.Plans.Any(plan => plan.TotalPieceCount == 6 && plan.TerminalPrerequisite == Guard) &&
            !TerminalPrerequisiteRules.ValidatePlan(shorter, LivePlan()),
            "Two missing CURRENT steps were replaced by one terminal-only prerequisite.");

        var disabled = new PieceFlowInput(CellKind.T, [], HoldKnowledge.KnownPiece, CellKind.I, holdAvailable: false);
        var forbiddenSwap = new PieceFlowPlan(
            [new(0, CellKind.I, PieceFlowHoldAction.SwapKnownPiece), new(1, CellKind.T, PieceFlowHoldAction.SwapKnownPiece)], 1, Guard);
        Require(!TerminalPrerequisiteRules.ValidatePlan(disabled, forbiddenSwap) &&
            !new PieceFlowAnalyzer().Analyze(disabled, 7).Plans.Any(plan => plan.TerminalPrerequisite == Guard),
            "An unavailable first-turn HOLD invented a queue-end held T.");
        var enabled = new PieceFlowInput(CellKind.T, [], HoldKnowledge.KnownPiece, CellKind.I);
        Require(TerminalPrerequisiteRules.ValidatePlan(enabled, forbiddenSwap),
            "A legal swap that stores CURRENT T lost its post-lock terminal.");
        var stored = new PieceFlowInput(CellKind.T, [CellKind.I]);
        var storeThenSwap = new PieceFlowPlan(
            [new(0, CellKind.I, PieceFlowHoldAction.StoreCurrentAndTakeNext), new(1, CellKind.T, PieceFlowHoldAction.SwapKnownPiece)], 1, Guard);
        Require(TerminalPrerequisiteRules.ValidatePlan(stored, storeThenSwap) &&
            new PieceFlowAnalyzer().Analyze(stored, 7).Plans.Any(plan => plan.TerminalPrerequisite == Guard && plan.TotalPieceCount == 2),
            "Empty HOLD consumed the wrong number of known NEXT entries.");
    }

    private static void PlanShapeAndRebinding()
    {
        var turns = LivePlan().Turns.ToArray();
        var plan = new PieceFlowPlan(turns, 6, Guard);
        turns[0] = new(0, CellKind.O, PieceFlowHoldAction.None);
        Require(plan.Turns[0].Piece == CellKind.I && plan.TerminalPrerequisite == Guard,
            "Caller mutation changed a retained guarded trace.");
        Throws<ArgumentOutOfRangeException>(() => new PieceFlowPlan(plan.Turns, 6, (PieceFlowTerminalPrerequisite)999));
        Throws<ArgumentException>(() => new PieceFlowPlan([new(0, CellKind.T, PieceFlowHoldAction.SwapKnownPiece)], 0, Guard));
        Throws<ArgumentException>(() => new PieceFlowPlan(
            [new(0, CellKind.I, PieceFlowHoldAction.None), new(1, CellKind.T, PieceFlowHoldAction.None)], 1, Guard));
        Throws<ArgumentException>(() => new PieceFlowPlan(
            [new(0, CellKind.I, PieceFlowHoldAction.None), new(1, CellKind.T, PieceFlowHoldAction.SwapKnownPiece),
             new(2, CellKind.O, PieceFlowHoldAction.None)], 1, Guard));
        var malformed = plan.Turns.ToArray();
        malformed[2] = new(99, CellKind.I, PieceFlowHoldAction.None);
        Require(!TerminalPrerequisiteRules.ValidatePlan(LiveInput(), new(malformed, 6, Guard)),
            "A noncontiguous trace satisfied a terminal prerequisite.");
        var noMarker = new PieceFlowPlan(plan.Turns, 6);
        Require(!TerminalPrerequisiteRules.ValidatePlan(LiveInput(), noMarker),
            "Missing NEXT was accepted without the explicit terminal prerequisite.");
        var newlyKnown = new PieceFlowInput(CellKind.I, LiveInput().NextQueue.Append(CellKind.O),
            HoldKnowledge.KnownPiece, CellKind.T);
        Require(!TerminalPrerequisiteRules.ValidatePlan(newlyKnown, plan) &&
            TerminalPrerequisiteRules.ValidatePlan(newlyKnown, noMarker),
            "Newly observed CURRENT did not rebind the obsolete guarded plan to normal exact flow.");
        Require(!TerminalPrerequisiteRules.ValidatePlan(new(null, LiveInput().NextQueue,
                HoldKnowledge.KnownPiece, CellKind.T), plan), "Unknown initial CURRENT passed the shared validator.");
        var ordinaryInput = new PieceFlowInput(CellKind.T, [], HoldKnowledge.Unknown);
        Require(TerminalPrerequisiteRules.ValidatePlan(ordinaryInput,
            new([new PieceTurn(0, CellKind.T, PieceFlowHoldAction.None)], 0)),
            "Ordinary no-HOLD known T was rejected because another HOLD alternative is unknown.");
    }

    private static void QueueEndIntegrity()
    {
        var queue = LiveInput().NextQueue;
        var state = new PieceFlowState(CellKind.J, queue.Count, CellKind.T, HoldKnowledge.KnownPiece, true, 5);
        var action = PieceFlowTransitions.Expand(state, queue).Actions.Single(item => item.HoldAction == PieceFlowHoldAction.None);
        Require(TerminalPrerequisiteRules.CanAppendAfterLock(state, action, queue) &&
            TerminalPrerequisiteRules.AllowsQueueEndTransition(LivePlan(), 5, state, action, queue) &&
            !PieceFlowTransitions.TryAdvanceAfterLock(state, action, queue, out var unknown) && unknown == default,
            "The guarded boundary changed normal advance or fabricated an unknown PieceFlowState.");
        Require(TerminalPrerequisiteRules.CanAppendAfterLock(state with { HoldAvailable = false }, action, queue),
            "HOLD was not re-enabled by the actual final setup lock.");
        foreach (var forged in new[]
        {
            action with { Piece = CellKind.I }, action with { Piece = CellKind.Empty },
            action with { HeldPieceAfter = CellKind.I }, action with { HoldKnowledgeAfter = HoldKnowledge.Unknown },
            action with { NextIndexAfterHold = queue.Count + 1 }, action with { HoldAction = (PieceFlowHoldAction)999 },
        })
            Require(!TerminalPrerequisiteRules.CanAppendAfterLock(state, forged, queue),
                "A forged action supplied a terminal T or skipped unseen CURRENT pieces.");
        foreach (var invalid in new[]
        {
            state with { Current = CellKind.Empty }, state with { NextIndex = -1 },
            state with { NextIndex = queue.Count + 1 }, state with { HeldPiece = null },
            state with { HoldKnowledge = HoldKnowledge.Unknown, HeldPiece = null },
        })
            Require(!TerminalPrerequisiteRules.CanAppendAfterLock(invalid, action, queue),
                "Malformed or unknown held state satisfied a known-held terminal.");
        Require(!TerminalPrerequisiteRules.AllowsQueueEndTransition(LivePlan(), 4, state, action, queue) &&
            !TerminalPrerequisiteRules.AllowsQueueEndTransition(LivePlan(), 5,
                state with { LockedPieceCount = 4 }, action, queue) &&
            !TerminalPrerequisiteRules.AllowsQueueEndTransition(new(LivePlan().Turns, 6), 5, state, action, queue),
            "A queue-end exception escaped its one exact guarded setup boundary.");
        var empty = new PieceFlowState(CellKind.T, 0, null, HoldKnowledge.KnownEmpty, true, 0);
        var stored = PieceFlowTransitions.Expand(empty, [CellKind.I]).Actions
            .Single(item => item.HoldAction == PieceFlowHoldAction.StoreCurrentAndTakeNext);
        Require(stored.NextIndexAfterHold == 1 && TerminalPrerequisiteRules.CanAppendAfterLock(empty, stored, [CellKind.I]) &&
            !TerminalPrerequisiteRules.CanAppendAfterLock(empty with { HoldAvailable = false }, stored, [CellKind.I]),
            "The boundary ignored the real before-lock empty-HOLD action.");
    }

    private static void UniversalSpawnGuard()
    {
        var enumerator = new ReachableLockEnumerator();
        bool CoreAllowsAll(SearchBoard board) => Kinds.All(piece =>
            enumerator.Enumerate(board.ToBoardSnapshot(), piece, MovementRuleProfile.TetrioSrsPlus).ReachableStateCount > 0);
        var spawnCells = Kinds.SelectMany(piece => TetrominoGeometry.GetAbsoluteCells(piece, RotationState.Spawn,
            TetrominoGeometry.SpawnX, TetrominoGeometry.SpawnY)).Distinct().ToArray();
        var iOnly = TetrominoGeometry.GetAbsoluteCells(CellKind.I, RotationState.Spawn,
            TetrominoGeometry.SpawnX, TetrominoGeometry.SpawnY).Except(Kinds.Where(piece => piece != CellKind.I)
                .SelectMany(piece => TetrominoGeometry.GetAbsoluteCells(piece, RotationState.Spawn,
                    TetrominoGeometry.SpawnX, TetrominoGeometry.SpawnY))).Single();
        Require(iOnly == new GameplayGridPoint(6, 22) && spawnCells.Length == 7,
            "The regression no longer targets the Core I-only fresh-spawn cell.");
        var blockedI = SearchBoard.Empty.WithCell(iOnly.X, iOnly.Y);
        Require(enumerator.Enumerate(blockedI.ToBoardSnapshot(), CellKind.T,
                MovementRuleProfile.TetrioSrsPlus).ReachableStateCount > 0 &&
            enumerator.Enumerate(blockedI.ToBoardSnapshot(), CellKind.I,
                MovementRuleProfile.TetrioSrsPlus).ReachableStateCount == 0 &&
            !TerminalPrerequisiteRules.AllFreshSpawnsLegal(blockedI) &&
            !TerminalPrerequisiteRules.IsSatisfiedOnBoard(LivePlan(), blockedI),
            "A reachable held T bypassed another possible CURRENT's block-out.");
        Require(TerminalPrerequisiteRules.IsSatisfiedOnBoard(LivePlan(), SearchBoard.Empty) &&
            TerminalPrerequisiteRules.IsSatisfiedOnBoard(new(LivePlan().Turns, 6), blockedI),
            "The fresh-unknown prerequisite was lost or applied to an ordinary plan.");
        foreach (var cell in spawnCells)
        {
            var board = SearchBoard.Empty.WithCell(cell.X, cell.Y);
            Require(TerminalPrerequisiteRules.AllFreshSpawnsLegal(board) == CoreAllowsAll(board),
                "The shared guard diverged from an independent Core fresh-spawn enumeration.");
        }
        var outside = SearchBoard.Empty.WithCell(6, 21).WithCell(0, 39).WithCell(9, 0);
        Require(TerminalPrerequisiteRules.AllFreshSpawnsLegal(outside) && CoreAllowsAll(outside),
            "The guard used a coarse rectangle instead of the exact seven-kind spawn cells.");
    }

    private static PieceFlowInput LiveInput(bool available = true) =>
        new(CellKind.I, [CellKind.I, CellKind.I, CellKind.L, CellKind.Z, CellKind.J],
            HoldKnowledge.KnownPiece, CellKind.T, available);
    private static PieceFlowPlan LivePlan() => new(
        new[] { CellKind.I, CellKind.I, CellKind.I, CellKind.L, CellKind.Z, CellKind.J, CellKind.T }
            .Select((piece, index) => new PieceTurn(index, piece,
                index == 6 ? PieceFlowHoldAction.SwapKnownPiece : PieceFlowHoldAction.None)), 6, Guard);
    private static void Require(bool condition, string reason) { if (!condition) throw new InvalidOperationException(reason); }
    private static void Throws<T>(Action action) where T : Exception
    { try { action(); } catch (T) { return; } throw new InvalidOperationException($"Expected {typeof(T).Name}."); }
}
