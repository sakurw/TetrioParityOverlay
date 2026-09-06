using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;

internal static class ExactLockBoundaryMatcherTests
{
    internal static void Register(Action<string, Action> run)
    {
        run("shared exact boundary advances normal swapped empty and previously disabled HOLD", HoldTransactions);
        run("shared exact boundary requires complete known NEXT and physical rules but re-ranks a new parity axis", QueueAndContext);
        run("shared exact boundary rejects untrusted ambiguous and invented physical locks", BoundaryGuards);
    }

    private static readonly Lazy<PlacementPoseEvidence> GroundedO = new(() =>
        new ReachableLockEnumerator().Enumerate(SearchBoard.Empty.ToBoardSnapshot(), CellKind.O,
            MovementRuleProfile.TetrioSrsPlus).Locks.First().Pose);

    private static void HoldTransactions()
    {
        var cases = new[]
        {
            (Input: new PieceFlowInput(CellKind.O, [CellKind.T, CellKind.I]),
                Action: PieceFlowHoldAction.None, Held: (CellKind?)null, NextIndex: 1),
            (Input: new PieceFlowInput(CellKind.L, [CellKind.T, CellKind.I], HoldKnowledge.KnownPiece, CellKind.O),
                Action: PieceFlowHoldAction.SwapKnownPiece, Held: (CellKind?)CellKind.L, NextIndex: 1),
            (Input: new PieceFlowInput(CellKind.L, [CellKind.O, CellKind.T, CellKind.I]),
                Action: PieceFlowHoldAction.StoreCurrentAndTakeNext, Held: (CellKind?)CellKind.L, NextIndex: 2),
            (Input: new PieceFlowInput(CellKind.O, [CellKind.T, CellKind.I], HoldKnowledge.KnownPiece,
                    CellKind.L, holdAvailable: false),
                Action: PieceFlowHoldAction.None, Held: (CellKind?)CellKind.L, NextIndex: 1),
        };
        foreach (var item in cases)
        {
            var fixture = Fixture(item.Input, item.Action, item.Held);
            foreach (var confidence in new double?[] { null, 0.70, 1 })
            {
                var transition = Match(fixture with { Boundary = fixture.Boundary with { Confidence = confidence } });
                Require(transition.HoldAction == item.Action && transition.AfterFlow.NextIndex == item.NextIndex &&
                    transition.AfterFlow.LockedPieceCount == 1 && transition.AfterFlow.Current == CellKind.T &&
                    transition.AfterFlow.HeldPiece == item.Held && transition.AfterFlow.HoldAvailable &&
                    transition.AfterFlow.HoldKnowledge == fixture.Next.PieceFlow.HoldKnowledge,
                    "The exact boundary changed a real HOLD transaction or consumed the wrong queue index.");
                Require(transition.Move.PlacedCells == fixture.Boundary.PlacedCells &&
                    transition.Move.HoldAction == item.Action && transition.Move.Piece == CellKind.O &&
                    transition.Move.Rotation == fixture.Boundary.Pose!.Rotation &&
                    transition.Move.OriginX == fixture.Boundary.Pose.OriginX &&
                    transition.Move.OriginY == fixture.Boundary.Pose.OriginY,
                    "Exact move identity lost the authoritative pose or action.");
            }
            Match(fixture with { Boundary = fixture.Boundary with { HoldAction = null, Pose = null } });
        }
    }

    private static void QueueAndContext()
    {
        var fixture = Fixture(new(CellKind.O, [CellKind.T, CellKind.I]), PieceFlowHoldAction.None);
        Match(fixture with { Next = Request(fixture.Next.InitialBoard,
            new(CellKind.T, [CellKind.I, CellKind.J, CellKind.S]), axis: 8) });
        foreach (var flow in new PieceFlowInput[]
        {
            new(CellKind.T, []), new(CellKind.T, [CellKind.J]), new(CellKind.T, [CellKind.J, CellKind.I]),
            new(CellKind.L, [CellKind.I]), new(null, [CellKind.I]),
            new(CellKind.T, [CellKind.I], HoldKnowledge.Unknown),
            new(CellKind.T, [CellKind.I], HoldKnowledge.KnownPiece, CellKind.O),
            new(CellKind.T, [CellKind.I], holdAvailable: false),
        })
            Reject(fixture with { Next = Request(fixture.Next.InitialBoard, flow) });
        foreach (var flow in new PieceFlowInput[]
        {
            new(null, [CellKind.T, CellKind.I]), new(CellKind.O, [CellKind.T, CellKind.I], HoldKnowledge.Unknown),
            new(CellKind.O, [CellKind.T, CellKind.I], HoldKnowledge.Unknown, holdAvailable: false),
            new(CellKind.O, []),
        })
            Reject(fixture with { Previous = Request(fixture.Previous.InitialBoard, flow) });
        Reject(fixture with { Next = Request(fixture.Next.InitialBoard, fixture.Next.PieceFlow, max: 6) });
        Reject(fixture with { Next = Request(fixture.Next.InitialBoard, fixture.Next.PieceFlow,
            objective: SearchObjective.ExhaustiveInScope) });
        Reject(fixture with { Next = Request(fixture.Next.InitialBoard, fixture.Next.PieceFlow,
            spin: SpinRuleProfile.TetrioTSpins) });
        var original = MovementRuleProfile.TetrioSrsPlus;
        Reject(fixture with { Next = Request(fixture.Next.InitialBoard, fixture.Next.PieceFlow,
            movement: new(original.Id, original.KickProvider, allow180: false,
                supportsTetrioSpinRecognition: original.SupportsTetrioSpinRecognition)) });
        var provider = new ForwardingKicks();
        var custom = new MovementRuleProfile(original.Id, provider, original.Allow180, original.SupportsTetrioSpinRecognition);
        var sameProvider = fixture with
        {
            Previous = Request(fixture.Previous.InitialBoard, fixture.Previous.PieceFlow, movement: custom),
            Next = Request(fixture.Next.InitialBoard, fixture.Next.PieceFlow, movement: custom),
        };
        Match(sameProvider);
        Reject(sameProvider with { Next = Request(fixture.Next.InitialBoard, fixture.Next.PieceFlow,
            movement: new(original.Id, new ForwardingKicks(), original.Allow180, original.SupportsTetrioSpinRecognition)) });
        Require(!ExactLockBoundaryMatcher.TryMatch(fixture.Previous, ConstructionPolicy.StrictRelevant, fixture.Boundary,
            fixture.Next, ConstructionPolicy.ExactOneParking, out _), "A construction-policy change reused positive state.");
    }

    private static void BoundaryGuards()
    {
        var fixture = Fixture(new(CellKind.O, [CellKind.T, CellKind.I]), PieceFlowHoldAction.None);
        foreach (var boundary in new[]
        {
            fixture.Boundary with { IsAuthoritative = false }, fixture.Boundary with { HiddenCellsKnown = false },
            fixture.Boundary with { PlacementCount = 0 }, fixture.Boundary with { PlacementCount = 2 },
            fixture.Boundary with { ClearedRowCount = 1 }, fixture.Boundary with { GarbageRowsAdded = 1 },
            fixture.Boundary with { Confidence = 0.699 }, fixture.Boundary with { Confidence = double.NaN },
            fixture.Boundary with { Confidence = double.PositiveInfinity }, fixture.Boundary with { Confidence = 1.001 },
            fixture.Boundary with { HoldAction = (PieceFlowHoldAction)999 },
            fixture.Boundary with { HoldAction = PieceFlowHoldAction.SwapKnownPiece },
            fixture.Boundary with { Piece = CellKind.Empty },
            fixture.Boundary with { BeforeBoard = SearchBoard.Empty.WithCell(9, 39) },
            fixture.Boundary with { AfterBoard = fixture.Next.InitialBoard.WithCell(9, 39) },
            fixture.Boundary with { PlacedCells = fixture.Boundary.PlacedCells.WithCell(9, 39) },
            fixture.Boundary with { Pose = TetrominoGeometry.CreatePose(CellKind.O, RotationState.Spawn, 6, 8) },
        })
            Reject(fixture with { Boundary = boundary });
        var ambiguous = Fixture(new(CellKind.O, [CellKind.T, CellKind.I], HoldKnowledge.KnownPiece, CellKind.O),
            PieceFlowHoldAction.None, CellKind.O);
        Match(ambiguous);
        Match(ambiguous with { Boundary = ambiguous.Boundary with { HoldAction = PieceFlowHoldAction.SwapKnownPiece } });
        Reject(ambiguous with { Boundary = ambiguous.Boundary with { HoldAction = null } });
        var disabled = Fixture(new(CellKind.L, [CellKind.T, CellKind.I], HoldKnowledge.KnownPiece,
            CellKind.O, holdAvailable: false), PieceFlowHoldAction.SwapKnownPiece, CellKind.L);
        Reject(disabled);
        var store = Fixture(new(CellKind.L, [CellKind.O, CellKind.T, CellKind.I]),
            PieceFlowHoldAction.StoreCurrentAndTakeNext, CellKind.L);
        Reject(store with { Previous = Request(SearchBoard.Empty, new(CellKind.L, [CellKind.O])) });

        var scattered = SearchBitboard.Empty.WithCell(0, 0).WithCell(2, 0).WithCell(4, 0).WithCell(6, 0);
        Reject(fixture with
        {
            Boundary = fixture.Boundary with { PlacedCells = scattered, AfterBoard = new(scattered), Pose = null },
            Next = Request(new(scattered), fixture.Next.PieceFlow),
        });
        var overlap = new SearchBoard(fixture.Boundary.PlacedCells);
        Reject(fixture with
        {
            Previous = Request(overlap, fixture.Previous.PieceFlow),
            Boundary = fixture.Boundary with { BeforeBoard = overlap },
        });
        var initial = SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows("######...."));
        var fullLock = new ReachableLockEnumerator().Enumerate(initial.ToBoardSnapshot(), CellKind.I,
            MovementRuleProfile.TetrioSrsPlus).Locks.First(item =>
                new SearchBoard(initial.Occupancy | Mask(item.Pose)).HasFullRows).Pose;
        var cells = Mask(fullLock);
        var after = new SearchBoard(initial.Occupancy | cells);
        Reject(fixture with
        {
            Previous = Request(initial, new(CellKind.I, [CellKind.T, CellKind.I])),
            Boundary = fixture.Boundary with { BeforeBoard = initial, AfterBoard = after, Piece = CellKind.I,
                PlacedCells = cells, Pose = fullLock },
            Next = Request(after, fixture.Next.PieceFlow),
        });
    }

    private static FixtureData Fixture(PieceFlowInput input, PieceFlowHoldAction action, CellKind? held = null)
    {
        var pose = GroundedO.Value;
        var cells = Mask(pose);
        var after = new SearchBoard(cells);
        return new(Request(SearchBoard.Empty, input), new(SearchBoard.Empty, after, CellKind.O, cells,
            action, pose, 1, 10, 11, 7, 1000, Confidence: 0.95), Request(after,
            new(CellKind.T, [CellKind.I, CellKind.J], held is null ? HoldKnowledge.KnownEmpty : HoldKnowledge.KnownPiece, held)));
    }

    private static GoalDirectedSearchRequest Request(SearchBoard board, PieceFlowInput flow,
        MovementRuleProfile? movement = null, SpinRuleProfile? spin = null, int max = 7,
        SearchObjective objective = SearchObjective.CandidateDiscovery, int? axis = null) =>
        new(board, flow, movement ?? MovementRuleProfile.TetrioSrsPlus, spin ?? SpinRuleProfile.TetrioAllMiniPlus,
            new(MaxTotalPieces: max), knownEventAxisColumn: axis, objective: objective);
    private static ExactLockTransition Match(FixtureData fixture)
    {
        Require(ExactLockBoundaryMatcher.TryMatch(fixture.Previous, ConstructionPolicy.StrictRelevant, fixture.Boundary,
            fixture.Next, ConstructionPolicy.StrictRelevant, out var transition), "A fully known physical lock was rejected.");
        return transition;
    }
    private static void Reject(FixtureData fixture) =>
        Require(!ExactLockBoundaryMatcher.TryMatch(fixture.Previous, ConstructionPolicy.StrictRelevant, fixture.Boundary,
            fixture.Next, ConstructionPolicy.StrictRelevant, out var transition) && transition == default,
            "An untrusted, ambiguous or incomplete boundary returned a usable positive transition.");
    private static SearchBitboard Mask(PlacementPoseEvidence pose) =>
        pose.Cells.Aggregate(SearchBitboard.Empty, (mask, cell) => mask.WithCell(cell.X, cell.Y));
    private sealed record FixtureData(GoalDirectedSearchRequest Previous, AuthoritativeSearchLock Boundary, GoalDirectedSearchRequest Next);
    private sealed class ForwardingKicks : IRotationKickProvider
    {
        public string ProfileId => MovementRuleProfile.TetrioSrsPlus.KickProvider.ProfileId;
        public IReadOnlyList<RotationKickAttempt> GetKickAttempts(CellKind piece, RotationState from, RotationState to) =>
            MovementRuleProfile.TetrioSrsPlus.KickProvider.GetKickAttempts(piece, from, to);
    }
    private static void Require(bool condition, string reason) { if (!condition) throw new InvalidOperationException(reason); }
}
