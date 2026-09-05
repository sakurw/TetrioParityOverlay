using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Structural;

internal static class VerifiedPlanTrieTests
{
    private static readonly Lazy<RealFixture> HeldTerminalL =
        new(CreateHeldTerminalLFixture);

    public static void Register(Action<string, Action> run)
    {
        run("verified trie indexes setup children but not terminal clears", ExactChildAndDeduplication);
        run("verified trie replays explicit and inferred HOLD exactly", HoldReplayAndAmbiguity);
        run("verified trie rejects untrusted lock boundaries", BoundaryGuards);
        run("verified trie requires exact context and preserves known NEXT", ContextAndQueueGuards);
        run("verified trie uses transposition only after exact physical replay", PoseAliasTransposition);
        run("verified trie retains immediate HOLD proofs with unknown CURRENT", UnknownCurrentImmediateTerminal);
    }

    private static void ExactChildAndDeduplication()
    {
        var fixture = CreateHeldTerminalFixture(CellKind.L);
        Require(fixture.Path.Construction.TerminalStep.HoldAction ==
                PieceFlowHoldAction.SwapKnownPiece,
            "The real N2 fixture did not consume the held terminal T.");
        var trie = new VerifiedPlanTrie(
            fixture.Request,
            ConstructionPolicy.StrictRelevant);
        var beforeBytes = trie.EstimatedMemoryBytes;

        trie.Add(fixture.Path);
        Equal(1, trie.PathCount);
        Equal(2, trie.NodeCount);
        Equal(1, trie.Root.ChildCount);
        Equal(1, trie.Root.TerminalSuffixes.Count);
        Equal(0, trie.Root.TerminalSuffixes[0].ConsumedPlacements);
        Require(trie.EstimatedMemoryBytes > beforeBytes &&
                trie.EstimatedMemoryBytes < 1_000_000,
            "Trie retained-size estimate is absent or unbounded for one N2 path.");

        var retainedBytes = trie.EstimatedMemoryBytes;
        trie.Add(fixture.Path);
        Equal(1, trie.PathCount);
        Equal(2, trie.NodeCount);
        Equal(retainedBytes, trie.EstimatedMemoryBytes);

        var next = CreateChildRequest(
            fixture,
            current: CellKind.I,
            next: [CellKind.O, CellKind.S, CellKind.Z, CellKind.J],
            HoldKnowledge.KnownPiece,
            held: CellKind.T,
            holdAvailable: true);
        var match = trie.TryMatch(
            fixture.Boundary,
            next,
            ConstructionPolicy.StrictRelevant);
        NotNull(match);
        Equal(SearchRootMatchKind.ExactChild, match!.Kind);
        Equal(1, match.Suffixes.Count);
        Require(ReferenceEquals(fixture.Path, match.Suffixes[0].Path) &&
                match.Suffixes[0].ConsumedPlacements == 1,
            "Matched suffix did not advance past exactly one setup lock.");
    }

    private static void HoldReplayAndAmbiguity()
    {
        var unique = CreateHeldTerminalFixture(CellKind.L);
        var uniqueTrie = new VerifiedPlanTrie(
            unique.Request,
            ConstructionPolicy.StrictRelevant);
        uniqueTrie.Add(unique.Path);
        var uniqueNext = CreateChildRequest(
            unique,
            CellKind.I,
            [CellKind.O, CellKind.S, CellKind.Z],
            HoldKnowledge.KnownPiece,
            CellKind.T,
            holdAvailable: true);
        var inferred = uniqueTrie.TryMatch(
            unique.Boundary with { HoldAction = null },
            uniqueNext,
            ConstructionPolicy.StrictRelevant);
        Require(inferred?.Kind == SearchRootMatchKind.ExactChild,
            "A uniquely provable no-HOLD action was not inferred.");

        var ambiguous = CreateRealFixture(
            new PieceFlowInput(
                CellKind.L,
                [CellKind.T, CellKind.O, CellKind.S, CellKind.Z],
                HoldKnowledge.KnownPiece,
                CellKind.L),
            path => IsN2Setup(
                path,
                CellKind.L,
                PieceFlowHoldAction.SwapKnownPiece,
                PieceFlowHoldAction.None));
        var ambiguousTrie = new VerifiedPlanTrie(
            ambiguous.Request,
            ConstructionPolicy.StrictRelevant);
        ambiguousTrie.Add(ambiguous.Path);
        var ambiguousNext = CreateChildRequest(
            ambiguous,
            CellKind.T,
            [CellKind.O, CellKind.S, CellKind.Z, CellKind.J],
            HoldKnowledge.KnownPiece,
            CellKind.L,
            holdAvailable: true);
        Require(ambiguousTrie.TryMatch(
                ambiguous.Boundary,
                ambiguousNext,
                ConstructionPolicy.StrictRelevant)?.Kind ==
                SearchRootMatchKind.ExactChild,
            "An explicit SwapKnownPiece setup did not match.");
        Null(ambiguousTrie.TryMatch(
            ambiguous.Boundary with { HoldAction = null },
            ambiguousNext,
            ConstructionPolicy.StrictRelevant));

        var store = CreateRealFixture(
            new PieceFlowInput(
                CellKind.I,
                [CellKind.L, CellKind.T, CellKind.O, CellKind.S, CellKind.Z],
                HoldKnowledge.KnownEmpty),
            path => IsN2Setup(
                path,
                CellKind.L,
                PieceFlowHoldAction.StoreCurrentAndTakeNext,
                PieceFlowHoldAction.None));
        var storeTrie = new VerifiedPlanTrie(
            store.Request,
            ConstructionPolicy.StrictRelevant);
        storeTrie.Add(store.Path);
        var storeNext = CreateChildRequest(
            store,
            CellKind.T,
            [CellKind.O, CellKind.S, CellKind.Z, CellKind.J],
            HoldKnowledge.KnownPiece,
            CellKind.I,
            holdAvailable: true);
        Require(storeTrie.TryMatch(
                store.Boundary,
                storeNext,
                ConstructionPolicy.StrictRelevant)?.Kind ==
                SearchRootMatchKind.ExactChild,
            "StoreCurrentAndTakeNext was not replayed from the original queue.");
    }

    private static void BoundaryGuards()
    {
        var fixture = CreateHeldTerminalFixture(CellKind.L);
        var trie = new VerifiedPlanTrie(
            fixture.Request,
            ConstructionPolicy.StrictRelevant);
        trie.Add(fixture.Path);
        var next = CreateChildRequest(
            fixture,
            CellKind.I,
            [CellKind.O, CellKind.S, CellKind.Z],
            HoldKnowledge.KnownPiece,
            CellKind.T,
            holdAvailable: true);

        var rejected = new[]
        {
            fixture.Boundary with { IsAuthoritative = false },
            fixture.Boundary with { HiddenCellsKnown = false },
            fixture.Boundary with { ClearedRowCount = 1 },
            fixture.Boundary with { GarbageRowsAdded = 1 },
            fixture.Boundary with { PlacementCount = 2 },
            fixture.Boundary with { Confidence = 0.699 },
            fixture.Boundary with { Confidence = double.NaN },
            fixture.Boundary with { Confidence = 1.001 },
            fixture.Boundary with
            {
                BeforeBoard = fixture.Request.InitialBoard.WithCell(9, 39),
            },
            fixture.Boundary with
            {
                AfterBoard = fixture.AfterBoard.WithCell(9, 39),
            },
            fixture.Boundary with
            {
                PlacedCells = fixture.Cells.WithCell(9, 39),
            },
            fixture.Boundary with
            {
                Pose = TetrominoGeometry.CreatePose(
                    fixture.SetupStep.Pose.Piece,
                    fixture.SetupStep.Pose.Rotation,
                    fixture.SetupStep.Pose.OriginX + 1,
                    fixture.SetupStep.Pose.OriginY),
            },
        };
        foreach (var boundary in rejected)
        {
            Null(trie.TryMatch(
                boundary,
                next,
                ConstructionPolicy.StrictRelevant));
        }

        var wrongBoardRequest = CreateChildRequest(
            fixture with { AfterBoard = fixture.AfterBoard.WithCell(9, 39) },
            CellKind.I,
            [CellKind.O, CellKind.S, CellKind.Z],
            HoldKnowledge.KnownPiece,
            CellKind.T,
            holdAvailable: true);
        Null(trie.TryMatch(
            fixture.Boundary,
            wrongBoardRequest,
            ConstructionPolicy.StrictRelevant));
    }

    private static void ContextAndQueueGuards()
    {
        var fixture = CreateHeldTerminalFixture(CellKind.L);
        var trie = new VerifiedPlanTrie(
            fixture.Request,
            ConstructionPolicy.StrictRelevant);
        trie.Add(fixture.Path);

        GoalDirectedSearchRequest Child(
            CellKind? current = CellKind.I,
            IEnumerable<CellKind>? next = null,
            HoldKnowledge knowledge = HoldKnowledge.KnownPiece,
            CellKind? held = CellKind.T,
            bool available = true,
            MovementRuleProfile? movement = null,
            SpinRuleProfile? spin = null,
            TSpinSearchOptions? scope = null,
            SearchObjective? objective = null) =>
            CreateChildRequest(
                fixture,
                current,
                next ?? [CellKind.O, CellKind.S, CellKind.Z, CellKind.J],
                knowledge,
                held,
                available,
                movement,
                spin,
                scope,
                objective);

        var changedMovement = new MovementRuleProfile(
            fixture.Request.MovementRules.Id,
            fixture.Request.MovementRules.KickProvider,
            allow180: false,
            supportsTetrioSpinRecognition:
                fixture.Request.MovementRules.SupportsTetrioSpinRecognition);
        var rejected = new[]
        {
            Child(current: CellKind.J),
            Child(next: [CellKind.O, CellKind.S]),
            Child(next: [CellKind.O, CellKind.J, CellKind.Z]),
            Child(held: CellKind.L),
            Child(available: false),
            Child(current: null),
            Child(knowledge: HoldKnowledge.Unknown, held: null),
            Child(movement: changedMovement),
            Child(spin: SpinRuleProfile.TetrioTSpins),
            Child(scope: new TSpinSearchOptions(MaxTotalPieces: 3)),
            Child(objective: SearchObjective.CandidateDiscovery),
        };
        foreach (var next in rejected)
        {
            Null(trie.TryMatch(
                fixture.Boundary,
                next,
                ConstructionPolicy.StrictRelevant));
        }

        Null(trie.TryMatch(
            fixture.Boundary,
            Child(),
            ConstructionPolicy.ExactOneParking));
        Require(trie.TryMatch(
                fixture.Boundary,
                Child(next: [CellKind.O, CellKind.S, CellKind.Z, CellKind.J, CellKind.L]),
                ConstructionPolicy.StrictRelevant) is not null,
            "A trusted suffix appended after the full old NEXT prefix was rejected.");
    }

    private static void PoseAliasTransposition()
    {
        var fixture = CreateRealAliasFixture();
        var alias = FindPoseAlias(fixture.SetupStep.Pose);
        var trie = new VerifiedPlanTrie(
            fixture.Request,
            ConstructionPolicy.StrictRelevant);
        trie.Add(fixture.Path);
        var next = CreateChildRequest(
            fixture,
            current: CellKind.T,
            next: [CellKind.O, CellKind.S, CellKind.Z, CellKind.J],
            HoldKnowledge.KnownEmpty,
            held: null,
            holdAvailable: true);

        var exact = trie.TryMatch(
            fixture.Boundary,
            next,
            ConstructionPolicy.StrictRelevant);
        Require(exact?.Kind == SearchRootMatchKind.ExactChild,
            "The stored representative pose was not an exact child.");
        var transposed = trie.TryMatch(
            fixture.Boundary with { Pose = alias },
            next,
            ConstructionPolicy.StrictRelevant);
        Require(transposed?.Kind == SearchRootMatchKind.ExactTransposition,
            "A legal non-T rotation alias did not use exact-state transposition.");
        Require(transposed!.Suffixes.All(suffix =>
                suffix.ConsumedPlacements >= 1 &&
                ReferenceEquals(suffix.Path, fixture.Path)),
            "Transposition exposed an unconsumed or unrelated suffix.");
    }

    private static void UnknownCurrentImmediateTerminal()
    {
        var board = SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows(
            "OOLIIII.JJ",
            "OOLLLZ...J",
            ".....ZZ..J",
            "......Z..."));
        var cases = new[]
        {
            (
                Flow: new PieceFlowInput(
                    currentPiece: null,
                    nextQueue: [],
                    HoldKnowledge.KnownPiece,
                    heldPiece: CellKind.T),
                Action: PieceFlowHoldAction.SwapKnownPiece),
            (
                Flow: new PieceFlowInput(
                    currentPiece: null,
                    nextQueue: [CellKind.T, CellKind.O],
                    HoldKnowledge.KnownEmpty),
                Action: PieceFlowHoldAction.StoreCurrentAndTakeNext),
        };

        foreach (var item in cases)
        {
            var request = new GoalDirectedSearchRequest(
                board,
                item.Flow,
                MovementRuleProfile.TetrioSrsPlus,
                SpinRuleProfile.TetrioAllMiniPlus,
                new TSpinSearchOptions(MaxTotalPieces: 1));
            var result = new GoalDirectedTSpinSearch().Search(request);
            var path = result.AllFirstMoves
                .Select(static move => move.BestPath)
                .FirstOrDefault(candidate =>
                    candidate.Construction.Steps.Count == 1 &&
                    candidate.Construction.TerminalStep.HoldAction == item.Action)
                ?? throw new InvalidOperationException(
                    "The real immediate layer produced no unknown-CURRENT HOLD proof.");
            var trie = new VerifiedPlanTrie(
                request,
                ConstructionPolicy.StrictRelevant);

            trie.Add(path);

            Equal(1, trie.PathCount);
            Equal(1, trie.NodeCount);
            Equal(0, trie.Root.ChildCount);
            Equal(1, trie.Root.TerminalSuffixes.Count);
            Equal(0, trie.Root.TerminalSuffixes[0].ConsumedPlacements);
            Require(ReferenceEquals(path, trie.Root.TerminalSuffixes[0].Path),
                "Immediate proof was not retained as a root-only suffix.");
        }
    }

    private static RealFixture CreateHeldTerminalFixture(CellKind setupPiece)
    {
        if (setupPiece != CellKind.L)
        {
            throw new ArgumentOutOfRangeException(nameof(setupPiece));
        }

        return HeldTerminalL.Value;
    }

    private static RealFixture CreateHeldTerminalLFixture()
    {
        return CreateRealFixture(
            new PieceFlowInput(
                CellKind.L,
                [CellKind.I, CellKind.O, CellKind.S, CellKind.Z],
                HoldKnowledge.KnownPiece,
                CellKind.T),
            path => IsN2Setup(
                path,
                CellKind.L,
                PieceFlowHoldAction.None,
                PieceFlowHoldAction.SwapKnownPiece));
    }

    private static RealFixture CreateRealAliasFixture()
    {
        // A grounded O adds the right roof corner above a floor-level T slot.
        // Unlike the structural-only oracle fixture, this must pass actual Core BFS.
        var board = SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows("####...###", "...#......"));
        var request = new GoalDirectedSearchRequest(
            board,
            new PieceFlowInput(
                CellKind.O,
                [CellKind.T, CellKind.O, CellKind.S, CellKind.Z],
                HoldKnowledge.KnownEmpty),
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus,
            new TSpinSearchOptions(MaxTotalPieces: 2),
            structuralBudget: new SearchBudget(
                MaxVisitedStates: 2_000_000,
                MaxResults: 50_000),
            objective: SearchObjective.ExhaustiveInScope);
        var result = new GoalDirectedTSpinSearch().Search(request);
        var path = result.AllFirstMoves.Select(move => move.BestPath).FirstOrDefault(path =>
            IsN2Setup(path, CellKind.O, PieceFlowHoldAction.None, PieceFlowHoldAction.None))
            ?? throw new InvalidOperationException("No real O-roof to terminal-T candidate.");
        Require(IsN2Setup(
                path,
                CellKind.O,
                PieceFlowHoldAction.None,
                PieceFlowHoldAction.None),
            "The real structural/Core pipeline did not produce the O→T alias fixture.");
        return BuildRealFixture(request, path);
    }

    private static RealFixture CreateRealFixture(
        PieceFlowInput flow,
        Func<RankedTerminalPath, bool> predicate)
    {
        var board = SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows(
            "####.#####",
            "####.#####",
            "####.#####"));
        var request = new GoalDirectedSearchRequest(
            board,
            flow,
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus,
            new TSpinSearchOptions(MaxTotalPieces: 2),
            structuralBudget: new SearchBudget(
                MaxVisitedStates: 2_000_000,
                MaxResults: 50_000),
            objective: SearchObjective.ExhaustiveInScope);
        var result = new GoalDirectedTSpinSearch().Search(request);
        var path = result.AllFirstMoves
            .Select(static move => move.BestPath)
            .FirstOrDefault(predicate)
            ?? throw new InvalidOperationException(
                "The real exhaustive N2 fixture produced no required setup path.");
        return BuildRealFixture(request, path);
    }

    private static RealFixture BuildRealFixture(
        GoalDirectedSearchRequest request,
        RankedTerminalPath path)
    {
        var board = request.InitialBoard;
        var setup = path.Construction.Steps[0];
        var cells = Mask(setup.Pose);
        Require(setup.Template?.Mask == cells,
            "Verified setup pose and structural template diverged.");
        var after = new SearchBoard(board.Occupancy | cells);
        var boundary = new AuthoritativeSearchLock(
            board,
            after,
            setup.Pose.Piece,
            cells,
            setup.HoldAction,
            setup.Pose,
            SessionId: 1,
            ParentBoardRevision: 10,
            BoardRevision: 11,
            Generation: 7,
            TimestampTicks: 1_000,
            Confidence: 0.95);
        return new RealFixture(request, path, setup, cells, after, boundary);
    }

    private static bool IsN2Setup(
        RankedTerminalPath path,
        CellKind setupPiece,
        PieceFlowHoldAction setupHold,
        PieceFlowHoldAction terminalHold) =>
        path.Construction.Steps.Count == 2 &&
        path.Construction.Steps[0].Pose.Piece == setupPiece &&
        path.Construction.Steps[0].HoldAction == setupHold &&
        path.Construction.TerminalStep.Pose.Piece == CellKind.T &&
        path.Construction.TerminalStep.HoldAction == terminalHold;

    private static GoalDirectedSearchRequest CreateChildRequest(
        RealFixture fixture,
        CellKind? current,
        IEnumerable<CellKind> next,
        HoldKnowledge holdKnowledge,
        CellKind? held,
        bool holdAvailable,
        MovementRuleProfile? movement = null,
        SpinRuleProfile? spin = null,
        TSpinSearchOptions? scope = null,
        SearchObjective? objective = null) =>
        new(
            fixture.AfterBoard,
            new PieceFlowInput(
                current,
                next,
                holdKnowledge,
                held,
                holdAvailable),
            movement ?? fixture.Request.MovementRules,
            spin ?? fixture.Request.SpinRules,
            scope ?? fixture.Request.SearchOptions,
            structuralBudget: fixture.Request.StructuralBudget,
            objective: objective ?? fixture.Request.Objective);

    private static PlacementPoseEvidence FindPoseAlias(
        PlacementPoseEvidence original)
    {
        var expected = original.Cells.ToHashSet();
        foreach (var rotation in Enum.GetValues<RotationState>())
        {
            var local = TetrominoGeometry.GetLocalCells(original.Piece, rotation);
            foreach (var target in expected)
            {
                foreach (var anchor in local)
                {
                    var candidate = TetrominoGeometry.CreatePose(
                        original.Piece,
                        rotation,
                        target.X - anchor.X,
                        target.Y - anchor.Y,
                        EvidenceConfidence.VisualExact);
                    if (candidate.Cells.ToHashSet().SetEquals(expected) &&
                        (candidate.Rotation != original.Rotation ||
                         candidate.OriginX != original.OriginX ||
                         candidate.OriginY != original.OriginY))
                    {
                        return candidate;
                    }
                }
            }
        }

        throw new InvalidOperationException(
            "The real non-T setup pose had no equivalent rotation alias.");
    }

    private static SearchBitboard Mask(PlacementPoseEvidence pose)
    {
        var mask = SearchBitboard.Empty;
        foreach (var cell in pose.Cells)
        {
            mask = mask.WithCell(cell.X, cell.Y);
        }

        return mask;
    }

    private static void Equal<T>(T expected, T actual)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException(
                $"Expected {expected}; actual {actual}.");
        }
    }

    private static void NotNull(object? value)
    {
        if (value is null)
        {
            throw new InvalidOperationException("Expected non-null.");
        }
    }

    private static void Null(object? value)
    {
        if (value is not null)
        {
            throw new InvalidOperationException("Expected null.");
        }
    }

    private static void Require(bool condition, string reason)
    {
        if (!condition)
        {
            throw new InvalidOperationException(reason);
        }
    }

    private sealed record RealFixture(
        GoalDirectedSearchRequest Request,
        RankedTerminalPath Path,
        OrderedPlacementStep SetupStep,
        SearchBitboard Cells,
        SearchBoard AfterBoard,
        AuthoritativeSearchLock Boundary);
}
