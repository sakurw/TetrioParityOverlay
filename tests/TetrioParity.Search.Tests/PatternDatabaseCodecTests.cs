using System.Buffers.Binary;
using System.Globalization;
using System.Security.Cryptography;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Structural;

internal static class PatternDatabaseCodecTests
{
    private const int ContainerHeaderBytes = 64;
    private static readonly MovementRuleProfile Movement =
        MovementRuleProfile.TetrioSrsPlus;
    private static readonly SpinRuleProfile Spin =
        SpinRuleProfile.TetrioAllMiniPlus;

    public static void Register(Action<string, Action> run)
    {
        run("pattern database codec is deterministic and round trips Brotli", RoundTripAndDeterminism);
        run("pattern rule signature uses content equality and spawn semantics", RuleSignatureContentEquality);
        run("pattern database codec rejects corrupt and resource-hostile packs", RejectsMalformedAndOversizedData);
        run("pattern normalizer canonicalizes translation aliases and same-kind exchange", NormalizesVerifiedConstructions);
        run("pattern reflection preserves evidence and swaps asymmetric pieces", ReflectionAndEmbedding);
        run("pattern scope policy is a maximum and template parking is bounded", PolicyScopeAndParkingBounds);
    }

    private static void RoundTripAndDeterminism()
    {
        var database = CreateDatabase(CreateCodecTemplate());
        var plainA = Encode(database, useBrotli: false);
        var plainB = Encode(database, useBrotli: false);
        SequenceEqual(plainA, plainB);

        var compressedA = Encode(database, useBrotli: true);
        var compressedB = Encode(database, useBrotli: true);
        SequenceEqual(compressedA, compressedB);

        foreach (var bytes in new[] { plainA, compressedA })
        {
            using var stream = new MemoryStream(bytes, writable: false);
            var decoded = PatternDatabaseCodec.Read(stream);
            Equal(PatternDatabaseFormat.CurrentSchemaVersion, decoded.SchemaVersion);
            Equal(database.Scope.ScopeId, decoded.Scope.ScopeId);
            Equal(database.Scope.Description, decoded.Scope.Description);
            Equal(database.Scope.SeedSetChecksum, decoded.Scope.SeedSetChecksum);
            Equal(database.Scope.Policy, decoded.Scope.Policy);
            Equal(database.PatternScopeComplete, decoded.PatternScopeComplete);
            Equal(1, decoded.Patterns.Count);
            Equal(database.Patterns[0].PatternId, decoded.Patterns[0].PatternId);
            Require(decoded.Patterns[0].Rules.Equals(database.Patterns[0].Rules),
                "Rule content changed during codec round trip.");
            Equal(database.Patterns[0].Terminal.FinalRotationWitnesses[0],
                decoded.Patterns[0].Terminal.FinalRotationWitnesses[0]);
            Require(decoded.Checksum is { IsSha256: true } &&
                    decoded.Checksum.HexDigest.Length == 64,
                "Decoded database did not expose verified SHA256 metadata.");

            var reencoded = Encode(decoded, useBrotli: bytes[12] == 1);
            SequenceEqual(bytes, reencoded);
        }
    }

    private static void RuleSignatureContentEquality()
    {
        var first = PatternRuleSignature.From(Movement, Spin);
        var second = PatternRuleSignature.From(Movement, Spin);
        Require(!ReferenceEquals(first, second) && first.Equals(second),
            "Equivalent rule signatures used reference equality.");
        Equal(first.GetHashCode(), second.GetHashCode());
        Equal(first.RuleKey, second.RuleKey);
        Equal(TetrominoGeometry.SpawnX, first.SpawnX);
        Equal(TetrominoGeometry.SpawnY, first.SpawnY);

        var changedSpawn = new PatternRuleSignature(
            first.MovementProfileId,
            first.KickProviderProfileId,
            first.KickVariant,
            first.Allow180,
            first.SupportsTetrioSpinRecognition,
            first.SpawnX + 1,
            first.SpawnY,
            first.SpinProfileId,
            first.SpinRecognitionRule,
            first.MiniPolicy,
            first.SpinUpgradeRules);
        Require(!first.Equals(changedSpawn) && first.RuleKey != changedSpawn.RuleKey,
            "Spawn semantics were omitted from the exact rule key.");

        var invariantTemplate = CreateCodecTemplate();
        var oldCulture = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("fa-IR");
            var localized = PatternRuleSignature.From(Movement, Spin);
            Equal(first.RuleKey, localized.RuleKey);
            Equal(invariantTemplate.PatternId, CreateCodecTemplate().PatternId);
        }
        finally
        {
            CultureInfo.CurrentCulture = oldCulture;
        }
    }

    private static void RejectsMalformedAndOversizedData()
    {
        var database = CreateDatabase(CreateCodecTemplate());
        var plain = Encode(database, useBrotli: false);
        var compressed = Encode(database, useBrotli: true);

        var corruptDigest = (byte[])plain.Clone();
        corruptDigest[^1] ^= 0x40;
        Reject(corruptDigest);

        Reject(plain[..^1]);
        Reject([.. plain, 0x5a]);

        var staleSchema = (byte[])plain.Clone();
        BinaryPrimitives.WriteInt32LittleEndian(
            staleSchema.AsSpan(ContainerHeaderBytes, sizeof(int)), 2);
        RewriteDigest(staleSchema);
        Reject(staleSchema);

        var hostileCount = (byte[])plain.Clone();
        var countOffset = LocatePatternCountOffset(hostileCount);
        BinaryPrimitives.WriteInt32LittleEndian(
            hostileCount.AsSpan(countOffset, sizeof(int)),
            PatternDatabaseCodec.MaxPatternCount + 1);
        RewriteDigest(hostileCount);
        Reject(hostileCount);

        var hostileString = (byte[])plain.Clone();
        BinaryPrimitives.WriteInt32LittleEndian(
            hostileString.AsSpan(ContainerHeaderBytes + sizeof(int), sizeof(int)),
            PatternDatabaseCodec.MaxStringBytes + 1);
        RewriteDigest(hostileString);
        Reject(hostileString);

        using (var limited = new MemoryStream(plain, writable: false))
        {
            Throws<InvalidDataException>(() =>
                PatternDatabaseCodec.Read(limited, maxPayloadBytes: 32));
        }

        var decompressionMismatch = (byte[])compressed.Clone();
        var declared = BinaryPrimitives.ReadInt64LittleEndian(
            decompressionMismatch.AsSpan(16, sizeof(long)));
        BinaryPrimitives.WriteInt64LittleEndian(
            decompressionMismatch.AsSpan(16, sizeof(long)), declared - 1);
        Reject(decompressionMismatch);

        var compressedTrailing = new byte[compressed.Length + 1];
        compressed.CopyTo(compressedTrailing, 0);
        compressedTrailing[^1] = 0x7f;
        var storedLength = BinaryPrimitives.ReadInt64LittleEndian(
            compressedTrailing.AsSpan(24, sizeof(long)));
        BinaryPrimitives.WriteInt64LittleEndian(
            compressedTrailing.AsSpan(24, sizeof(long)), storedLength + 1);
        Reject(compressedTrailing);

        var path = Path.Combine(
            Path.GetTempPath(), $"pattern-codec-{Guid.NewGuid():N}.tspdb");
        try
        {
            File.WriteAllBytes(path, hostileCount);
            Require(!PatternDatabaseCodec.TryLoad(path, out var loaded, out var reason) &&
                    loaded is null && !string.IsNullOrWhiteSpace(reason),
                "TryLoad did not fail closed with a diagnostic.");
        }
        finally
        {
            if (File.Exists(path))
                File.Delete(path);
        }
    }

    private static void NormalizesVerifiedConstructions()
    {
        var first = CreateVerifiedFixture(offsetX: 0, targetY: 2);
        var translated = CreateVerifiedFixture(offsetX: 1, targetY: 4);
        var alias = CreateVerifiedFixture(
            offsetX: 0, targetY: 2, useReverseAlias: true);
        var firstTemplate = PatternNormalizer.FromVerified(
            first.Initial, first.Candidate, Movement, Spin,
            ConstructionPolicy.StrictRelevant);
        var translatedTemplate = PatternNormalizer.FromVerified(
            translated.Initial, translated.Candidate, Movement, Spin,
            ConstructionPolicy.StrictRelevant);
        var aliasTemplate = PatternNormalizer.FromVerified(
            alias.Initial, alias.Candidate, Movement, Spin,
            ConstructionPolicy.StrictRelevant);

        Equal(firstTemplate.PatternId, translatedTemplate.PatternId);
        Equal(firstTemplate.PatternId, aliasTemplate.PatternId);
        Require(!firstTemplate.SourceWindowTouchesFloor &&
                firstTemplate.WindowWidth < SearchBitboard.Width,
            "Local normalization retained remote full-row filler or invented floor support.");

        var twoSetup = CreateVerifiedFixture(
            offsetX: 0, targetY: 2, includeSecondSetup: true);
        var swapped = CreateVerifiedFixture(
            offsetX: 0, targetY: 2,
            includeSecondSetup: true, swapSameKindOrder: true);
        var normalOrder = PatternNormalizer.FromVerified(
            twoSetup.Initial, twoSetup.Candidate, Movement, Spin,
            ConstructionPolicy.StrictRelevant);
        var swappedOrder = PatternNormalizer.FromVerified(
            swapped.Initial, swapped.Candidate, Movement, Spin,
            ConstructionPolicy.StrictRelevant);
        Equal(normalOrder.PatternId, swappedOrder.PatternId);

        Equal(first.Initial.Occupancy, first.InitialBeforeNormalization);
        SequenceEqual(first.StepMasksBeforeNormalization,
            first.Candidate.Steps.Take(first.Candidate.Steps.Count - 1)
                .Select(step => Mask(step.Pose.Cells)));
    }

    private static void ReflectionAndEmbedding()
    {
        var template = CreateAsymmetricTemplate();
        var reflected = PatternNormalizer.ReflectTemplate(template);
        var twice = PatternNormalizer.ReflectTemplate(reflected);
        Equal(template.PatternId, twice.PatternId);
        Equal(template.AddedCells, twice.AddedCells);
        SequenceEqual(
            template.Placements.Select(static placement => placement.Piece),
            twice.Placements.Select(static placement => placement.Piece));
        foreach (var original in template.Placements)
        {
            var reflectedMask = ReflectMask(template.WindowWidth, original.Mask);
            var mapped = reflected.Placements.Single(
                placement => placement.Mask == reflectedMask);
            Equal(MirrorKind(original.Piece), mapped.Piece);
        }
        Equal(ReachabilityEdgeKind.RotateCounterClockwise,
            reflected.Terminal.FinalRotationWitnesses[0].EdgeKind);
        Equal(-template.Terminal.FinalRotationWitnesses[0].KickOffsetX,
            reflected.Terminal.FinalRotationWitnesses[0].KickOffsetX);
        Require(reflected.Terminal.FinalRotationWitnesses.All(
                static witness => witness.RequiresRuntimeReverification),
            "Reflected discovery witness was treated as a runtime proof.");

        var embedding = PatternNormalizer.Transform(template, 0, 1, reflect: true);
        Equal(reflected.Terminal.OriginY + 1, embedding.Terminal.OriginY);
        Equal(template.PatternId, embedding.PatternId);
        Equal(template.Policy, embedding.Policy);
        Equal(template.Rules.RuleKey, embedding.Rules.RuleKey);
        Require(!embedding.SourceWindowTouchesFloor &&
                embedding.RequiredEmpty.ContainsAll(embedding.Terminal.Mask),
            "Embedding lost floor provenance or terminal-empty constraints.");
        Require(!PatternNormalizer.TryTransform(
                template, SearchBitboard.Width, 1, reflect: false, out var invalid) &&
                invalid is null,
            "Out-of-board embedding did not fail closed.");
        Throws<ArgumentException>(() =>
            PatternNormalizer.Transform(template, 0, 0, reflect: false));
    }

    private static void PolicyScopeAndParkingBounds()
    {
        var strict = CreateCodecTemplate();
        var scope = CreateScope(ConstructionPolicy.ExactOneParking);
        _ = new PatternDatabase(
            PatternDatabaseFormat.CurrentSchemaVersion,
            scope,
            CreateOptions(),
            patternScopeComplete: true,
            [strict]);

        var parked = new NormalizedPlacement(
            0,
            strict.Placements[0].Piece,
            strict.Placements[0].Rotation,
            strict.Placements[0].OriginX,
            strict.Placements[0].OriginY,
            isParking: true);
        Throws<ArgumentException>(() => new TSpinConstructionTemplate(
            strict.SchemaVersion,
            patternId: null,
            strict.Terminal,
            strict.AddedCells,
            strict.RequiredExistingSupport,
            strict.RequiredEmpty,
            strict.SetupPieces,
            [parked],
            strict.SupportOrder,
            strict.ActualClearRows,
            strict.Classification,
            ConstructionPolicy.StrictRelevant,
            strict.WindowWidth,
            strict.WindowHeight,
            strict.SourceWindowTouchesFloor,
            strict.Rules));
        _ = new TSpinConstructionTemplate(
            strict.SchemaVersion,
            patternId: null,
            strict.Terminal,
            strict.AddedCells,
            strict.RequiredExistingSupport,
            strict.RequiredEmpty,
            strict.SetupPieces,
            [parked],
            strict.SupportOrder,
            strict.ActualClearRows,
            strict.Classification,
            ConstructionPolicy.ExactOneParking,
            strict.WindowWidth,
            strict.WindowHeight,
            strict.SourceWindowTouchesFloor,
            strict.Rules);
    }

    private static PatternDatabase CreateDatabase(TSpinConstructionTemplate template) => new(
        PatternDatabaseFormat.CurrentSchemaVersion,
        CreateScope(ConstructionPolicy.ExactOneParking),
        CreateOptions(),
        patternScopeComplete: true,
        [template]);

    private static PatternGenerationScope CreateScope(ConstructionPolicy policy) => new(
        "test-finite-seeds-v1",
        "Exact test seed set x all declared multisets and no-HOLD orders.",
        string.Concat(Enumerable.Repeat("ab", 32)),
        maxTotalPieces: 5,
        clearCounts: [1],
        terminalOrientations: [RotationState.Right],
        maxWindowWidth: SearchBitboard.Width,
        maxWindowHeight: 16,
        PatternRuleSignature.From(Movement, Spin),
        policy);

    private static PatternGenerationOptions CreateOptions() => new(
        "codec-tests-v1",
        "0000000000000000000000000000000000000000",
        maxVisitedStates: 10_000,
        maxResults: 100);

    private static TSpinConstructionTemplate CreateCodecTemplate()
    {
        var rules = PatternRuleSignature.From(Movement, Spin);
        var placement = new NormalizedPlacement(
            0, CellKind.O, RotationState.Spawn, 0, -1);
        var terminal = new NormalizedTerminalPose(
            RotationState.Right,
            4,
            0,
            [new NormalizedRotationWitness(
                RotationState.Spawn, 4, 0,
                RotationState.Right, 4, 0,
                ReachabilityEdgeKind.RotateClockwise,
                rules.KickProviderProfileId,
                overallAttemptIndex: 0,
                directExcludedIndex: null,
                kickOffsetX: 0,
                kickOffsetY: 0)]);
        return new TSpinConstructionTemplate(
            PatternDatabaseFormat.CurrentSchemaVersion,
            patternId: null,
            terminal,
            placement.Mask,
            SearchBitboard.Empty,
            terminal.Mask,
            PieceMultiset.From([CellKind.O]),
            [placement],
            new SupportPartialOrder(1),
            actualClearRows: [0],
            TSpinClassification.Full,
            ConstructionPolicy.StrictRelevant,
            windowWidth: 7,
            windowHeight: 3,
            sourceWindowTouchesFloor: true,
            rules);
    }

    private static TSpinConstructionTemplate CreateAsymmetricTemplate()
    {
        var rules = PatternRuleSignature.From(Movement, Spin);
        NormalizedPlacement[] placements =
        [
            new(0, CellKind.J, RotationState.Spawn, 0, -1),
            new(1, CellKind.L, RotationState.Spawn, 3, 1),
            new(2, CellKind.S, RotationState.Spawn, 0, 4),
            new(3, CellKind.Z, RotationState.Spawn, 3, 7),
        ];
        var added = placements.Aggregate(
            SearchBitboard.Empty,
            static (mask, placement) => mask | placement.Mask);
        var terminal = new NormalizedTerminalPose(
            RotationState.Right,
            7,
            0,
            [new NormalizedRotationWitness(
                RotationState.Spawn, 7, 0,
                RotationState.Right, 7, 0,
                ReachabilityEdgeKind.RotateClockwise,
                rules.KickProviderProfileId,
                0, null, 0, 0)]);
        return new TSpinConstructionTemplate(
            PatternDatabaseFormat.CurrentSchemaVersion,
            null,
            terminal,
            added,
            SearchBitboard.Empty,
            terminal.Mask,
            PieceMultiset.From(placements.Select(static item => item.Piece)),
            placements,
            new SupportPartialOrder(placements.Length),
            [0],
            TSpinClassification.Full,
            ConstructionPolicy.StrictRelevant,
            windowWidth: 10,
            windowHeight: 10,
            sourceWindowTouchesFloor: false,
            rules);
    }

    private static VerifiedFixture CreateVerifiedFixture(
        int offsetX,
        int targetY,
        bool useReverseAlias = false,
        bool includeSecondSetup = false,
        bool swapSameKindOrder = false)
    {
        var terminal = TetrominoGeometry.CreatePose(
            CellKind.T,
            RotationState.Right,
            6 + offsetX,
            targetY,
            EvidenceConfidence.ReplayMetadata);
        var terminalMask = Mask(terminal.Cells);
        var firstSpawn = new PlacedPieceTemplate(
            new PieceOccurrence(0, CellKind.S),
            RotationState.Spawn,
            offsetX,
            targetY - 1);
        var firstPose = useReverseAlias
            ? TetrominoGeometry.CreatePose(
                CellKind.S,
                RotationState.Reverse,
                offsetX,
                targetY,
                EvidenceConfidence.ReplayMetadata)
            : TetrominoGeometry.CreatePose(
                CellKind.S,
                RotationState.Spawn,
                offsetX,
                targetY - 1,
                EvidenceConfidence.ReplayMetadata);
        Equal(firstSpawn.Mask, Mask(firstPose.Cells));

        var secondSpawn = new PlacedPieceTemplate(
            new PieceOccurrence(1, CellKind.S),
            RotationState.Spawn,
            3 + offsetX,
            targetY + 1);
        var setupMasks = includeSecondSetup
            ? firstSpawn.Mask | secondSpawn.Mask
            : firstSpawn.Mask;

        var initial = SearchBoard.Empty;
        for (var x = 0; x < SearchBitboard.Width; x++)
        {
            if (!terminalMask.IsOccupied(x, targetY) &&
                !setupMasks.IsOccupied(x, targetY))
                initial = initial.WithCell(x, targetY);
        }
        initial = initial
            .WithCell(6 + offsetX, targetY + 2)
            .WithCell(offsetX, targetY - 1)
            .WithCell(offsetX + 1, targetY - 1);
        if (includeSecondSetup)
        {
            initial = initial
                .WithCell(3 + offsetX, targetY + 1)
                .WithCell(4 + offsetX, targetY + 1);
        }
        if (initial.Occupancy.Intersects(setupMasks | terminalMask))
            throw new InvalidOperationException("Verified fixture masks overlap.");

        var beforeTerminal = new SearchBoard(initial.Occupancy | setupMasks);
        var simulation = new LockedPlacementSimulator().Simulate(
            beforeTerminal.ToBoardSnapshot(),
            CellKind.T,
            terminal.Cells.Select(static cell => new GridPoint(cell.X, cell.Y)).ToArray());
        Require(simulation.IsValid && simulation.ClearedRows.SequenceEqual([targetY]),
            "Verified fixture did not produce its exact line clear.");

        var edge = new RotationEndEdge(
            new ReachabilityPose(
                RotationState.Spawn, terminal.OriginX, terminal.OriginY),
            new ReachabilityPose(
                terminal.Rotation, terminal.OriginX, terminal.OriginY),
            ReachabilityEdgeKind.RotateClockwise,
            new RotationKickEvidence(
                Movement.KickProvider.ProfileId,
                new RotationTransition(RotationState.Spawn, RotationState.Right),
                new RotationKickAttempt(KickOffset.Zero, 0, null)));
        var spin = new TSpinRuleEvaluator().Evaluate(
            beforeTerminal.ToBoardSnapshot(),
            terminal,
            lastSuccessfulActionWasRotation: true,
            Spin,
            edge.KickEvidence);
        Require(spin.IsSpin, "Verified fixture was not an actual T-spin.");

        PlacedPieceTemplate[] setupGeometries = includeSecondSetup
            ? new[] { firstSpawn, secondSpawn }
            : [firstSpawn];
        if (swapSameKindOrder)
            setupGeometries = setupGeometries.Reverse().ToArray();
        var steps = setupGeometries.Select((placement, index) =>
        {
            var pose = placement == firstSpawn && useReverseAlias
                ? firstPose
                : TetrominoGeometry.CreatePose(
                    placement.Piece,
                    placement.Rotation,
                    placement.OriginX,
                    placement.OriginY,
                    EvidenceConfidence.ReplayMetadata);
            var rebound = new PlacedPieceTemplate(
                new PieceOccurrence(index, CellKind.S),
                pose.Rotation,
                pose.OriginX,
                pose.OriginY);
            return new OrderedPlacementStep(
                index, PieceFlowHoldAction.None, pose, rebound);
        }).Append(new OrderedPlacementStep(
            setupGeometries.Length,
            PieceFlowHoldAction.None,
            terminal,
            Template: null)).ToArray();
        var turns = Enumerable.Range(0, setupGeometries.Length)
            .Select(index => new PieceTurn(
                index, CellKind.S, PieceFlowHoldAction.None))
            .Append(new PieceTurn(
                setupGeometries.Length, CellKind.T, PieceFlowHoldAction.None));
        var plan = new PieceFlowPlan(turns, setupGeometries.Length);
        var rowWithoutTerminal = SearchBitboard.Empty;
        for (var x = 0; x < SearchBitboard.Width; x++)
        {
            if (!terminalMask.IsOccupied(x, targetY))
                rowWithoutTerminal = rowWithoutTerminal.WithCell(x, targetY);
        }
        var corners = SearchBitboard.Empty;
        foreach (var x in new[] { terminal.OriginX, terminal.OriginX + 2 })
        foreach (var y in new[] { terminal.OriginY, terminal.OriginY + 2 })
            corners = corners.WithCell(x, y);
        var core = new TSpinGoalCore(
            terminal,
            [targetY],
            rowWithoutTerminal,
            rowWithoutTerminal | (corners & beforeTerminal.Occupancy),
            terminalMask,
            corners,
            rowWithoutTerminal | terminalMask | corners);
        var goal = new TSpinGoal(
            core,
            new AutoConstructionEnvelope(
                0, SearchBitboard.Width, 0, SearchBitboard.Height),
            plan,
            minLineFillPieces: 1,
            lowerBandAxisColumn: null);
        var candidate = new VerifiedOrderedConstruction(
            OrderedTerminalKind.PlannedGoal,
            goal,
            steps,
            beforeTerminal,
            [new OrderedTSpinRoute(edge, spin)],
            simulation);
        return new VerifiedFixture(
            initial,
            candidate,
            initial.Occupancy,
            steps.Take(steps.Length - 1).Select(step => Mask(step.Pose.Cells)).ToArray());
    }

    private static byte[] Encode(PatternDatabase database, bool useBrotli)
    {
        using var stream = new MemoryStream();
        PatternDatabaseCodec.Write(stream, database, useBrotli);
        Require(stream.CanWrite, "Codec closed the caller-owned output stream.");
        return stream.ToArray();
    }

    private static void Reject(byte[] bytes)
    {
        using var stream = new MemoryStream(bytes, writable: false);
        Throws<InvalidDataException>(() => PatternDatabaseCodec.Read(stream));
    }

    private static int LocatePatternCountOffset(byte[] container)
    {
        using var stream = new MemoryStream(container, writable: false);
        stream.Position = ContainerHeaderBytes;
        using var reader = new BinaryReader(stream);
        _ = reader.ReadInt32();
        SkipString(reader);
        SkipString(reader);
        SkipString(reader);
        _ = reader.ReadInt32();
        var clears = reader.ReadInt32();
        stream.Position += clears * sizeof(int);
        var orientations = reader.ReadInt32();
        stream.Position += orientations;
        _ = reader.ReadInt32();
        _ = reader.ReadInt32();
        SkipRules(reader);
        _ = reader.ReadByte();
        SkipString(reader);
        SkipString(reader);
        _ = reader.ReadInt64();
        _ = reader.ReadInt32();
        _ = reader.ReadByte();
        _ = reader.ReadByte();
        return checked((int)stream.Position);
    }

    private static void SkipRules(BinaryReader reader)
    {
        SkipString(reader);
        SkipString(reader);
        _ = reader.ReadByte();
        _ = reader.ReadByte();
        _ = reader.ReadByte();
        _ = reader.ReadInt32();
        _ = reader.ReadInt32();
        SkipString(reader);
        _ = reader.ReadByte();
        _ = reader.ReadByte();
        var count = reader.ReadInt32();
        for (var index = 0; index < count; index++)
        {
            SkipString(reader);
            _ = reader.ReadByte();
            _ = reader.ReadByte();
            _ = reader.ReadInt32();
            _ = reader.ReadInt32();
            _ = reader.ReadInt32();
        }
    }

    private static void SkipString(BinaryReader reader)
    {
        var length = reader.ReadInt32();
        reader.BaseStream.Position += length;
    }

    private static void RewriteDigest(byte[] container)
    {
        var digest = SHA256.HashData(container.AsSpan(ContainerHeaderBytes));
        digest.CopyTo(container.AsSpan(32, SHA256.HashSizeInBytes));
    }

    private static SearchBitboard Mask(IEnumerable<GameplayGridPoint> cells)
    {
        var result = SearchBitboard.Empty;
        foreach (var cell in cells)
            result = result.WithCell(cell.X, cell.Y);
        return result;
    }

    private static SearchBitboard ReflectMask(int width, SearchBitboard source)
    {
        var result = SearchBitboard.Empty;
        foreach (var cell in source.GetOccupiedCells())
            result = result.WithCell(width - 1 - cell.X, cell.Y);
        return result;
    }

    private static CellKind MirrorKind(CellKind piece) => piece switch
    {
        CellKind.J => CellKind.L,
        CellKind.L => CellKind.J,
        CellKind.S => CellKind.Z,
        CellKind.Z => CellKind.S,
        _ => piece,
    };

    private static void Equal<T>(T expected, T actual)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
            throw new InvalidOperationException($"Expected {expected}; actual {actual}.");
    }

    private static void SequenceEqual<T>(IEnumerable<T> expected, IEnumerable<T> actual)
    {
        if (!expected.SequenceEqual(actual))
            throw new InvalidOperationException("Sequences differ.");
    }

    private static void Require(bool value, string reason)
    {
        if (!value)
            throw new InvalidOperationException(reason);
    }

    private static void Throws<TException>(Action action)
        where TException : Exception
    {
        try
        {
            action();
        }
        catch (TException)
        {
            return;
        }
        throw new InvalidOperationException($"Expected {typeof(TException).Name}.");
    }

    private sealed record VerifiedFixture(
        SearchBoard Initial,
        VerifiedOrderedConstruction Candidate,
        SearchBitboard InitialBeforeNormalization,
        IReadOnlyList<SearchBitboard> StepMasksBeforeNormalization);
}
