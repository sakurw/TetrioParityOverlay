using System.Globalization;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;

namespace TetrioParity.Search.Patterns;

public static class PatternNormalizer
{
    public static TSpinConstructionTemplate FromVerified(
        SearchBoard initial,
        VerifiedOrderedConstruction candidate,
        MovementRuleProfile movement,
        SpinRuleProfile spin,
        ConstructionPolicy policy,
        SearchBitboard additionalRequiredSupport = default)
    {
        ArgumentNullException.ThrowIfNull(candidate);
        ArgumentNullException.ThrowIfNull(movement);
        ArgumentNullException.ThrowIfNull(spin);
        if (candidate.TerminalKind != OrderedTerminalKind.PlannedGoal)
            throw new ArgumentException(
                "Pattern normalization requires the planned terminal outcome.",
                nameof(candidate));
        if (!Enum.IsDefined(policy))
            throw new ArgumentOutOfRangeException(nameof(policy));
        if (!initial.Occupancy.ContainsAll(additionalRequiredSupport))
            throw new ArgumentException("Additional required support must be present in the verified initial board.", nameof(additionalRequiredSupport));
        var setupSteps = candidate.Steps.Take(candidate.Steps.Count - 1).ToArray();
        if (setupSteps.Length > 6 ||
            setupSteps.Any(static step => step.Template is null))
            throw new ArgumentException(
                "A verified pattern requires zero through six concrete setup placements.",
                nameof(candidate));
        var expectedParking = policy switch
        {
            ConstructionPolicy.StrictRelevant => 0,
            ConstructionPolicy.ExactOneParking => 1,
            ConstructionPolicy.HeuristicTwoParking => 2,
            _ => throw new ArgumentOutOfRangeException(nameof(policy)),
        };
        if (setupSteps.Count(static step => step.IsParking) != expectedParking)
            throw new ArgumentException(
                "Parking proof metadata does not match the construction policy.",
                nameof(policy));

        var rawPlacements = setupSteps
            .Select((step, index) => RawPlacement.From(index, step))
            .ToArray();
        var added = Union(rawPlacements.Select(static item => item.Mask));
        if (initial.Occupancy.Intersects(added) ||
            new SearchBoard(initial.Occupancy | added) !=
                candidate.BeforeTerminalBoard)
            throw new ArgumentException(
                "The supplied initial board is not the candidate's exact no-clear root.",
                nameof(initial));
        if (candidate.BeforeTerminalBoard.HasFullRows)
            throw new ArgumentException(
                "Pattern construction cannot contain an intermediate full row.",
                nameof(candidate));

        var terminalMask = PoseMask(candidate.TerminalPose);
        var requiredEmpty =
            candidate.PlannedGoal.RequiredEmpty | terminalMask;
        if (requiredEmpty.Intersects(initial.Occupancy | added))
            throw new ArgumentException(
                "Required-empty cells collide with the verified construction.",
                nameof(candidate));

        // Full-row filler outside the local mechanism is deliberately not a
        // database prerequisite. Runtime ordered verification proves the
        // complete line again. The declared local window retains every root
        // cell it contains after being anchored by construction support,
        // terminal corners, setup cells, and rotation witnesses.
        var supportSeed = additionalRequiredSupport | (initial.Occupancy & (
            candidate.PlannedGoal.CornerMask |
            DirectSupportCells(rawPlacements, candidate.TerminalPose)));
        var witnessCells = SearchBitboard.Empty;
        foreach (var route in candidate.Routes)
        {
            var edge = route.FinalRotationEdge;
            witnessCells |= PoseMask(TetrominoGeometry.CreatePose(
                CellKind.T, edge.From.Rotation,
                edge.From.OriginX, edge.From.OriginY));
            witnessCells |= PoseMask(TetrominoGeometry.CreatePose(
                CellKind.T, edge.To.Rotation,
                edge.To.OriginX, edge.To.OriginY));
        }

        var extent = added | requiredEmpty | supportSeed |
            terminalMask | witnessCells;
        foreach (var row in candidate.Simulation.ClearedRows)
        {
            var anchorX = Math.Clamp(
                candidate.TerminalPose.Pivot.X, 0, SearchBitboard.Width - 1);
            extent = extent.WithCell(anchorX, row);
        }
        var bounds = Bounds.From(extent);
        var rootSupport = supportSeed;
        foreach (var cell in initial.Occupancy.GetOccupiedCells())
        {
            if (bounds.Contains(cell.X, cell.Y))
                rootSupport = rootSupport.WithCell(cell.X, cell.Y);
        }

        var dx = -bounds.MinX;
        var dy = -bounds.MinY;
        var translatedPlacements = rawPlacements
            .Select(item => item.Translate(dx, dy))
            .ToArray();
        var normalizedPlacements = NormalizePlacements(translatedPlacements);
        var support = Shift(rootSupport, dx, dy);
        var normalizedTerminal = new NormalizedTerminalPose(
            candidate.TerminalPose.Rotation,
            candidate.TerminalPose.OriginX + dx,
            candidate.TerminalPose.OriginY + dy,
            candidate.Routes
                .Select(route => TranslateWitness(
                    route.FinalRotationEdge, dx, dy))
                .Distinct());
        var supportOrder = BuildSupportOrder(
            translatedPlacements, normalizedPlacements, support);
        var setupPieces = PieceMultiset.From(
            normalizedPlacements.Select(static placement => placement.Piece));
        var rules = PatternRuleSignature.From(movement, spin);
        var normalized = new TSpinConstructionTemplate(
            PatternDatabaseFormat.CurrentSchemaVersion,
            patternId: null,
            normalizedTerminal,
            Shift(added, dx, dy),
            support,
            Shift(requiredEmpty, dx, dy),
            setupPieces,
            normalizedPlacements,
            supportOrder,
            candidate.Simulation.ClearedRows.Select(row => row + dy),
            candidate.BestClassification,
            policy,
            bounds.Width,
            bounds.Height,
            sourceWindowTouchesFloor: bounds.MinY == 0,
            rules);

        var reflected = ReflectTemplate(normalized);
        return string.CompareOrdinal(
            normalized.PatternId, reflected.PatternId) <= 0
            ? normalized
            : reflected;
    }

    public static PatternEmbedding Transform(
        TSpinConstructionTemplate template,
        int dx,
        int dy,
        bool reflect)
    {
        ArgumentNullException.ThrowIfNull(template);
        if (dx < 0 || dx > SearchBitboard.Width - template.WindowWidth)
            throw new ArgumentOutOfRangeException(nameof(dx));
        if (dy < 0 || dy > SearchBitboard.Height - template.WindowHeight)
            throw new ArgumentOutOfRangeException(nameof(dy));
        if (template.SourceWindowTouchesFloor ? dy != 0 : dy == 0)
            throw new ArgumentException(
                "Vertical embedding would change whether the source window touches the floor.",
                nameof(dy));

        var source = reflect ? ReflectTemplate(template) : template;
        var placements = source.Placements
            .Select(placement => new NormalizedPlacement(
                placement.OccurrenceIndex,
                placement.Piece,
                placement.Rotation,
                placement.OriginX + dx,
                placement.OriginY + dy,
                placement.IsParking))
            .ToArray();
        var terminal = new NormalizedTerminalPose(
            source.Terminal.Rotation,
            source.Terminal.OriginX + dx,
            source.Terminal.OriginY + dy,
            source.Terminal.FinalRotationWitnesses.Select(witness =>
                TranslateWitness(witness, dx, dy)));
        return new PatternEmbedding(
            template.PatternId,
            dx,
            dy,
            reflect,
            terminal,
            placements,
            Shift(source.AddedCells, dx, dy),
            Shift(source.RequiredExistingSupport, dx, dy),
            Shift(source.RequiredEmpty, dx, dy),
            source.ActualClearRows.Select(row => row + dy),
            source.SupportOrder,
            source.SetupPieces,
            source.Classification,
            source.Policy,
            source.Rules,
            source.SourceWindowTouchesFloor);
    }

    public static bool TryTransform(
        TSpinConstructionTemplate template,
        int dx,
        int dy,
        bool reflect,
        out PatternEmbedding? embedding)
    {
        try
        {
            embedding = Transform(template, dx, dy, reflect);
            return true;
        }
        catch (ArgumentException)
        {
            embedding = null;
            return false;
        }
    }

    public static TSpinConstructionTemplate ReflectTemplate(
        TSpinConstructionTemplate source)
    {
        var reflectedItems = source.Placements
            .Select(placement =>
            {
                var piece = ReflectPiece(placement.Piece);
                var mask = Reflect(source.WindowWidth, placement.Mask);
                var pose = ResolvePose(piece, mask);
                return new ReflectedPlacement(
                    placement.OccurrenceIndex,
                    piece,
                    pose.Rotation,
                    pose.OriginX,
                    pose.OriginY,
                    placement.IsParking,
                    MaskKey(mask));
            })
            .OrderBy(static item => item.Piece)
            .ThenBy(static item => item.MaskKey, StringComparer.Ordinal)
            .ThenBy(static item => item.Rotation)
            .ThenBy(static item => item.OriginY)
            .ThenBy(static item => item.OriginX)
            .ThenBy(static item => item.IsParking)
            .ToArray();
        var oldToNew = new int[reflectedItems.Length];
        var placements = new NormalizedPlacement[reflectedItems.Length];
        for (var index = 0; index < reflectedItems.Length; index++)
        {
            var item = reflectedItems[index];
            oldToNew[item.OldIndex] = index;
            placements[index] = new NormalizedPlacement(
                index, item.Piece, item.Rotation,
                item.OriginX, item.OriginY, item.IsParking);
        }
        var dependencies = source.SupportOrder.Dependencies.Select(edge =>
            new SupportDependency(
                oldToNew[edge.BeforePlacementIndex],
                oldToNew[edge.AfterPlacementIndex]));
        var reflectedTerminalPose = ResolvePose(
            CellKind.T,
            Reflect(source.WindowWidth, source.Terminal.Mask));
        var terminal = new NormalizedTerminalPose(
            reflectedTerminalPose.Rotation,
            reflectedTerminalPose.OriginX,
            reflectedTerminalPose.OriginY,
            source.Terminal.FinalRotationWitnesses.Select(witness =>
                ReflectWitness(
                    witness,
                    source.WindowWidth,
                    reflectedTerminalPose)));
        return new TSpinConstructionTemplate(
            source.SchemaVersion,
            patternId: null,
            terminal,
            Reflect(source.WindowWidth, source.AddedCells),
            Reflect(source.WindowWidth, source.RequiredExistingSupport),
            Reflect(source.WindowWidth, source.RequiredEmpty),
            PieceMultiset.From(
                placements.Select(static placement => placement.Piece)),
            placements,
            new SupportPartialOrder(placements.Length, dependencies),
            source.ActualClearRows,
            source.Classification,
            source.Policy,
            source.WindowWidth,
            source.WindowHeight,
            source.SourceWindowTouchesFloor,
            source.Rules);
    }

    private static NormalizedRotationWitness ReflectWitness(
        NormalizedRotationWitness witness,
        int width,
        PlacementPoseEvidence reflectedTerminal)
    {
        var from = ResolvePose(
            CellKind.T,
            Reflect(width, PoseMask(TetrominoGeometry.CreatePose(
                CellKind.T,
                witness.FromRotation,
                witness.FromOriginX,
                witness.FromOriginY))));
        var edgeKind = witness.EdgeKind switch
        {
            ReachabilityEdgeKind.RotateClockwise =>
                ReachabilityEdgeKind.RotateCounterClockwise,
            ReachabilityEdgeKind.RotateCounterClockwise =>
                ReachabilityEdgeKind.RotateClockwise,
            _ => witness.EdgeKind,
        };
        return new NormalizedRotationWitness(
            from.Rotation,
            from.OriginX,
            from.OriginY,
            reflectedTerminal.Rotation,
            reflectedTerminal.OriginX,
            reflectedTerminal.OriginY,
            edgeKind,
            witness.MovementProfileId,
            witness.OverallAttemptIndex,
            witness.DirectExcludedIndex,
            -witness.KickOffsetX,
            witness.KickOffsetY);
    }

    private static IReadOnlyList<NormalizedPlacement> NormalizePlacements(
        IEnumerable<RawPlacement> source)
    {
        var canonical = source.Select(item =>
        {
            var pose = item.Piece == CellKind.T
                ? TetrominoGeometry.CreatePose(
                    item.Piece, item.Rotation, item.OriginX, item.OriginY)
                : ResolvePose(item.Piece, item.Mask);
            return new CanonicalPlacement(
                item.OriginalIndex,
                item.Piece,
                pose.Rotation,
                pose.OriginX,
                pose.OriginY,
                item.IsParking,
                MaskKey(item.Mask));
        })
        .OrderBy(static item => item.Piece)
        .ThenBy(static item => item.MaskKey, StringComparer.Ordinal)
        .ThenBy(static item => item.Rotation)
        .ThenBy(static item => item.OriginY)
        .ThenBy(static item => item.OriginX)
        .ThenBy(static item => item.IsParking)
        .ThenBy(static item => item.OriginalIndex)
        .ToArray();
        return canonical.Select((item, index) =>
            new NormalizedPlacement(
                index,
                item.Piece,
                item.Rotation,
                item.OriginX,
                item.OriginY,
                item.IsParking)).ToArray();
    }

    private static SupportPartialOrder BuildSupportOrder(
        IReadOnlyList<RawPlacement> actualOrder,
        IReadOnlyList<NormalizedPlacement> canonicalPlacements,
        SearchBitboard existingSupport)
    {
        var dependencies = new HashSet<SupportDependency>();
        var canonicalByMask = canonicalPlacements.ToDictionary(
            static placement => (placement.Piece, placement.Mask),
            static placement => placement.OccurrenceIndex);
        var ordered = actualOrder
            .OrderBy(static placement => placement.OriginalIndex)
            .ToArray();
        for (var actualAfter = 0; actualAfter < ordered.Length; actualAfter++)
        {
            var placement = ordered[actualAfter];
            var after = canonicalByMask[(placement.Piece, placement.Mask)];
            foreach (var cell in placement.Mask.GetOccupiedCells())
            {
                if (cell.Y == 0 ||
                    placement.Mask.IsOccupied(cell.X, cell.Y - 1) ||
                    existingSupport.IsOccupied(cell.X, cell.Y - 1))
                    continue;
                // Only contacts which were already present in the verified
                // setup order are witnessed dependencies. Looking at future
                // geometry invents cycles for valid interlocking roofs.
                for (var actualBefore = 0;
                     actualBefore < actualAfter;
                     actualBefore++)
                {
                    var prior = ordered[actualBefore];
                    if (prior.Mask.IsOccupied(cell.X, cell.Y - 1))
                    {
                        var before = canonicalByMask[(prior.Piece, prior.Mask)];
                        dependencies.Add(new SupportDependency(before, after));
                    }
                }
            }
        }
        return new SupportPartialOrder(canonicalPlacements.Count, dependencies);
    }

    private static SearchBitboard DirectSupportCells(
        IReadOnlyList<RawPlacement> placements,
        PlacementPoseEvidence terminal)
    {
        var result = SearchBitboard.Empty;
        foreach (var mask in placements.Select(static placement => placement.Mask)
                     .Append(PoseMask(terminal)))
        {
            foreach (var cell in mask.GetOccupiedCells())
            {
                if (cell.Y > 0 && !mask.IsOccupied(cell.X, cell.Y - 1))
                    result = result.WithCell(cell.X, cell.Y - 1);
            }
        }
        return result;
    }

    private static NormalizedRotationWitness TranslateWitness(
        RotationEndEdge edge,
        int dx,
        int dy) => new(
        edge.From.Rotation,
        edge.From.OriginX + dx,
        edge.From.OriginY + dy,
        edge.To.Rotation,
        edge.To.OriginX + dx,
        edge.To.OriginY + dy,
        edge.Kind,
        edge.KickEvidence.MovementProfileId,
        edge.KickEvidence.OverallAttemptIndex,
        edge.KickEvidence.DirectExcludedIndex,
        edge.KickEvidence.Offset.X,
        edge.KickEvidence.Offset.Y);

    private static NormalizedRotationWitness TranslateWitness(
        NormalizedRotationWitness witness,
        int dx,
        int dy) => new(
        witness.FromRotation,
        witness.FromOriginX + dx,
        witness.FromOriginY + dy,
        witness.ToRotation,
        witness.ToOriginX + dx,
        witness.ToOriginY + dy,
        witness.EdgeKind,
        witness.MovementProfileId,
        witness.OverallAttemptIndex,
        witness.DirectExcludedIndex,
        witness.KickOffsetX,
        witness.KickOffsetY);

    private static PlacementPoseEvidence ResolvePose(
        CellKind piece,
        SearchBitboard mask)
    {
        var cells = mask.GetOccupiedCells()
            .Select(static cell => new GameplayGridPoint(cell.X, cell.Y))
            .ToArray();
        if (!TetrominoGeometry.TryResolvePose(
                piece, cells, EvidenceConfidence.GeometryDerived, out var pose) ||
            pose is null)
            throw new ArgumentException(
                "A transformed placement mask is not a canonical tetromino.");
        return pose;
    }

    private static CellKind ReflectPiece(CellKind piece) => piece switch
    {
        CellKind.J => CellKind.L,
        CellKind.L => CellKind.J,
        CellKind.S => CellKind.Z,
        CellKind.Z => CellKind.S,
        _ => piece,
    };

    private static SearchBitboard Union(IEnumerable<SearchBitboard> masks)
    {
        var result = SearchBitboard.Empty;
        foreach (var mask in masks)
            result |= mask;
        return result;
    }

    private static SearchBitboard PoseMask(PlacementPoseEvidence pose)
    {
        var result = SearchBitboard.Empty;
        foreach (var cell in pose.Cells)
        {
            if ((uint)cell.X >= SearchBitboard.Width ||
                (uint)cell.Y >= SearchBitboard.Height)
                throw new ArgumentOutOfRangeException(
                    nameof(pose), "Pattern evidence must stay inside 10x40.");
            result = result.WithCell(cell.X, cell.Y);
        }
        return result;
    }

    private static SearchBitboard Shift(
        SearchBitboard source,
        int dx,
        int dy)
    {
        var result = SearchBitboard.Empty;
        foreach (var cell in source.GetOccupiedCells())
        {
            var x = cell.X + dx;
            var y = cell.Y + dy;
            if ((uint)x >= SearchBitboard.Width ||
                (uint)y >= SearchBitboard.Height)
                throw new ArgumentOutOfRangeException(
                    nameof(source), "Pattern translation leaves the 10x40 board.");
            result = result.WithCell(x, y);
        }
        return result;
    }

    private static SearchBitboard Reflect(
        int width,
        SearchBitboard source)
    {
        var result = SearchBitboard.Empty;
        foreach (var cell in source.GetOccupiedCells())
        {
            if (cell.X >= width)
                throw new ArgumentException(
                    "Pattern cell lies outside its reflection window.",
                    nameof(source));
            result = result.WithCell(width - 1 - cell.X, cell.Y);
        }
        return result;
    }

    private static string MaskKey(SearchBitboard mask) => string.Join(
        ';',
        mask.GetOccupiedCells().Select(static cell =>
            cell.Y.ToString("D2", CultureInfo.InvariantCulture) + "," +
            cell.X.ToString("D2", CultureInfo.InvariantCulture)));

    private readonly record struct RawPlacement(
        int OriginalIndex,
        CellKind Piece,
        RotationState Rotation,
        int OriginX,
        int OriginY,
        bool IsParking,
        SearchBitboard Mask)
    {
        public static RawPlacement From(
            int index,
            OrderedPlacementStep step) => new(
            index,
            step.Pose.Piece,
            step.Pose.Rotation,
            step.Pose.OriginX,
            step.Pose.OriginY,
            step.IsParking,
            PoseMask(step.Pose));

        public RawPlacement Translate(int dx, int dy) => new(
            OriginalIndex,
            Piece,
            Rotation,
            OriginX + dx,
            OriginY + dy,
            IsParking,
            Shift(Mask, dx, dy));
    }

    private readonly record struct CanonicalPlacement(
        int OriginalIndex,
        CellKind Piece,
        RotationState Rotation,
        int OriginX,
        int OriginY,
        bool IsParking,
        string MaskKey);

    private readonly record struct ReflectedPlacement(
        int OldIndex,
        CellKind Piece,
        RotationState Rotation,
        int OriginX,
        int OriginY,
        bool IsParking,
        string MaskKey);

    private readonly record struct Bounds(
        int MinX,
        int MaxX,
        int MinY,
        int MaxY)
    {
        public int Width => MaxX - MinX + 1;
        public int Height => MaxY - MinY + 1;
        public bool Contains(int x, int y) =>
            x >= MinX && x <= MaxX && y >= MinY && y <= MaxY;

        public static Bounds From(SearchBitboard mask)
        {
            var cells = mask.GetOccupiedCells();
            if (cells.Count == 0)
                throw new ArgumentException("A pattern extent cannot be empty.", nameof(mask));
            return new Bounds(
                cells.Min(static cell => cell.X),
                cells.Max(static cell => cell.X),
                cells.Min(static cell => cell.Y),
                cells.Max(static cell => cell.Y));
        }
    }
}
