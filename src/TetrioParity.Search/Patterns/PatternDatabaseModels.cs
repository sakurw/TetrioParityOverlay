using System.Collections.ObjectModel;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;

namespace TetrioParity.Search.Patterns;

public static class PatternDatabaseFormat
{
    public const int CurrentSchemaVersion = 1;
}

public sealed record PatternSpinUpgradeRule(
    string MovementProfileId,
    RotationState From,
    RotationState To,
    int DirectExcludedKickIndex,
    int OffsetX,
    int OffsetY)
{
    internal static PatternSpinUpgradeRule FromRule(SpinUpgradeRule rule) => new(
        rule.MovementProfileId,
        rule.Transition.From,
        rule.Transition.To,
        rule.DirectExcludedKickIndex,
        rule.RequiredOffset.X,
        rule.RequiredOffset.Y);
}

/// <summary>Full built-in movement and spin semantics required by a pattern.</summary>
public sealed class PatternRuleSignature : IEquatable<PatternRuleSignature>
{
    private readonly IReadOnlyList<PatternSpinUpgradeRule> _spinUpgradeRules;
    private readonly string _ruleKey;

    public PatternRuleSignature(
        string movementProfileId,
        string kickProviderProfileId,
        SrsKickVariant kickVariant,
        bool allow180,
        bool supportsTetrioSpinRecognition,
        int spawnX,
        int spawnY,
        string spinProfileId,
        SpinRecognitionRule spinRecognitionRule,
        MiniPolicy miniPolicy,
        IEnumerable<PatternSpinUpgradeRule>? spinUpgradeRules = null)
    {
        if (string.IsNullOrWhiteSpace(movementProfileId))
            throw new ArgumentException("A movement profile id is required.", nameof(movementProfileId));
        if (string.IsNullOrWhiteSpace(kickProviderProfileId))
            throw new ArgumentException("A kick-provider profile id is required.", nameof(kickProviderProfileId));
        if (string.IsNullOrWhiteSpace(spinProfileId))
            throw new ArgumentException("A spin profile id is required.", nameof(spinProfileId));
        if (!Enum.IsDefined(kickVariant) ||
            !Enum.IsDefined(spinRecognitionRule) ||
            !Enum.IsDefined(miniPolicy))
            throw new ArgumentException("A rule signature contains an unknown enum.");
        if (spawnX is < -64 or > 64 || spawnY is < -64 or > 64)
            throw new ArgumentOutOfRangeException(
                nameof(spawnX), "Spawn coordinates are outside the supported rule range.");

        MovementProfileId = movementProfileId;
        KickProviderProfileId = kickProviderProfileId;
        KickVariant = kickVariant;
        Allow180 = allow180;
        SupportsTetrioSpinRecognition = supportsTetrioSpinRecognition;
        SpawnX = spawnX;
        SpawnY = spawnY;
        SpinProfileId = spinProfileId;
        SpinRecognitionRule = spinRecognitionRule;
        MiniPolicy = miniPolicy;
        var rules = (spinUpgradeRules ?? [])
            .OrderBy(static rule => rule.MovementProfileId, StringComparer.Ordinal)
            .ThenBy(static rule => rule.From)
            .ThenBy(static rule => rule.To)
            .ThenBy(static rule => rule.DirectExcludedKickIndex)
            .ThenBy(static rule => rule.OffsetX)
            .ThenBy(static rule => rule.OffsetY)
            .ToArray();
        if (rules.Any(static rule =>
                rule is null ||
                string.IsNullOrWhiteSpace(rule.MovementProfileId) ||
                !Enum.IsDefined(rule.From) ||
                !Enum.IsDefined(rule.To) ||
                rule.From == rule.To ||
                rule.DirectExcludedKickIndex < 0) ||
            rules.Distinct().Count() != rules.Length)
            throw new ArgumentException("A spin-upgrade signature is malformed.", nameof(spinUpgradeRules));
        _spinUpgradeRules = new ReadOnlyCollection<PatternSpinUpgradeRule>(rules);
        _ruleKey = PatternIdentity.RuleKey(this);
    }

    public string MovementProfileId { get; }
    public string KickProviderProfileId { get; }
    public SrsKickVariant KickVariant { get; }
    public bool Allow180 { get; }
    public bool SupportsTetrioSpinRecognition { get; }
    public int SpawnX { get; }
    public int SpawnY { get; }
    public string SpinProfileId { get; }
    public SpinRecognitionRule SpinRecognitionRule { get; }
    public MiniPolicy MiniPolicy { get; }
    public IReadOnlyList<PatternSpinUpgradeRule> SpinUpgradeRules => _spinUpgradeRules;
    public string RuleKey => _ruleKey;

    public static PatternRuleSignature From(
        MovementRuleProfile movement,
        SpinRuleProfile spin)
    {
        ArgumentNullException.ThrowIfNull(movement);
        ArgumentNullException.ThrowIfNull(spin);
        if (movement.KickProvider is not SrsKickProvider provider ||
            !movement.IsSupportedTetrioRecognitionProfile)
            throw new NotSupportedException(
                "Pattern databases require a supported built-in SRS movement profile.");
        if (!spin.IsSupported)
            throw new NotSupportedException("The spin profile is unsupported.");
        return new PatternRuleSignature(
            movement.Id,
            movement.KickProvider.ProfileId,
            provider.Variant,
            movement.Allow180,
            movement.SupportsTetrioSpinRecognition,
            TetrominoGeometry.SpawnX,
            TetrominoGeometry.SpawnY,
            spin.Id,
            spin.RecognitionRule,
            spin.MiniPolicy,
            spin.UpgradeRules.Select(PatternSpinUpgradeRule.FromRule));
    }

    public bool Matches(MovementRuleProfile movement, SpinRuleProfile spin)
    {
        try
        {
            return Equals(From(movement, spin));
        }
        catch (NotSupportedException)
        {
            return false;
        }
    }

    public bool Equals(PatternRuleSignature? other) =>
        other is not null && PatternRuleSignatureComparer.Equals(this, other);

    public override bool Equals(object? obj) =>
        obj is PatternRuleSignature other && Equals(other);

    public override int GetHashCode() =>
        StringComparer.Ordinal.GetHashCode(RuleKey);
}

public sealed record NormalizedPlacement
{
    public NormalizedPlacement(
        int occurrenceIndex,
        CellKind piece,
        RotationState rotation,
        int originX,
        int originY,
        bool isParking = false)
    {
        if (occurrenceIndex is < 0 or > 5)
            throw new ArgumentOutOfRangeException(nameof(occurrenceIndex));
        if (!TetrominoGeometry.IsTetromino(piece) || !Enum.IsDefined(rotation))
            throw new ArgumentException("A normalized placement is malformed.");
        var cells = TetrominoGeometry.GetAbsoluteCells(
            piece, rotation, originX, originY);
        if (cells.Any(static cell =>
                (uint)cell.X >= SearchBitboard.Width ||
                (uint)cell.Y >= SearchBitboard.Height))
            throw new ArgumentOutOfRangeException(
                nameof(originX), "A normalized placement must stay inside 10x40.");
        var mask = SearchBitboard.Empty;
        foreach (var cell in cells)
            mask = mask.WithCell(cell.X, cell.Y);

        OccurrenceIndex = occurrenceIndex;
        Piece = piece;
        Rotation = rotation;
        OriginX = originX;
        OriginY = originY;
        IsParking = isParking;
        Mask = mask;
    }

    public int OccurrenceIndex { get; }
    public CellKind Piece { get; }
    public RotationState Rotation { get; }
    public int OriginX { get; }
    public int OriginY { get; }
    public bool IsParking { get; }
    public SearchBitboard Mask { get; }
}

/// <summary>
/// A source final-rotation witness retained for discovery only. Runtime must
/// prove the edge again with its authoritative movement and spin evaluator.
/// </summary>
public sealed record NormalizedRotationWitness
{
    public NormalizedRotationWitness(
        RotationState fromRotation,
        int fromOriginX,
        int fromOriginY,
        RotationState toRotation,
        int toOriginX,
        int toOriginY,
        ReachabilityEdgeKind edgeKind,
        string movementProfileId,
        int overallAttemptIndex,
        int? directExcludedIndex,
        int kickOffsetX,
        int kickOffsetY)
    {
        if (!Enum.IsDefined(fromRotation) ||
            !Enum.IsDefined(toRotation) ||
            !Enum.IsDefined(edgeKind) ||
            string.IsNullOrWhiteSpace(movementProfileId))
            throw new ArgumentException("A normalized rotation witness is malformed.");
        var expectedTo = edgeKind switch
        {
            ReachabilityEdgeKind.RotateClockwise =>
                (RotationState)(((int)fromRotation + 1) & 3),
            ReachabilityEdgeKind.RotateCounterClockwise =>
                (RotationState)(((int)fromRotation + 3) & 3),
            ReachabilityEdgeKind.Rotate180 =>
                (RotationState)(((int)fromRotation + 2) & 3),
            _ => throw new ArgumentException(
                "A terminal witness must be a rotation edge.", nameof(edgeKind)),
        };
        if (toRotation != expectedTo)
            throw new ArgumentException(
                "The terminal witness transition does not match its rotation edge.",
                nameof(toRotation));
        ValidatePose(fromRotation, fromOriginX, fromOriginY);
        ValidatePose(toRotation, toOriginX, toOriginY);
        _ = new RotationKickAttempt(
            new KickOffset(kickOffsetX, kickOffsetY),
            overallAttemptIndex,
            directExcludedIndex);
        FromRotation = fromRotation;
        FromOriginX = fromOriginX;
        FromOriginY = fromOriginY;
        ToRotation = toRotation;
        ToOriginX = toOriginX;
        ToOriginY = toOriginY;
        EdgeKind = edgeKind;
        MovementProfileId = movementProfileId;
        OverallAttemptIndex = overallAttemptIndex;
        DirectExcludedIndex = directExcludedIndex;
        KickOffsetX = kickOffsetX;
        KickOffsetY = kickOffsetY;
    }

    public RotationState FromRotation { get; }
    public int FromOriginX { get; }
    public int FromOriginY { get; }
    public RotationState ToRotation { get; }
    public int ToOriginX { get; }
    public int ToOriginY { get; }
    public ReachabilityEdgeKind EdgeKind { get; }
    public string MovementProfileId { get; }
    public int OverallAttemptIndex { get; }
    public int? DirectExcludedIndex { get; }
    public int KickOffsetX { get; }
    public int KickOffsetY { get; }
    public bool RequiresRuntimeReverification => true;

    public static NormalizedRotationWitness FromRotationEndEdge(RotationEndEdge edge) => new(
        edge.From.Rotation, edge.From.OriginX, edge.From.OriginY,
        edge.To.Rotation, edge.To.OriginX, edge.To.OriginY, edge.Kind,
        edge.KickEvidence.MovementProfileId, edge.KickEvidence.OverallAttemptIndex,
        edge.KickEvidence.DirectExcludedIndex, edge.KickEvidence.Offset.X, edge.KickEvidence.Offset.Y);

    public RotationEndEdge ToRotationEndEdge() => new(
        new ReachabilityPose(FromRotation, FromOriginX, FromOriginY),
        new ReachabilityPose(ToRotation, ToOriginX, ToOriginY),
        EdgeKind,
        new RotationKickEvidence(
            MovementProfileId,
            new RotationTransition(FromRotation, ToRotation),
            new RotationKickAttempt(
                new KickOffset(KickOffsetX, KickOffsetY),
                OverallAttemptIndex,
                DirectExcludedIndex)));

    private static void ValidatePose(
        RotationState rotation,
        int originX,
        int originY)
    {
        var cells = TetrominoGeometry.GetAbsoluteCells(
            CellKind.T, rotation, originX, originY);
        if (cells.Any(static cell =>
                (uint)cell.X >= SearchBitboard.Width ||
                (uint)cell.Y >= SearchBitboard.Height))
            throw new ArgumentOutOfRangeException(
                nameof(originX), "A terminal witness must stay inside 10x40.");
    }
}

public sealed record NormalizedTerminalPose
{
    private readonly IReadOnlyList<NormalizedRotationWitness> _witnesses;

    public NormalizedTerminalPose(
        RotationState rotation,
        int originX,
        int originY,
        IEnumerable<NormalizedRotationWitness> witnesses)
    {
        if (!Enum.IsDefined(rotation))
            throw new ArgumentOutOfRangeException(nameof(rotation));
        ArgumentNullException.ThrowIfNull(witnesses);
        var cells = TetrominoGeometry.GetAbsoluteCells(
            CellKind.T, rotation, originX, originY);
        if (cells.Any(static cell =>
                (uint)cell.X >= SearchBitboard.Width ||
                (uint)cell.Y >= SearchBitboard.Height))
            throw new ArgumentOutOfRangeException(
                nameof(originX), "The normalized terminal must stay inside 10x40.");
        var mask = SearchBitboard.Empty;
        foreach (var cell in cells)
            mask = mask.WithCell(cell.X, cell.Y);
        var copy = witnesses
            .OrderBy(static witness => witness.EdgeKind)
            .ThenBy(static witness => witness.FromRotation)
            .ThenBy(static witness => witness.FromOriginY)
            .ThenBy(static witness => witness.FromOriginX)
            .ThenBy(static witness => witness.OverallAttemptIndex)
            .ThenBy(static witness => witness.KickOffsetY)
            .ThenBy(static witness => witness.KickOffsetX)
            .ToArray();
        if (copy.Length == 0 ||
            copy.Distinct().Count() != copy.Length ||
            copy.Any(witness =>
                witness.ToRotation != rotation ||
                witness.ToOriginX != originX ||
                witness.ToOriginY != originY))
            throw new ArgumentException(
                "Terminal witnesses must be unique and end at the exact terminal pose.",
                nameof(witnesses));

        Rotation = rotation;
        OriginX = originX;
        OriginY = originY;
        Mask = mask;
        _witnesses = new ReadOnlyCollection<NormalizedRotationWitness>(copy);
    }

    public RotationState Rotation { get; }
    public int OriginX { get; }
    public int OriginY { get; }
    public SearchBitboard Mask { get; }
    public IReadOnlyList<NormalizedRotationWitness> FinalRotationWitnesses => _witnesses;
}

public readonly record struct SupportDependency(
    int BeforePlacementIndex,
    int AfterPlacementIndex);

public sealed record SupportPartialOrder
{
    private readonly IReadOnlyList<SupportDependency> _dependencies;

    public SupportPartialOrder(
        int placementCount,
        IEnumerable<SupportDependency>? dependencies = null)
    {
        if (placementCount is < 0 or > 6)
            throw new ArgumentOutOfRangeException(nameof(placementCount));
        var copy = (dependencies ?? [])
            .OrderBy(static dependency => dependency.BeforePlacementIndex)
            .ThenBy(static dependency => dependency.AfterPlacementIndex)
            .ToArray();
        if (copy.Distinct().Count() != copy.Length ||
            copy.Any(dependency =>
                dependency.BeforePlacementIndex < 0 ||
                dependency.BeforePlacementIndex >= placementCount ||
                dependency.AfterPlacementIndex < 0 ||
                dependency.AfterPlacementIndex >= placementCount ||
                dependency.BeforePlacementIndex == dependency.AfterPlacementIndex))
            throw new ArgumentException(
                "A support dependency is malformed.", nameof(dependencies));
        if (!IsAcyclic(placementCount, copy))
            throw new ArgumentException(
                "A support partial order must be acyclic.", nameof(dependencies));
        PlacementCount = placementCount;
        _dependencies = new ReadOnlyCollection<SupportDependency>(copy);
    }

    public int PlacementCount { get; }
    public IReadOnlyList<SupportDependency> Dependencies => _dependencies;

    private static bool IsAcyclic(
        int count,
        IReadOnlyList<SupportDependency> dependencies)
    {
        Span<int> indegree = stackalloc int[count];
        foreach (var edge in dependencies)
            indegree[edge.AfterPlacementIndex]++;
        var queue = new Queue<int>();
        for (var index = 0; index < count; index++)
        {
            if (indegree[index] == 0)
                queue.Enqueue(index);
        }
        var visited = 0;
        while (queue.TryDequeue(out var current))
        {
            visited++;
            foreach (var edge in dependencies)
            {
                if (edge.BeforePlacementIndex == current &&
                    --indegree[edge.AfterPlacementIndex] == 0)
                    queue.Enqueue(edge.AfterPlacementIndex);
            }
        }
        return visited == count;
    }
}

public sealed record PatternGenerationScope
{
    private readonly IReadOnlyList<int> _clearCounts;
    private readonly IReadOnlyList<RotationState> _terminalOrientations;

    public PatternGenerationScope(
        string scopeId,
        string description,
        string seedSetChecksum,
        int maxTotalPieces,
        IEnumerable<int> clearCounts,
        IEnumerable<RotationState> terminalOrientations,
        int maxWindowWidth,
        int maxWindowHeight,
        PatternRuleSignature rules,
        ConstructionPolicy policy)
    {
        if (string.IsNullOrWhiteSpace(scopeId))
            throw new ArgumentException("A finite scope id is required.", nameof(scopeId));
        if (string.IsNullOrWhiteSpace(description))
            throw new ArgumentException("A finite scope description is required.", nameof(description));
        if (!IsSha256Hex(seedSetChecksum))
            throw new ArgumentException(
                "The exact seed-board set requires a SHA256 checksum.",
                nameof(seedSetChecksum));
        if (maxTotalPieces is < 1 or > 7)
            throw new ArgumentOutOfRangeException(nameof(maxTotalPieces));
        ArgumentNullException.ThrowIfNull(clearCounts);
        ArgumentNullException.ThrowIfNull(terminalOrientations);
        var clears = clearCounts.Distinct().Order().ToArray();
        var rotations = terminalOrientations.Distinct().Order().ToArray();
        if (clears.Length == 0 || clears.Any(static count => count is < 1 or > 3))
            throw new ArgumentException("Clear counts must be in [1,3].", nameof(clearCounts));
        if (rotations.Length == 0 || rotations.Any(static value => !Enum.IsDefined(value)))
            throw new ArgumentException("Terminal orientations are malformed.", nameof(terminalOrientations));
        if (maxWindowWidth is < 1 or > SearchBitboard.Width)
            throw new ArgumentOutOfRangeException(nameof(maxWindowWidth));
        if (maxWindowHeight is < 1 or > SearchBitboard.Height)
            throw new ArgumentOutOfRangeException(nameof(maxWindowHeight));
        if (!Enum.IsDefined(policy))
            throw new ArgumentOutOfRangeException(nameof(policy));

        ScopeId = scopeId;
        Description = description;
        SeedSetChecksum = seedSetChecksum.ToLowerInvariant();
        MaxTotalPieces = maxTotalPieces;
        _clearCounts = Array.AsReadOnly(clears);
        _terminalOrientations = Array.AsReadOnly(rotations);
        MaxWindowWidth = maxWindowWidth;
        MaxWindowHeight = maxWindowHeight;
        Rules = rules ?? throw new ArgumentNullException(nameof(rules));
        Policy = policy;
    }

    public string ScopeId { get; }
    public string Description { get; }
    public string SeedSetChecksum { get; }
    public int MaxTotalPieces { get; }
    public IReadOnlyList<int> ClearCounts => _clearCounts;
    public IReadOnlyList<RotationState> TerminalOrientations => _terminalOrientations;
    public int MaxWindowWidth { get; }
    public int MaxWindowHeight { get; }
    public PatternRuleSignature Rules { get; }
    public ConstructionPolicy Policy { get; }

    private static bool IsSha256Hex(string? value) =>
        value is { Length: 64 } &&
        value.All(static character => char.IsAsciiHexDigit(character));
}

public sealed record PatternGenerationOptions
{
    public PatternGenerationOptions(
        string generatorVersion,
        string sourceRevision,
        long maxVisitedStates,
        int maxResults,
        bool normalizeReflections = true)
    {
        if (string.IsNullOrWhiteSpace(generatorVersion))
            throw new ArgumentException("A generator version is required.", nameof(generatorVersion));
        if (string.IsNullOrWhiteSpace(sourceRevision))
            throw new ArgumentException("A source revision is required.", nameof(sourceRevision));
        if (maxVisitedStates <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxVisitedStates));
        if (maxResults <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxResults));
        GeneratorVersion = generatorVersion;
        SourceRevision = sourceRevision;
        MaxVisitedStates = maxVisitedStates;
        MaxResults = maxResults;
        NormalizeReflections = normalizeReflections;
    }

    public string GeneratorVersion { get; }
    public string SourceRevision { get; }
    public long MaxVisitedStates { get; }
    public int MaxResults { get; }
    public bool NormalizeReflections { get; }
}

public sealed record PatternChecksumMetadata(
    string Algorithm,
    string HexDigest)
{
    public bool IsSha256 =>
        string.Equals(Algorithm, "SHA256", StringComparison.Ordinal) &&
        HexDigest.Length == 64 &&
        HexDigest.All(static value => char.IsAsciiHexDigit(value));
}

public sealed record TSpinConstructionTemplate
{
    private readonly IReadOnlyList<NormalizedPlacement> _placements;
    private readonly IReadOnlyList<int> _actualClearRows;

    public TSpinConstructionTemplate(
        int schemaVersion,
        string? patternId,
        NormalizedTerminalPose terminal,
        SearchBitboard addedCells,
        SearchBitboard requiredExistingSupport,
        SearchBitboard requiredEmpty,
        PieceMultiset setupPieces,
        IEnumerable<NormalizedPlacement> placements,
        SupportPartialOrder supportOrder,
        IEnumerable<int> actualClearRows,
        TSpinClassification classification,
        ConstructionPolicy policy,
        int windowWidth,
        int windowHeight,
        bool sourceWindowTouchesFloor,
        PatternRuleSignature rules)
    {
        if (schemaVersion <= 0)
            throw new ArgumentOutOfRangeException(nameof(schemaVersion));
        Terminal = terminal ?? throw new ArgumentNullException(nameof(terminal));
        ArgumentNullException.ThrowIfNull(placements);
        var placementCopy = placements
            .OrderBy(static placement => placement.OccurrenceIndex)
            .ToArray();
        if (placementCopy.Length > 6 ||
            placementCopy.Select(static placement => placement.OccurrenceIndex)
                .SequenceEqual(Enumerable.Range(0, placementCopy.Length)) is false)
            throw new ArgumentException(
                "Placement identities must be contiguous from zero.", nameof(placements));
        if (setupPieces.Count != placementCopy.Length ||
            !MatchesMultiset(setupPieces, placementCopy))
            throw new ArgumentException(
                "Setup pieces do not match normalized placements.", nameof(setupPieces));
        var union = SearchBitboard.Empty;
        foreach (var placement in placementCopy)
        {
            if (union.Intersects(placement.Mask))
                throw new ArgumentException("Normalized placements overlap.", nameof(placements));
            union |= placement.Mask;
        }
        if (union != addedCells)
            throw new ArgumentException(
                "Added cells must equal the exact placement union.", nameof(addedCells));
        if (addedCells.Intersects(requiredExistingSupport) ||
            addedCells.Intersects(requiredEmpty) ||
            requiredExistingSupport.Intersects(requiredEmpty))
            throw new ArgumentException(
                "Added, support, and required-empty masks must be disjoint.");
        if (!requiredEmpty.ContainsAll(terminal.Mask))
            throw new ArgumentException(
                "Required-empty must include the complete terminal footprint.",
                nameof(requiredEmpty));
        if (supportOrder is null || supportOrder.PlacementCount != placementCopy.Length)
            throw new ArgumentException(
                "Support order must address the normalized placement list.",
                nameof(supportOrder));
        ArgumentNullException.ThrowIfNull(actualClearRows);
        var rows = actualClearRows.Distinct().Order().ToArray();
        if (rows.Length is < 1 or > 3 ||
            rows.Any(static row => row is < 0 or >= SearchBitboard.Height))
            throw new ArgumentException(
                "Actual clear rows must contain one through three board rows.",
                nameof(actualClearRows));
        if (classification is not (TSpinClassification.Mini or TSpinClassification.Full))
            throw new ArgumentOutOfRangeException(nameof(classification));
        if (!Enum.IsDefined(policy))
            throw new ArgumentOutOfRangeException(nameof(policy));
        var maximumParking = policy switch
        {
            ConstructionPolicy.StrictRelevant => 0,
            ConstructionPolicy.ExactOneParking => 1,
            ConstructionPolicy.HeuristicTwoParking => 2,
            _ => 0,
        };
        if (placementCopy.Count(static placement => placement.IsParking) >
            maximumParking)
            throw new ArgumentException(
                "Parking placement count exceeds the template policy.",
                nameof(placements));
        if (windowWidth is < 1 or > SearchBitboard.Width)
            throw new ArgumentOutOfRangeException(nameof(windowWidth));
        if (windowHeight is < 1 or > SearchBitboard.Height)
            throw new ArgumentOutOfRangeException(nameof(windowHeight));
        if (!FitsWindow(terminal.Mask, windowWidth, windowHeight) ||
            !FitsWindow(addedCells | requiredExistingSupport | requiredEmpty,
                windowWidth, windowHeight) ||
            terminal.FinalRotationWitnesses.Any(witness =>
                !FitsWindow(PoseMask(
                        witness.FromRotation,
                        witness.FromOriginX,
                        witness.FromOriginY),
                    windowWidth,
                    windowHeight)) ||
            rows.Any(row => row >= windowHeight))
            throw new ArgumentException(
                "Normalized cells and clear rows must fit the declared window.");

        SchemaVersion = schemaVersion;
        AddedCells = addedCells;
        RequiredExistingSupport = requiredExistingSupport;
        RequiredEmpty = requiredEmpty;
        SetupPieces = setupPieces;
        _placements = new ReadOnlyCollection<NormalizedPlacement>(placementCopy);
        SupportOrder = supportOrder;
        _actualClearRows = Array.AsReadOnly(rows);
        Classification = classification;
        Policy = policy;
        WindowWidth = windowWidth;
        WindowHeight = windowHeight;
        SourceWindowTouchesFloor = sourceWindowTouchesFloor;
        Rules = rules ?? throw new ArgumentNullException(nameof(rules));
        if (terminal.FinalRotationWitnesses.Any(witness =>
                !string.Equals(
                    witness.MovementProfileId,
                    Rules.KickProviderProfileId,
                    StringComparison.Ordinal)))
            throw new ArgumentException(
                "Terminal witnesses must use the declared kick-provider profile.",
                nameof(terminal));

        var computed = PatternIdentity.Compute(this);
        if (patternId is not null &&
            !string.Equals(patternId, computed, StringComparison.Ordinal))
            throw new ArgumentException(
                "PatternId does not match the canonical template payload.",
                nameof(patternId));
        PatternId = computed;
    }

    public int SchemaVersion { get; }
    public string PatternId { get; }
    public NormalizedTerminalPose Terminal { get; }
    public SearchBitboard AddedCells { get; }
    public SearchBitboard RequiredExistingSupport { get; }
    public SearchBitboard RequiredEmpty { get; }
    public PieceMultiset SetupPieces { get; }
    public IReadOnlyList<NormalizedPlacement> Placements => _placements;
    public SupportPartialOrder SupportOrder { get; }
    public IReadOnlyList<int> ActualClearRows => _actualClearRows;
    public int ClearCount => _actualClearRows.Count;
    public TSpinClassification Classification { get; }
    public ConstructionPolicy Policy { get; }
    public int WindowWidth { get; }
    public int WindowHeight { get; }
    public bool SourceWindowTouchesFloor { get; }
    public PatternRuleSignature Rules { get; }

    private static bool MatchesMultiset(
        PieceMultiset expected,
        IReadOnlyList<NormalizedPlacement> placements)
    {
        foreach (var piece in new[]
                 {
                     CellKind.I, CellKind.J, CellKind.L, CellKind.O,
                     CellKind.S, CellKind.T, CellKind.Z,
                 })
        {
            if (expected.Get(piece) != placements.Count(item => item.Piece == piece))
                return false;
        }
        return true;
    }

    private static bool FitsWindow(
        SearchBitboard mask,
        int width,
        int height) => mask.GetOccupiedCells().All(cell =>
        cell.X < width && cell.Y < height);

    private static SearchBitboard PoseMask(
        RotationState rotation,
        int originX,
        int originY)
    {
        var mask = SearchBitboard.Empty;
        foreach (var cell in TetrominoGeometry.GetAbsoluteCells(
                     CellKind.T, rotation, originX, originY))
            mask = mask.WithCell(cell.X, cell.Y);
        return mask;
    }
}

public sealed record PatternDatabase
{
    private readonly IReadOnlyList<TSpinConstructionTemplate> _patterns;

    public PatternDatabase(
        int schemaVersion,
        PatternGenerationScope scope,
        PatternGenerationOptions generationOptions,
        bool patternScopeComplete,
        IEnumerable<TSpinConstructionTemplate> patterns,
        PatternChecksumMetadata? checksum = null)
    {
        if (schemaVersion <= 0)
            throw new ArgumentOutOfRangeException(nameof(schemaVersion));
        Scope = scope ?? throw new ArgumentNullException(nameof(scope));
        GenerationOptions = generationOptions ??
            throw new ArgumentNullException(nameof(generationOptions));
        ArgumentNullException.ThrowIfNull(patterns);
        var copy = patterns
            .OrderBy(static pattern => pattern.PatternId, StringComparer.Ordinal)
            .ToArray();
        if (copy.Any(pattern =>
                pattern.SchemaVersion != schemaVersion ||
                PolicyRank(pattern.Policy) > PolicyRank(scope.Policy) ||
                pattern.ClearCount is < 1 or > 3 ||
                !scope.ClearCounts.Contains(pattern.ClearCount) ||
                pattern.Placements.Count + 1 > scope.MaxTotalPieces ||
                pattern.WindowWidth > scope.MaxWindowWidth ||
                pattern.WindowHeight > scope.MaxWindowHeight ||
                !AllowsNormalizedOrientation(
                    scope.TerminalOrientations,
                    pattern.Terminal.Rotation) ||
                !PatternRuleSignatureComparer.Equals(pattern.Rules, scope.Rules)) ||
            copy.Select(static pattern => pattern.PatternId)
                .Distinct(StringComparer.Ordinal).Count() != copy.Length)
            throw new ArgumentException(
                "Database patterns must be unique and match its schema and scope.",
                nameof(patterns));
        if (checksum is not null && !checksum.IsSha256)
            throw new ArgumentException("Checksum metadata is malformed.", nameof(checksum));
        SchemaVersion = schemaVersion;
        PatternScopeComplete = patternScopeComplete;
        _patterns = new ReadOnlyCollection<TSpinConstructionTemplate>(copy);
        Checksum = checksum;
    }

    public int SchemaVersion { get; }
    public PatternGenerationScope Scope { get; }
    public PatternGenerationOptions GenerationOptions { get; }

    /// <summary>
    /// Complete only for <see cref="Scope"/>'s declared finite offline domain;
    /// it never certifies the caller's full runtime search scope.
    /// </summary>
    public bool PatternScopeComplete { get; }
    public IReadOnlyList<TSpinConstructionTemplate> Patterns => _patterns;
    public PatternChecksumMetadata? Checksum { get; }

    internal PatternDatabase WithChecksum(PatternChecksumMetadata checksum) =>
        new(SchemaVersion, Scope, GenerationOptions, PatternScopeComplete,
            Patterns, checksum);

    private static int PolicyRank(ConstructionPolicy policy) => policy switch
    {
        ConstructionPolicy.StrictRelevant => 0,
        ConstructionPolicy.ExactOneParking => 1,
        ConstructionPolicy.HeuristicTwoParking => 2,
        _ => int.MaxValue,
    };

    private static bool AllowsNormalizedOrientation(
        IReadOnlyList<RotationState> sourceOrientations,
        RotationState normalized) =>
        sourceOrientations.Contains(normalized) ||
        sourceOrientations.Contains(normalized switch
        {
            RotationState.Right => RotationState.Left,
            RotationState.Left => RotationState.Right,
            _ => normalized,
        });
}

public sealed record PatternEmbedding
{
    private readonly IReadOnlyList<NormalizedPlacement> _placements;
    private readonly IReadOnlyList<int> _targetClearRows;

    public PatternEmbedding(
        string patternId,
        int offsetX,
        int offsetY,
        bool reflected,
        NormalizedTerminalPose terminal,
        IEnumerable<NormalizedPlacement> placements,
        SearchBitboard addedCells,
        SearchBitboard requiredExistingSupport,
        SearchBitboard requiredEmpty,
        IEnumerable<int> targetClearRows,
        SupportPartialOrder supportOrder,
        PieceMultiset setupPieces,
        TSpinClassification classification,
        ConstructionPolicy policy,
        PatternRuleSignature rules,
        bool sourceWindowTouchesFloor)
    {
        PatternId = patternId;
        OffsetX = offsetX;
        OffsetY = offsetY;
        Reflected = reflected;
        Terminal = terminal;
        _placements = Array.AsReadOnly(placements.ToArray());
        AddedCells = addedCells;
        RequiredExistingSupport = requiredExistingSupport;
        RequiredEmpty = requiredEmpty;
        _targetClearRows = Array.AsReadOnly(targetClearRows.ToArray());
        SupportOrder = supportOrder;
        SetupPieces = setupPieces;
        Classification = classification;
        Policy = policy;
        Rules = rules;
        SourceWindowTouchesFloor = sourceWindowTouchesFloor;
    }

    public string PatternId { get; }
    public int OffsetX { get; }
    public int OffsetY { get; }
    public bool Reflected { get; }
    public NormalizedTerminalPose Terminal { get; }
    public IReadOnlyList<NormalizedPlacement> Placements => _placements;
    public SearchBitboard AddedCells { get; }
    public SearchBitboard RequiredExistingSupport { get; }
    public SearchBitboard RequiredEmpty { get; }
    public IReadOnlyList<int> TargetClearRows => _targetClearRows;
    public SupportPartialOrder SupportOrder { get; }
    public PieceMultiset SetupPieces { get; }
    public TSpinClassification Classification { get; }
    public ConstructionPolicy Policy { get; }
    public PatternRuleSignature Rules { get; }
    public bool SourceWindowTouchesFloor { get; }
}

internal static class PatternRuleSignatureComparer
{
    public static bool Equals(
        PatternRuleSignature left,
        PatternRuleSignature right) =>
        left.MovementProfileId == right.MovementProfileId &&
        left.KickProviderProfileId == right.KickProviderProfileId &&
        left.KickVariant == right.KickVariant &&
        left.Allow180 == right.Allow180 &&
        left.SupportsTetrioSpinRecognition ==
            right.SupportsTetrioSpinRecognition &&
        left.SpawnX == right.SpawnX &&
        left.SpawnY == right.SpawnY &&
        left.SpinProfileId == right.SpinProfileId &&
        left.SpinRecognitionRule == right.SpinRecognitionRule &&
        left.MiniPolicy == right.MiniPolicy &&
        left.SpinUpgradeRules.SequenceEqual(right.SpinUpgradeRules);
}

internal static class PatternIdentity
{
    public static string Compute(TSpinConstructionTemplate template)
    {
        var text = new StringBuilder();
        text.Append("template|");
        AppendInvariant(text, template.SchemaVersion).Append('|');
        AppendTerminal(text, template.Terminal);
        AppendMask(text, template.AddedCells);
        AppendMask(text, template.RequiredExistingSupport);
        AppendMask(text, template.RequiredEmpty);
        AppendInvariant(text, template.SetupPieces.Packed).Append('|');
        text.Append("placements:");
        AppendInvariant(text, template.Placements.Count).Append('|');
        foreach (var placement in template.Placements)
        {
            AppendInvariant(text, placement.OccurrenceIndex).Append(',');
            AppendInvariant(text, (int)placement.Piece).Append(',');
            AppendInvariant(text, (int)placement.Rotation).Append(',');
            AppendInvariant(text, placement.OriginX).Append(',');
            AppendInvariant(text, placement.OriginY).Append(',')
                .Append(placement.IsParking ? '1' : '0').Append('|');
        }
        text.Append("dependencies:");
        AppendInvariant(text, template.SupportOrder.Dependencies.Count).Append('|');
        foreach (var edge in template.SupportOrder.Dependencies)
        {
            AppendInvariant(text, edge.BeforePlacementIndex).Append('>');
            AppendInvariant(text, edge.AfterPlacementIndex).Append('|');
        }
        text.Append("rows:");
        foreach (var row in template.ActualClearRows)
            AppendInvariant(text, row).Append(',');
        text.Append('|');
        AppendInvariant(text, (int)template.Classification).Append('|');
        AppendInvariant(text, (int)template.Policy).Append('|');
        AppendInvariant(text, template.WindowWidth).Append('|');
        AppendInvariant(text, template.WindowHeight).Append('|')
            .Append(template.SourceWindowTouchesFloor ? '1' : '0').Append('|');
        AppendString(text, RuleKey(template.Rules));
        return Sha256(text.ToString());
    }

    public static string RuleKey(PatternRuleSignature rules)
    {
        var text = new StringBuilder();
        AppendString(text, rules.MovementProfileId);
        AppendString(text, rules.KickProviderProfileId);
        AppendInvariant(text, (int)rules.KickVariant).Append('|')
            .Append(rules.Allow180 ? '1' : '0').Append('|')
            .Append(rules.SupportsTetrioSpinRecognition ? '1' : '0').Append('|');
        AppendInvariant(text, rules.SpawnX).Append('|');
        AppendInvariant(text, rules.SpawnY).Append('|');
        AppendString(text, rules.SpinProfileId);
        AppendInvariant(text, (int)rules.SpinRecognitionRule).Append('|');
        AppendInvariant(text, (int)rules.MiniPolicy).Append('|');
        text.Append("upgrades:");
        AppendInvariant(text, rules.SpinUpgradeRules.Count).Append('|');
        foreach (var rule in rules.SpinUpgradeRules)
        {
            AppendString(text, rule.MovementProfileId);
            AppendInvariant(text, (int)rule.From).Append(',');
            AppendInvariant(text, (int)rule.To).Append(',');
            AppendInvariant(text, rule.DirectExcludedKickIndex).Append(',');
            AppendInvariant(text, rule.OffsetX).Append(',');
            AppendInvariant(text, rule.OffsetY).Append('|');
        }
        return Sha256(text.ToString());
    }

    private static void AppendTerminal(
        StringBuilder text,
        NormalizedTerminalPose terminal)
    {
        AppendInvariant(text, (int)terminal.Rotation).Append(',');
        AppendInvariant(text, terminal.OriginX).Append(',');
        AppendInvariant(text, terminal.OriginY).Append('|');
        text.Append("witnesses:");
        AppendInvariant(text, terminal.FinalRotationWitnesses.Count).Append('|');
        foreach (var witness in terminal.FinalRotationWitnesses)
        {
            AppendInvariant(text, (int)witness.FromRotation).Append(',');
            AppendInvariant(text, witness.FromOriginX).Append(',');
            AppendInvariant(text, witness.FromOriginY).Append(',');
            AppendInvariant(text, (int)witness.ToRotation).Append(',');
            AppendInvariant(text, witness.ToOriginX).Append(',');
            AppendInvariant(text, witness.ToOriginY).Append(',');
            AppendInvariant(text, (int)witness.EdgeKind).Append(',');
            AppendString(text, witness.MovementProfileId);
            AppendInvariant(text, witness.OverallAttemptIndex).Append(',');
            AppendInvariant(text, witness.DirectExcludedIndex ?? -1).Append(',');
            AppendInvariant(text, witness.KickOffsetX).Append(',');
            AppendInvariant(text, witness.KickOffsetY).Append('|');
        }
    }

    internal static void AppendMask(StringBuilder text, SearchBitboard mask)
    {
        Span<ulong> words = stackalloc ulong[SearchBitboard.WordCount];
        mask.CopyWordsTo(words);
        foreach (var word in words)
            text.Append(word.ToString("X16", CultureInfo.InvariantCulture)).Append(',');
        text.Append('|');
    }

    private static void AppendString(StringBuilder text, string value)
    {
        AppendInvariant(text, value.Length).Append(':').Append(value).Append('|');
    }

    private static StringBuilder AppendInvariant(StringBuilder text, int value) =>
        text.Append(value.ToString(CultureInfo.InvariantCulture));

    private static StringBuilder AppendInvariant(StringBuilder text, ulong value) =>
        text.Append(value.ToString(CultureInfo.InvariantCulture));

    private static string Sha256(string value) =>
        Convert.ToHexString(
            SHA256.HashData(Encoding.UTF8.GetBytes(value))).ToLowerInvariant();
}
