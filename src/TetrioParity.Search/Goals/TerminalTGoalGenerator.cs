using System.Numerics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;

namespace TetrioParity.Search.Goals;

public interface ITerminalTGoalGenerator
{
    IEnumerable<TSpinGoal> GenerateForClearCount(
        SearchBoard board, PieceFlowPlan plan, MovementRuleProfile movementRules,
        SpinRuleProfile spinRules, int targetClearCount, CancellationToken cancellationToken) =>
        Generate(board, plan, movementRules, spinRules, cancellationToken)
            .Where(goal => goal.TargetClearRows.Count == targetClearCount);

    IEnumerable<TSpinGoal> Generate(
        SearchBoard board,
        PieceFlowPlan plan,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules);

    IEnumerable<TSpinGoal> Generate(
        SearchBoard board,
        PieceFlowPlan plan,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        foreach (var goal in Generate(board, plan, movementRules, spinRules))
        {
            cancellationToken.ThrowIfCancellationRequested();
            yield return goal;
        }
    }
}

/// <summary>Deterministic, goal-first enumeration of all in-scope terminal T geometries.</summary>
public sealed class TerminalTGoalGenerator : ITerminalTGoalGenerator
{
    private readonly IAutoConstructionEnvelopeBuilder _envelopeBuilder;
    private readonly IFixedWellLowerBandValidator _lowerBandValidator;
    private readonly IPieceSpecificLineFillLowerBound _lineFillLowerBound;
    private readonly int _lineFillLowerBoundMaxEntries;
    private readonly FinalRotationAlternativeCatalog _rotations = new();
    private long _rotationChecks, _rotationPrunes, _lineQueries, _linePrunes, _lineInconclusive;
    public long GoalCacheEstimatedBytes => _rotations.EstimatedMemoryBytes +
        ((_lineFillLowerBound as CachedPieceSpecificLineFillLowerBound)?.EstimatedMemoryBytes ?? 0);
    public SafePruningMetrics PruningMetrics => new(RotationChecks: _rotationChecks, RotationPrunes: _rotationPrunes,
        Inconclusive: _lineInconclusive, LineSignatureQueries: _lineQueries,
        LineSignatureCacheHits: (_lineFillLowerBound as CachedPieceSpecificLineFillLowerBound)?.Hits ?? 0,
        LineSignaturePrunes: _linePrunes);

    public TerminalTGoalGenerator(
        IAutoConstructionEnvelopeBuilder? envelopeBuilder = null,
        IFixedWellLowerBandValidator? lowerBandValidator = null,
        IPieceSpecificLineFillLowerBound? lineFillLowerBound = null,
        int lineFillLowerBoundMaxEntries =
            PieceSpecificLineFillLowerBound.DefaultMaxEntries)
    {
        if (lineFillLowerBoundMaxEntries <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(lineFillLowerBoundMaxEntries));
        }

        _envelopeBuilder = envelopeBuilder ?? new AutoConstructionEnvelopeBuilder();
        _lowerBandValidator = lowerBandValidator ?? new FixedWellLowerBandValidator();
        _lineFillLowerBound = lineFillLowerBound ?? new CachedPieceSpecificLineFillLowerBound();
        _lineFillLowerBoundMaxEntries = lineFillLowerBoundMaxEntries;
    }

    public IEnumerable<TSpinGoal> Generate(
        SearchBoard board,
        PieceFlowPlan plan,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules) =>
        Generate(board, plan, movementRules, spinRules, CancellationToken.None);

    public IEnumerable<TSpinGoal> Generate(
        SearchBoard board,
        PieceFlowPlan plan,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        CancellationToken cancellationToken)
        => GenerateSelected(board, plan, movementRules, spinRules, null, cancellationToken);

    public IEnumerable<TSpinGoal> GenerateForClearCount(
        SearchBoard board, PieceFlowPlan plan, MovementRuleProfile movementRules,
        SpinRuleProfile spinRules, int targetClearCount, CancellationToken cancellationToken)
    {
        if (targetClearCount is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(targetClearCount));
        return GenerateSelected(board, plan, movementRules, spinRules, targetClearCount, cancellationToken);
    }

    public IEnumerable<TSpinGoal?> GenerateProgressively(
        SearchBoard board, PieceFlowPlan plan, MovementRuleProfile movementRules,
        SpinRuleProfile spinRules, int targetClearCount, CancellationToken cancellationToken = default)
    {
        if (targetClearCount is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(targetClearCount));
        return GenerateSelectedSteps(board, plan, movementRules, spinRules, targetClearCount, cancellationToken);
    }

    private IEnumerable<TSpinGoal> GenerateSelected(
        SearchBoard board, PieceFlowPlan plan, MovementRuleProfile movementRules,
        SpinRuleProfile spinRules, int? targetClearCount, CancellationToken cancellationToken) =>
        GenerateSelectedSteps(board, plan, movementRules, spinRules, targetClearCount, cancellationToken).OfType<TSpinGoal>();

    private IEnumerable<TSpinGoal?> GenerateSelectedSteps(
        SearchBoard board, PieceFlowPlan plan, MovementRuleProfile movementRules,
        SpinRuleProfile spinRules, int? targetClearCount, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(movementRules);
        ArgumentNullException.ThrowIfNull(spinRules);
        if (plan.TerminalTurnIndex != plan.TotalPieceCount - 1 ||
            plan.Turns[^1].Piece != CellKind.T)
        {
            throw new ArgumentException("The piece-flow plan must end at its terminal T.", nameof(plan));
        }

        _ = movementRules.Id;
        var setupPieceCount = plan.TotalPieceCount - 1;
        if (setupPieceCount is < 0 or > 6)
        {
            throw new ArgumentOutOfRangeException(nameof(plan), "A goal supports zero through six setup pieces.");
        }

        var setupPieces = plan.Turns
            .Take(setupPieceCount)
            .Select(static turn => turn.Piece)
            .ToArray();
        var terminalTopExclusive = CalculateTerminalTopExclusive(board, setupPieceCount);
        cancellationToken.ThrowIfCancellationRequested();
        return GenerateCore(
            board,
            plan,
            movementRules,
            spinRules,
            setupPieceCount,
            setupPieces,
            terminalTopExclusive,
            targetClearCount,
            cancellationToken);
    }

    private IEnumerable<TSpinGoal?> GenerateCore(
        SearchBoard board,
        PieceFlowPlan plan,
        MovementRuleProfile movementRules,
        SpinRuleProfile spinRules,
        int setupPieceCount,
        IReadOnlyList<CellKind> setupPieces,
        int terminalTopExclusive,
        int? targetClearCount,
        CancellationToken cancellationToken)
    {
        var lowerBandByFillBottom =
            new FixedWellLowerBandResult?[SearchBitboard.Height];

        // Lazily visit TST, TSD, then singles; never materialize/sort all goals.
        for (var clearCount = targetClearCount ?? 3; clearCount >= (targetClearCount ?? 1); clearCount--)
        foreach (var rotation in PracticalRotationOrder.Values)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var local = TetrominoGeometry.GetLocalCells(CellKind.T, rotation);
            var minLocalX = local.Min(static cell => cell.X);
            var maxLocalX = local.Max(static cell => cell.X);
            var minLocalY = local.Min(static cell => cell.Y);
            var maxLocalY = local.Max(static cell => cell.Y);
            var maxOriginY = terminalTopExclusive - 1 - maxLocalY;

            for (var originY = -minLocalY; originY <= maxOriginY; originY++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                for (var originX = -minLocalX;
                     originX <= SearchBitboard.Width - 1 - maxLocalX;
                     originX++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    // A null step is a resumable scheduling boundary even when many
                    // terminal poses fail bounds before the next real goal is found.
                    yield return null;
                    var pose = TetrominoGeometry.CreatePose(
                        CellKind.T,
                        rotation,
                        originX,
                        originY,
                        EvidenceConfidence.GeometryDerived);
                    var terminalMask = ToMask(pose.Cells);
                    if (terminalMask.Intersects(board.Occupancy))
                    {
                        continue;
                    }

                    var rotationAlternatives = _rotations.Get(pose, movementRules);
                    _rotationChecks++;
                    if (rotationAlternatives.SurvivingBits(board.Occupancy, rotationAlternatives.AllBits).IsZero)
                    { _rotationPrunes++; continue; }

                    var distinctTRows = pose.Cells
                        .Select(static cell => cell.Y)
                        .Distinct()
                        .Order()
                        .ToArray();
                    var allCorners = GetInBoardCornerMask(pose);
                    var cornerRequirements = GetCornerRequirementMasks(pose, spinRules);
                    var subsetCount = 1 << distinctTRows.Length;
                    for (var subset = 1; subset < subsetCount; subset++)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        if (BitOperations.PopCount((uint)subset) != clearCount)
                        {
                            continue;
                        }

                        var targetRows = distinctTRows
                            .Where((_, index) => (subset & (1 << index)) != 0)
                            .ToArray();
                        var fillBottom = targetRows[0];
                        var cachedLowerBand = lowerBandByFillBottom[fillBottom];
                        if (cachedLowerBand is null)
                        {
                            cachedLowerBand = _lowerBandValidator.Validate(board, fillBottom);
                            lowerBandByFillBottom[fillBottom] = cachedLowerBand;
                        }

                        var lowerBand = cachedLowerBand.Value;
                        if (!lowerBand.IsValid)
                        {
                            continue;
                        }

                        var targetRowsMask = CreateFullRowsMask(targetRows);
                        var lineRequired = targetRowsMask & ~terminalMask;
                        int? minLineFillPieces = null;
                        var lineFillBoundCalculated = false;
                        foreach (var cornerRequirement in cornerRequirements)
                        {
                            cancellationToken.ThrowIfCancellationRequested();
                            var requiredOccupied = lineRequired | cornerRequirement;
                            if (requiredOccupied.Intersects(terminalMask))
                            {
                                continue;
                            }

                            var missingRequired = requiredOccupied & ~board.Occupancy;
                            if (missingRequired.OccupiedCount > 4 * setupPieceCount)
                            {
                                continue;
                            }

                            if (!lineFillBoundCalculated)
                            {
                                var lineFillBound = CalculateLineFillBound(
                                    board,
                                    lineRequired,
                                    terminalMask,
                                    setupPieces,
                                    cancellationToken);
                                _lineQueries++;
                                _linePrunes += lineFillBound.Status == PieceSpecificLineFillLowerBoundStatus.ProvenImpossible ? 1 : 0;
                                _lineInconclusive += lineFillBound.Status == PieceSpecificLineFillLowerBoundStatus.InconclusiveBudget ? 1 : 0;
                                minLineFillPieces = lineFillBound.Status switch
                                {
                                    PieceSpecificLineFillLowerBoundStatus.Exact =>
                                        lineFillBound.MinimumPieces ??
                                        throw new InvalidOperationException(
                                            "An exact line-fill bound must include its minimum."),
                                    PieceSpecificLineFillLowerBoundStatus.ProvenImpossible =>
                                        null,
                                    PieceSpecificLineFillLowerBoundStatus.InconclusiveBudget =>
                                        DivideRoundUp(
                                            (lineRequired & ~board.Occupancy).OccupiedCount,
                                            4),
                                    _ => throw new InvalidOperationException(
                                        $"Unsupported line-fill lower-bound status {lineFillBound.Status}."),
                                };
                                lineFillBoundCalculated = true;
                            }

                            if (minLineFillPieces is null ||
                                minLineFillPieces > setupPieceCount)
                            {
                                break;
                            }

                            var core = new TSpinGoalCore(
                                pose,
                                targetRows,
                                lineRequired,
                                requiredOccupied,
                                terminalMask,
                                cornerRequirement,
                                targetRowsMask | terminalMask | allCorners,
                                rotationAlternatives);
                            yield return new TSpinGoal(
                                core,
                                _envelopeBuilder.Build(board, core, setupPieceCount),
                                plan,
                                minLineFillPieces.Value,
                                lowerBand.AxisColumn);
                        }
                    }
                }
            }
        }

    }

    /// <summary>
    /// Safe exclusive upper bound for terminal T cells. Each setup tetromino
    /// can extend a construction dependency chain by at most four cells.
    /// </summary>
    public static int CalculateTerminalTopExclusive(
        SearchBoard board,
        int setupPieceCount)
    {
        if (setupPieceCount is < 0 or > 6)
        {
            throw new ArgumentOutOfRangeException(nameof(setupPieceCount));
        }

        var surfaceHeight = Enumerable.Range(0, SearchBitboard.Width)
            .Max(board.GetSurfaceHeight);
        return Math.Min(
            SearchBitboard.Height,
            surfaceHeight + (4 * setupPieceCount) + 3);
    }

    private static IReadOnlyList<SearchBitboard> GetCornerRequirementMasks(
        PlacementPoseEvidence pose,
        SpinRuleProfile spinRules)
    {
        var corners = new[]
        {
            new GameplayGridPoint(pose.Pivot.X - 1, pose.Pivot.Y + 1),
            new GameplayGridPoint(pose.Pivot.X + 1, pose.Pivot.Y + 1),
            new GameplayGridPoint(pose.Pivot.X - 1, pose.Pivot.Y - 1),
            new GameplayGridPoint(pose.Pivot.X + 1, pose.Pivot.Y - 1),
        };
        var inBoard = corners.Where(IsInBoard).ToArray();
        var outsideCount = corners.Length - inBoard.Length;
        var requiredInBoard = Math.Max(0, 3 - outsideCount);
        var masks = new HashSet<SearchBitboard>();
        var subsetCount = 1 << inBoard.Length;
        for (var subset = 0; subset < subsetCount; subset++)
        {
            if (BitOperations.PopCount((uint)subset) != requiredInBoard)
            {
                continue;
            }

            var mask = SearchBitboard.Empty;
            for (var index = 0; index < inBoard.Length; index++)
            {
                if ((subset & (1 << index)) != 0)
                {
                    mask = mask.WithCell(inBoard[index].X, inBoard[index].Y);
                }
            }

            masks.Add(mask);
        }

        if (spinRules.RecognitionRule == SpinRecognitionRule.ThreeCornerOrImmobile)
        {
            masks.Add(SearchBitboard.Empty);
        }

        return masks
            .OrderBy(static mask => mask.OccupiedCount)
            .ThenBy(static mask => mask.StableHash64)
            .ToArray();
    }

    private static SearchBitboard GetInBoardCornerMask(PlacementPoseEvidence pose)
    {
        var result = SearchBitboard.Empty;
        var offsets = new[] { (-1, 1), (1, 1), (-1, -1), (1, -1) };
        foreach (var (deltaX, deltaY) in offsets)
        {
            var point = new GameplayGridPoint(pose.Pivot.X + deltaX, pose.Pivot.Y + deltaY);
            if (IsInBoard(point))
            {
                result = result.WithCell(point.X, point.Y);
            }
        }

        return result;
    }

    private static SearchBitboard CreateFullRowsMask(IEnumerable<int> rows)
    {
        var result = SearchBitboard.Empty;
        foreach (var row in rows)
        {
            for (var x = 0; x < SearchBitboard.Width; x++)
            {
                result = result.WithCell(x, row);
            }
        }

        return result;
    }

    private static SearchBitboard ToMask(IEnumerable<GameplayGridPoint> cells)
    {
        var result = SearchBitboard.Empty;
        foreach (var cell in cells)
        {
            if (!IsInBoard(cell))
            {
                throw new ArgumentOutOfRangeException(nameof(cells), "Terminal T cells must be in board.");
            }

            result = result.WithCell(cell.X, cell.Y);
        }

        return result;
    }

    private static bool IsInBoard(GameplayGridPoint point) =>
        (uint)point.X < SearchBitboard.Width &&
        (uint)point.Y < SearchBitboard.Height;

    private static int DivideRoundUp(int value, int divisor) =>
        (value + divisor - 1) / divisor;

    private PieceSpecificLineFillLowerBoundResult CalculateLineFillBound(
        SearchBoard board,
        SearchBitboard lineRequired,
        SearchBitboard terminalMask,
        IReadOnlyList<CellKind> setupPieces,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (_lineFillLowerBound is IBoundedPieceSpecificLineFillLowerBound bounded)
        {
            return bounded.CalculateBounded(
                board,
                lineRequired,
                terminalMask,
                setupPieces,
                _lineFillLowerBoundMaxEntries,
                cancellationToken);
        }

        var minimum = _lineFillLowerBound.Calculate(
            board,
            lineRequired,
            terminalMask,
            setupPieces);
        cancellationToken.ThrowIfCancellationRequested();
        return minimum is { } value
            ? PieceSpecificLineFillLowerBoundResult.Exact(value, 0)
            : PieceSpecificLineFillLowerBoundResult.ProvenImpossible(0);
    }
}
