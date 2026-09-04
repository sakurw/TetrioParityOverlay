using System.Collections.ObjectModel;
using TetrioParity.Core.Analysis;
using TetrioParity.Core.Domain;

namespace TetrioParity.Core.ParityTracking;

/// <summary>Result of resolving the common hole below an event row.</summary>
public sealed record FixedWellValidationResult
{
    /// <summary>Creates an immutable well-validation result.</summary>
    public FixedWellValidationResult(
        TransitionScopeStatus scopeStatus,
        int? axisColumn,
        IReadOnlyList<int> candidateAxisColumns,
        string? diagnostic)
    {
        ScopeStatus = scopeStatus;
        AxisColumn = axisColumn;
        ArgumentNullException.ThrowIfNull(candidateAxisColumns);
        CandidateAxisColumns = new ReadOnlyCollection<int>(candidateAxisColumns.ToArray());
        Diagnostic = diagnostic;
    }

    /// <summary>Gets ExactAffine, Ambiguous, OutOfScope, or Invalid.</summary>
    public TransitionScopeStatus ScopeStatus { get; }
    /// <summary>Gets the unique common hole column only when exact.</summary>
    public int? AxisColumn { get; }
    /// <summary>Gets every column empty in every row below the reference.</summary>
    public IReadOnlyList<int> CandidateAxisColumns { get; }
    /// <summary>Gets a diagnostic for non-exact validation.</summary>
    public string? Diagnostic { get; }
}

/// <summary>Validates the fixed single-column well below an event row.</summary>
public interface IFixedWellValidator
{
    /// <summary>Finds the unique common hole for every row y &lt; referenceRow.</summary>
    FixedWellValidationResult Validate(
        BoardSnapshot board,
        int referenceRow,
        int? expectedAxisColumn = null);
}

/// <summary>
/// Strict version-one validator for a ten-wide, nine-filled fixed well.
/// It never breaks ties by depth or horizontal position.
/// </summary>
public sealed class FixedWellValidator : IFixedWellValidator
{
    /// <inheritdoc />
    public FixedWellValidationResult Validate(
        BoardSnapshot board,
        int referenceRow,
        int? expectedAxisColumn = null)
    {
        ArgumentNullException.ThrowIfNull(board);
        if (board.Width != BoardSnapshot.StandardWidth)
        {
            return Result(
                TransitionScopeStatus.OutOfScope,
                null,
                Array.Empty<int>(),
                $"Fixed-well transitions require width {BoardSnapshot.StandardWidth}; got {board.Width}.");
        }

        if (referenceRow < 0 || referenceRow >= board.Height)
        {
            return Result(
                TransitionScopeStatus.Invalid,
                null,
                Array.Empty<int>(),
                "The event reference row is outside the board.");
        }

        if (expectedAxisColumn is < 0 || expectedAxisColumn >= board.Width)
        {
            return Result(
                TransitionScopeStatus.Invalid,
                null,
                Array.Empty<int>(),
                "The expected fixed-well axis is outside the board.");
        }

        if (expectedAxisColumn is { } expectedAxis)
        {
            for (var y = 0; y < referenceRow; y++)
            {
                for (var x = 0; x < board.Width; x++)
                {
                    if (board.IsOccupied(x, y) == (x != expectedAxis))
                    {
                        continue;
                    }

                    return Result(
                        TransitionScopeStatus.OutOfScope,
                        null,
                        [expectedAxis],
                        $"Row {y} contradicts the expected hole at column {expectedAxis}.");
                }
            }

            return Result(
                TransitionScopeStatus.ExactAffine,
                expectedAxis,
                [expectedAxis],
                null);
        }

        var candidates = new List<int>();
        for (var x = 0; x < board.Width; x++)
        {
            var commonHole = true;
            for (var y = 0; y < referenceRow; y++)
            {
                if (board.IsOccupied(x, y))
                {
                    commonHole = false;
                    break;
                }
            }

            if (commonHole)
            {
                candidates.Add(x);
            }
        }

        if (candidates.Count == 0)
        {
            return Result(
                TransitionScopeStatus.OutOfScope,
                null,
                candidates,
                "Rows below the event do not share one hole column.");
        }

        if (candidates.Count > 1)
        {
            return Result(
                TransitionScopeStatus.Ambiguous,
                null,
                candidates,
                "Rows below the event have multiple common hole candidates.");
        }

        var axis = candidates[0];
        for (var y = 0; y < referenceRow; y++)
        {
            for (var x = 0; x < board.Width; x++)
            {
                var shouldBeOccupied = x != axis;
                if (board.IsOccupied(x, y) != shouldBeOccupied)
                {
                    return Result(
                        TransitionScopeStatus.OutOfScope,
                        null,
                        candidates,
                        $"Row {y} is not nine-filled with its only hole at column {axis}.");
                }
            }
        }

        return Result(TransitionScopeStatus.ExactAffine, axis, candidates, null);
    }

    private static FixedWellValidationResult Result(
        TransitionScopeStatus status,
        int? axis,
        IReadOnlyList<int> candidates,
        string? diagnostic) => new(status, axis, candidates, diagnostic);
}

/// <summary>Computes raw checkerboard weight contributed by placed cells.</summary>
public interface IPlacedCellParityCalculator
{
    /// <summary>Returns contribution ordered even-width side, odd-width side.</summary>
    PtVector Calculate(
        BoardSnapshot board,
        ParityFrame frame,
        IReadOnlyList<GridPoint> placedCells);
}

/// <summary>Uses the same physical outside-edge checkerboard as the analyzer.</summary>
public sealed class PlacedCellParityCalculator : IPlacedCellParityCalculator
{
    /// <inheritdoc />
    public PtVector Calculate(
        BoardSnapshot board,
        ParityFrame frame,
        IReadOnlyList<GridPoint> placedCells)
    {
        ArgumentNullException.ThrowIfNull(board);
        ArgumentNullException.ThrowIfNull(placedCells);
        ValidateFrame(board, frame);
        if (placedCells.Count != new HashSet<GridPoint>(placedCells).Count)
        {
            throw new ArgumentException("Placed cells must be unique.", nameof(placedCells));
        }

        var even = 0;
        var odd = 0;
        foreach (var cell in placedCells)
        {
            if (cell.X < 0 || cell.X >= board.Width ||
                cell.Y < 0 || cell.Y >= board.Height)
            {
                throw new ArgumentOutOfRangeException(
                    nameof(placedCells),
                    cell,
                    "Every placed cell must be inside the board.");
            }

            if (cell.X == frame.AxisColumn || cell.Y < frame.ReferenceRow)
            {
                continue;
            }

            var isLeft = cell.X < frame.AxisColumn;
            var sideWidth = isLeft
                ? frame.AxisColumn
                : board.Width - frame.AxisColumn - 1;
            var horizontalDistance = isLeft
                ? cell.X
                : board.Width - 1 - cell.X;
            var weight = ((horizontalDistance + cell.Y - frame.ReferenceRow) & 1) == 0
                ? 1
                : -1;

            if ((sideWidth & 1) == 0)
            {
                even = checked(even + weight);
            }
            else
            {
                odd = checked(odd + weight);
            }
        }

        return new PtVector(even, odd);
    }

    private static void ValidateFrame(BoardSnapshot board, ParityFrame frame)
    {
        if (frame.AxisColumn < 0 || frame.AxisColumn >= board.Width ||
            frame.ReferenceRow < 0 || frame.ReferenceRow >= board.Height)
        {
            throw new ArgumentOutOfRangeException(nameof(frame));
        }
    }
}

/// <summary>Builds the common parity operator from actual line-count parity.</summary>
public interface ILineClearParityOperator
{
    /// <summary>Builds the event transform from L and placed-cell contribution.</summary>
    PtTransform CreateTransform(int actualClearCount, PtVector placedPieceContribution);
}

/// <summary>
/// Applies identity for an even clear count and -p+(0,1) for an odd count.
/// No spin display kind participates in this calculation.
/// </summary>
public sealed class LineClearParityOperator : ILineClearParityOperator
{
    /// <inheritdoc />
    public PtTransform CreateTransform(
        int actualClearCount,
        PtVector placedPieceContribution)
    {
        if (actualClearCount < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(actualClearCount));
        }

        if ((actualClearCount & 1) == 0)
        {
            return new PtTransform(placedPieceContribution, V4Element.Identity);
        }

        return new PtTransform(
            new PtVector(
                checked(-placedPieceContribution.Even),
                checked(1 - placedPieceContribution.Odd)),
            V4Element.RowFlip);
    }
}

/// <summary>Result of recounting one post-board in a different frame.</summary>
public sealed record FrameRebaseResolution(
    TransitionScopeStatus ScopeStatus,
    ParityAnalysis? SourceParity,
    ParityAnalysis? TargetParity,
    PtTransform? RebaseTransform,
    string? Diagnostic);

/// <summary>Derives an affine frame change from direct recounts.</summary>
public interface IFrameRebaseResolver
{
    /// <summary>Resolves a rebase only when source and target use the same axis.</summary>
    FrameRebaseResolution Resolve(
        BoardSnapshot board,
        ParityFrame sourceFrame,
        ParityFrame targetFrame);
}

/// <summary>
/// Recounts both frames, uses reference-row parity for r, and derives z so the
/// raw affine action maps the source recount to the target recount exactly.
/// </summary>
public sealed class FrameRebaseResolver : IFrameRebaseResolver
{
    private readonly IFrameAwareParityAnalyzer _analyzer;

    /// <summary>Creates a resolver using the existing checkerboard analyzer.</summary>
    public FrameRebaseResolver(IFrameAwareParityAnalyzer? analyzer = null)
    {
        _analyzer = analyzer ?? new CheckerboardParityAnalyzer();
    }

    /// <inheritdoc />
    public FrameRebaseResolution Resolve(
        BoardSnapshot board,
        ParityFrame sourceFrame,
        ParityFrame targetFrame)
    {
        ArgumentNullException.ThrowIfNull(board);
        if (!IsValidFrame(board, sourceFrame) || !IsValidFrame(board, targetFrame))
        {
            return new(
                TransitionScopeStatus.Invalid,
                null,
                null,
                null,
                "A rebase frame lies outside the board.");
        }

        var source = _analyzer.Analyze(board, sourceFrame);
        var target = _analyzer.Analyze(board, targetFrame);
        if (sourceFrame.AxisColumn != targetFrame.AxisColumn)
        {
            return new(
                TransitionScopeStatus.OutOfScope,
                source,
                target,
                null,
                "Version one frame rebase requires the same axis column.");
        }

        var sourceRaw = ToRaw(source);
        var targetRaw = ToRaw(target);
        var rowFlip = (Math.Abs(targetFrame.ReferenceRow - sourceFrame.ReferenceRow) & 1) != 0;
        var linearSource = rowFlip
            ? new PtVector(checked(-sourceRaw.Even), checked(-sourceRaw.Odd))
            : sourceRaw;
        var transform = new PtTransform(
            new PtVector(
                checked(targetRaw.Even - linearSource.Even),
                checked(targetRaw.Odd - linearSource.Odd)),
            rowFlip ? V4Element.RowFlip : V4Element.Identity);

        if (PtAlgebra.Apply(transform, sourceRaw) != targetRaw)
        {
            return new(
                TransitionScopeStatus.Invalid,
                source,
                target,
                null,
                "Derived frame rebase failed its raw recount invariant.");
        }

        return new(TransitionScopeStatus.ExactAffine, source, target, transform, null);
    }

    private static bool IsValidFrame(BoardSnapshot board, ParityFrame frame) =>
        frame.AxisColumn >= 0 && frame.AxisColumn < board.Width &&
        frame.ReferenceRow >= 0 && frame.ReferenceRow < board.Height;

    internal static PtVector ToRaw(ParityAnalysis parity) => new(
        parity.EvenWidthSide.Difference,
        parity.OddWidthSide.Difference);
}
