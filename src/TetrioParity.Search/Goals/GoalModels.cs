using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.PieceFlow;

namespace TetrioParity.Search.Goals;

public readonly record struct AutoConstructionEnvelope(
    int MinX,
    int MaxXExclusive,
    int MinY,
    int MaxYExclusive)
{
    public int Width => MaxXExclusive - MinX;

    public int Height => MaxYExclusive - MinY;

    public bool Contains(int x, int y) =>
        x >= MinX && x < MaxXExclusive &&
        y >= MinY && y < MaxYExclusive;
}

public sealed class TSpinGoalCore
{
    private readonly IReadOnlyList<int> _targetClearRows;

    public TSpinGoalCore(
        PlacementPoseEvidence terminalT,
        IEnumerable<int> targetClearRows,
        SearchBitboard lineRequiredMask,
        SearchBitboard requiredOccupied,
        SearchBitboard requiredEmpty,
        SearchBitboard cornerMask,
        SearchBitboard coreMask,
        FinalRotationAlternativeSet? finalRotationAlternatives = null)
    {
        TerminalT = terminalT ?? throw new ArgumentNullException(nameof(terminalT));
        ArgumentNullException.ThrowIfNull(targetClearRows);
        var rows = targetClearRows.Distinct().Order().ToArray();
        if (rows.Length is < 1 or > 3 || rows.Any(static row => row is < 0 or >= SearchBitboard.Height))
        {
            throw new ArgumentException("A goal requires one through three in-board clear rows.", nameof(targetClearRows));
        }

        _targetClearRows = Array.AsReadOnly(rows);
        LineRequiredMask = lineRequiredMask;
        RequiredOccupied = requiredOccupied;
        RequiredEmpty = requiredEmpty;
        CornerMask = cornerMask;
        CoreMask = coreMask;
        FinalRotationAlternatives = finalRotationAlternatives;
    }

    public PlacementPoseEvidence TerminalT { get; }

    public IReadOnlyList<int> TargetClearRows => _targetClearRows;

    public SearchBitboard LineRequiredMask { get; }

    public SearchBitboard RequiredOccupied { get; }

    public SearchBitboard RequiredEmpty { get; }

    public SearchBitboard CornerMask { get; }

    public SearchBitboard CoreMask { get; }

    /// <summary>Null is an uncomputed legacy/externally supplied scope, never proof of no alternatives.</summary>
    public FinalRotationAlternativeSet? FinalRotationAlternatives { get; }

    public int FillBottom => _targetClearRows[0];

    public int FillTopExclusive => _targetClearRows[^1] + 1;
}

public sealed class TSpinGoal
{
    public TSpinGoal(
        TSpinGoalCore core,
        AutoConstructionEnvelope envelope,
        PieceFlowPlan pieceFlowPlan,
        int minLineFillPieces,
        int? lowerBandAxisColumn)
    {
        Core = core ?? throw new ArgumentNullException(nameof(core));
        Envelope = envelope;
        PieceFlowPlan = pieceFlowPlan ?? throw new ArgumentNullException(nameof(pieceFlowPlan));
        if (minLineFillPieces < 0 || minLineFillPieces > SetupPieceCount)
        {
            throw new ArgumentOutOfRangeException(nameof(minLineFillPieces));
        }

        if (lowerBandAxisColumn is < 0 or >= SearchBitboard.Width)
        {
            throw new ArgumentOutOfRangeException(nameof(lowerBandAxisColumn));
        }

        MinLineFillPieces = minLineFillPieces;
        LowerBandAxisColumn = lowerBandAxisColumn;
        Geometry = new TSpinGoalGeometry(core, envelope, PieceMultiset.FromPlan(pieceFlowPlan),
            minLineFillPieces, lowerBandAxisColumn);
    }

    public TSpinGoalCore Core { get; }

    public TSpinGoalGeometry Geometry { get; }

    public PlacementPoseEvidence TerminalT => Core.TerminalT;

    public IReadOnlyList<int> TargetClearRows => Core.TargetClearRows;

    public SearchBitboard RequiredOccupied => Core.RequiredOccupied;

    public SearchBitboard RequiredEmpty => Core.RequiredEmpty;

    public SearchBitboard CornerMask => Core.CornerMask;

    public SearchBitboard CoreMask => Core.CoreMask;

    public AutoConstructionEnvelope Envelope { get; }

    public PieceFlowPlan PieceFlowPlan { get; }

    public int SetupPieceCount => PieceFlowPlan.TotalPieceCount - 1;

    public int MinLineFillPieces { get; }

    public int MaxRoofPieces => SetupPieceCount - MinLineFillPieces;

    public int? LowerBandAxisColumn { get; }
}
