namespace TetrioParity.Core.Domain;

public enum BoardSide
{
    Left,
    Right,
}

public sealed record SideParity(
    BoardSide Side,
    int Width,
    int SkyCount,
    int YellowCount,
    int Difference,
    int Residue,
    ParityType Type)
{
    public bool HasEvenWidth => Width % 2 == 0;
}

public sealed record ParityAnalysis(
    int AxisColumn,
    int AxisSurfaceHeight,
    int ReferenceRow,
    SideParity Left,
    SideParity Right)
{
    public int AxisColumnNumber => AxisColumn + 1;

    public SideParity EvenWidthSide => Left.HasEvenWidth ? Left : Right;

    public SideParity OddWidthSide => Left.HasEvenWidth ? Right : Left;

    public string StateName => $"{EvenWidthSide.Type.Symbol()}{OddWidthSide.Type.Symbol()}";
}
public sealed record ParityEvaluation(
    int AxisColumn,
    int AxisSurfaceHeight,
    int? ReferenceRow,
    ParityAnalysis? Parity)
{
    public int AxisColumnNumber => AxisColumn + 1;

    public int? ReferenceRowNumber => ReferenceRow is { } row ? row + 1 : null;
}