using TetrioParity.Vision.Pixels;

namespace TetrioParity.Tetrio.Vision;

public sealed record TetrioScreenLayout(
    int FrameWidth,
    int FrameHeight,
    float CellSize,
    PixelRect Board,
    IReadOnlyList<PixelRect> NextSlots,
    float Confidence,
    PixelRect? HoldSlot = null)
{
    public const int BoardColumns = 10;
    public const int VisibleBoardRows = 20;

    public bool MatchesFrame(int width, int height) =>
        width == FrameWidth && height == FrameHeight;
}
