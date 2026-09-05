using TetrioParity.Vision.Pixels;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Client-image pixel coordinates for exactly the visible 10 x 20 cells.</summary>
public sealed record ManualBoardRegion(int FrameWidth, int FrameHeight, PixelRect Board)
{
    public bool MatchesFrame(int width, int height) => width == FrameWidth && height == FrameHeight;

    public void Validate()
    {
        if (FrameWidth <= 0 || FrameHeight <= 0 || Board.X < 0 || Board.Y < 0 ||
            Board.Width < 40 || Board.Height < 80 ||
            (long)Board.X + Board.Width > FrameWidth || (long)Board.Y + Board.Height > FrameHeight ||
            Math.Abs(Board.Height / (2.0 * Board.Width) - 1) > 0.06)
            throw new ArgumentException("盤面は画像内の10列×20段を指定してください（高さは幅の約2倍）。");
    }

    public TetrioScreenLayout ToLayout()
    {
        Validate();
        return new(FrameWidth, FrameHeight, (Board.Width / 10f + Board.Height / 20f) / 2,
            Board, [], 1);
    }
}
