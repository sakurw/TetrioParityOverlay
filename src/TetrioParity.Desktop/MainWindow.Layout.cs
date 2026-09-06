using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Tracking;
using RotationState = TetrioParity.Core.Gameplay.RotationState;

namespace TetrioParity.Desktop;

public partial class MainWindow
{
    // Only unanimous NEXT/HOLD/input facts are shown. Optional active-piece
    // geometry and NEXT[0] are never used to guess CURRENT.
    private void RenderPieceFlow()
    {
        var history = _liveRuntime.PieceFlowHistory?.Snapshot;
        var display = PieceFlowDisplay.From(history);
        CurrentPieceText.Text = display.Current?.ToString() ?? "未確定";
        HoldPieceText.Text = display.HoldUnknown ? "未確定" : display.Held?.ToString() ?? "空";
        HoldAvailabilityText.Text = display.HoldAvailable is { } available ? available ? "使用可" : "使用済" : "—";
        CurrentPieceTile.BorderBrush = PieceOutline(display.Current);
        HoldPieceTile.BorderBrush = PieceOutline(display.HoldUnknown ? null : display.Held);
        CurrentPieceTile.ToolTip = display.Current is null
            ? "CURRENT はまだ履歴から確定できません。NEXTの先頭をCURRENTとはみなしません。"
            : "NEXT・HOLD・操作履歴から確定した CURRENT";
        HoldPieceTile.ToolTip = display.HoldUnknown ? "HOLD の中身は未取得です。空とは限りません。"
            : display.Held is null ? "HOLD が空であることを画像で確認済みです。" : "画像と時刻順の履歴から確定した HOLD";
        DrawPiece(CurrentPiecePreview, display.Current);
        DrawPiece(HoldPiecePreview, display.HoldUnknown ? null : display.Held);
        PieceFlowStatusText.Text = history?.UnresolvedHoldTransactions.Count > 0
            ? "HOLD確認待ち · 入力意図を画像・確定ロックと照合中"
            : history?.AwaitingNext == true
            ? "NEXT・確定ロック待ち · 入力だけではCURRENTを進めません"
            : history is not null
                ? display.Current is null || display.HoldUnknown || display.HoldAvailable is null
                    ? "CURRENT / HOLD：未確定の項目は履歴待ち"
                    : "CURRENT / HOLD：画像・確定履歴から確認済み"
                : "デモ盤面 · CURRENT / HOLD は未確定";
        PieceFlowStatusText.ToolTip = history is null ? PieceFlowStatusText.Text :
            $"{PieceFlowStatusText.Text}\nEpoch {history.GameEpoch} / Turn {history.TurnId} / {history.EpochPhase}" +
            $"\n仮説 {history.HypothesisCount} / 確定度 {history.Certainty}" +
            $"\n画像時刻 NEXT={history.Freshness.NextAtTicks} HOLD={history.Freshness.HoldAtTicks} LOCK={history.Freshness.LockAtTicks}";

        NextQueuePanel.Children.Clear();
        var queue = history?.Next ?? _liveRuntime.Snapshot?.NextQueue ?? Array.Empty<CellKind>();
        NextQueuePanel.Columns = Math.Max(1, queue.Count);
        if (queue.Count == 0)
        {
            NextQueuePanel.Children.Add(new TextBlock { Text = "未取得", Height = 42,
                VerticalAlignment = VerticalAlignment.Center, Foreground = Brushes.SlateGray });
            return;
        }
        for (var index = 0; index < queue.Count; index++)
        {
            var piece = queue[index];
            var color = PieceOutline(piece);
            var shape = new Canvas { Width = 48, Height = 27 };
            DrawPiece(shape, piece);
            var content = new StackPanel { Margin = new Thickness(3, 2, 3, 2) };
            content.Children.Add(new TextBlock { Text = $"{index + 1} · {piece}", FontSize = 10,
                HorizontalAlignment = HorizontalAlignment.Center, Foreground = color });
            content.Children.Add(new Viewbox { Child = shape, Height = 23, Stretch = Stretch.Uniform });
            NextQueuePanel.Children.Add(new Border { Child = content,
                Background = new SolidColorBrush(Color.FromRgb(10, 13, 20)),
                BorderBrush = index == 0 ? color : new SolidColorBrush(Color.FromRgb(38, 46, 63)),
                BorderThickness = new Thickness(1), CornerRadius = new CornerRadius(6),
                Margin = new Thickness(0, 0, index == queue.Count - 1 ? 0 : 4, 0),
                ToolTip = $"NEXT {index + 1}: {piece} / 認識信頼度 {NextConfidenceText.Text}" });
        }
    }

    private static Brush PieceOutline(CellKind? piece) => piece is { } kind && PieceColors.TryGetValue(kind, out var color)
        ? new SolidColorBrush(color) : new SolidColorBrush(Color.FromRgb(93, 108, 128));

    private static void DrawPiece(Canvas canvas, CellKind? piece)
    {
        canvas.Children.Clear();
        if (piece is not { } kind || !TetrominoGeometry.IsTetromino(kind)) return;
        var cells = TetrominoGeometry.GetLocalCells(kind, RotationState.Spawn);
        var minX = cells.Min(cell => cell.X); var maxX = cells.Max(cell => cell.X);
        var minY = cells.Min(cell => cell.Y); var maxY = cells.Max(cell => cell.Y);
        const double size = 10;
        var left = (canvas.Width - (maxX - minX + 1) * size) / 2;
        var top = (canvas.Height - (maxY - minY + 1) * size) / 2;
        foreach (var cell in cells)
        {
            var square = new Border { Width = size - 1, Height = size - 1,
                Background = PieceOutline(kind), CornerRadius = new CornerRadius(1) };
            Canvas.SetLeft(square, left + (cell.X - minX) * size);
            Canvas.SetTop(square, top + (maxY - cell.Y) * size);
            canvas.Children.Add(square);
        }
    }
}

internal sealed record PieceFlowDisplay(CellKind? Current, CellKind? Held, bool HoldUnknown, bool? HoldAvailable)
{
    internal static PieceFlowDisplay From(CausalPieceFlowSnapshot? history) =>
        history is not null
            ? new(history.Current, history.Held, history.HoldUnknown,
                history.HoldAvailabilityKnown ? history.HoldAvailable : null)
            : new(null, null, true, null);
}
