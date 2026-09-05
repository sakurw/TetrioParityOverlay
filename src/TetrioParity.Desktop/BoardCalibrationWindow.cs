using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using TetrioParity.Tetrio.Vision;
using TetrioParity.Vision.Pixels;

namespace TetrioParity.Desktop;

internal sealed class BoardCalibrationWindow : Window
{
    private readonly BitmapSource _image;
    private readonly Canvas _surface;
    private readonly TextBlock _status;
    private readonly Button _accept;
    private Point? _dragStart;
    public ManualBoardRegion? Selection { get; private set; }

    public BoardCalibrationWindow(BitmapSource image, PixelRect? initialBoard)
    {
        _image = image;
        Title = "盤面範囲を指定 — 10列 × 20段";
        Width = Math.Min(1240, SystemParameters.WorkArea.Width - 48);
        Height = Math.Min(850, SystemParameters.WorkArea.Height - 48);
        MinWidth = 640; MinHeight = 480;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        Background = new SolidColorBrush(Color.FromRgb(15, 20, 29));
        Foreground = Brushes.White;
        var root = new DockPanel { Margin = new Thickness(16) };
        var instructions = new TextBlock
        {
            Text = "盤面の内側を左上から右下へドラッグしてください。隠し段は含めず、最下段まで20段が入ることを確認します。\n" +
                   "枠は認識中の範囲を初期表示します。NEXTは指定した盤面の右隣から自動認識します。",
            FontSize = 15, TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 0, 0, 12),
        };
        DockPanel.SetDock(instructions, Dock.Top); root.Children.Add(instructions);
        var footer = new DockPanel { Margin = new Thickness(0, 12, 0, 0) };
        DockPanel.SetDock(footer, Dock.Bottom); root.Children.Add(footer);
        var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right };
        DockPanel.SetDock(buttons, Dock.Right); footer.Children.Add(buttons);
        _accept = new Button { Content = "この範囲で固定", IsDefault = true, IsEnabled = false, Margin = new Thickness(8, 0, 8, 0), Padding = new Thickness(14, 8, 14, 8) };
        _accept.Click += (_, _) => { if (Selection is not null) DialogResult = true; };
        buttons.Children.Add(_accept);
        buttons.Children.Add(new Button { Content = "キャンセル", IsCancel = true, Padding = new Thickness(14, 8, 14, 8) });
        _status = new TextBlock { FontSize = 14, TextWrapping = TextWrapping.Wrap, VerticalAlignment = VerticalAlignment.Center };
        footer.Children.Add(_status);
        _surface = new Canvas { Width = image.PixelWidth, Height = image.PixelHeight, Background = Brushes.Black, Cursor = Cursors.Cross, ClipToBounds = true };
        _surface.Children.Add(new Image { Source = image, Width = image.PixelWidth, Height = image.PixelHeight, Stretch = Stretch.Fill });
        root.Children.Add(new Viewbox { Stretch = Stretch.Uniform, Child = _surface });
        Content = root;
        _surface.MouseLeftButtonDown += (_, e) =>
        {
            _dragStart = Clamp(e.GetPosition(_surface));
            _surface.CaptureMouse();
            e.Handled = true;
        };
        _surface.MouseMove += (_, e) => { if (_dragStart is { } start) UpdateSelection(start, Clamp(e.GetPosition(_surface))); };
        _surface.MouseLeftButtonUp += (_, e) =>
        {
            if (_dragStart is { } start) UpdateSelection(start, Clamp(e.GetPosition(_surface)));
            _dragStart = null; _surface.ReleaseMouseCapture(); e.Handled = true;
        };
        if (initialBoard is { } board)
            UpdateSelection(new Point(board.X, board.Y), new Point(board.Right, board.Bottom));
        else _status.Text = "左上から右下へドラッグして範囲を選択";
    }

    private Point Clamp(Point point) => new(Math.Clamp(point.X, 0, _image.PixelWidth), Math.Clamp(point.Y, 0, _image.PixelHeight));

    internal static ManualBoardRegion FromImagePoints(int width, int height, Point first, Point second)
    {
        var left = (int)Math.Round(Math.Clamp(Math.Min(first.X, second.X), 0, width));
        var top = (int)Math.Round(Math.Clamp(Math.Min(first.Y, second.Y), 0, height));
        var right = (int)Math.Round(Math.Clamp(Math.Max(first.X, second.X), 0, width));
        var bottom = (int)Math.Round(Math.Clamp(Math.Max(first.Y, second.Y), 0, height));
        var region = new ManualBoardRegion(width, height, new PixelRect(left, top, right - left, bottom - top));
        region.Validate();
        return region;
    }

    private void UpdateSelection(Point first, Point second)
    {
        while (_surface.Children.Count > 1) _surface.Children.RemoveAt(_surface.Children.Count - 1);
        Selection = null; _accept.IsEnabled = false;
        var x = Math.Min(first.X, second.X); var y = Math.Min(first.Y, second.Y);
        var width = Math.Abs(first.X - second.X); var height = Math.Abs(first.Y - second.Y);
        var brush = Brushes.Turquoise;
        for (var column = 0; column <= 10; column++) AddLine(x + width * column / 10, y, x + width * column / 10, y + height);
        for (var row = 0; row <= 20; row++) AddLine(x, y + height * row / 20, x + width, y + height * row / 20);
        try
        {
            Selection = FromImagePoints(_image.PixelWidth, _image.PixelHeight, first, second);
            _status.Text = $"10×20 / X{Selection.Board.X} Y{Selection.Board.Y} / {Selection.Board.Width}×{Selection.Board.Height}px\n最下段と床が枠に入っていますか？";
            _accept.IsEnabled = true;
        }
        catch (ArgumentException exception) { _status.Text = exception.Message; }
        void AddLine(double x1, double y1, double x2, double y2) => _surface.Children.Add(new Line
        { X1 = x1, Y1 = y1, X2 = x2, Y2 = y2, Stroke = brush, StrokeThickness = 1.5, IsHitTestVisible = false });
    }
}
