using System.ComponentModel;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using Microsoft.Win32;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Models;
using TetrioParity.Search.Patterns;

namespace TetrioParity.Desktop;

/// <summary>Local pattern browsing and exact-verified manual authoring.</summary>
public sealed class PatternDatabaseWindow : Window
{
    public const string ExampleBoard = "......#...\n.....##..#\n######...#\n#######.##";
    public const string ExampleSteps = "T Reverse 6 0";
    private readonly DataGrid _patterns = new() { AutoGenerateColumns = false, IsReadOnly = true,
        SelectionMode = DataGridSelectionMode.Single, CanUserAddRows = false, RowHeaderWidth = 0,
        Background = Brushes.White, Foreground = Brushes.Black, MinHeight = 170 };
    private readonly Canvas _patternCanvas = new();
    private readonly ComboBox _filter = new() { ItemsSource = new[] { "すべて", "TST", "TSD", "TSS", "Mini" }, SelectedIndex = 0,
        Margin = new Thickness(0, 0, 0, 10) };
    private readonly Canvas _manualCanvas = new();
    private readonly TextBox _details = TextArea(true);
    private readonly TextBox _boardInput = TextArea(false);
    private readonly TextBox _stepsInput = TextArea(false);
    private readonly ComboBox _policy = new() { ItemsSource = Enum.GetValues<ConstructionPolicy>(), MinWidth = 185 };
    private readonly TextBlock _summary = Label("");
    private readonly TextBlock _status = Label("一覧からパターンを選択すると、照合形状と詳細を表示します。");
    private readonly TextBlock _previewStatus = Label("");
    private readonly Button _add = new() { Content = "確認済みパターンを追加", IsEnabled = false };
    private readonly Button _validate = new() { Content = "手順の成立を確認" };
    private readonly Button _cancel = new() { Content = "確認を中止", IsEnabled = false, Visibility = Visibility.Collapsed };
    private readonly StackPanel _toolbar = new() { Orientation = Orientation.Horizontal };
    private readonly TabControl _tabs = new() { Background = Brushes.Transparent, BorderThickness = new Thickness(0) };
    private readonly StackPanel _manualInputs = new();
    private readonly StackPanel _manualConfirmation = new();
    private PatternDatabase _database;
    private TSpinConstructionTemplate? _validatedTemplate;
    private CancellationTokenSource? _validationCancellation;
    private bool _closed;
    private bool _embedded;
    private bool _dirty;
    private string? _path;
    private int _manualRevision;
    private int _previewRows = 8;

    public event Action<string?>? DatabaseSelected;
    public PatternDatabase Database => _database;
    public string? DatabasePath => _path;
    public bool IsDirty => _dirty;

    public PatternDatabaseWindow(string? path = null)
    {
        NameScope.SetNameScope(this, new NameScope());
        Title = "Pattern DB — 一覧・手入力・保存";
        Width = 1120; Height = 810; MinWidth = 920; MinHeight = 650;
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        Background = new SolidColorBrush(Color.FromRgb(15, 20, 29));
        Foreground = Brushes.White;
        _database = PatternDatabaseEditor.Load(path);
        _path = path is null ? null : System.IO.Path.GetFullPath(path);
        _embedded = path is null;

        var root = new DockPanel { Margin = new Thickness(18) };
        var heading = new StackPanel();
        DockPanel.SetDock(heading, Dock.Top); root.Children.Add(heading);
        heading.Children.Add(Label("PATTERN DB", 24));
        heading.Children.Add(Label("形状を読む → 手入力で成立確認 → 追加して保存 → 探索に適用", 14));
        _toolbar.Margin = new Thickness(0, 12, 0, 8);
        _toolbar.Children.Add(ActionButton("DBを開く…", OpenDatabase));
        _toolbar.Children.Add(ActionButton("内蔵DBを開く", () => ReplaceDatabase(null, false)));
        _toolbar.Children.Add(ActionButton("空のDBを作成", () => ReplaceDatabase(null, true)));
        _toolbar.Children.Add(ActionButton("名前を付けて保存…", () => SaveDatabaseWithDialog()));
        _toolbar.Children.Add(ActionButton("JSONを出力…", ExportJson));
        _toolbar.Children.Add(ActionButton("このDBを探索に適用", ApplyDatabase));
        heading.Children.Add(new ScrollViewer { Content = _toolbar, HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
            VerticalScrollBarVisibility = ScrollBarVisibility.Disabled });
        _summary.Margin = new Thickness(0, 0, 0, 10); heading.Children.Add(_summary);
        var footer = new DockPanel { Margin = new Thickness(0, 10, 0, 0) };
        DockPanel.SetDock(footer, Dock.Bottom); root.Children.Add(footer);
        DockPanel.SetDock(_cancel, Dock.Right); footer.Children.Add(_cancel); footer.Children.Add(_status);
        _cancel.Click += (_, _) => _validationCancellation?.Cancel();
        root.Children.Add(_tabs);
        _tabs.Items.Add(new TabItem { Header = TabLabel("一覧・詳細"), Content = BuildBrowser() });
        _tabs.Items.Add(new TabItem { Header = TabLabel("手入力で追加"), Content = BuildManualEditor() });
        _tabs.Items.Add(new TabItem { Header = TabLabel("使い方"), Content = new ScrollViewer { Content = Label(HelpText, 14),
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Padding = new Thickness(16) } });
        Content = root;
        _filter.ItemTemplate = LightItemTemplate();
        _policy.ItemTemplate = LightItemTemplate();
        RegisterName("PatternGrid", _patterns);
        RegisterName("ManualBoardInput", _boardInput);
        RegisterName("ManualStepsInput", _stepsInput);
        RegisterName("ManualPolicy", _policy);
        RegisterName("ValidatePatternButton", _validate);
        RegisterName("AddPatternButton", _add);
        RegisterName("PatternStatus", _status);
        RegisterName("PatternTabs", _tabs);
        _patterns.SelectionChanged += (_, _) => RenderSelected();
        _boardInput.TextChanged += (_, _) => ManualChanged();
        _stepsInput.TextChanged += (_, _) => ManualChanged();
        _policy.SelectionChanged += (_, _) => ManualChanged();
        _manualCanvas.MouseLeftButtonDown += ToggleBoardCell;
        _validate.Click += async (_, _) => await ValidateManualAsync();
        _add.Click += (_, _) => AddValidatedPattern();
        LoadExample();
        RefreshPatterns();
    }

    private UIElement BuildBrowser()
    {
        var grid = TwoColumns();
        var left = new DockPanel { Margin = new Thickness(0, 0, 14, 0) };
        DockPanel.SetDock(_filter, Dock.Top); left.Children.Add(_filter);
        _filter.SelectionChanged += (_, _) =>
        {
            var selected = _filter.SelectedItem as string;
            _patterns.ItemsSource = Rows().Where(row => selected switch
            {
                "TST" => row.Pattern.ClearCount == 3, "TSD" => row.Pattern.ClearCount == 2,
                "TSS" => row.Pattern.ClearCount == 1 && row.Pattern.Classification == TSpinClassification.Full,
                "Mini" => row.Pattern.Classification == TSpinClassification.Mini, _ => true,
            }).ToArray();
            if (_patterns.Items.Count > 0) _patterns.SelectedIndex = 0;
        };
        AddColumn("ID", nameof(PatternRow.ShortId), 112);
        AddColumn("消去", nameof(PatternRow.Clear), 85);
        AddColumn("ミノ数", nameof(PatternRow.TotalPieces), 58);
        AddColumn("準備ミノ", nameof(PatternRow.Setup), 94);
        AddColumn("範囲", nameof(PatternRow.Policy), 145);
        left.Children.Add(_patterns); grid.Children.Add(left);
        var right = new DockPanel(); Grid.SetColumn(right, 1); grid.Children.Add(right);
        var picture = new StackPanel();
        picture.Children.Add(Label("照合形状（正規化後の局所座標）", 15));
        picture.Children.Add(new ScrollViewer { Content = _patternCanvas, Height = 265,
            HorizontalScrollBarVisibility = ScrollBarVisibility.Auto, VerticalScrollBarVisibility = ScrollBarVisibility.Auto });
        picture.Children.Add(Label("灰 #：既存セル条件   ×：空けるセル   色：追加ミノ\n無印：条件なし。照合用の局所形状です。配置番号は識別子です。", 12));
        DockPanel.SetDock(picture, Dock.Top); right.Children.Add(picture);
        _details.Margin = new Thickness(0, 8, 0, 0);
        right.Children.Add(_details);
        return grid;
    }

    private UIElement BuildManualEditor()
    {
        var grid = TwoColumns();
        var left = new DockPanel();
        grid.Children.Add(left);
        DockPanel.SetDock(_manualConfirmation, Dock.Bottom);
        left.Children.Add(_manualConfirmation);
        var inputScroll = new ScrollViewer { Content = _manualInputs, VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            Margin = new Thickness(0, 0, 14, 0) };
        left.Children.Add(inputScroll);
        _manualInputs.Children.Add(Label("1. 元の盤面を入力", 17));
        _manualInputs.Children.Add(Label("#＝既存ブロック、.＝空。各行10文字、上から下へ。末行が床 y=0。", 12));
        _boardInput.Height = 125; _boardInput.MaxLength = 1000; _manualInputs.Children.Add(_boardInput);
        _manualInputs.Children.Add(Label("2. 実際に置く順番を入力", 17));
        _manualInputs.Children.Add(Label("1行＝ミノ 回転 原点X 原点Y [park]。最後はT、合計1〜7ミノ。\n回転：Spawn / Right / Reverse / Left。座標はSRSの3×3または4×4枠の原点。", 12));
        _stepsInput.Height = 85; _stepsInput.MaxLength = 1200; _manualInputs.Children.Add(_stepsInput);
        var builder = new WrapPanel { Margin = new Thickness(0, 7, 0, 7) };
        var piece = new ComboBox { ItemsSource = new[] { "I", "J", "L", "O", "S", "T", "Z" }, SelectedIndex = 5, Width = 58 };
        var rotation = new ComboBox { ItemsSource = Enum.GetValues<RotationState>(), SelectedIndex = 0, Width = 100 };
        piece.ItemTemplate = LightItemTemplate(); rotation.ItemTemplate = LightItemTemplate();
        var x = new TextBox { Text = "3", Width = 42, ToolTip = "SRS原点 X（左端の列番号とは異なる場合があります）" };
        var y = new TextBox { Text = "0", Width = 42, ToolTip = "SRS原点 Y（床は0）" };
        var parking = new CheckBox { Content = "park", VerticalAlignment = VerticalAlignment.Center, Foreground = Brushes.White,
            Margin = new Thickness(5, 0, 5, 0) };
        foreach (var control in new UIElement[] { piece, rotation, x, y, parking }) builder.Children.Add(control);
        builder.Children.Add(ActionButton("手順に追記", () =>
        {
            var line = $"{piece.SelectedItem} {rotation.SelectedItem} {x.Text.Trim()} {y.Text.Trim()}" + (parking.IsChecked == true ? " park" : "");
            _stepsInput.Text = _stepsInput.Text.TrimEnd() + (_stepsInput.Text.Trim().Length == 0 ? "" : "\n") + line;
        }));
        _manualInputs.Children.Add(builder);
        _manualConfirmation.Margin = new Thickness(0, 8, 14, 0);
        _manualConfirmation.Children.Add(Label("3. 範囲を選び、成立を確認", 17));
        _policy.SelectedItem = ConstructionPolicy.StrictRelevant;
        _manualConfirmation.Children.Add(_policy);
        _manualConfirmation.Children.Add(Label("park付き配置数に応じてExactOneParking / HeuristicTwoParkingを選択。途中のライン消去・不正な移動・T-Spin不成立は追加できません。", 12));
        var actions = new WrapPanel { Margin = new Thickness(0, 10, 0, 6) };
        _validate.Margin = new Thickness(0, 0, 8, 5); _add.Margin = new Thickness(0, 0, 0, 5);
        actions.Children.Add(_validate); actions.Children.Add(_add); _manualConfirmation.Children.Add(actions);
        _manualInputs.Children.Add(ActionButton("成立するTSDの例を入力", LoadExample));
        var draftActions = new WrapPanel { Margin = new Thickness(0, 8, 0, 0) };
        draftActions.Children.Add(ActionButton("手入力JSONを開く…", OpenManualDraft));
        draftActions.Children.Add(ActionButton("入力をJSONに保存…", SaveManualDraft));
        _manualInputs.Children.Add(draftActions);
        _manualInputs.Children.Add(Label("入力JSONには元盤面と手順を保存します。後から開いて修正できます。", 12));

        var right = new DockPanel(); Grid.SetColumn(right, 1); grid.Children.Add(right);
        var previewHeading = new StackPanel();
        previewHeading.Children.Add(Label("入力プレビュー", 17));
        previewHeading.Children.Add(Label("盤面をクリックすると既存セルを塗る／消すことができます。\n色の配置は入力内容の図示で、成立確認の結果は下に表示します。", 12));
        DockPanel.SetDock(previewHeading, Dock.Top); right.Children.Add(previewHeading);
        DockPanel.SetDock(_previewStatus, Dock.Bottom); right.Children.Add(_previewStatus);
        right.Children.Add(new ScrollViewer { Content = _manualCanvas,
            HorizontalScrollBarVisibility = ScrollBarVisibility.Auto, VerticalScrollBarVisibility = ScrollBarVisibility.Auto });
        return grid;
    }

    private static Grid TwoColumns()
    {
        var result = new Grid { Margin = new Thickness(12) };
        result.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.12, GridUnitType.Star) });
        result.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        return result;
    }

    private void AddColumn(string title, string path, double width)
    {
        var textStyle = new Style(typeof(TextBlock));
        textStyle.Setters.Add(new Setter(TextBlock.ForegroundProperty, Brushes.Black));
        textStyle.Setters.Add(new Setter(TextBlock.MarginProperty, new Thickness(5, 3, 5, 3)));
        _patterns.Columns.Add(new DataGridTextColumn { Header = TabLabel(title), Binding = new Binding(path), Width = width, ElementStyle = textStyle });
    }

    private IEnumerable<PatternRow> Rows() => _database.Patterns
        .OrderByDescending(pattern => pattern.ClearCount).ThenBy(pattern => pattern.SetupPieces.Count)
        .Select(pattern => new PatternRow(pattern));

    private void RefreshPatterns()
    {
        _filter.SelectedIndex = 0;
        _patterns.ItemsSource = Rows().ToArray();
        if (_patterns.Items.Count > 0) _patterns.SelectedIndex = 0;
        else { _patternCanvas.Children.Clear(); _details.Clear(); }
        _summary.Text = $"{(_dirty ? "未保存の変更あり · " : "")}{_database.Patterns.Count}件 · " +
            (_embedded ? "内蔵DB（保存は別ファイルへ）" : _path ?? "新しいDB（未保存）");
    }

    private void RenderSelected()
    {
        if (_patterns.SelectedItem is not PatternRow row) return;
        var p = row.Pattern;
        DrawBoard(_patternCanvas, p.WindowHeight, (x, y) =>
        {
            if (p.Terminal.Mask.IsOccupied(x, y)) return ("T", PieceBrush(CellKind.T));
            var placement = p.Placements.FirstOrDefault(item => item.Mask.IsOccupied(x, y));
            if (placement is not null) return (placement.Piece.ToString(), PieceBrush(placement.Piece));
            if (p.RequiredExistingSupport.IsOccupied(x, y)) return ("#", Brushes.SlateGray);
            if (p.RequiredEmpty.IsOccupied(x, y)) return ("×", Brushes.Transparent);
            return ("", Brushes.Transparent);
        }, p.ActualClearRows, p.WindowWidth);
        var text = new StringBuilder();
        text.AppendLine($"PatternId: {p.PatternId}");
        text.AppendLine($"{row.Clear} · {row.TotalPieces}ミノ · {p.Policy}");
        text.AppendLine($"範囲: {p.WindowWidth}×{p.WindowHeight} · 元windowが床に接する: {p.SourceWindowTouchesFloor}");
        text.AppendLine($"消去行(y): {string.Join(", ", p.ActualClearRows)}");
        text.AppendLine($"終端: T {p.Terminal.Rotation} {p.Terminal.OriginX} {p.Terminal.OriginY}");
        foreach (var step in p.Placements)
            text.AppendLine($"配置ID {step.OccurrenceIndex}: {step.Piece} {step.Rotation} {step.OriginX} {step.OriginY}" + (step.IsParking ? " park" : ""));
        text.AppendLine($"最終回転の証拠: {p.Terminal.FinalRotationWitnesses.Count}件");
        foreach (var witness in p.Terminal.FinalRotationWitnesses)
            text.AppendLine($"  {witness.FromRotation}({witness.FromOriginX},{witness.FromOriginY}) → {witness.ToRotation}" +
                $" · {witness.EdgeKind} · kick({witness.KickOffsetX},{witness.KickOffsetY})");
        text.AppendLine($"規則: {p.Rules.MovementProfileId} / {p.Rules.SpinProfileId}");
        text.AppendLine("局所形状を現在盤面に照合し、実際のNEXT/HOLDで再検証します。");
        _details.Text = text.ToString();
    }

    private void LoadExample()
    {
        _boardInput.Text = ExampleBoard;
        _stepsInput.Text = ExampleSteps;
        _policy.SelectedItem = ConstructionPolicy.StrictRelevant;
    }

    private void ManualChanged()
    {
        _manualRevision++;
        _validatedTemplate = null; _add.IsEnabled = false;
        _previewStatus.Text = "入力を変更しました。「手順の成立を確認」を実行してください。";
        RenderManual();
    }

    private void RenderManual()
    {
        var lines = _boardInput.Text.Replace("\r", "").Trim('\n').Split('\n');
        if (lines.Length is < 1 or > 40 || lines.Any(line => line.Length != 10 || line.Any(c => c is not ('#' or '.'))))
        { _manualCanvas.Children.Clear(); return; }
        var additions = new Dictionary<(int X, int Y), CellKind>();
        try
        {
            foreach (var line in _stepsInput.Text.Split('\n', StringSplitOptions.RemoveEmptyEntries))
            {
                var fields = line.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
                if (fields.Length < 4 || !Enum.TryParse<CellKind>(fields[0], true, out var kind) || !TetrominoGeometry.IsTetromino(kind) ||
                    !Enum.TryParse<RotationState>(fields[1], true, out var rotation) || !Enum.IsDefined(rotation) ||
                    !int.TryParse(fields[2], out var x) || !int.TryParse(fields[3], out var y) ||
                    x is < -4 or > 10 || y is < -4 or > 40) continue;
                foreach (var cell in TetrominoGeometry.GetAbsoluteCells(kind, rotation, x, y))
                    if (cell.X is >= 0 and < 10 && cell.Y is >= 0 and < 40) additions[(cell.X, cell.Y)] = kind;
            }
        }
        catch (ArgumentException) { }
        _previewRows = Math.Clamp(Math.Max(8, Math.Max(lines.Length, additions.Keys.Select(c => c.Y + 2).DefaultIfEmpty(0).Max())), 1, 40);
        DrawBoard(_manualCanvas, _previewRows, (x, y) => additions.TryGetValue((x, y), out var kind)
            ? (kind.ToString(), PieceBrush(kind))
            : y < lines.Length && lines[lines.Length - 1 - y][x] == '#' ? ("#", Brushes.SlateGray) : ("", Brushes.Transparent), []);
    }

    private void ToggleBoardCell(object sender, MouseButtonEventArgs e)
    {
        if (_validationCancellation is not null) return;
        var point = e.GetPosition(_manualCanvas);
        var x = (int)Math.Floor((point.X - 28) / 25);
        var y = _previewRows - 1 - (int)Math.Floor((point.Y - 24) / 25);
        if (x is < 0 or >= 10 || y < 0 || y >= _previewRows) return;
        var lines = _boardInput.Text.Replace("\r", "").Trim('\n').Split('\n').Reverse().ToList();
        if (lines.Any(line => line.Length != 10 || line.Any(c => c is not ('#' or '.')))) return;
        while (lines.Count <= y) lines.Add("..........");
        var chars = lines[y].ToCharArray(); chars[x] = chars[x] == '#' ? '.' : '#'; lines[y] = new string(chars);
        _boardInput.Text = string.Join('\n', lines.AsEnumerable().Reverse());
    }

    public async Task ValidateManualAsync()
    {
        if (_validationCancellation is not null) return;
        var board = _boardInput.Text;
        var steps = _stepsInput.Text;
        var policy = (ConstructionPolicy)(_policy.SelectedItem ?? ConstructionPolicy.StrictRelevant);
        var revision = _manualRevision;
        using var cancellation = new CancellationTokenSource(TimeSpan.FromSeconds(15));
        _validationCancellation = cancellation;
        _validatedTemplate = null; _add.IsEnabled = false;
        _manualInputs.IsEnabled = false; _manualConfirmation.IsEnabled = false;
        _toolbar.IsEnabled = false; _cancel.IsEnabled = true; _cancel.Visibility = Visibility.Visible;
        _status.Text = "指定された順序・移動・最終回転を確認中…（上限15秒、中止できます）";
        try
        {
            var template = await Task.Run(() => PatternDatabaseEditor.CreateFromManual(board, steps, policy, cancellation.Token));
            if (_closed || revision != _manualRevision) return;
            _validatedTemplate = template; _add.IsEnabled = true;
            _previewStatus.Text = $"成立確認済み：{ClearName(template)} / {template.SetupPieces.Count + 1}ミノ。\n「確認済みパターンを追加」で一覧に加え、保存してください。";
            _status.Text = _previewStatus.Text;
        }
        catch (OperationCanceledException) { if (!_closed) _status.Text = "確認を中止しました（中止操作または15秒の上限）。まだDBには追加していません。"; }
        catch (Exception exception) when (IsExpected(exception))
        { if (!_closed) { _status.Text = "追加できません: " + exception.Message; _previewStatus.Text = _status.Text; } }
        finally
        {
            _validationCancellation = null;
            if (!_closed)
            {
                _manualInputs.IsEnabled = true; _manualConfirmation.IsEnabled = true;
                _toolbar.IsEnabled = true; _cancel.IsEnabled = false; _cancel.Visibility = Visibility.Collapsed;
            }
        }
    }

    public bool AddValidatedPattern()
    {
        if (_validatedTemplate is not { } pattern) return false;
        try
        {
            var before = _database.Patterns.Count;
            _database = PatternDatabaseEditor.AddTemplates(_database, [pattern]);
            if (_database.Patterns.Count == before)
            { _status.Text = "同じパターンがすでに登録されています（反転・平行移動の正規化を含む）。"; return false; }
            _dirty = true; _embedded = false;
            RefreshPatterns();
            _patterns.SelectedItem = _patterns.Items.Cast<PatternRow>().First(row => row.Pattern.PatternId == pattern.PatternId);
            _tabs.SelectedIndex = 0;
            _status.Text = "パターンを追加しました。「名前を付けて保存」でDBを保存してください。";
            return true;
        }
        catch (Exception exception) when (IsExpected(exception)) { _status.Text = exception.Message; return false; }
    }

    private void OpenDatabase()
    {
        if (!ConfirmDiscard()) return;
        var dialog = new OpenFileDialog { Title = "Pattern DBを開く", Filter = "Pattern DB (*.tspdb)|*.tspdb", CheckFileExists = true };
        if (dialog.ShowDialog(this) == true) ReplaceDatabase(dialog.FileName, false, true);
    }

    private void ReplaceDatabase(string? path, bool empty, bool discardConfirmed = false)
    {
        if (!discardConfirmed && !ConfirmDiscard()) return;
        try
        {
            var loaded = empty ? PatternDatabaseEditor.CreateEmpty() : PatternDatabaseEditor.Load(path);
            _database = loaded; _path = path; _embedded = path is null && !empty; _dirty = empty;
            _validatedTemplate = null; _add.IsEnabled = false;
            RefreshPatterns();
            _status.Text = empty ? "空のDBを作成しました。「手入力で追加」から始めてください。" : "DBを読み込みました。";
        }
        catch (Exception exception) when (IsExpected(exception)) { _status.Text = "読込できません: " + exception.Message; }
    }

    public void SaveToPath(string path, bool overwrite = false)
    {
        if (!string.Equals(System.IO.Path.GetExtension(path), ".tspdb", StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("DBは拡張子 .tspdb で保存してください。");
        PatternDatabaseEditor.Save(_database, path, overwrite);
        _path = System.IO.Path.GetFullPath(path); _dirty = false; _embedded = false;
        RefreshPatterns();
        _status.Text = "保存しました: " + _path;
    }

    private bool SaveDatabaseWithDialog()
    {
        var dialog = new SaveFileDialog { Title = "Pattern DBを保存", Filter = "Pattern DB (*.tspdb)|*.tspdb",
            DefaultExt = ".tspdb", AddExtension = true, FileName = _path is null ? "user-patterns.tspdb" : System.IO.Path.GetFileName(_path),
            OverwritePrompt = true };
        if (dialog.ShowDialog(this) != true) return false;
        try { SaveToPath(dialog.FileName, overwrite: true); return true; }
        catch (Exception exception) when (IsExpected(exception)) { _status.Text = "保存できません: " + exception.Message; return false; }
    }

    private void ExportJson()
    {
        var dialog = new SaveFileDialog { Title = "閲覧用JSONを出力", Filter = "JSON (*.json)|*.json",
            DefaultExt = ".json", AddExtension = true, FileName = "pattern-db-contents.json", OverwritePrompt = true };
        if (dialog.ShowDialog(this) != true) return;
        try
        {
            if (!string.Equals(System.IO.Path.GetExtension(dialog.FileName), ".json", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(System.IO.Path.GetFullPath(dialog.FileName), _path, StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException("閲覧用JSONはDBと別の .json ファイルへ出力してください。");
            File.WriteAllText(dialog.FileName, PatternDatabaseEditor.ExportJson(_database), new UTF8Encoding(false));
            _status.Text = "閲覧用JSONを出力しました。手動追加は「手入力で追加」タブを使います。";
        }
        catch (Exception exception) when (IsExpected(exception)) { _status.Text = "出力できません: " + exception.Message; }
    }

    private void ApplyDatabase()
    {
        if ((_dirty || (!_embedded && _path is null)) && !SaveDatabaseWithDialog()) return;
        DatabaseSelected?.Invoke(_embedded ? null : _path);
        _status.Text = "このDBを探索に適用しました（Pattern DB ON）。次回起動時は内蔵DBに戻ります。";
    }

    public string ExportManualInputJson() => JsonSerializer.Serialize(new ManualDraft(
        _boardInput.Text.Replace("\r", "").Trim('\n').Split('\n'),
        _stepsInput.Text.Replace("\r", "").Trim('\n').Split('\n'),
        _policy.SelectedItem?.ToString() ?? nameof(ConstructionPolicy.StrictRelevant)),
        new JsonSerializerOptions { WriteIndented = true });

    public void LoadManualInput(string path)
    {
        if (new FileInfo(path).Length > 64 * 1024) throw new ArgumentException("手入力JSONは64 KiB以下にしてください。");
        var draft = JsonSerializer.Deserialize<ManualDraft>(File.ReadAllText(path), new JsonSerializerOptions
        { PropertyNameCaseInsensitive = true, UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow })
            ?? throw new ArgumentException("手入力JSONを読み取れません。");
        if (draft.BoardTopDown is null || draft.Steps is null ||
            !Enum.TryParse<ConstructionPolicy>(draft.Policy ?? "StrictRelevant", true, out var policy) || !Enum.IsDefined(policy))
            throw new ArgumentException("BoardTopDown、Steps、Policyを確認してください。閲覧用JSONは手入力形式と異なります。");
        var board = string.Join('\n', draft.BoardTopDown);
        var steps = string.Join('\n', draft.Steps);
        if (board.Length > _boardInput.MaxLength || steps.Length > _stepsInput.MaxLength)
            throw new ArgumentException("入力が長すぎます。盤面40行、手順7行までを目安にしてください。");
        _boardInput.Text = board; _stepsInput.Text = steps; _policy.SelectedItem = policy;
        _tabs.SelectedIndex = 1;
    }

    private void OpenManualDraft()
    {
        var dialog = new OpenFileDialog { Title = "手入力JSONを開く", Filter = "JSON (*.json)|*.json", CheckFileExists = true };
        if (dialog.ShowDialog(this) != true) return;
        try { LoadManualInput(dialog.FileName); _status.Text = "元盤面と手順を読み込みました。成立確認後に追加できます。"; }
        catch (Exception exception) when (IsExpected(exception)) { _status.Text = "入力を読めません: " + exception.Message; }
    }

    private void SaveManualDraft()
    {
        var dialog = new SaveFileDialog { Title = "元盤面と手順を保存", Filter = "JSON (*.json)|*.json",
            DefaultExt = ".json", AddExtension = true, FileName = "manual-pattern.json", OverwritePrompt = true };
        if (dialog.ShowDialog(this) != true) return;
        try
        {
            if (!System.IO.Path.GetExtension(dialog.FileName).Equals(".json", StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException("手入力データは .json に保存してください。");
            File.WriteAllText(dialog.FileName, ExportManualInputJson(), new UTF8Encoding(false));
            _status.Text = "元盤面・手順を保存しました。DBへの追加・保存は別の操作です。";
        }
        catch (Exception exception) when (IsExpected(exception)) { _status.Text = "入力を保存できません: " + exception.Message; }
    }

    private sealed record ManualDraft(string[]? BoardTopDown, string[]? Steps, string? Policy);

    private bool ConfirmDiscard()
    {
        if (!_dirty) return true;
        var answer = MessageBox.Show(this, "DBに未保存の変更があります。保存しますか？", "Pattern DB",
            MessageBoxButton.YesNoCancel, MessageBoxImage.Question);
        return answer == MessageBoxResult.No || answer == MessageBoxResult.Yes && SaveDatabaseWithDialog();
    }

    protected override void OnClosing(CancelEventArgs e)
    {
        if (!ConfirmDiscard()) { e.Cancel = true; return; }
        _validationCancellation?.Cancel(); _closed = true;
        base.OnClosing(e);
    }

    private static bool IsExpected(Exception exception) => exception is ArgumentException or InvalidOperationException or
        IOException or UnauthorizedAccessException or NotSupportedException or JsonException or System.Security.Cryptography.CryptographicException;

    private static Button ActionButton(string content, Action action)
    {
        var button = new Button { Content = content, Margin = new Thickness(0, 0, 7, 0), Padding = new Thickness(10, 8, 10, 8) };
        button.Click += (_, _) => action();
        return button;
    }

    private static TextBlock Label(string text, double size = 13) => new() { Text = text, FontSize = size,
        TextWrapping = TextWrapping.Wrap, Margin = new Thickness(0, 4, 0, 7), Foreground = Brushes.White };

    private static TextBlock TabLabel(string text) => new() { Text = text, Foreground = Brushes.Black,
        FontSize = 13, Margin = new Thickness(5, 3, 5, 3) };

    private static DataTemplate LightItemTemplate()
    {
        var factory = new FrameworkElementFactory(typeof(TextBlock));
        factory.SetBinding(TextBlock.TextProperty, new Binding());
        factory.SetValue(TextBlock.ForegroundProperty, Brushes.Black);
        return new DataTemplate { VisualTree = factory };
    }

    private static TextBox TextArea(bool readOnly) => new() { IsReadOnly = readOnly, AcceptsReturn = true, AcceptsTab = false,
        VerticalScrollBarVisibility = ScrollBarVisibility.Auto, HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
        FontFamily = new FontFamily("Consolas"), FontSize = 13, HorizontalContentAlignment = HorizontalAlignment.Left,
        TextAlignment = TextAlignment.Left, Padding = new Thickness(8) };

    private static string ClearName(TSpinConstructionTemplate pattern) => pattern.Classification == TSpinClassification.Mini
        ? pattern.ClearCount == 1 ? "Mini" : $"Mini-{pattern.ClearCount}"
        : pattern.ClearCount switch { 3 => "TST", 2 => "TSD", _ => "TSS" };

    private sealed record PatternRow(TSpinConstructionTemplate Pattern)
    {
        public string ShortId => Pattern.PatternId[..12];
        public string Clear => ClearName(Pattern);
        public int TotalPieces => Pattern.SetupPieces.Count + 1;
        public string Setup => string.Concat(Pattern.Placements.Select(p => p.Piece.ToString()));
        public string Policy => Pattern.Policy.ToString();
    }

    private static Brush PieceBrush(CellKind piece) => new SolidColorBrush(piece switch
    {
        CellKind.I => Color.FromRgb(45, 200, 225), CellKind.J => Color.FromRgb(58, 96, 218),
        CellKind.L => Color.FromRgb(236, 145, 40), CellKind.O => Color.FromRgb(222, 192, 42),
        CellKind.S => Color.FromRgb(64, 169, 100), CellKind.T => Color.FromRgb(171, 88, 219),
        CellKind.Z => Color.FromRgb(218, 68, 94), _ => Colors.SlateGray,
    });

    private static void DrawBoard(Canvas canvas, int height, Func<int, int, (string Text, Brush Fill)> cell,
        IReadOnlyList<int> clearRows, int width = 10)
    {
        height = Math.Clamp(height, 1, 40);
        canvas.Children.Clear(); canvas.Width = 40 + width * 25; canvas.Height = 28 + height * 25;
        for (var x = 0; x < width; x++) PutText(x.ToString(), 28 + x * 25 + 7, 2);
        for (var y = 0; y < height; y++)
        {
            var top = 24 + (height - 1 - y) * 25;
            PutText(y.ToString(), 2, top + 3);
            for (var x = 0; x < width; x++)
            {
                var value = cell(x, y);
                var square = new Rectangle { Width = 24, Height = 24, Fill = value.Fill,
                    Stroke = clearRows.Contains(y) ? Brushes.Gold : Brushes.DimGray, StrokeThickness = clearRows.Contains(y) ? 1.5 : 0.5 };
                Canvas.SetLeft(square, 28 + x * 25); Canvas.SetTop(square, top); canvas.Children.Add(square);
                if (value.Text.Length != 0) PutText(value.Text, 35 + x * 25, top + 3);
            }
        }
        void PutText(string text, double x, double y)
        {
            var label = new TextBlock { Text = text, Foreground = Brushes.White, FontFamily = new FontFamily("Consolas"),
                FontSize = 13, IsHitTestVisible = false };
            Canvas.SetLeft(label, x); Canvas.SetTop(label, y); canvas.Children.Add(label);
        }
    }

    public const string HelpText =
        "一覧を読む\n" +
        "「DBを開く」で.tspdbを選ぶか、「内蔵DBを開く」を押します。内蔵DBは従来の参照113形を保持し、2～7ミノTSD/TSTのproduction 1,413形を加えた計1,526形です。productionは明示した有限入力だけで完全であり、任意盤面の探索完了を意味しません。2個parkingのprovisional DBは別packです。行を選択すると右に照合形状、終端T、配置情報、回転の証拠が表示されます。JSONを出力すると全件の詳細をテキストで読めます。\n\n" +
        "手入力で追加する\n" +
        "①「空のDBを作成」→「手入力で追加」タブを開き、「成立するTSDの例を入力」を押すと一通り試せます。内蔵DBには同じTSD例があるため、そのまま追加すると重複になります。\n" +
        "② 元の盤面を # と . で入力します。各行10文字、上から下へ並べ、末行を床(y=0)にします。図をクリックして塗る／消すこともできます。\n" +
        "③ ミノを置く順番を1行ずつ入力します。形式は「ミノ 回転 原点X 原点Y」。例は T Reverse 6 0。最後はT、終端Tを含めて7個までです。\n" +
        "④ 回転はSpawn=初期向き、Right=右90度、Reverse=180度、Left=左90度。座標はSRS枠の原点で、左下の占有セルとは一致しない場合があります。配置図を確認してください。\n" +
        "⑤ 待避する配置には末尾にparkを付け、構築ポリシーをExactOneParking（最大1個）またはHeuristicTwoParking（最大2個）にします。通常はStrictRelevantです。待避ミノも実際にロックする配置です。\n" +
        "⑥「手順の成立を確認」を押します。実際の移動、途中消去なし、最後の回転によるT-Spinを確認します。確認済み表示後に「確認済みパターンを追加」を押します。反転・平行移動で同じパターンは重複登録されません。\n\n" +
        "入力を残して修正する\n" +
        "「入力をJSONに保存」で元盤面と指定順序を保存し、「手入力JSONを開く」で再編集できます。一覧の「JSONを出力」は照合テンプレートの閲覧用で、入力形式とは別です。\n\n" +
        "保存して探索で使う\n" +
        "「名前を付けて保存」で自分の.tspdbを保存し、「このDBを探索に適用」を押します。メイン画面のPattern DBがONになります。保存ファイルは再度開けますが、選択設定は今回の起動中のみ有効です。\n\n" +
        "確認できないとき\n" +
        "全行10文字か、X/Yと回転が図と合うか、ミノが落下・移動して到達できるかを確認してください。途中でラインが消える手順、T-Spinにならない終端、strict構築で不要と判定される配置は登録できません。parkingはpark指定を付けます。15秒で中止した場合は手数を減らして確認してください。\n\n" +
        "収録と探索範囲\n" +
        "手入力では指定した順番の1手順を検証します。移動はTetrio SRS+、spinはAll Mini+です。表示図は正規化した照合条件なので、元盤面の全セルや実際のNEXT/HOLDを保存したものではありません。実行時にも現在盤面とNEXT/HOLDで再検証します。編集済みDBは、全パターンを網羅した証明にはなりません。";
}
