using System.Diagnostics;
using System.IO;
using System.Windows;

namespace TetrioParity.Desktop;

public partial class MainWindow
{
    private void PatternDatabaseManageButton_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var manager = new PatternDatabaseWindow(_patternDatabasePath) { Owner = this };
            manager.DatabaseSelected += ApplyPatternDatabase;
            manager.ShowDialog();
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            MessageBox.Show(this, "DBを開けません: " + exception.Message + "\n内蔵DBへ戻す場合は「内蔵DBを使う」を押してください。",
                "Pattern DB", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void UseEmbeddedPatternDatabase_Click(object sender, RoutedEventArgs e) => ApplyPatternDatabase(null);

    private void ApplyPatternDatabase(string? path)
    {
        _patternDatabasePath = path;
        _updatingSearchSettings = true;
        try { _enablePatternDatabase = true; EnablePatternDatabaseCheckBox.IsChecked = true; }
        finally { _updatingSearchSettings = false; }
        // Reapplying the same file must reload its new contents, even when the path/options are equal.
        _liveController.Search.InvalidateDecisionAnalysis("Pattern DBの選択・内容を更新しました。", Stopwatch.GetTimestamp());
        RefreshEffectiveSearchSettingsText();
        RestartDecisionSearchForSettings();
    }
}
