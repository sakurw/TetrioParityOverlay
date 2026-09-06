using TetrioParity.Core.Domain;
using TetrioParity.Tracking;
using TetrioParity.Tracking.PieceFlow;

namespace TetrioParity.Desktop;

/// <summary>Detached, bounded text only. UI reads facts; it never resolves a HOLD transaction.</summary>
internal sealed record PieceFlowDiagnosticsPresentation(
    string StatusText, string CurrentToolTip, string HoldToolTip, string StatusToolTip)
{
    private const int MaximumTransactions = 8;

    internal static PieceFlowDiagnosticsPresentation Create(CausalPieceFlowSnapshot? history, PieceFlowDiagnostics? diagnostics)
    {
        var display = PieceFlowDisplay.From(history);
        var currentTip = display.Current is null
            ? "CURRENT はまだ履歴から確定できません。NEXTの先頭をCURRENTとはみなしません。"
            : "NEXT・HOLD・操作履歴から確定した CURRENT";
        var holdTip = display.HoldUnknown ? "HOLD の中身は未取得です。空とは限りません。"
            : display.Held is null ? "HOLD は既知の空状態です。" : "画像と時刻順の履歴から確定した HOLD";
        var status = history?.UnresolvedHoldTransactions.Count > 0
            ? "HOLD確認待ち · 入力意図を画像・確定ロックと照合中"
            : history?.AwaitingNext == true
            ? "NEXT・確定ロック待ち · 入力だけではCURRENTを進めません"
            : history is not null
                ? display.Current is null || display.HoldUnknown || display.HoldAvailable is null
                    ? "CURRENT / HOLD：未確定の項目は履歴待ち"
                    : "CURRENT / HOLD：画像・確定履歴から確認済み"
                : "デモ盤面 · CURRENT / HOLD は未確定";
        if (history is null) return new(status, currentTip, holdTip, status);

        var details = $"Epoch {history.GameEpoch} / Turn {history.TurnId} / {history.EpochPhase}" +
            $"\nsession={history.SessionId} / layout={history.LayoutRevision}; 仮説 {history.HypothesisCount} / 確定度 {history.Certainty}" +
            $"\nHOLD knowledge={history.HoldKnowledge}; availability=" +
            $"{(history.HoldAvailabilityKnown ? history.HoldAvailable ? "使用可" : "使用済" : "未確定（画像の中身だけでは推定しません）")}" +
            $"\n画像時刻 NEXT={Time(history.Freshness.NextAtTicks)} HOLD={Time(history.Freshness.HoldAtTicks)} LOCK={Time(history.Freshness.LockAtTicks)}" +
            $"\n初期画像確認={Time(history.Freshness.InitialVisualAtTicks)}; authoritative revision={history.LastAuthoritativeLockRevision}; " +
            $"last lock HOLD={history.LastLockHoldAction?.ToString() ?? "未確定"}; journal={history.BufferedEvents}" +
            $"\n{FormatDiagnostics(diagnostics)}\n{FormatTransactions(history)}";
        return new(status, currentTip, $"{holdTip}\n{details}", $"{status}\n{details}");
    }

    private static string FormatDiagnostics(PieceFlowDiagnostics? diagnostics) => diagnostics is null
        ? "flow diagnostics: 未取得"
        : $"flow diagnostics: stale={diagnostics.StaleRejections}; foreign={diagnostics.ForeignRejections}; " +
          $"repeat={diagnostics.RepeatSuppressions}; duplicate={diagnostics.DuplicateRejections}; " +
          $"replay={diagnostics.ReplayPasses}/{diagnostics.ReplayedEvents}; collapse={diagnostics.HypothesisCollapses}; " +
          $"peakHypotheses={diagnostics.PeakHypotheses}; epochs={diagnostics.EpochBoundaries}; " +
          $"input={diagnostics.InputEvents}; NEXT={diagnostics.NextObservations}; HOLD={diagnostics.HoldObservations}; " +
          $"lock={diagnostics.AuthoritativeLocks}";

    private static string FormatTransactions(CausalPieceFlowSnapshot history)
    {
        var all = history.UnresolvedHoldTransactions.Concat(history.RecentHoldTransactions)
            .DistinctBy(item => item.IntentId).OrderBy(item => item.IsClosed)
            .ThenByDescending(item => item.InputTimestampTicks).ToArray();
        var shown = all.Take(MaximumTransactions).ToArray();
        var header = $"HOLD取引: 未解決={history.UnresolvedHoldTransactions.Count}; 表示={shown.Length}/{all.Length}（上限{MaximumTransactions}、未解決優先）";
        if (all.Length == 0) return header;
        return header + "\n" + string.Join("\n", shown.Select(item =>
            $"intent={item.IntentId}; physicalPress={item.PhysicalPressId}; state={item.Status}; closed={item.IsClosed}; " +
            $"preSpawn={item.IsPreSpawn}; epoch={item.GameEpoch}; turn={item.TurnId}; " +
            $"input={Time(item.InputTimestampTicks)}; updated={Time(item.UpdatedAtTicks)}; evidence={item.Evidence}\n" +
            $"  before: CURRENT={Piece(item.Before.Current)}, HOLD={item.Before.HoldKnowledge}/{Piece(item.Before.Held)}, " +
            $"available={item.Before.HoldAvailable}, NEXT={Queue(item.Before.Next)}; " +
            $"expected={FormatExpectations(item.ExpectedTransitions)}")) +
            (all.Length > shown.Length ? $"\n… {all.Length - shown.Length}件は省略（取引の解決状態は変更しません）" : string.Empty);
    }

    private static string FormatExpectations(IReadOnlyList<HoldTransitionExpectation> expected) =>
        expected.Count == 0 ? "—" : string.Join(" | ", expected.Take(4).Select(item =>
            $"{item.Kind}:CURRENT={Piece(item.Current)},HOLD={item.HoldKnowledge}/{Piece(item.Held)},NEXT={Queue(item.Next)}")) +
            (expected.Count > 4 ? $" (+{expected.Count - 4}候補省略)" : string.Empty);

    private static string Piece(CellKind? piece) => piece?.ToString() ?? "?";
    private static string Queue(IReadOnlyList<CellKind> queue) => queue.Count == 0 ? "—" :
        string.Join(',', queue.Take(5)) + (queue.Count > 5 ? "…" : string.Empty);
    private static string Time(long value) => value == long.MinValue ? "未取得" : value.ToString();
}
