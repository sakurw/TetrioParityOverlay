using TetrioParity.Core.Domain;

namespace TetrioParity.Core.Mock;

public static class MockScenarioFactory
{
    public static IReadOnlyList<MockScenario> CreateDefaultSet() =>
    [
        new(
            "中央井戸",
            "5列目が最深。左右のパリティを盤面から再計数します。",
            BoardSnapshot.FromBottomRows(
                "JJJZ.SSLLL",
                "JJZZ.TSSLL",
                "IIZO.TTOLL",
                "IIZO.ZTTOO",
                "IIOO.ZZZOO",
                "II...ZZ...",
                ".........L"),
            [CellKind.T, CellKind.I, CellKind.S, CellKind.L, CellKind.O],
            0.994,
            0.987),
        new(
            "左寄り井戸",
            "3列目へ軸が移動した例。偶数列側・奇数列側も自動で入れ替わります。",
            BoardSnapshot.FromBottomRows(
                "JJ.SSLLLOO",
                "JZ.TSSLLLO",
                "ZZ.TTTOOII",
                "ZO.STTOIII",
                "OO.SZZZIII",
                "...SSZ....",
                "I........Z"),
            [CellKind.I, CellKind.Z, CellKind.T, CellKind.J, CellKind.S],
            0.982,
            0.973),
        new(
            "同深度タイ",
            "2列目と8列目が同じ深さ。仕様どおり左の2列目を選択します。",
            BoardSnapshot.FromBottomRows(
                "J.SSLLL.OO",
                "J.TSSLL.IO",
                "Z.TTTOO.II",
                "Z.STTOI.II",
                "O.OZZOI.II",
                "..........",
                "S.......Z."),
            [CellKind.L, CellKind.O, CellKind.T, CellKind.S, CellKind.I],
            0.968,
            0.961),
    ];
}
