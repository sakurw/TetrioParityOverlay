# Codex実装指示：TSS/TSD/TSTを区別しない共通地形遷移エンジン

対象リポジトリ：

```text
sakurw/TetrioParityOverlay
```

## 0. 最初に行うこと

現在の作業ツリーを正本として調査してください。公開`main`はローカル作業より古い可能性があります。

次を禁止します。

- `git reset --hard`
- 未コミット変更の破棄
- 公開`main`への強制的な巻き戻し
- 既存TSD/TST実装を読まずに新規実装で置換

最初に次の語をリポジトリ全体で検索してください。

```text
TSD
TST
TSS
Tsd
Tst
SpinClearKind
ClearedRows
ReferenceRow
AxisColumn
PtTransform
ProjectedTransform
R0
F1
ParityFrame
```

現在のTSD用・TST用経路について、次を一覧化してから修正してください。

1. 候補検出
2. 軸決定
3. 基準段決定
4. ライン消去シミュレーション
5. 前後パリティ計数
6. PT変換算出
7. 次屋根への遷移
8. UI表示
9. テストfixture

---

# 1. 目的

TSS、TSD、TSTという種別で遷移計算を分岐する設計をやめ、全てのT配置を次の一つの処理へ統合してください。

```text
Tを置く直前の確定盤面
→ Tの最終4セルを設置
→ 実際の完成行を検出
→ ライン消去・落下をシミュレーション
→ 前後盤面を同じパリティ規則で再計数
→ PT変換とRk/Fkを抽出
→ 実消去数からTSS/TSD/TSTを表示用メタデータとして付与
```

遷移式を選ぶ入力に、`Tss`、`Tsd`、`Tst`などのenumを使用してはいけません。

---

# 2. 今回のスコープ

再利用可能な正確なPT変換として扱うのは、次を全て満たす場合です。

1. 盤面幅は10列。
2. 基準列`c`が一意。
3. T-Spinより下の各段は、同じ基準列`c`だけ空き、他の9マスが埋まっている。
4. 発火前後で基準列を変更しない。
5. 実際に消える行が連続している。
6. 実消去数は1～3。APIは将来0を扱える形にしてよい。
7. active/ghostを除くlocked fieldと、Tの最終4セルが確定している。
8. 消去前盤面と消去後盤面の対応が確定している。

非連続消去、井戸移動、複数井戸、空中T-Spin、ドネイトは初期版で無理に一般化しないでください。明示的に、

```text
DirectRecountOnly
Ambiguous
OutOfScope
Invalid
```

のいずれかを返してください。

---

# 3. 共通理論

実際の消去行を、

\[
C=\{d,d+1,\ldots,d+L-1\}
\]

とします。

標準イベントフレームは発火前後とも、

```text
AxisColumn  = c
ReferenceRow = d
```

です。

発火前盤面を \(B^-\)、Tの4セルを \(M\)、T設置直後を \(B^\star\)、消去後を \(B^+\) とします。

\[
p_0=\Pi_{c,d}(B^-)
\]

\[
t=\Pi_{c,d}(B^\star)-\Pi_{c,d}(B^-)
\]

連続ライン消去作用は、

\[
C_L(p)=
\begin{cases}
p & L\text{ が偶数}\\
-p+(0,1)^T & L\text{ が奇数}
\end{cases}
\]

したがって、全T-Spin共通で、

\[
\boxed{p_1=C_L(p_0+t)}
\]

です。

## 偶数本消去

\[
p_1=p_0+t
\]

```text
Translation = t
RowFlip = false
SideSwap = false
```

## 奇数本消去

\[
p_1=-(p_0+t)+(0,1)^T
\]

```text
Translation = (0,1) - t
RowFlip = true
SideSwap = false
```

この偶奇分岐はライン消去作用の数学的分岐であり、TSD/TST種別分岐ではありません。

4状態射影は、

\[
q=(p_e+p_o)\bmod4
\]

\[
\sigma=(z_e+z_o)\bmod4
\]

\[
q'=(-1)^rq+\sigma\pmod4
\]

です。

---

# 4. 発火作用と次屋根へのRebaseを分離

現在のTSD/TST別コードで、次屋根の高さ、次候補の基準段、井戸再選択まで一つの処理に混ぜている場合は分離してください。

## Event transition

```text
BeforeBoard at frame (c,d)
→ T lock + actual clear
→ AfterBoard at frame (c,d)
```

## Frame rebase

```text
AfterBoard at frame (c,d)
→ the same AfterBoard at next terrain frame (c,hNext)
```

最終作用は、

```text
TotalTransform = Compose(RebaseTransform, EventTransform)
```

です。

`hNext`が複数ある場合は全候補を返し、左端、最上段、最深列などで無条件に一つへ決めないでください。

---

# 5. 推奨型

既存命名へ合わせて変更して構いませんが、責務は維持してください。

```csharp
public readonly record struct ParityFrame(
    int AxisColumn,
    int ReferenceRow);

public sealed record LockedPlacementTransition(
    BoardSnapshot BeforeBoard,
    BoardSnapshot AfterBoard,
    CellKind Piece,
    IReadOnlyList<GridPoint> PlacedCells,
    IReadOnlyList<int> ClearedRows,
    SpinEvidence? SpinEvidence);

public enum TransitionScopeStatus
{
    ExactAffine,
    DirectRecountOnly,
    Ambiguous,
    OutOfScope,
    Invalid,
}

public sealed record TerrainTransitionRequest(
    LockedPlacementTransition Placement,
    IReadOnlyList<ParityFrame> TargetFrames);

public sealed record TargetTerrainTransition(
    ParityFrame TargetFrame,
    ParityAnalysis TargetParity,
    PtTransform RebaseTransform,
    PtTransform TotalTransform,
    ProjectedTransform Projection);

public sealed record TerrainTransitionResult(
    int ActualClearCount,
    SpinClearDisplayKind DisplayKind,
    ParityFrame EventFrame,
    ParityAnalysis SourceParity,
    ParityAnalysis CanonicalPostParity,
    PtVector PlacedPieceContribution,
    PtTransform EventTransform,
    IReadOnlyList<TargetTerrainTransition> Targets,
    TransitionScopeStatus ScopeStatus,
    string? Diagnostic);
```

表示用種別は実消去数から導出して構いません。

```csharp
var displayKind = clearedRows.Count switch
{
    1 => SpinClearDisplayKind.Single,
    2 => SpinClearDisplayKind.Double,
    3 => SpinClearDisplayKind.Triple,
    _ => SpinClearDisplayKind.Other,
};
```

ただし、この値で遷移計算器または数式を選ばないでください。

---

# 6. 推奨コンポーネント

```text
IFrameAwareParityAnalyzer
    指定された(axis, referenceRow)でrawパリティを再計数

IFixedWellValidator
    dより下が同一穴列cの9マス準充塡か検証

ILockedPlacementSimulator
    Tの最終4セルを置き、実完成行を検出してcollapse

IPlacedCellParityCalculator
    Tの4セルだけから寄与tを計算

ILineClearParityOperator
    実消去数Lの偶奇から共通ライン消去作用を作成

IFrameRebaseResolver
    同じpost-boardを次候補フレームへ移す作用を計算

IUnifiedTerrainTransitionEngine
    上記を統合する唯一の遷移計算経路

ITransitionConsensusReducer
    複数候補を確定／グループ確定／条件付き／不明へ集約
```

TSD/TST固有の検出器を候補列挙の高速化として残しても構いません。ただし、候補は必ず同じ`IUnifiedTerrainTransitionEngine`へ渡してください。

---

# 7. 共通アルゴリズム

```text
1. BeforeBoardとTのPlacedCellsを受け取る。
2. BeforeBoardへTを置き、PreClearBoardを作る。
3. PreClearBoardから実際のClearedRowsを検出する。
4. ClearedRowsを使ってAfterBoardを生成する。
5. 追跡履歴にAfterBoardがある場合、シミュレーション結果と一致することを確認する。
6. ClearedRowsが連続していなければDirectRecountOnlyへ落とす。
7. d = min(ClearedRows)、L = ClearedRows.Countを求める。
8. 下部準充塡から唯一のaxis cを求める。
9. EventFrame = (c,d)を作る。
10. p0 = Analyze(BeforeBoard, EventFrame)。
11. t = SumWeights(PlacedCells, EventFrame)。
12. Lが偶数ならz=t,r=0。奇数ならz=(0,1)-t,r=1。
13. predicted = Apply(EventTransform,p0)。
14. recounted = Analyze(AfterBoard,EventFrame)。
15. predictedとrecountedをraw整数値で比較する。
16. 不一致ならInvalidとして診断を返し、予測をUIへ出さない。
17. TargetFrame候補ごとに同じAfterBoardを再計数する。
18. EventFrame→TargetFrameをRebaseTransformとして抽出する。
19. Compose(RebaseTransform,EventTransform)でTotalTransformを得る。
20. q、sigma、Rk/Fk、16状態遷移先を結果へ格納する。
21. 実消去数とSpinEvidenceを表示用メタデータとして付与する。
```

直接再計数を表示結果の正本にしてください。PT式は分類、キャッシュ、整合性検証に使用してください。

---

# 8. 現行コードからの段階移行

大規模一括置換を避けてください。

## Phase 1：並列追加

新しい共通エンジンを既存TSD/TSTコードと並列に追加します。UIは変更しません。

## Phase 2：TSDのgolden比較

既存TSDケースを共通エンジンへ通し、現在結果とrawパリティ、mod 4、Rk/Fk、次状態を比較します。

## Phase 3：TSTのgolden比較

既存TSTケースも同じ経路へ通し、現在結果と比較します。

## Phase 4：TSS追加

TSS候補を同じ入力型へ追加します。TSS専用遷移計算器は作りません。

## Phase 5：旧計算経路の縮退

全golden一致後に、重複したTSD/TST遷移計算を削除します。種別固有コードは候補検出器または互換adapterへ限定します。

現在の作業ツリーに既にPT群、Rk/Fk、TST候補、fixtureがある場合は再実装せず、既存型を利用してください。

---

# 9. 必須テスト

## 9.1 既存保護

- 現在の全テストを無変更で通す。
- 既存TSD表示とTST表示のgolden結果を保持する。

## 9.2 共通経路

- TSS、TSD、TSTが同じpublic methodと内部pipelineを通る。
- core内に`switch (SpinClearDisplayKind)`で式を選ぶ箇所がない。
- 概形TSD・実消去TSSをSingleとして正しく処理する。
- 概形TST・実消去TSDをDoubleとして正しく処理する。

## 9.3 数学

- 1ラインと3ラインで同じ奇数ライン消去作用を使う。
- 2ラインで偶数ライン消去作用を使う。
- `predicted == direct recount`をraw整数で確認する。
- mod 4、q射影、Rk/Fkがraw結果と一致する。
- PT変換の合成順序を`Compose(after,before)`へ統一する。

## 9.4 プロパティテスト

固定井戸、連続1～3ライン、合法T配置を満たす盤面を生成し、少なくとも数千例で、

```text
Apply(EventTransform, Analyze(BeforeBoard, EventFrame))
==
Analyze(AfterBoard, EventFrame)
```

を確認してください。

## 9.5 Fail closed

- 非連続消去：`DirectRecountOnly`
- 下部の穴列不一致：`OutOfScope`
- 軸候補複数：`Ambiguous`
- 前後盤面不整合：`Invalid`
- 複数TargetFrameの結果が異なる：一つへ自動決定しない

---

# 10. 譜面fixture

この指示と一緒に次を渡します。

```text
fumen_examples.json
FUMEN_EXAMPLES.md
fumen_examples.html
```

`actualClassExamples`には、固定井戸、3-corner、標準SRS四分の一回転、正確な1ラインまたは2ライン消去を検証したR0～R3/F0～F3の具体例があります。

これらをテストfixtureへ変換してください。ただし、Fumenコードを実行時依存にせず、テストではデコード済み盤面fixture、またはリポジトリ内のFumen decoder adapterを使用してください。

---

# 11. 禁止事項

- TSS/TSD/TST enumで別の遷移公式を選ぶ。
- 「TSTだからRowFlip=true」などをハードコードする。
- 概形名を実消去数として扱う。
- 最深列を全T-Spinの軸として無条件採用する。
- 複数候補から左端を無条件採用する。
- raw整数差を捨て、mod 4だけを正本にする。
- 式の予測値だけを表示し、AfterBoardの再計数を省略する。
- 非連続消去を連続消去式へ押し込む。
- 公開mainへresetして現在のローカル作業を消す。

---

# 12. 完了条件

1. TSS/TSD/TSTが同じ遷移エンジンを使用する。
2. 種別固有の遷移公式が除去されるか、互換adapterへ限定される。
3. 既存全テストと新規テストが成功する。
4. `docs/UNIFIED_TSPIN_TERRAIN_TRANSITION.md`を追加する。
5. 旧経路と新経路の対応表を文書化する。
6. 最終報告に、変更ファイル、削除した重複、残る対象外、テスト件数を記載する。
7. 数学的に不確かなケースは推測で実装せず、fail-closed状態として明示する。
