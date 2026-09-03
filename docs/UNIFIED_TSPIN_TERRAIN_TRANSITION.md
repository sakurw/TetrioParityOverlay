# T-Spin種別非依存の地形遷移

## 目的

TSS、TSD、TSTという表示名から遷移式を選ばず、確定した一回のT配置を
同じパイプラインで評価する。計算の正本は次の事実である。

- Tを置く直前のlocked盤面
- Tの最終4セル
- 実際に完成した行
- collapse後のlocked盤面
- 発火前後の計数フレーム

Single、Double、Tripleは実消去数から最後に付ける表示メタデータであり、
数式の入力にはしない。

## 既存表示とのフレームの違い

既存UIの基準段は、発火前の下向きTSDについて二つの消去行を数えない
`d + 2`である。この規則と画面表示は変更しない。

共通遷移エンジンの標準イベントフレームは、最下実消去行をそのまま使う。

```text
EventFrame.AxisColumn   = 固定井戸から一意に得た穴列 c
EventFrame.ReferenceRow = 最下実消去行 d
```

二つは用途の異なる基準段であり、相互に置き換えない。

## 共通パイプライン

```text
BeforeBoard
  -> Tの最終4セルを設置
  -> 完成行を盤面から検出
  -> ライン消去とcollapseをシミュレーション
  -> supplied ClearedRows / AfterBoardと照合
  -> 固定井戸から唯一の軸cを検証
  -> EventFrame=(c,d)でBefore/Afterを直接再計数
  -> Tセル寄与tとEventTransformを算出
  -> 予測raw値とAfterBoard直接再計数を照合
  -> 各TargetFrameを直接再計数
  -> Rebaseを分離してTotalTransformを合成
```

AfterBoardの直接再計数を表示結果の正本にする。式による予測値は、
分類、合成、キャッシュ、実装不整合の検出に使う。

## 共通イベント式

明示フレームで数えたraw状態を

```text
p0 = Pi(c,d)(BeforeBoard)
t  = Pi(c,d)(BeforeBoard union PlacedCells) - p0
```

とする。基準列上または基準段未満のTセルは寄与0、それ以外は既存の
左右別市松重みを使い、偶数幅側、奇数幅側の順に格納する。

実消去数をLとすると、

```text
Lが偶数: p1 = p0 + t
Lが奇数: p1 = -(p0 + t) + (0,1)
```

したがってPT変換は、

```text
Lが偶数: z=t,       rowFlip=false, sideSwap=false
Lが奇数: z=(0,1)-t, rowFlip=true,  sideSwap=false
```

となる。1ラインと3ラインは同じ奇数作用、2ラインは偶数作用を使う。
raw整数値を途中でmod 4へ丸めない。

## q射影とR/Fクラス

```text
q     = (p_even + p_odd) mod 4
sigma = (z_even + z_odd) mod 4
q'    = (-1)^rowFlip * q + sigma mod 4
```

- rowFlip=false: R0、R1、R2、R3
- rowFlip=true: F0、F1、F2、F3

旧P/X/E/O名との対応は、`F0=E`、`F1=P`、`F2=O`、
`F3=X`である。屋根名やTSS/TSD/TST名からクラスを推測しない。

## EventとRebase

発火作用と、同じAfterBoardを次候補フレームで表現し直す作用を分離する。

```text
TotalTransform = Compose(RebaseTransform, EventTransform)
```

初期ExactAffine範囲では軸は同じでなければならない。sourceの基準段を
`h0`、targetを`h1`とすると、共通領域の市松色は段差の偶奇だけ反転する。

```text
rowFlip = abs(h1 - h0) mod 2
sideSwap = false
z = targetRaw - Linear(rowFlip, sourceRaw)
```

このzは、二つの基準段間で追加または除外される実盤面セルの寄与である。
target側は必ず同じAfterBoardから直接再計数し、合成後の予測ともraw値で照合する。

候補フレームが複数なら全件を返す。左端、最上段、最深列などで一つへ
自動決定しない。

## Fail-closed

| 状態 | 条件 |
|---|---|
| `ExactAffine` | 固定井戸、唯一軸、連続1～3行、同一軸の対応が全て確認できる |
| `DirectRecountOnly` | 直接再計数は可能だが、0行消去や非連続消去など一つの共通作用へできない |
| `Ambiguous` | 下部盤面から軸候補が複数得られる |
| `OutOfScope` | 10列でない、固定井戸不成立、井戸移動、4行以上など |
| `Invalid` | 配置、申告消去行、post盤面、またはraw予測と直接再計数が矛盾する |

非Exact結果で偽のIdentity変換を返さない。作れないフレームや変換は
nullableな詳細として明示する。

結果全体の`ScopeStatus`はイベントと全TargetFrameの集約値であり、
`Invalid > Ambiguous > OutOfScope > DirectRecountOnly > ExactAffine`の順で
安全側へ倒す。各TargetFrameの個別状態と診断は`Targets`に残す。

## 旧経路との対応

| 既存経路 | 共通経路での扱い |
|---|---|
| `DeepestColumnAxisSelector` | 現行UI専用として維持。T-Spinイベント軸には使わない |
| `AdjacentColumnsReferenceRowSelector` | 現行の発火前TSD表示 `d+2` として維持 |
| `CheckerboardParityAnalyzer.Evaluate` | 現行UI用の自動軸・基準段計数として維持 |
| `CheckerboardParityAnalyzer`の明示フレーム計数 | Event/Targetの直接再計数に再利用 |
| `PtAlgebra` | Event、Rebase、Totalの作用と `Compose(after,before)` に再利用 |
| `PttProjection` | q、sigma、R0～R3/F0～F3の導出に再利用 |
| TSS/TSD/TST別遷移計算器 | 現行リポジトリには存在しないため、削除対象なし |

## 段階導入

この変更は共通エンジンを既存表示と並列追加する段階である。既存UIの
パリティ表示、軸選択、基準段選択は変更しない。

ライブ画像追跡へ接続するには、現在候補探索中だけ存在する配置向き・座標・
直前盤面を、確定境界まで失わず運ぶ必要がある。複数配置を最終盤面だけで
dedupeせず、全候補を共通エンジンとconsensusへ渡す。複数ミノを一度に復旧した
履歴や、配置後にgarbageが上昇した履歴は、一回のTイベントへ分解できない限り
`DirectRecountOnly`とする。

Mini/Full、3-corner、最終回転、SRS kickは`SpinEvidence`側の責務であり、
パリティ式を切り替えない。

## 検証方針

- 同梱の実TSS/TSD 8 fixtureを盤面へ復元し、p0、p1、z、q、R/Fを照合する
- 3ラインTSTは固定井戸を満たす独立fixtureで補う
- 全10軸、複数基準段、Tの4方向、連続1～3ラインの合法T形状を数千例生成し、
  予測raw値と直接再計数を照合する
- 非連続、穴列不一致、複数軸、post不一致、異軸targetをfail-closedで確認する
- 複数TargetFrameが削減前に全て保持されることを確認する
