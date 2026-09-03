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

ライブ経路では、画像追跡が保持した全配置候補を`BoardRevision`の
authoritative commit後に評価する。候補探索中やcommit前のraw observationから
結果を公開しない。

## 既存表示とのフレームの違い

通常盤面表示の基準段は、発火前の下向きTSDについて二つの消去行を数えない
`d + 2`である。この規則はTイベントがないときの表示に維持する。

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

## 実時間統合と候補間consensus

実時間経路の責務境界は次のとおりである。

```text
visual frame history
  -> 一回の合法配置候補を全件保持
  -> BoardObservationへミノ種・最終4セル・実消去行をimmutable transport
  -> commit gateでSession / BoardRevision / Before / Afterを検証
  -> authoritative commit
  -> 全候補をtargetなしでUnifiedTerrainTransitionEngineへ通してEventFrameを検証
  -> 全候補を共有canonical TargetFrameで再評価
  -> 全配置候補のbatch consensus
  -> AnalysisSnapshotの内部テレメトリ
```

同じpost盤面へ至る配置候補が複数残っても、向き、原点、探索順、最初の候補などを
根拠に一つへ決めない。全候補を同じエンジンへ一度通し、全てが同じ標準イベント
フレームを返した場合だけ、そのフレームを共有TargetFrameとして全候補を再評価する。
最後にbatch reducerが全ての直接再計数結果を集約する。

| batch状態 | 意味 |
|---|---|
| `Confirmed` | 全候補が同じexact raw状態まで合意する |
| `GroupConfirmed` | raw状態は異なるが全候補が同じq群へ合意する |
| `Conditional` | 全候補はexactだが候補により結論が異なる |
| `Unknown` | all-T候補は揃ったが、非exact、盤面不整合、共通フレーム不成立などで安全な集約条件を満たさない |

既定のTargetFrameは、エンジンが実盤面から検証した標準イベントフレームそのものを
使う。すなわち固定井戸から一意に得た軸`c`と最下実消去行`d`による`(c,d)`である。
既存UIの`DeepestColumnAxisSelector`や発火前TSD表示の`d + 2`を、イベント軸や
TargetFrameの代用にしない。

結果はauthoritative commit後のテレメトリであり、存在する間はメイン画面と
オーバーレイを統一遷移表示へ切り替える。実消去数によるTSS/TSD/TST、全候補の
R/Fクラス、consensus、イベント軸・基準段を表示する。`Confirmed`の場合だけ、
共有フレームで直接再計数した発火後の物理左右屋根を表示する。`GroupConfirmed`、
`Conditional`、`Unknown`では候補を一つ選ばず、左右屋根を未確定として表示する。
raw observation、NEXT変化、入力予測だけで値を更新せず、次の屋根も推測しない。
NEXTのみの更新では最後の確定Tイベントを保持し、次の非T commit、garbage併発、
複数配置、Retry、`HistoryLost`、reseed、停止では消去して通常または保留表示へ戻す。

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

実時間経路では、次の境界でも一回のTイベントを合成しない。

- non-T候補、またはTとnon-Tが混在する候補集合
- 配置とgarbage上昇が同じcommitに含まれる場合
- 複数配置を一つのcommitで復旧した場合
- Retry、`HistoryLost`、初期化、stable-consensusによるreseed

non-T混在、garbage、複数配置、再同期境界では遷移テレメトリを空にする。全候補がTで
イベント自体は対象でも、固定井戸・盤面・フレーム検証が成立しない場合は`Unknown`を残す。
いずれも候補選択で回避せずfail-closedにする。
後続の新しい一回配置が証明されるまで、古いTイベント結果を新commitへ流用しない。

## 旧経路との対応

| 既存経路 | 共通経路での扱い |
|---|---|
| `DeepestColumnAxisSelector` | 通常盤面UI用として維持。T-Spinイベント軸には使わない |
| `AdjacentColumnsReferenceRowSelector` | 通常盤面の発火前TSD表示 `d+2` として維持 |
| `CheckerboardParityAnalyzer.Evaluate` | 通常盤面UI用の自動軸・基準段計数として維持 |
| `CheckerboardParityAnalyzer`の明示フレーム計数 | Event/Targetの直接再計数に再利用 |
| `PtAlgebra` | Event、Rebase、Totalの作用と `Compose(after,before)` に再利用 |
| `PttProjection` | q、sigma、R0～R3/F0～F3の導出に再利用 |
| `TstOddFrameClass`と変換API | P/X/E/Oを必要とする既存呼出し向けcompatibility adapterのみ。production経路の分岐には使わない |
| TSS/TSD/TST別遷移計算器 | 現行リポジトリには存在しないため、削除対象なし |

## 段階導入の完了状態

| Phase | 完了内容 |
|---|---|
| 1 | TSS/TSD/TST共通の盤面シミュレーション、event/rebase、直接再計数、TargetFrame consensusをCoreへ追加 |
| 2 | 入力予測で一意に証明できたTSD配置証拠をauthoritative commitまで保持 |
| 3 | visual trackerが一回配置のミノ種・最終セル・実消去行を保持し、同じpost盤面の曖昧候補も欠落させない |
| 4 | immutableな配置候補を`BoardObservation`からcommit gateへ運び、TSS/TSD/TSTを同じ`LockedPlacementTransition`へ変換 |
| 5 | commit後に全候補を単一エンジンで評価し、候補間batch consensusを内部snapshotへ格納。旧P/X/E/O APIをcompatibility境界へ限定 |

TSS/TSD/TST別のproduction計算器は元から存在しなかったため、Phase 5で削除した
別計算経路はない。通常盤面UI用の軸・基準段計数は用途が異なるため維持し、統一
エンジンの入力にはしない。確定Tイベントの表示だけは統一エンジン出力を優先する。

`SpinEvidence`はMini/Full、3-corner、最終回転、SRS kickを受け渡すための任意
メタデータであり、パリティ式を切り替えない。現在の画像経路はこれらを判定しておらず、
T配置と実消去行が一致する地形遷移を評価している。

現段階で対象外の機能は次のとおりである。

- 画像または入力履歴からのMini/Full、3-corner、最終回転、kickの認定
- 発火後の候補地形探索やNEXTを使った次屋根の推論
- garbage併発や複数配置復旧を、一回ずつ証明可能なTイベントへ再分解する処理

## 検証方針

- 同梱の実TSS/TSD 8 fixtureを盤面へ復元し、p0、p1、z、q、R/Fを照合する
- 3ラインTSTは固定井戸を満たす独立fixtureで補う
- visual tracker由来の実1～3行消去T配置をauthoritative commitへ通し、同じ共通エンジンで照合する
- 全10軸、複数基準段、Tの4方向、連続1～3ラインの合法T形状を数千例生成し、
  予測raw値と直接再計数を照合する
- 非連続、穴列不一致、複数軸、post不一致、異軸targetをfail-closedで確認する
- 複数TargetFrameが削減前に全て保持されることを確認する
- 同じpost盤面の複数配置候補を順序非依存でbatch集約し、non-T混在、garbage、
  複数配置、Retry、`HistoryLost`、reseedでテレメトリがfail-closedになることを確認する
