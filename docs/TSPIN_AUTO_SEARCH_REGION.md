# T-Spin 自動探索領域

## 目的

T-Spin の pivot 範囲、fill 範囲、roof 高さをユーザーへ入力させず、各 piece-flow plan と terminal goal から安全かつ決定的に求めます。

自動領域は盤面画像の crop ではありません。10×40の `SearchBoard` 全体を保持したまま、新しく置く準備ミノの構築候補を goal 周辺へ制限するモデルです。envelope 外の既存セルも、衝突、支持、full-row、到達性の判定に使います。

この文書で使う座標は次の通りです。

- 盤面幅 `W=10`、高さ `B=40`。
- `x=0..9`。
- `y=0` が床側、`y=39` が最上段。
- 区間上端は exclusive。
- `N = TotalPieceCount` は終端 T を含む。
- `s = N - 1` は準備ミノ数で、`0..6`。
- `H` は現在盤面の全列 surface height の最大値。最上 occupied cell が `y=5` なら `H=6`。

## goal 生成の順序

```text
exact piece-flow plan
  -> terminal T の safe Y 上限
  -> 全4回転・全合法 X/Y
  -> T セルを含む消去行部分集合
  -> fixed-well lower band
  -> required/corner/core masks
  -> capacity と piece-specific lower bound
  -> goal-specific construction envelope
```

各段階の棄却条件は後段の到達性検証を置き換えません。goal/structural stage は候補を安全に減らし、最終的な合法配置、SRS 回転、Full/Mini、実消去行は ordered verifier が再検証します。

## terminal T の高さ上限

現在盤面の最大 surface height を `H` とすると、terminal T cell の exclusive 上限は次です。

```text
terminalTopExclusive = min(40, H + 4*s + 3)
```

全 terminal T cell が

```text
0 <= y < terminalTopExclusive
```

に入る pose だけを列挙します。

この式は、各準備テトロミノが goal core への接触・支持依存鎖を一方向へ最大4セル延長できることと、terminal T 自身の footprint 余裕3セルを使う、この構築モデルの safe bound です。独立した駐車ミノや goal へ寄与しない塔を許すモデルの上限ではありません。

回帰例:

| 現在盤面 | `s` | 計算 | `terminalTopExclusive` |
|---|---:|---:|---:|
| 空盤面 (`H=0`) | 0 | `0 + 0 + 3` | 3 |
| 空盤面 (`H=0`) | 6 | `0 + 24 + 3` | 27 |
| `y=5` にセルあり (`H=6`) | 2 | `6 + 8 + 3` | 17 |
| `y=37` にセルあり (`H=38`) | 0 | `min(40, 41)` | 40 |

上限は「terminal origin」の上限ではなく、T の各 cell の上限です。rotation ごとの local min/max を使い、board 外になる origin は列挙しません。

## terminal pose と消去行

各 plan について terminal T の次を列挙します。

1. `Spawn / Right / Reverse / Left` の4回転。
2. 4セルが `x=0..9` に入る全 origin X。
3. 4セルが board 内かつ terminal height bound 内に入る全 origin Y。
4. 現在盤面と terminal footprint が重ならない pose。

発火前には full row が存在せず、中間消去も許可しません。そのため、終端で新たに消える行は必ず terminal T のセルを含みます。

T が占有する distinct Y の非空部分集合を取り、1～3行の `TargetClearRows` を作ります。

```text
FillBottom       = min(TargetClearRows)
FillTopExclusive = max(TargetClearRows) + 1
```

TSS/TSD/TST はこの時点で別公式を選ぶ enum ではありません。ordered simulation が返す実消去数1/2/3から表示名を導出します。

## fixed-well lower band

各 goal について、`FillBottom` より**厳密に下**の各行

```text
y = 0 .. FillBottom - 1
```

を検証します。

- 各行は occupied 9セル、hole 1セルである。
- hole の X は全行で同じである。
- 共通 hole X を `LowerBandAxisColumn` として goal に保持する。

いずれかの行が8セル以下、10セル、または hole X 不一致なら、その goal は fixed-well exact model 外として生成しません。

`FillBottom=0` では検査対象行がないため `EmptyBand` として goal 自体は有効ですが、axis は `null` です。情報がないのに左端列を event axis として選びません。別の観測コンテキストが既知軸を持つ場合だけ request の `KnownEventAxisColumn` を使えます。

この制約は発火後 next terrain の軸選択とは別です。発火後は after-board から `DeepestColumnAxisSelector` と `AdjacentColumnsReferenceRowSelector` を再実行します。

## goal mask

1つの `TSpinGoalCore` は、次の compact bitboard を持ちます。

| mask | 内容 |
|---|---|
| terminal footprint / `RequiredEmpty` | 終端 T が占有する4セル。現在盤面と準備ミノが占有してはいけない |
| target rows mask | `TargetClearRows` の各行10セル |
| `LineRequiredMask` | target rows mask から terminal T cell を除いたセル |
| corner requirement | spin profile を満たすために必要な in-board corner の選択 |
| `RequiredOccupied` | `LineRequiredMask ∪ corner requirement` |
| all-corners mask | pivot 周囲の in-board 4 corner |
| `CoreMask` | target rows mask、terminal footprint、all-corners mask の和 |

board 外 corner は profile の corner 数判定で考慮します。`ThreeCornerOrImmobile` profile では corner requirement を置かない候補も goal stage に残しますが、最終 spin 成立を仮定するものではありません。ordered reachability と `TSpinRuleEvaluator` が実際の pose、回転 edge、kick evidence、盤面で再判定します。

## goal 生成時の safe pruning

### terminal collision

terminal footprint が現在盤面と重なる goal は棄却します。

### cell-capacity bound

現在盤面にまだない `RequiredOccupied` cell 数が

```text
missing required cells > 4*s
```

なら、準備ミノの総セル数でも埋められないため棄却します。

### piece-specific line-fill lower bound

`PieceSpecificLineFillLowerBound` は、plan に実在する各 setup occurrence について、全回転・全盤面内配置から `LineRequiredMask` との intersection signature を作り、DP で不足セルを覆う最小 occurrence 数を求めます。

この DP は次を守ります。

- 現在盤面および terminal footprint と交差する配置を使わない。
- generic な `ceil(missing/4)` ではなく、実際の piece 種別と配置 signature を使う。
- occurrence ごとの使用回数を守る。

一方、piece 間 overlap は意図的に許す relaxation です。そのため値は後段 exact solver に対する安全な**下界**です。

- relaxed problem でも覆えない場合は goal を棄却。
- `MinLineFillPieces > s` なら棄却。
- 下界以下では構築不能ですが、下界だけで構築可能とは断定しません。

`MaxRoofPieces` は

```text
MaxRoofPieces = s - MinLineFillPieces
```

です。line-fill に最低限必要な occurrence を差し引いた残りだけを、corner、scaffold、roof へ使えます。

## construction envelope

goal core の occupied cell から

```text
CoreMinY
CoreMaxYExclusive
```

を求め、次の領域を作ります。

```text
MinX          = 0
MaxXExclusive = 10
MinY          = max(0,  CoreMinY          - 4*s)
MaxYExclusive = min(40, CoreMaxYExclusive + 4*s)
```

X は常に盤面全幅です。壁際 kick、横方向の支持・依存鎖、左右に離れた line-fill cell を、固定 pivot window で欠落させないためです。

Y は core と setup budget から goal ごとに決まります。1個の準備ミノが依存鎖を上下へ延長できる安全量を4セルとして、`4*s` を上下へ加えます。固定 margin やユーザー入力値ではありません。

例として、Phase 4 回帰 fixture の中央 goal は terminal T が `Spawn, origin=(4,9)`、target row が10、`s=2` のとき

```text
AutoConstructionEnvelope(0, 10, 1, 20)
```

になります。同じ core で `s=3` なら下端を0へ clamp し、上端は24です。上端側の fixture では `AutoConstructionEnvelope(0, 10, 29, 40)` へ clamp します。

envelope の決定に既存盤面 occupancy は使いません。同じ core と `s` なら同じ envelope です。ただしこれは envelope 外の既存セルを捨てるという意味ではありません。

```text
candidate generation: 新しい setup placement を envelope 内へ限定
legality/reachability: 10x40 の既存盤面全体を使用
```

envelope 外の既存セルは、衝突、支持、full row、surface、SRS 到達性へ影響します。

## structural exact search との境界

auto goal/region は「必要そうな形」を点数化して選ぶ heuristic ではなく、宣言した構築モデルの候補領域と safe bound を作ります。

後段は次の順で候補を確定します。

1. `LineFillExactCoverSolver` が不足 line cell を exact cover。
2. MRV で候補数が最少の未充塡 cell を選択。
3. 同種 piece occurrence の交換対称性を正準化。
4. `(required mask, remaining counts, occupied mask)` 相当を memoize。
5. `ScaffoldAndRoofSolver` が残り occurrence を corner、支持、roof へ配置。
6. setup 後の full row を棄却。
7. construction relevance を検査。
8. ordered verifier が NEXT/HOLD 順、SRS reachability、途中消去なし、terminal spin と実消去行を再検証。

goal-first pruning だけを根拠に T-Spin 成立や parity 品質を確定しません。

## 対象外と fail-closed

次は現在の exact model 外です。

- T-Spin より下で hole 列が段ごとに変わる地形。
- 下部に9マス未満の段がある構築。
- T 発火前の任意の中間 line clear。
- goal core へ寄与しない駐車ミノや、budget を消費して離れた場所へ積む構築。
- 7ミノを超える構築。
- hidden row を推測しなければ証明できない構築。

対象外を検出したときは別の形へ補正したり、左端軸を仮定したりしません。候補を棄却するか、上位探索で `Unknown*` / resource stop / parity scope diagnostic として保持します。

## 再検証可能な情報

各候補または layer の詳細で、少なくとも次を追跡できます。

- terminal T rotation/origin/cells。
- target clear rows と `FillBottom / FillTopExclusive`。
- `RequiredOccupied / RequiredEmpty / CornerMask / CoreMask`。
- `MinLineFillPieces / MaxRoofPieces`。
- `LowerBandAxisColumn` または `null`。
- `AutoConstructionEnvelope`。
- piece-flow plan。
- generated goal 数、line-fill states、roof states、structural candidates。
- ordered simulation の実消去行と after-board。

`GoalsPrunedByBounds` と `PeakFrontier` は、現在の instrumentation が値を測っていない場合 `null` です。`0` と表示して未発生を装いません。

## 実装・回帰

- goal generator: [`TerminalTGoalGenerator.cs`](../src/TetrioParity.Search/Goals/TerminalTGoalGenerator.cs)
- envelope: [`AutoConstructionEnvelopeBuilder.cs`](../src/TetrioParity.Search/Goals/AutoConstructionEnvelopeBuilder.cs)
- fixed well: [`FixedWellLowerBandValidator.cs`](../src/TetrioParity.Search/Goals/FixedWellLowerBandValidator.cs)
- piece lower bound: [`PieceSpecificLineFillLowerBound.cs`](../src/TetrioParity.Search/Goals/PieceSpecificLineFillLowerBound.cs)
- goal model: [`GoalModels.cs`](../src/TetrioParity.Search/Goals/GoalModels.cs)
- Phase 4 回帰: [`Phase4Tests.cs`](../tests/TetrioParity.Search.Tests/Phase4Tests.cs)
- structural oracle 比較: [`Phase5OracleTests.cs`](../tests/TetrioParity.Search.Tests/Phase5OracleTests.cs)

