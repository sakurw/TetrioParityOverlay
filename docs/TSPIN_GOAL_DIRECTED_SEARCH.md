# T-Spin 即時探索と goal-first 構築探索

## 目的と保証範囲

`TetrioParity.Search` は、観測済みの盤面と `CURRENT / NEXT / HOLD` から、次に成立するライン消去付き T-Spin までの構築を探索し、その発火後盤面を直接再計数して現在手を順位付けします。

この探索の「完全」は無制限の全テトリス局面に対する完全性ではありません。次の自動構築モデル内で、指定した全 layer を resource limit なしに列挙できたことを表します。

- 総使用ミノ数は終端 T を含めて `1..MaxTotalPieces`。設定可能範囲は1～7、準備ミノは最大6個。
- 終端は実際に1～3ラインを消す最初の T-Spin。T-Spin Zero は認識モデルには存在しますが、既定の探索終端には含めません。
- 終端前のライン消去は禁止します。
- 各準備ミノは対象行、corner、足場、壁、屋根、配置順または終端 T の回転到達性へ寄与する必要があります。独立した駐車ミノは対象外です。
- 2ミノ以上の構築探索では、T-Spin より下は各段が同じ1列だけ空いた9マス充塡である固定井戸モデルです。準備不要の1ミノ探索にはこの制限を課しません。
- 未知の CURRENT、HOLD、NEXT suffix は推測で補いません。
- movement/spin rule は request で明示し、アプリ既定は `tetrio:SRS+` と `all-mini+` です。

したがって `CompleteAutoScope` は「1ミノの到達可能な消去付きT-spinと、2ミノ以上の自動 goal・自動領域・固定井戸構築モデルを設定上限まで完全探索した」という意味です。任意の中間消去、可変穴列、駐車ミノを含む全盤面探索の完全性ではありません。

この機能は許可されたソロ、リプレイ解析、開発用途を対象とします。

## 探索手法の比較

| 手法 | 完全性と再現性 | TETR.IO ルール統合 | 計算量 | 採否 |
|---|---|---|---|---|
| 全局面の前向き列挙 | 上限内を全列挙すれば完全だが、配置候補と盤面状態の分岐が手数ごとに増える | 自前で厳密に統合可能 | 最大7ミノの主探索には大きすぎる | 主探索には不採用。small-N の forward oracle を検証に限定 |
| goal-first exact | 終端条件から必要セルを逆算し、safe bound と exact cover で枝刈りできる | 既存の NEXT/HOLD、SRS+、spin profile、parity engine を直接共有 | 構築に関係する候補へ限定できる | 採用 |
| beam search / MCTS | beam幅、rollout、乱数に依存し、候補未発見や順位証明不能が残る | 統合可能 | 時間を固定しやすい | 補助ヒューリスティック候補。完全性・Top 5 証明には不採用 |
| 外部 solution-finder | 成熟した操作・setup・spin 探索を利用できる | field/sequence/kick/profile の変換と外部プロセスの版管理が必要 | 外部実装と条件次第 | 必須依存にはしない。アルゴリズム比較とオフライン照合の参考 |

採用構成は `即時Tの前向き到達性探索 + goal-first exact + structural MRV + ordered BFS` です。1ミノだけなら既存盤面に対する有限の移動グラフで解決できるため、構築問題へ変換しません。理由は次の通りです。

- 自動構築モデル内の完全性と停止理由を結果に残せる。
- wall-clock timeout に達しない同じ入力、rule profile、budget から決定的な候補順を得られる。timeout 境界はOS schedulingの影響を受けます。
- CURRENT/NEXT/HOLD と TETR.IO の movement/spin profile を既存 Core と共有できる。
- 長時間処理へ cancellation を伝播し、stage 境界でも確認するため、capture/vision/UI thread から切り離せる。
- 外部プロセス、独自 field encoding、別 kick 定義を権威にしなくてよい。
- small-N だけは独立した forward oracle と候補集合を比較できる。

beam/MCTS の推測値や presentation tie-break は、完全性または `CertifiedTopK` の証明には使いません。
実盤面commitのT-spin検知は探索候補生成とは別の保証段階であり、候補別pose・context付き
回転証拠・到達性・rule評価・地形評価の仕様は
[TSPIN_RECOGNITION_PIPELINE.md](TSPIN_RECOGNITION_PIPELINE.md) に記録します。

## パイプライン

```text
current-board direct assessment
  -> ImmediateTSpinLayer (CURRENT=T / known HOLD=T / known-empty HOLD + NEXT[0]=T)
  -> immediate FirstMove ranking (SAME is also retained for CURRENT=T)
  -> PieceFlowAnalyzer
  -> TerminalTGoalGenerator
  -> AutoConstructionEnvelopeBuilder
  -> LineFillExactCoverSolver
  -> ScaffoldAndRoofSolver
  -> OrderedConstructionVerifier
  -> ReachableLockEnumerator / TSpinRuleEvaluator
  -> UnifiedTerrainTransitionEngine
  -> post-board direct recount
  -> FirstMoveAggregator
  -> layer-boundary certification
```

### 1. 現在盤面と同一 T

探索開始時に現在盤面の地形を直接評価し、今すぐ使えるTを先に探索します。CURRENT=T、使用可能な既知HOLD=T、既知の空HOLDでNEXT先頭=Tの経路を扱います。同じreachability・spin rule・消去シミュレーションで成立した候補は、構築探索を待たずに内部の初手ランキングへ登録します。CURRENT=Tの場合の`SAME`統計も残しますが、表示専用の参考件数ではありません。

既定pipelineの1ミノlayerはこの結果を利用し、固定井戸の仮定、exact cover、構築state/result/memo予算を使いません。構築予算1・極小timeout・NEXT末尾やHOLDが未知の場合も、独立に証明できた即時候補を失いません。2ミノ以上の探索が上限で止まっても、この候補は結果に残ります。呼び出し元の新contextキャンセルは即時探索にも適用します。

1ミノlayerを完了し、その最善候補が品質確定済み・発火後hole 0・`Balanced`かつFullの3ライン消去なら、2ミノ以上を使う未探索
frontierより「少ない総使用ミノ数」で厳密に上位になるため`CertifiedBest`で停止できます。
これは即時T-Spinの最善手1件だけの証明であり、2位以下やTop 5集合の列挙完了を意味しません。
即時候補にholeが残る、1～2ライン消去、`OneSideDisturbed`以下、同順位の可能性が残る、または1ミノlayer自体が未完なら
この短絡は使わず、設定した上限までの探索またはresource stopへ進みます。

### 2. exact piece-flow

`PieceFlowAnalyzer` は盤面候補を作る前に、CURRENT、既知 NEXT、既知 HOLD と1ターン1回までの HOLD を状態遷移させます。

- HOLD なし、既知 HOLD 交換、空 HOLD を別遷移として扱います。
- HOLD 後に実際に置くミノまで plan に含めます。
- terminal T が置かれる turn と総使用ミノ数を plan に記録します。
- 同一 piece-flow state は統合します。
- 既知 prefix に T が到達しなければ盤面探索前に `NoReachableTargetT` を返します。
- NEXT 不足または HOLD 未知なら、既知 prefix だけを探索した後に未知理由を返します。

総使用ミノ数1から設定値まで反復深化します。`MaxTotalPieces=7` は「ちょうど7個」ではなく「最大7個」です。

### 3. terminal goal と自動領域

各 exact piece-flow plan について、終端 T の全回転、全合法 X、safe Y 範囲、T セルを含む1～3本の消去行部分集合を列挙します。goal mask、固定井戸検証、piece-specific lower bound、自動 construction envelope の詳細は [TSPIN_AUTO_SEARCH_REGION.md](TSPIN_AUTO_SEARCH_REGION.md) を参照してください。

使用ミノ数の反復深化は維持し、各layerでは全planを横断して3ライン、2ライン、1ラインの順で
goalを探索します。同じ消去数の向きは下・左右・上の既存順です。全goalの先行生成やsortはせず、
指定消去数のmaskだけを遅延生成します。即時Tの有限lock集合も実消去数の多い順に検証・評価し、
HOLD有無を含む即時候補、ordered verifierが返した終端候補も同じ処理順にします。
これは計算順の変更であり、候補集合の除外や最終`ParityRank`の比較順の変更ではありません。

### 4. 構造探索

`LineFillExactCoverSolver` は対象消去行の不足セルを piece occurrence で exact cover します。配置 signature の事前生成、MRV、同種 occurrence の正準化、memoization を使います。

残り occurrence は `ScaffoldAndRoofSolver` が corner、足場、壁、屋根へ割り当てます。終端 T footprint との重なり、途中 full row、construction relevance を検査します。

`SearchBudget.MaxVisitedStates` と `MaxResults` は `SearchBudgetLedger` により request 全 layer で共有します。`MaxMemoEntries` は各 structural solver invocation の memo 上限です。

### 5. 順序、HOLD、到達性

構造探索が作るのは配置集合です。`OrderedConstructionVerifier` が piece-flow plan に従って実際の順番を決め、subset DP と BFS reachability で次を検証します。

- 各 turn の piece と HOLD action が plan と一致する。
- 各配置が指定 movement profile で spawn から到達できる。
- 衝突しない。
- setup 後に完成行がない。
- terminal T の最後の操作を回転にできる経路がある。
- spin profile で Full/Mini を評価できる。
- 実消去行が goal と一致し、1～3行である。

setup 中の T が先にライン消去付き T-Spin を成立させた場合は、その物理 prefix を early terminal として終了し、未来の planned goal まで継続しません。

構造カタログは占有マスクで同型を除き、順序検証も、到達性の確認後に限って非Tの同一マスク姿勢を代表化します。S/Z/I/Oの回転ラベルだけで初手frontierを増やしません。L/Jの異なるマスク、Tの回転姿勢・最終回転証拠、HOLDの違いは統合しません。

同じ物理手順が別 goal または `PlannedGoal / EarlySetupTSpin` の双方から見つかっても、provenance を除いた `GameplayPathKey` で parity 評価前に request 全体で重複排除します。

### 6. 発火後パリティ

各 verified terminal は必ず `UnifiedTerrainTransitionEngine` を通ります。探索側へ TSS/TSD/TST 別の遷移式は複製しません。

順位の正本は `simulation.AfterBoard` の独立した direct recount です。

1. 発火後盤面で `DeepestColumnAxisSelector` を再実行します。同じ深さなら最も左を選びます。
2. `AdjacentColumnsReferenceRowSelector` で次 frame の基準段を求めます。
3. `CheckerboardParityAnalyzer` でその frame を直接再計数します。
4. even-width side は residue `0/1/3`、odd-width side は `0/1` を受理します。
5. 両側受理を `Balanced`、片側だけを `OneSideDisturbed`、両側不受理を `BothSidesDisturbed` とします。

次のTSD用frameが存在しない場合、今回の遷移が`ExactAffine`で、canonicalなevent frameと
post parityが共通エンジンで検証済みなら、そのframeで同じ式を直接再計数します。
`FrameResolution.Status=ResolvedEventFrame`として評価の基準を明示します。通常のnext frameが
得られる盤面は従来どおりで、未検証のevent軸・床・未来のTSDを補って確定にはしません。
提供画像の再現テストと原因は[品質確定の修正記録](EVENT_QUALITY_AND_NEXT_SEARCH_GUARD.md)を参照。

event axis と発火後の next-frame axis は別の情報です。event axis には request の既知軸を優先し、planned goal では検証済み fixed-well axis を使用できます。early terminal へ未来 goal の軸を流用せず、floor-level で既知軸がない場合に next-frame の左端 tie-break を event 軸として推測しません。

transition が `Invalid` の候補は、direct recount が得られても rank を `Unknown` にして fail closed します。`OutOfScope`、`Ambiguous`、`DirectRecountOnly` でも after-board が確定しnext frameでdirect recountができる場合は、raw transition の診断を保持したまま品質だけを `QualityConfirmed` として利用できます。transition と direct recount が同一の検証済みtarget/event frame・同一値で一致するときは `ExactAffine` です。遷移とnext frameの両方が証明不能なら、探索で候補が見つかっても品質は未確定のままです。

## FirstMove 集約と順位

現在手の識別子は次の5項目です。

```text
UsesHoldBeforePlacement
Piece
Rotation
OriginX
OriginY
```

同じ `FirstMoveKey` に複数の終端経路がある場合、最良の1経路を代表として採用し、全経路数は統計として保持します。`TotalTerminalPathCount` は goal/provenance の重複を除いた物理経路について、ordering で統合された equivalent path 数と final-rotation route 数を含みます。

`ParityRank` は次だけで比較します。

1. 品質が確定している候補を優先。`ExactAffine` と `QualityConfirmed` は同じ確定 bucket。
2. 発火・ライン消去後の盤面全体で、SFinder準拠の`PostSpinHoleCount`が少ない。
3. `Balanced > OneSideDisturbed > BothSidesDisturbed`。
4. 終端Tの実消去ライン数が多い（3 > 2 > 1）。
5. 同じ消去数ならFullをMiniより優先（1ラインではTSS > TSM）。
6. 総使用ミノ数が少ない。

上位項目が同じなら`TST > TSD > TSS > TSM`です。holeは「直上がoccupiedである空セル」の数で、
埋まった穴の全体積ではありません。消去で落下した`Simulation.AfterBoard`の40段全体を数えます。
定義・公式ソース・回帰テストは[SFinder hole評価](HOLE_RANKING_AND_BOARD_CALIBRATION.md)を参照。

同じ `ParityRank` の表示順は、初手の向き **下 → 左右（同順位）→ 上** を最優先し、その後に HOLD 回数、input cost、座標と stable key を使います。この順序はgoal・配置・到達性結果・順序検証の列挙にも反映します。向きの希望は確定性・hole・品質・消去数・総使用ミノ数の順位を逆転させず、未探索候補についての証明にも使いません。現在の scalar reachability graph は入力距離を返さないため、`InputCost=null` は「不明」であり、0入力ではありません。経路数や continuation 数も順位へ入れません。

`TopCandidates` はこの順序で最大5件、かつ互いに異なる `FirstMoveKey` です。

## 完全性と停止条件

| 結果 | 意味 |
|---|---|
| `NoReachableTargetT` | exact な既知 piece-flow prefix に terminal T がない |
| `CompleteAutoScope` | 設定した1..N layer の全 plan、goal、構造、順序を自動構築モデル内で完了 |
| `CertifiedBest` | 完了した layer 境界で、現在の1位が未探索 layer の admissible optimistic rank を厳密に上回る。最善手だけを証明し、Top 5全体は未確定 |
| `CertifiedTopK` | 完了した layer 境界で、現在の5位が未探索 layer の admissible optimistic rank を厳密に上回る |
| `CertifiedParityMax5` | 5つの異なる確定・hole 0・`Balanced`・Fullの3ライン消去の first move があり、各勝者より浅い layer が完了。未列挙の同順位候補は残り得る |
| `UnknownCurrentPiece / UnknownHold / UnknownQueueSuffix` | 未知情報を推測せず、既知 prefix だけを扱った |
| `UnsupportedMovementRules / UnsupportedSpinRules` | result contract の予約値。現行 `GoalDirectedTSpinSearch` 自体にはこの値を送出する分岐はない |
| `NodeLimitReached / MemoryLimitReached / TimeLimitReached` | resource limit により暫定終了 |
| `CancelledByNewerContext` | 新しい decision context に置換された |

現在の一般 `CertifiedBest` / `CertifiedTopK` bound は layer 境界だけで作ります。exact piece-flow の layer `d` が完全終了したとき、未探索の物理経路は `d+1` 個以上を使うため、未探索 frontier 全体を楽観的に

```text
quality confirmed + 0 post-spin holes + Balanced + 3 cleared lines + Full + total pieces (d + 1)
```

と評価します。1位がこの上限を**厳密に上回る**場合は `CertifiedBest`、5位が厳密に上回る場合は `CertifiedTopK` です。同順位の可能性がある場合は確定しません。incomplete layer、unknown piece-flow、resource stop ではこの証明を出しません。beam score、HOLD、input、座標は bound に混ぜません。

`IsBestCertified` は候補が1件以上あり、自動探索範囲内でその候補の最高 `ParityRank` が確定した場合だけtrueです。`IsTopFiveCertified` は候補が1件以上あり、返却された最大5件の順序付き集合が確定した場合だけtrueです。`CertifiedBest` は前者だけを満たし、`TieSetFullyEnumerated` もfalseのままです。候補0件の `CompleteAutoScope` は探索完了ではあっても、存在しない最善手・Top 5を確定済みとは扱いません。

`CertifiedParityMax5` は品質確定済み・hole 0・最高品質 `Balanced`・Fullの3ライン消去の異なる初手を5件確認した条件です。同率候補の全件列挙や表示tie-break後の順序付きTop 5は保証しないため、`IsBestCertified=true` でも `IsTopFiveCertified=false` です。holeが残る5候補では成立しません。

`FrontierUpperBound` は結果へ残り、証明の再検証に使えます。`GoalsPrunedByBounds` と `PeakFrontier` は未計測なら `null` であり、0件を意味しません。

## resource limit と cancellation

- 実時間`TimeLimit`は100msです。即時Tの有限移動グラフ探索を先に完了して候補を保持しますが、その経過時間も同じ100msから差し引き、残りだけを構築探索へ渡します。即時段階で予算を使い切ったら構築へ進みません。goal、structural、orderingへlinked cancellationを伝播し、NEXT変化・新contextのtokenは即時段階も中断します。`PieceFlowAnalyzer.Analyze`自体はtokenを受けず前後で確認します。キャンセルは協調的なため、`TimeLimit`以内の実経過時間を保証しません。100ms待ってから処理や表示を始める仕様ではありません。
- `OperationCanceledException` を処理する時点で、timeout token が要求済みかつ呼び出し元 token が未要求なら `TimeLimitReached`、それ以外は `CancelledByNewerContext` です。両 token の「どちらが先だったか」という時系列は記録しません。
- request-wide structural state/result budget を使い切ると `NodeLimitReached` です。
- structural memo 上限到達では新規キャッシュ追加だけを止め、state/result/time上限内で未キャッシュ探索を続けます。未登録を探索済み扱いせず、memo有無で完全性を変えません。`MemoryLimitReached` は旧版/custom componentとの結果互換のため残します。
- goal は決定的な順序のまま遅延列挙し、停止後に使わない goal を先行生成しません。lower-band 判定は同じ盤面・fill-bottom 行ごとに再利用します。
- piece-specific line-fill lower bound は1回の計算につきcollection entryを累計4,096件までに制限し、各piece・signature・DP stateの反復で同じcancellation tokenを確認します。結果は `Exact` / `ProvenImpossible` / `InconclusiveBudget` の三値です。`ProvenImpossible` だけがgoalを除外し、`InconclusiveBudget` は `ceil(未充足line cell数 / 4)` という常にadmissibleな下限へfail-openします。このためDP予算切れを「構築不能」の証明として誤用しません。従来のnullable interfaceを実装するcustom lower boundは従来経路のままです。
- structural placement catalog と goal 固定の dependency anchor は1 solve内で再利用します。line-fill と scaffold の成功leafはいずれもstate予算へ数える一方、transposition memoへは追加しません。これにより中間partialだけが無制限に蓄積される経路をなくしつつ、成功leafでmemo上限を消費しません。最後の1ミノで全required cellを覆えない、または最終static-support条件を満たせない分岐はterminal state生成前に除外します。
- 既定concrete pipelineではSAME-currentとordered verificationが到達性結果をrequest単位で最大16件だけ共有します。特にCURRENT=Tの同一初期盤面をlayer 1で再度BFSしません。上限到達後は新規entryを保存せず再計算するため、cache容量は固定され、hitの有無は探索結果と完全性を変えません。constructorへ独自reachabilityを渡したconcrete componentを含め、custom component間では共有せず、異なる列挙意味論を混在させません。
- Node/Memory stop は停止した structural invocation の diagnostics を含めて返します。timeout/caller cancellation では進行中 layer が結果へ戻らないため、返却済み layer の候補と作業量だけが観測下限として残ります。いずれも完全探索済みとは表示しません。

これらは一時割当と不要な枝を減らす最適化であり、3ミノ以内の全局面を既定budgetで完了する
保証ではありません。回帰用の複雑な`MaxTotalPieces=3`盤面では、即時候補を初手ランキングにも保持し、
構造状態を1,000未満に抑えても`NodeLimitReached`で暫定終了します。候補が表示されていても、
`CompleteAutoScope`または該当certificateがない限り未探索範囲は残ります。

## ベンチマーク

`benchmarks/TetrioParity.Search.Benchmarks` は harness 自体ではなく、実際の `GoalDirectedTSpinSearch.Search` を呼びます。

既定値は短い smoke run 用です。

```powershell
dotnet run --project benchmarks/TetrioParity.Search.Benchmarks -c Release -- `
  --samples 3 `
  --warmup 1 `
  --timeout-ms 250 `
  --max-states 2500 `
  --max-results 100 `
  --max-memo 1000
```

記録用には同じマシンが空いている状態で、少なくとも10 sample/scene を使います。

```powershell
dotnet run --project benchmarks/TetrioParity.Search.Benchmarks -c Release -- `
  --samples 10 `
  --warmup 1 `
  --timeout-ms 250 `
  --max-states 2500 `
  --max-results 100 `
  --max-memo 1000 `
  --source-revision "<commit-or-working-tree-id>" `
  --output artifacts/tspin-search-benchmark.json `
  --no-stdout
```

固定 corpus は次の3種類です。

- CURRENT=T の低い即時 TSS fixture。
- 3段固定井戸と既知 HOLD=T。
- 浅い非対称盤面で、T が既知 queue prefix の後方にあるケース。

各 scene を `MaxTotalPieces=1..7` で測定します。JSON は raw sample、scene/N別集計、N別集計を持ち、次を実測値として保存します。

- `Stopwatch` ticks と elapsed milliseconds。
- `GC.GetAllocatedBytesForCurrentThread` の sample 内差分。
- completeness、stop reason、diagnostic、frontier bound。
- SAME、FIRST、PATH、GOAL。
- 全 `SearchLayerMetrics`。未計測値は `null` のまま保持。
- request-wide structural states/results。timeout/cancellation が進行中 layer の diagnostics を返せない場合は `null`。
- `workMetricsComplete`。`false` の sample では、SAME/FIRST/PATH/GOAL と layer work の数値も返却済み layer だけの観測下限。
- Top 5 の semantic rank、first move、path count。
- 全 search protocol 終了時点の process-lifetime peak working set と GC heap/committed bytes。
- 40行の bottom-up row masks、HOLD可否、piece flow。JSON単体から盤面入力を再構成可能。
- source revision、Search/benchmark assembly SHA-256、OS/process architecture、CPU識別子。
- corpus全体のstage exercise集計。SAME、goal、line-fill、roof、structural、ordering、terminal reachability、parity ranking、first-move aggregationの必須stageが0ならrunを失敗させる。

P50/P95/P99 は raw ticks に対する nearest-rank です。sample 数が小さいと、特に P95/P99 はほぼ最大値になり、分布の統計的保証にはなりません。既定3 sample/scene は機能確認用であり、性能保証用ではありません。

allocation は同一 thread で search が割り当てた managed bytes で、保持メモリや process RSS ではありません。process peak は全 run、JIT、warm-up、runtime を含む単一値で、N別またはsample別 peakではありません。

request-wide work の集計は、値を取得できた sample 数、取得できなかった sample 数、取得できた sample だけの合計を分けます。進行中 stage が cancellation された際の未観測作業量を0と推測しません。その他の work 合計にも complete/incomplete sample 数を併記し、`workMetricsComplete=false` の数値を全作業量とは扱いません。

各深さで同じ時間・state・result・memo budget を使うため、N間の値は「同じ運用上限内で観測したコスト」です。無制限探索の漸近的な増加率ではありません。timeout/resource stop は成功 sample へ読み替えず、stop reason ごとの件数で分離して解釈します。

現行APIでは `StopReason` は `Completeness` のaliasなので、両JSONフィールドと両集計は同じ値です。将来のモデル分離に備え、schema上は明示的に両方を保持します。`NodeLimitReached` の下位要因がstate上限かresult上限かは `diagnostic` で確認します。

## 実装・検証箇所

- 探索制御: [`GoalDirectedTSpinSearch.cs`](../src/TetrioParity.Search/Planning/GoalDirectedTSpinSearch.cs)
- layer compose: [`GoalDirectedSearchLayerExplorer.cs`](../src/TetrioParity.Search/Planning/GoalDirectedSearchLayerExplorer.cs)
- 順位と集約: [`FirstMoveAggregator.cs`](../src/TetrioParity.Search/Ranking/FirstMoveAggregator.cs)
- direct recount: [`PostSpinParityEvaluator.cs`](../src/TetrioParity.Search/Ranking/PostSpinParityEvaluator.cs)
- Phase 2～7 回帰: [`tests/TetrioParity.Search.Tests`](../tests/TetrioParity.Search.Tests)
- small-N forward oracle: [`ForwardStructuralOracle.cs`](../src/TetrioParity.Search/Oracle/ForwardStructuralOracle.cs)
- 実ベンチ: [`TetrioParity.Search.Benchmarks`](../benchmarks/TetrioParity.Search.Benchmarks)

## 一次資料

- [TETR.IO mechanics FAQ](https://github.com/tetrio/faq/blob/main/mechanics.html): SRS と TETR.IO mechanics の公式説明。
- [TETR.IO issue #626](https://github.com/tetrio/issues/issues/626): kickset によって Full/Mini 結果が変わり得る具体例。規範仕様ではなく、profile を固定値にしない理由を確認する資料。
- [solution-finder](https://github.com/knewjade/solution-finder): piece operation、setup、spin 等を探索する外部 CLI の一次資料。
- [solution-finder releases](https://github.com/knewjade/solution-finder/releases): 外部照合に使う場合の版確認先。
