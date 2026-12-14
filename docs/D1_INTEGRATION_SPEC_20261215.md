# D1 の組み込み仕様（2026-12-15、案）

対象は、`docs/DISPLAY_PLAN_20261215.md` の段階 D1（v0 の表示）です。
`tools/EdgeVerify` にある b8d1 の根の値（`m5c-e1root`）を製品のコードに移し、オーバーレイに P_1〜P_5 を出すまでの設計を書きます。
コードの骨組みは `docs/d1-skeleton/` に `.cs.txt` で置きました（どのプロジェクトにも入っていません）。

## 要約

- **出す値は b8d1 の根の値です。** ビーム幅8で、今のミノとネクスト1個を読みます。E1 で合否の基準を満たしたのはこの設定だけです（§10.10c の E1）。b8d3 と b16d5 は P_4・P_5 で基準を外れたので、D1 では表示に使いません。
- **移すのは4つのファイルの一部、製品側で約 1,900行（見積もり）です。** ネット（fp32 と int8）、特徴の計算、手の生成、根の探索を `TetrioParity.Search` に置きます。`m5c-search` の `Query`、ベンチ、CPU 負荷の計測は移しません。
- **7種1巡の残りは、今のアプリのどこにもありません。** `SevenBagSequenceConstraint` は製品の経路で使われておらず、呼んでいるのはテストだけです。NEXT の流れから残りを追う小さいクラスを新しく足します。
- **残りが決まらない間は、候補（最大8個）ごとに計算して平均し、「袋?」の印を付けます。** 途中から見始めた場合、候補が1つになるまでのミノ数は中央値10個、90% 点 17個です（シミュレーション、4.2）。
- **精度は fp32 を基本にし、候補を平均するときだけ int8 を使う案です。** fp32 の b8d1 は p95 21.8ms で、基準の 100ms に収まります。fp32 は Python と小数2桁が 100% 一致し、int8 は 95.8% です。
- **合格の判定は、E1 の 546 の開始状態で EdgeVerify の出力と一致することです。** fp32 は最大差 1e-6 以下、小数2桁は全部一致を求めます。
- 決めてほしいことは6つあります（11章）。最初に要るのは「重みファイルを git に入れるか」と「HOLD を使った後の根の扱い」です。

## 調べ方

- 読んだ文書: `DISPLAY_PLAN_20261215.md`（全体）、`CONTINUATION_RESEARCH_GOALS.md` §10.10c の 2026-12-15 の追記（C# 実行時、E1 の根の値の C# 化、E1）。
- 読んだコード（読むだけ）:
  - `tools/EdgeVerify`: `M5cE1Root.cs`、`M5cRuntime.cs`、`M5cFast.cs`、`FastReach.cs`（全部）、`FullBoard.cs`（冒頭と `FullBoardMoves`・`Expand`）
  - Engine: `LatestDecisionAnalysisCoordinator.cs`（構成・`ObserveNext`・`Submit`・`Invalidate`・`ProcessAsync` の冒頭・`Publish`・`DisposeAsync`）
  - Desktop: `LiveDecisionSearchBridge.cs`（全部）、`OverlayWindow.xaml`（欄の構成）、`OverlayWindow.xaml.cs`（`Present` の冒頭）、`DecisionAnalysisPresentation.cs`（公開メンバーの一覧）
  - ピースの流れ: `PieceFlowModels.cs`、`PieceFlowNextReducer.cs`、`PieceFlowSnapshotProjector.cs`、`CausalPieceFlowHistory.cs`、`SevenBagSequenceConstraint.cs`（全部）
- 見たデータ: `benchmarks/results/e1-csharp-root-20261215.json`、`benchmarks/results/m2/e1cs/` の入力と出力、`benchmarks/results/m2/m5c2-models/A_m5c2_final_seed0-f32/`。
- 実行したもの:
  - e1cs のファイルの読み出しとハッシュの計算
  - 7種1巡の候補の数のシミュレーション（4.2）
  - 骨組みのコンパイルの確認（`src/` の外の一時フォルダで、ビルド済みの DLL を参照。エラー0）
- 既存のファイルは変えていません。「見積もり」と書いた数字は未計測です。

## 1. D1 で出すもの

| 項目 | 内容 |
|---|---|
| 値 | P_1〜P_5。行き止まりまでに T-spin を n 回以上できる確率（このツールの読みで打ったとき） |
| 探索 | b8d1。ビーム幅8、読むのは今のミノとネクスト1個 |
| ネット | M5c v2（`A_m5c2_final_seed0`）。特徴 155個、全結合 155→1024→1024→1024→1024→5、出力はシグモイド |
| 段階 | 1つだけ。計算が終わったら1回出す |
| 丸め | `floor(x × 100 + 0.5) / 100`（表示の側） |

- `DISPLAY_PLAN` の 3.4 は S0・S1・S2 の3段階でした。E1 の結果で、深い探索（b8d3・b16d5）の根の値は P_4・P_5 で実際より低く出ると分かりました。D1 は b8d1 の1段階にします。
- 深さとビーム幅は引数に残します。b8d3 の正解の値（`cs-fp32-b8d3.f32`）もあるので、深さ3 の一致も同じテストで確かめられます。
- `m5c-search` の表示（`Query`、ビーム64、k=0）とは定義が違います。次の既知のミノで全部の筋が行き止まりになるとき、E1 は1つ前の段の値を残し、`Query` は 0 にします（実戦の根で3つ）。D1 は E1 の定義に合わせます。

## 2. 移す部品

### 2.1 ファイルごとの仕分け

| 元のファイル | 移すもの | 落とすもの | 移す先（`src/TetrioParity.Search/ContinuationValue/`） |
|---|---|---|---|
| `M5cRuntime.cs`（707行） | 定数 `MAXN`・`HOLD_EMPTY`・`NF`、`Features`、`Key`、`Mlp`（`Load`・`Evaluate`・`Kernel`・`Mad`） | `Eval`、`Search`、`Stats`、`Summ`、`Level`、`EvalLevel`、`Query`、`Verbose`、環境変数 `M5C_KB` の分岐 | `ContinuationValueNet.cs`、`ContinuationRootSearch.cs`（`Key`） |
| `M5cFast.cs`（584行） | `INet`、`EvalKeys`、`MlpQ`（構成・`Items`・`Evaluate`・`QuantRow`・`St`・`KernelQ`） | `CapExpanded`、`BestRootChild`、`V5`・`NetCache`、`QCheck`、`Root`、`DistinctBoards`、`IndepRoots`、`SeqRoots`、`Bench`、環境変数 `M5C_QLAYERS` | `ContinuationValueNet.cs`、`ContinuationRootSearch.cs`（`EvalKeys`） |
| `M5cE1Root.cs`（346行） | `E1Node`、`E1Query`、`E1Stats` の回数の部分 | `CpuSampler`、`GetSystemTimes`、`LatSumm`、`E1Root`（コマンド）、`probe` | `ContinuationRootSearch.cs` |
| `FastReach.cs`（302行） | 静的な表の構築（`Cells`・`Kicks`・`Upgrade`）、`Legal`、`Occupied`、`Moves` | `Placements`、`PoseCells`、`ThreadTable`、環境変数 `EDGEVERIFY_IKICK_FIX` | `ContinuationMoveGenerator.cs` |
| `FullBoard.cs`（288行） | `FullBoardMoves`（天井の判定と `FbKey` の重複除き） | `Expand`、`FbChild`、`FullBoardVerify`・`Sample`・`Expand` のコマンド | `ContinuationMoveGenerator.cs` |
| `Pilot.cs` | `Move` の形（盤面・最大の行・種類）、`Ceiling = 20` | ほか全部 | `ContinuationMoveGenerator.cs` |

### 2.2 製品に置くクラス

| クラス | プロジェクト | 役割 | 骨組み |
|---|---|---|---|
| `ContinuationFeatureEncoder` | Search | 特徴 155個の計算 | `ContinuationValueNet.cs.txt` |
| `ContinuationValueModel`、`Fp32ValueNet`、`Int8ValueNet` | Search | 重みの読み込み、一括推論 | 同上 |
| `ContinuationMoveGenerator` | Search | 1盤面 × 1ミノの子の列挙 | `ContinuationMoveGenerator.cs.txt` |
| `ContinuationRootSearch`、`ContinuationRootRequest`・`Result` | Search | b8d1 の根の値。公開 API | `ContinuationRootSearch.cs.txt` |
| `SevenBagRemainderTracker` | Tracking | 7種1巡の残りの候補 | `SevenBagRemainderTracker.cs.txt` |
| `ContinuationProbabilityTelemetry`・`Request` | Engine（Models） | 結果の入れ物 | `ContinuationProbabilityTelemetry.cs.txt` |
| `ContinuationProbabilityCoordinator` | Engine（Realtime） | 最新の1件だけを計算して公開 | `ContinuationProbabilityCoordinator.cs.txt` |
| `ContinuationProbabilityPresentation` | Desktop | 文字列と印 | `ContinuationProbabilityPresentation.cs.txt` |

- 参照の向きは今のままで足ります（Search → Core、Engine → Search、Tracking → Engine、Desktop → 全部）。
- `Search` には `TetrioParity.Search.Tests` と `TetrioParity.Engine` への `InternalsVisibleTo` が既にあります。

### 2.3 移すときに変えること・変えないこと

| 点 | 扱い | 理由 |
|---|---|---|
| 子の順序（`FastReach` の幅優先の順、`FullBoardMoves` の重複除き） | 変えない | ビームの同点の順が子の順で決まります。変えると EdgeVerify と値が合わなくなります |
| 重複除きの鍵が（盤面、種類、最大の行） | 変えない | 盤面が同じでも最大の行が違う子は2つ残ります。E1 と同じです |
| P_1〜P_5 の5本の探索を同時に進める | 変えない | 手の生成とネットの一括推論を共有するためです |
| `Moves` の `yield return` | ループに直してよい | 値は変わりません。割り当てが減ります |
| I の壁蹴りの表の選び方 | 引数にする | 2.4 |
| `Mlp` の作業用の配列をインスタンスが持つ | そのまま。「同時に呼ぶのは1人」を契約にする | ワーカーは1本です（5章） |
| `threads` の上限8 | そのまま | 測定が8スレッドまでです |

### 2.4 I の壁蹴りの表

- v2 のネットは、Core の今の表（L→0 と L→2 が入れ替わった表）で作った手で学習しています。
- `FastReach` は Core から表を読みます。D0 で Core を直すと、移したコードの手が黙って変わります。
- 移す先では、表を `ContinuationRulesTable`（`AsTrainedM5c2` / `TetrioCorrected`）で明示します。両方の行をコードの中の定数から作り、Core の表がどちらと同じかを起動時に確かめます。
- 重みの横の `model.json` に `RulesId` を書き、生成器の `RulesId` と違えば計算を始めません（6章）。

## 3. 公開 API

### 3.1 入力（`ContinuationRootRequest`）

| 項目 | 型 | 内容 |
|---|---|---|
| `Rows` | `ushort[40]` | 確定した盤面。行 y のビット x、y=0 が底。落下中のミノは含めない |
| `Current` | 0〜6 | 今のミノ。順は I J L O S T Z（`(int)CellKind − 2`） |
| `Hold` | 0〜7 | HOLD のミノ。7 は空 |
| `HoldUsed` | bool | このミノで既に HOLD を押したか |
| `Next` | 0〜6 の列、最大5個 | ネクスト。D1 が読むのは先頭の1個 |
| `RemainingBagHypotheses` | 1〜127 の列、1〜8個 | 7種1巡の残りの候補（3.2） |

- アプリの型から作る入口は `ContinuationRootRequest.TryCreate(SearchBoard, CellKind, CellKind?, bool, IReadOnlyList<CellKind>, IReadOnlyList<int>, out request, out reason)` です。作れないときは理由の文字列を返します。

### 3.2 7種1巡の残りの定義

- 「`Next[0]` が配られる直前に、今の1巡でまだ配られていないミノの集合」です。ビット p がミノ p。127 は `Next[0]` から新しい1巡が始まることを表します。
- 今のミノと HOLD のミノは、どちらも配られた後として数えます。こう決めると、HOLD を使ったかどうかで定義が変わりません。
- EdgeVerify の `bag0`（今のミノを含む残り）とは、`RemainingBagFromE1Bag0(bag0, current)` で行き来できます。`bag0` から今のミノを抜き、空なら 127 にします。`E1Query` の `after[0]` と同じ値です。

### 3.3 HOLD を使った後の根

| 状況 | 根で作る子 |
|---|---|
| `HoldUsed = false` | E1 と同じ。今のミノを置く子。HOLD が空なら「今のミノを HOLD に入れる」子、HOLD が別のミノなら「HOLD のミノを置く」子 |
| `HoldUsed = true` | 今のミノを置く子だけ。子の HOLD は入力の `Hold`、子の残りは `after[0]` |

- `HoldUsed = true` の扱いは、E1 にない追加です。空の HOLD に入れた場合も、入れ替えた場合も、「今のミノを置く・HOLD はそのまま」で同じ子になります。
- 2段目（ネクストの1個目）からは E1 と同じです。
- この根の値と実際の割合の差は測っていません（12章）。

### 3.4 出力（`ContinuationRootResult`）

| 項目 | 内容 |
|---|---|
| `Mean` | P_1〜P_5。候補が1つならその値、複数なら単純平均 |
| `Min`、`Max` | 候補の中の最小・最大（候補が1つなら `Mean` と同じ） |
| `BagHypotheses` | 候補の数 |
| `DepthUsed`、`Beam` | 実際に読んだ深さ（`min(Depth, Next.Count)`）とビーム幅 |
| `PrecisionUsed` | fp32 / int8 |
| `IsDeadEnd` | 根に子が1つもない（値は全部 0） |
| `NetEvaluations`、`MoveCalls`、`Children`、`Elapsed` | 診断用 |
| `ModelId`、`RulesId` | 重みと規則の版 |

### 3.5 端の場合

| 場合 | 扱い |
|---|---|
| ネクストが0個 | 深さ0（今のミノだけ）で計算し、`DepthUsed = 0` を返す |
| 20行目以上にマスがある | 弾かない。子が出なければ行き止まりで 0 |
| 候補が `Next` と矛盾（`Next[0]` が残りにない） | `TryCreate` が失敗。理由は「袋の同期待ち」 |
| 候補が9個以上 | 計算しない。理由は「袋の位置を確認中」 |
| P_{n+1} > P_n | 値はそのまま返す。v2 のネットは5本の出力が独立です（11章の5） |

## 4. 7種1巡の残りをどこから取るか

### 4.1 今のアプリの状態

- `CausalPieceFlowSnapshot` にあるのは、今のミノ・HOLD・HOLD を使えるか・ネクスト・epoch の番号です。7種1巡の位置はありません。`HypothesisCount` は HOLD の解釈の候補の数で、7種1巡とは別です。
- `SevenBagSequenceConstraint`（Vision）は、使ったミノの集合の候補を 128個の真偽で持つ仕組みです。`src/` の中に呼び出しはなく、使っているのは `tests/TetrioParity.Vision.Tests/Program.cs` だけです。
- そこで、NEXT の流れから残りを追うクラス `SevenBagRemainderTracker` を Tracking に足します。考え方は `SevenBagSequenceConstraint` と同じです。

### 4.2 追い方

1. `CausalPieceFlowHistory.BeginEpoch` を呼ぶ場所（`LiveRecoveryCoordinator.cs` の6か所）で、追跡も最初に戻します。最初は「どの位置か分からない」（候補 127個）です。
2. `LiveBoardObservationCoordinator.ApplyLiveNextObservation` で `history.ObserveNext` が true を返した後に、同じ NEXT の列を渡します。
3. 最初の列は、全部のミノを順に入れます。2回目からは、前の列をずらして重なる最小のずれ s を探し、新しく現れた s 個だけを入れます。
4. 重なりが見つからないとき、またはどの候補にも合わないミノが来たときは、最初に戻して今の列を入れ直します（回数を診断に出します）。
5. 候補は「列の最後のミノまで使った集合」で持ちます。出すときに列を逆にたどり、`Next[0]` の直前の残りに直します。

候補の数（シミュレーション、位置不明から始めて 20,000回）:

| 見えたミノの数 | 候補の最大 | 候補の平均 |
|---:|---:|---:|
| 5 | 8 | 6.3 |
| 6 | 7 | 4.9 |

- 候補が1つになるまでのミノの数は、中央値 10、90% 点 17、99% 点 25、最大 41 でした。
- ネクスト5個が見えた時点で候補は8個以下です。上限8 で、最初の列から計算できます。

### 4.3 ゲームの最初から見ているとき（任意の追加）

- 開始・リトライの epoch の最初の手番で、HOLD が空・今のミノが分かっている・まだ1つも置いていないなら、配られたのは今のミノだけです。残りは「127 から今のミノを抜いた集合」に決まります（`TrySeedFirstTurn`）。
- これを入れると、最初から見ている対戦では最初の手から候補が1つになります。
- カウントダウン中の NEXT の見え方（1個目が NEXT の先頭にある間の列）を実機の記録で確かめてから入れます。確かめるまでは 4.2 だけで動かします。

### 4.4 決まらないときの扱い

| 状況 | 扱い | 表示 |
|---|---|---|
| 候補が1つ | その残りで計算 | 値 |
| 候補が2〜8個 | 候補ごとに計算して平均。手の生成は共有 | 値 + 「袋?」。ツールチップに最小〜最大 |
| 候補が9個以上、または0個 | 計算しない | 「—」と「袋の位置を確認中」 |
| 追跡の列の先頭が `flow.Next` の先頭と合わない | 計算しない | 「—」と「袋の同期待ち」 |

- 平均は単純平均です。候補ごとの確からしさの重みは付けません。
- 平均した値の精度は測っていません。残りはネットの入力 8個（7ビットと個数）にしか効かないので、候補の間の差は `Min`・`Max` で見えるようにします。

## 5. スレッドと取り消し

### 5.1 構成（`ContinuationProbabilityCoordinator`）

| 点 | 設計 | 既存との対応 |
|---|---|---|
| 置き方 | 別のクラス。既存の `LatestDecisionAnalysisCoordinator` には足さない | `DISPLAY_PLAN` 4章の7 |
| 待ち行列 | 容量1、古いものを捨てるチャンネル | `_work` と同じ |
| ワーカー | 1本。専用スレッド、優先度 `BelowNormal` | 継続性のワーカーと同じ扱い |
| 番号 | `ContextId` を投入・無効化のたびに進める | 同じ |
| 公開 | `Updated` イベント。`ContextId` が最新のときだけ | `Publish` と同じ |
| 重複 | 盤面・今のミノ・HOLD・HOLD 使用・ネクスト・残りの候補が同じなら、やり直さない | `DecisionFingerprint` と同じ考え方 |

### 5.2 止める合図

| 合図 | 呼ぶ場所 | 動き |
|---|---|---|
| 新しい投入 | `LiveDecisionSearchBridge.ScheduleDecisionAnalysis`。既存の `coordinator.Submit(request)` の直後 | 動いている計算を止め、新しい番号で積む |
| 無効化 | `LiveDecisionSearchBridge.InvalidateDecisionAnalysis` | 止めて「出せない（理由）」を返す |
| NEXT の変化 | `LiveObservationCoordinator.cs` の `Decisions?.ObserveNext(next)` の隣 | 止めて「NEXT変化 / 確定待ち」にする |
| 終了 | `DisposeAsync` | 番号を進め、チャンネルを閉じ、ワーカーを待つ |

- 止め方: 探索の段の切れ目と、候補の切れ目で `CancellationToken` を見ます。b8d1 は1回 5〜22ms（中央値〜p95）なので、段の途中では見ません。
- 止まった計算の結果は捨てます。前の局面の値は残しません（計算中は「—」）。

### 5.3 並列数

- 探索の中の並列（`Parallel.For`）は、スレッドプールのスレッドで動きます。ワーカーの優先度 `BelowNormal` はそこに引き継がれません。
- 並列数は設定にし、初期値は 4 にします。実測は8スレッドの値だけです。4スレッドの時間は 10章の手順8 で測ります。
- `ContinuationRootSearch` とネットは、同時に呼ぶのは1人だけです。コーディネータのワーカー以外から呼びません。
- UI スレッドでは文字列を入れるだけです。ウィンドウの最前面化とフォーカスの移動はしません（`ShowActivated="False"` のまま）。

### 5.4 投入の前の条件（ブリッジ）

既存の待ち（盤面の確定、HOLD の確認、CURRENT の確認、NEXT の確定）に加えて、次を見ます。

| 条件 | 満たさないとき |
|---|---|
| ピースの流れがある（`flow` が null でない） | 「出せない」 |
| HOLD が分かっている（`HoldUnknown == false`） | 「HOLD確認待ち」 |
| HOLD を使えるかが分かっている（`HoldAvailabilityKnown`） | 「HOLD確認待ち」 |
| 残りの候補が1〜8個で、列の先頭が合う | 4.4 |
| 重みが読めている | 「モデルなし」 |

- `HoldUsed` は `HoldAvailabilityKnown && !HoldAvailable` です。
- 既存の探索は HOLD が不明でも進みます。継続確率は HOLD がネットの入力なので、不明なら出しません。

## 6. 重みファイル

### 6.1 今の形

`benchmarks/dump_mlp_weights.py` の出力です。場所は `benchmarks/results/m2/m5c2-models/A_m5c2_final_seed0-f32/`（git の管理の外）。

| ファイル | 大きさ | 内容 |
|---|---:|---|
| `mlp.json` | 646 バイト | 層ごとの入力数・出力数・ファイル名 |
| `layer0.weight.f32` / `.bias.f32` | 634,880 / 4,096 | 155 → 1024 |
| `layer1〜3.weight.f32` / `.bias.f32` | 各 4,194,304 / 4,096 | 1024 → 1024 |
| `layer4.weight.f32` / `.bias.f32` | 20,480 / 20 | 1024 → 5 |
| 合計 | 13,255,322 バイト | float32、リトルエンディアン、重みは出力 × 入力の行優先 |

### 6.2 製品での形と場所

- 形は変えません。同じフォルダに `model.json` を1つ足します。EdgeVerify と同じファイルを読むので、変換の誤りが入りません。

| `model.json` の項目 | 値（m5c2 の場合） |
|---|---|
| `modelId` | `m5c2-seed0` |
| `rulesId` | `srsplus-allminiplus-ikick-core20261215` |
| `encoding` | `A155` |
| `source` | `A_m5c2_final_seed0.pt` |
| `layers[]` | `mlp.json` の内容 + ファイルごとの SHA-256 |

- 場所は、実行ファイルの隣の `assets/models/m5c2-seed0/` にします（スキンの `assets/skins/` と同じ並び）。Desktop のプロジェクトに `Content`・`CopyToOutputDirectory` で入れます。
- 13MB を git に入れるかは判断待ちです（11章の1）。

### 6.3 読み込み

1. ライブの開始のときに、バックグラウンドで1回読みます。UI スレッドでは読みません。
2. 大きさ（入力数 × 出力数 × 4）と層のつながり（155 → … → 5）を確かめます。
3. SHA-256 を確かめます。
4. fp32 の詰め直し（16出力ごとの並び）をし、AVX-VNNI があれば int8 の重みも作ります。
5. 生成器の `RulesId` と `model.json` の `rulesId` を比べます。
6. どこかで失敗したら、継続確率だけを止めます（欄は「—」と「モデルなし」）。ほかの機能には触りません。

- 読み込みの時間とメモリは未計測です。fp32 の詰めた重みが約 13MB、int8 が約 3MB（1024 × 1024 × 3 バイト、見積もり）です。

## 7. int8 と fp32

E1 の 546 の開始状態、b8d1、8スレッド、CPU 負荷 39〜40%（ほかの作業中）の実測です。

| 項目 | fp32 | int8（AVX-VNNI） |
|---|---:|---:|
| 時間 中央値 / p95 / p99 / 最大 | 8.7 / 21.8 / 30.8 / 47.1 ms | 4.9 / 9.6 / 13.5 / 19.4 ms |
| ネットの評価の回数 中央値 / p95 / 最大 | 210 / 602 / 1,200 | 212 / 579 / 1,229 |
| Python fp32 との最大差 | 7e-7 | 0.016 |
| 小数2桁が同じ値の割合 | 100% | 95.8% |
| P_1〜P_5 が全部同じ根の割合 | 100% | 85.7% |
| 平均のずれ | 0 | +0.0001 |
| 要る CPU の命令 | AVX2（FMA があれば使う） | AVX-VNNI |

- int8 の P ごとの一致は 99.1 / 96.3 / 95.2 / 93.8 / 94.3% です。ずれるのは主に P_2〜P_5 です。
- 時間の約 95% はネットの計算です（fp32 の中央値で 8.26ms / 8.7ms）。手の生成は中央値 0.37ms です。

案:

| 状況 | 使う精度 | 理由 |
|---|---|---|
| 残りの候補が1つ | fp32 | p95 21.8ms で基準（100ms）に収まります。E1 の合否を測った値と小数2桁が同じです |
| 候補が2〜8個（平均する） | int8 | 評価の回数が候補の数だけ増えます。8個で fp32 は p95 約 174ms、int8 は約 77ms（どちらも見積もり）。「袋?」の印が付く値なので、0.016 の差は表示の意味を変えません |
| AVX-VNNI がない | fp32 だけ | int8 は作れません |
| 設定で固定 | fp32 / int8 | プレイ中の実測で fp32 が重いときに切り替えられるようにします |

- int8 を全部に使う案もあります（時間が半分）。その場合、14% の根で P のどれかが1目盛りずれます。E1 の合否は fp32 相当の値で測ったので、int8 の値での測り直しが要ります。

## 8. アプリ側の配線（実装のときに触る既存のファイル）

| ファイル | 足すこと |
|---|---|
| `Engine/Models/Observations.cs` | `AnalysisSnapshot` に `CurrentContinuationProbability` |
| `Desktop/Live/LiveAnalysisRuntime.cs` | コーディネータと追跡の入れ場所 |
| `Desktop/Live/LiveRecoveryCoordinator.cs` | 開始と終了、`BeginEpoch` の6か所で追跡を戻す |
| `Desktop/Live/LiveBoardObservationCoordinator.cs` | `history.ObserveNext` の後に追跡へ NEXT を渡す |
| `Desktop/Live/LiveObservationCoordinator.cs` | `ObserveNext` を新しいコーディネータにも送る |
| `Desktop/Live/LiveDecisionSearchBridge.cs` | 投入と無効化を同じ場所から送る（5.2、5.4） |
| `Desktop/Live/LiveAnalysisController.cs`、`MainWindow.xaml.cs` | 生成、`Updated` の受け取り、終了 |
| `Desktop/OverlayWindow.xaml`、`.xaml.cs` | P_1〜P_5 の5つの欄と状態の1行。`Present` で新しい欄だけ更新 |
| `Desktop` のプロジェクトファイル | 重みの `Content` |

- 既存の欄の出し分け（推奨 / 遷移 / 現在のパリティ）には触りません。
- 表示は実験用の切り替え（設定）の下に置き、初期値は切にします（`DISPLAY_PLAN` 4章の3）。

## 9. テスト計画

### 9.1 正解の値

`benchmarks/results/m2/e1cs/`（git の管理の外）から、テストのフォルダ `tests/TetrioParity.Search.Tests/Fixtures/d1/` に写します。

| ファイル | 大きさ | SHA-256 の先頭 | 内容 |
|---|---:|---|---|
| `e1-states.bin` | 27,304 | `1920425f8a379841` | int32 の個数 546、続いて 50バイトの記録（盤面20行、HOLD、`bag0`、今のミノ + ネクスト5個、群） |
| `cs-fp32-b8d1.f32` | 10,920 | `eb3c1c5b934859f9` | EdgeVerify fp32 の根の値。float32 [546, 5] |
| `cs-int8-b8d1.f32` | 10,920 | `472799deab543f87` | EdgeVerify int8 の根の値 |
| `py-fp32-b8d1.f64` | 21,840 | `3e48c163fb5e940e` | Python fp32（CPU）の根の値。float64 [546, 5] |
| `cs-fp32-b8d3.f32` | 10,920 | — | 深さ3 の確認用（任意） |

- 群の内訳は、実戦 346、高い盤面 100、易しい盤面 100 です。HOLD が空の根は 290、値が全部 0 の根は1つあります。
- 重み（13MB）はテストのフォルダに写しません。環境変数 `D1_MODEL_DIR`、`assets/models/m5c2-seed0/`、`benchmarks/results/m2/m5c2-models/A_m5c2_final_seed0-f32/` の順に探します。見つからないテストは「未実行」と報告し、合格に数えません。

値の例（fp32、b8d1。写し間違いの確認用）:

| 番号 | 群 | 高さ | HOLD | `bag0` | 今 + ネクスト | P_1 | P_2 | P_3 | P_4 | P_5 |
|---:|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| 345 | 実戦 | 13 | I | 120 | TOSZOT | 1.000000 | 1.000000 | 0.999957 | 0.995321 | 0.944060 |
| 400 | 高い盤面 | 15 | 空 | 127 | IZJTOS | 1.000000 | 0.999871 | 0.982391 | 0.819498 | 0.419748 |
| 545 | 易しい盤面 | 18 | 空 | 127 | JTOSIZ | 1.000000 | 0.999923 | 0.990811 | 0.851190 | 0.471349 |

### 9.2 テストの一覧

| # | 対象 | 内容 | 合格の基準 |
|---:|---|---|---|
| T1 | 特徴 | 手で計算できる状態（空の盤面、1列だけ、HOLD と残りのビット）の 155個 | 全部一致 |
| T2 | 状態の鍵 | 盤面 → 鍵 → 盤面、HOLD と残りの出し入れ | 元に戻る |
| T3 | 手の生成 | 546 の盤面 × 7ミノで、Core の `ReachableLockEnumerator` から作った同じ規則の子の集合と比べる（`FastReachDiff.cs` の手順） | 集合が一致。順序は T4 で確かめる |
| T4 | 根の値（fp32） | 546 の根を b8d1 で計算 | `cs-fp32-b8d1.f32` との最大差 ≤ 1e-6、`py-fp32-b8d1.f64` との最大差 ≤ 2e-6、小数2桁が全部一致 |
| T5 | 根の値（int8） | 同じ | `cs-int8-b8d1.f32` との最大差 ≤ 1e-6。fp32 との最大差 ≤ 0.017、小数2桁の一致 ≥ 95% |
| T6 | 並列数 | スレッド 1・4・8 | fp32 の値がビット単位で同じ |
| T7 | HOLD 使用後 | 手で作った盤面で、根の HOLD の子だけが消える | `HoldUsed = true` の値 ≤ `false` の値。HOLD の子がない盤面では同じ |
| T8 | 候補の平均 | 候補 2〜3個 | `Mean` が1個ずつの結果の平均。`Min ≤ Mean ≤ Max` |
| T9 | 取り消し | 止めたトークンで呼ぶ | `OperationCanceledException`。次の呼び出しは正しい値 |
| T10 | 重みの読み込み | 大きさ違い、ハッシュ違い、`rulesId` 違い | ファイル名つきの例外 |
| T11 | 残りの追跡 | 最初から、途中から、ずれ 1〜3、合わない列、古い観測 | 候補の集合が総当たりの答えと同じ。4.2 の表の最大値（8・7）を再現 |
| T12 | コーディネータ | 偽の評価器で、連続の投入・無効化・NEXT の変化・同じ入力の再投入・終了 | 古い番号の結果が出ない。同じ入力でやり直さない。終了が戻る |
| T13 | 表示 | 丸め（0.0049 → 0.00、0.0051 → 0.01、0.995 → 1.00）、出せない・計算中・完了・「袋?」・行き止まり | 文字列が一致 |

- T3〜T6 が EdgeVerify との一致の確認です。T4 が通れば、特徴・ネット・手の生成・子の順序・ビームの全部が E1 と同じ動きです。
- T4 の基準の根拠: EdgeVerify fp32 と Python fp32 の最大差は 7e-7 でした。同じ核を移すので、同じ CPU ではビット単位で同じになる見込みです（未確認）。FMA のない CPU では丸めが変わるので、基準は 1e-6 にします。
- T5 で `cs-int8-b8d1.f32` と合わない CPU が出たら、fp32 との比較だけで判定します。
- T11 は Tracking のテスト、T12 は Realtime のテスト、T13 は Desktop のテストに置きます。テストは既存と同じコンソールの実行形式です。

### 9.3 時間の測定（テストとは別）

| 測るもの | 場所 | 基準 |
|---|---|---|
| 546 の根の時間（fp32 / int8、スレッド 4 / 8） | `benchmarks/TetrioParity.Search.Benchmarks` に1コマンド | EdgeVerify の実測（fp32 p95 21.8ms、int8 p95 9.6ms）と同じ程度 |
| プレイ中の時間 | 診断ログに `Elapsed` と評価の回数 | 最初の値 p95 ≤ 100ms、p99 ≤ 250ms（`DISPLAY_PLAN` の D1） |
| 画面認識への影響 | 表示の入・切で認識の遅れを比べる | 差が見えないこと |

## 10. 実装の順序と大きさ

行数と時間は見積もりです。

| # | すること | 新しいコード | テスト | 時間 | 終わりの確認 |
|---:|---|---:|---:|---:|---|
| 0 | 正解の値をテストのフォルダに写す。重みの置き場所を決め、`model.json` を作る | — | — | 0.5h | ハッシュが 9.1 の表と同じ |
| 1 | 特徴、fp32 のネット、重みの読み込み | 約 350行 | 約 120行 | 3〜4h | T1、T10 |
| 2 | int8 のネット | 約 200行 | 約 40行 | 2h | fp32 との差が 0.017 以下（ネット単体） |
| 3 | 手の生成（I の表の切り替えを含む） | 約 250行 | 約 150行 | 3〜4h | T3 |
| 4 | 状態の鍵、根の探索、入力の変換 | 約 320行 | 約 200行 | 4〜5h | T2、T4〜T9。**ここが EdgeVerify との一致の関門** |
| 5 | 残りの追跡 | 約 150行 | 約 150行 | 2〜3h | T11 |
| 6 | 結果の入れ物、コーディネータ | 約 330行 | 約 200行 | 4h | T12 |
| 7 | 表示の文字列、オーバーレイの欄、8章の配線、設定の切り替え | 約 300行 | 約 100行 | 5〜6h | T13。既存のテストが全部通る |
| 8 | ベンチのコマンド、プレイ中の測定 | 約 150行 | — | 3h | 9.3 の表 |
| 合計 | | 約 2,050行（製品 約 1,900、ベンチ 約 150） | 約 960行 | 27〜32h（3.5〜4日） | |

- 手順1〜4 は `Search` の中だけで、アプリの動きを変えません。手順4 が通るまで配線（手順7）に入りません。
- 手順5 は 1〜4 と独立です。並行できます。
- `DISPLAY_PLAN` の D1 の見積もり（実装 3〜5日）の中に収まります。

## 11. 決めてほしいこと

| # | 選ぶこと | 選択肢 | おすすめ | 理由 |
|---:|---|---|---|---|
| 1 | 重み（13MB）の置き方 | git に入れる / git の外に置き、ビルドのときに写す | git に入れる | 今の場所は git の管理の外です。入れないと、別の環境でテスト T4・T5 が「未実行」になります |
| 2 | HOLD を使った後の根 | 今のミノを置く子だけにする（3.3）/ 出さない | 子だけにする | 出さないと、HOLD を押すたびに欄が消えます。ただし精度は未計測です |
| 3 | 精度 | 候補1つは fp32・平均は int8 / 全部 int8 / 全部 fp32 | 候補1つは fp32・平均は int8 | 7章 |
| 4 | 残りが決まらないとき | 候補 8個まで平均して「袋?」/ 決まるまで出さない | 平均する | 途中から見ると、決まるまで中央値で 10個かかります |
| 5 | P_{n+1} > P_n のとき | そのまま出す / 表示で P_n に合わせる | そのまま出す | E1 で測った値と同じものを出すためです。v3 で層の形を直す予定です |
| 6 | 最初の手番で残りを決める追加（4.3） | 入れる / 入れない | 記録で確かめてから入れる | 入れないと、毎回の対戦の最初の約 10個に「袋?」が付きます |

## 12. 確かめていないこと

- 製品側のコードは書いていません。骨組みはシグネチャだけで、中身は `TODO` です。コンパイルの確認は、骨組みを1つの一時プロジェクトにまとめ、ビルド済みの DLL を参照して行いました（エラー0）。実際のプロジェクトの分け方（`InternalsVisibleTo` を含む）では確かめていません。
- 「同じ CPU ならビット単位で同じ値になる」は見込みです。
- HOLD を使った後の根の値（3.3）と、候補を平均した値（4.4）の精度は、測定がありません。E1 の開始状態には「HOLD 使用済み」の区別がありません。
- 時間の実測は、8スレッド・CPU 負荷 39〜40% の値だけです。負荷なし、4スレッド、プレイ中、候補を平均したときの時間は未計測です。7章の 174ms と 77ms は、1個の p95 を8倍しただけの見積もりです。
- 重みの読み込みの時間、int8 の重みを作る時間、メモリの量は未計測です。
- カウントダウン中の NEXT の見え方（4.3）と、`flow.Next`（候補に共通の先頭部分）が追跡の列とずれる頻度は、確かめていません。
- 残りの追跡は、NEXT の誤認識が1回通ると候補が外れます。合わないミノが来れば最初に戻りますが、気づくまでの間は違う残りで計算します。頻度は測っていません。
- `LatestDecisionAnalysisCoordinator.cs` の付け替え（reroot）と継続性のワーカーの細部、`OverlayWindow.xaml.cs` の `Present` より後ろ、`MainWindow.xaml.cs` の `DecisionCoordinator_Updated` の中身は読んでいません。8章の配線は、呼び出しの場所を検索で確かめた範囲の案です。
- 作業ツリーには未コミットの変更が多数あります。読んだのはその状態です。Core の `RotationRules.cs` は未変更で、I の表は直っていません。
