# D1 の配線パッチ（2026-12-15）

`d1-wiring-20261215.patch` は、P_1〜P_5（T-spin 継続確率）をオーバーレイに出すための配線です。
作ったときの土台は、2026-12-15 の作業ツリー（未コミットの変更を含む）です。コミットはしていません。

## 何が変わるか

### ライブラリの置き場所

- `tools/ContinuationRuntime` は移さず、`TetrioParity.Engine` からプロジェクト参照します。
- 仕様の 2.2 は `Search`・`Tracking` に移す案でした。移さなかった理由は次の3つです。
  - 正解の値のテスト（`tools/ContinuationRuntime.Tests`、T1〜T11）が、このライブラリをそのまま確かめています。移すとテストの付け替えが要り、パッチも大きくなります。
  - ライブラリは他のプロジェクトに依存しないので、循環参照になりません。
  - Engine に参照を置けば、Tracking と Desktop からも推移的に使えます。
- 2つのプロジェクト（ライブラリとテスト）を `TetrioParityOverlay.sln` の `tools` フォルダに足しました。全体のビルドで両方がビルドされます。
- 名前空間は `TetrioParity.ContinuationRuntime` のままです。あとで `src/` に移すときは、ファイルを動かして参照を1行変えるだけで済みます。

### 新しいファイル

| ファイル | 中身 |
|---|---|
| `src/TetrioParity.Engine/Models/ContinuationProbabilityTelemetry.cs` | 要求（アプリの型）と結果の入れ物。アプリの型をネットの入力（行のビット、0〜6 のミノ番号、HOLD 空 = 7）に直す処理 |
| `src/TetrioParity.Engine/Realtime/ContinuationProbabilityCoordinator.cs` | 最新の1件だけを計算するワーカー。容量1のチャンネルで古いものを捨て、ワーカーは1本（優先度 BelowNormal）。投入・無効化・NEXT の変化・終了で計算を取り消す。同じ入力なら計算し直さない |
| `src/TetrioParity.Desktop/Live/ContinuationProbabilityFeature.cs` | 設定（環境変数）、重みのバックグラウンド読み込み、コーディネータの持ち主 |
| `src/TetrioParity.Desktop/ContinuationProbabilityPresentation.cs` | 表示用の文字列。小数2桁（`floor(x*100+0.5)/100`）、不明なら「—」、候補が複数なら「袋?」 |
| `tests/TetrioParity.Tracking.Tests/ContinuationProbabilityCoordinatorTests.cs` | コーディネータのテスト（偽の評価器）と、本物の重みでの動作確認 |

### 既存のファイルの変更

| ファイル | 変更 |
|---|---|
| `Engine/TetrioParity.Engine.csproj` | ライブラリへの参照を1行 |
| `Engine/Models/Observations.cs` | `AnalysisSnapshot.CurrentContinuationProbability` を足した |
| `Desktop/Live/LiveAnalysisRuntime.cs` | 機能と 7種1巡の追跡（`SevenBagRemainderTracker`）の置き場所 |
| `Desktop/Live/LiveAnalysisState.cs` | `LiveObservationContext` の最後に省略できる引数 `Continuation` を足した（既存の呼び出しはそのまま通る） |
| `Desktop/Live/LiveObservationCoordinator.cs` | 認識スレッドで、NEXT を新しいコーディネータにも渡す |
| `Desktop/Live/LiveBoardObservationCoordinator.cs` | 履歴が NEXT を受け入れた直後に、追跡にも同じ列を渡す |
| `Desktop/Live/LiveRecoveryCoordinator.cs` | 開始時に追跡を作る。`BeginEpoch` の6か所すべてで追跡を最初に戻す。終了時に止める |
| `Desktop/Live/LiveDecisionSearchBridge.cs` | 既存の探索の投入と無効化の直後に、継続確率も投入・無効化する。条件は仕様 5.4（HOLD が分かっている、候補が1〜8個、追跡の列の先頭が NEXT と合う） |
| `Desktop/Live/LiveAnalysisController.cs` | 機能の生成、セッション開始で重みの読み込み開始、終了で破棄 |
| `Desktop/MainWindow.xaml.cs` | 設定を環境変数から読んでコントローラに渡す（2か所） |
| `Desktop/OverlayWindow.xaml`、`.xaml.cs` | P1〜P5 の5つの欄と状態の1行を足した。既存の欄は触っていない |
| `tests/TetrioParity.Tracking.Tests/Program.cs` | 上のテストを登録 |

合計 19 ファイル、追加 1,105 行、削除 8 行です。

### 決めてほしいこと（仕様 11章）への対応

| # | 扱い |
|---:|---|
| 1 重み | git に入れていません。場所は環境変数で指定します（下の「使い方」） |
| 2 HOLD を使った後 | 今のミノを置く子だけにする案のままです。表示に「HOLD済」を出します |
| 3 精度 | 初期値は Auto（候補1つは fp32、複数は int8）。環境変数で固定できます |
| 4 決まらないとき | 候補8個まで平均して「袋?」。ツールチップに最小〜最大を出します |
| 5 P_{n+1} > P_n | そのまま出します |
| 6 最初の手番で決める追加 | 入れていません（実機の記録で確かめる前のため） |

## 使い方

1. パッチを当てます。

   ```
   cd E:\TetrioParityOverlay
   git apply --check docs\patches\d1-wiring-20261215.patch
   git apply docs\patches\d1-wiring-20261215.patch
   ```

2. 表示は初期値で切です。入れるときは、アプリを起動する前に環境変数を設定します。

   | 変数 | 内容 |
   |---|---|
   | `TETRIO_D1_MODEL_DIR` | 重みのフォルダ。設定すると表示が入る。例: `E:\TetrioParityOverlay\benchmarks\results\m2\m5c2-models\A_m5c2_final_seed0-f32`（`mlp.json` だけでも読めます。`model.json` があればそちらを使い、SHA-256 も確かめます） |
   | `TETRIO_D1_CONTINUATION` | `1` にすると、実行ファイルの隣の `assets\models\m5c2-seed0` を使って表示を入れる |
   | `TETRIO_D1_THREADS` | 並列数 1〜8。初期値 4 |
   | `TETRIO_D1_PRECISION` | `auto`（初期値）/ `fp32` / `int8` |

3. 重みが読めないときは、継続確率の欄だけが「— · モデルなし」になります。ほかの機能には影響しません。
4. 元に戻すときは `git apply -R docs\patches\d1-wiring-20261215.patch` です。

## 確かめたこと

本物の作業ツリーには何も書いていません（このフォルダの2ファイルを除く）。確認は一時フォルダで行いました。

1. 作業ツリーを一時フォルダに写した（未コミットの変更を含む。`bin`・`obj`・`.git`・`benchmarks/results` は除外）。
2. `git apply` がエラーなしで当たった。本物の作業ツリーにも `git apply --check` を実行し、当たることを確かめた（`--check` は何も書きません）。
3. ソリューション全体のビルド（Debug、23 プロジェクト、`--no-incremental` でも実施）: 警告 0、エラー 0。`TreatWarningsAsErrors` は有効です。
4. テスト（どれもコンソールで動くもの。重みは `D1_MODEL_DIR` で本物の作業ツリーの `benchmarks/results` を読み取り専用で指定）:

| テスト | 結果 |
|---|---|
| `TetrioParity.Core.Tests` | 50 合格、0 失敗 |
| `TetrioParity.Search.Tests` | 1,045 合格、0 失敗 |
| `TetrioParity.Tracking.Tests` | 43/43 合格（新しいコーディネータのテストを含む）。本物の重みでの確認も合格 |
| `TetrioParity.ParityTracking.Tests` | 15 合格、0 失敗 |
| `tools/ContinuationRuntime.Tests`（`--threads 8 --core-dll` 付き） | 17 合格、0 失敗、未実行 0（T1〜T11、時間の測定を含む） |

- コーディネータのテストで確かめたこと: アプリの型からネットの入力への変換（ミノ番号、HOLD、行のビット、候補）、同じ入力で計算し直さないこと、新しい投入で前の計算が取り消され古い結果が出ないこと、無効化と NEXT の変化（古い観測・確信度 0.70 未満は無視）、NEXT の変化より古い投入を断ること、候補 9個以上と NEXT に合わない候補を断ること、計算中でも終了が戻ること。
- 本物の重みでの確認: 空の盤面・今のミノ T・ネクスト IZJOS で、コーディネータを通した値と直接計算した値が5本とも同じでした（P = 0.6131 0.5936 0.5914 0.5877 0.5892、67ms）。

## 確かめていないこと

- **アプリの起動、オーバーレイの見た目、プレイ中の動き**。TETR.IO と OBS が動いていたので、Desktop のアプリは起動していません。
- **ウィンドウを開く可能性のあるテスト**（`Desktop.Tests`、`Realtime.Tests`、`Vision.Tests`、`Tetrio.Tests`、`Capture.Windows.Tests`、`Input.Windows.Tests`）。ビルドは通っていますが、実行していません。
- `LiveDecisionSearchBridge.GetContinuationWaitReason` と表示の文字列（`ContinuationProbabilityPresentation`）の単体テストは書いていません（Desktop のテストに置くことになるため）。仕様の T13 は未実施です。
- 重みの読み込みの時間とメモリ、プレイ中の時間（p95 ≤ 100ms の基準）は測っていません。

## 気をつけること

- **オーバーレイの高さ**: 継続確率の欄が初めて出たとき、ウィンドウの高さと最小の高さを 36px 増やします。表示が切のときは何も変わりません。欄の配置は実機で見ていません。
- **計算中は「—」**: 盤面や NEXT が変わるたびに、前の値を消して計算し直します（仕様 5.2）。ちらつきが気になる可能性があります。
- **「新しいNEXTの反映待ち」で止まる可能性**: NEXT の変化は認識スレッドで先に受け取ります。履歴がその NEXT を受け入れないと、次に受け入れるまで値が出ません。既存の探索のコーディネータと同じ動きです。
- **7種1巡の追跡は誤認識に弱い**: NEXT の誤認識が1回通ると、合わないミノが来るまで違う残りで計算します（仕様 12章）。追跡が最初に戻った回数は診断ログ（`CONTINUATION bag-tracker reset`）に出ます。
- **`BeginEpoch` の6か所すべてで追跡を戻します**。`PreserveConfirmedFacts`（確定した事実を残す回復）でも戻すので、その後しばらく「袋?」が付きます。
- **I の壁蹴りの表**: 生成器は `AsTrainedM5c2`（学習に使った表）で固定です。仕様 2.4 の「起動時に Core の表と比べる」は入れていません（ライブラリのテスト T3b が Core と比べています）。
- **重みのファイルを Desktop のプロジェクトに `Content` で入れる設定はしていません**（git に入れないため）。`TETRIO_D1_CONTINUATION=1` を使うときは、`assets\models\m5c2-seed0` を自分で出力先に置く必要があります。
- パッチを作った後に `src/`・`tests/` の未コミットの変更がさらに進むと、当たらなくなる場合があります。先に `git apply --check` で確かめてください。
