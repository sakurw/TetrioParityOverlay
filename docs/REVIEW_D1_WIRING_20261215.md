# D1 の配線パッチの見直し（2026-12-15）

対象は `docs/patches/d1-wiring-20261215.patch`（SHA-256 の先頭 `eef4d95fce9f93bc`、05:05 版、1,439行）と `docs/patches/README_D1_WIRING_20261215.md`（05:41 版）です。
基準にした文書は `docs/D1_INTEGRATION_SPEC_20261215.md`（仕様）と `docs/DISPLAY_PLAN_v2_20261215.md`（v2 計画）です。

## 要約

- **当てるのを止める指摘（高）はありません。** スレッド・取り消し・入力の対応・丸めは、読んだ範囲で正しく書けています。
- **中の指摘が 6件あります。** 先に直す価値が高いのは、指摘 1（回復のたびに 7種1巡の追跡を捨てる）、指摘 3（ビームの行き止まりの 0.00 に印が付かない）、指摘 4（欄が出たときにウィンドウが 36px 伸び、配置を計算し直さない）です。
- **未コミットの変更とはぶつかりません。** 本物の作業ツリーに `git apply --check` が通りました。パッチの元のハッシュは、手が入っている 5ファイルで作業ツリーと同じです。
- 一時フォルダの写しにパッチを当て、ビルドとテストを通しました（Tracking.Tests 43/43、本物の重みでの確認も合格）。
- **報告が1つあります。** 写しの上で `TetrioParity.Desktop.Tests` を 1回実行しました（05:40 ごろ、約10秒）。このテストは WPF のウィンドウを画面の外（-20000）に開き、1つは作業領域の中に短く出します。README はこの理由で実行を避けていました。撮影中の画面に影響した可能性があります。以後は実行していません。

## 調べ方

- 読んだもの: パッチの全部、README、仕様の全部、v2 計画の 2章・3章・4章・5章、`tools/ContinuationRuntime` の `ContinuationRootSearch.cs`（04:49 版の全部と 05:37 版の差分）・`SevenBagRemainderTracker.cs`（全部）・`ContinuationValueNet.cs`（読み込みの部分）。
- 読んだ `src/`（読むだけ）: `LiveDecisionSearchBridge.cs`、`LiveAnalysisController.cs`、`LiveBoardObservationCoordinator.cs`（NEXT の適用）、`LiveRecoveryCoordinator.cs`（開始・終了・`BeginEpoch` の6か所）、`LiveObservationCoordinator.cs`、`LatestDecisionAnalysisCoordinator.cs`（`ObserveNext`・`Submit`・`Invalidate`）、`PieceFlowReconciler.cs`・`PieceFlowNextReducer.cs`・`PieceFlowSnapshotProjector.cs`・`PieceFlowHoldReducer.cs`（HOLD の可否）、`BoardSnapshot.cs`、`CellKind.cs`、`OverlayWindow.xaml`・`.xaml.cs`（行の定義、配置）、`MainWindow.xaml.cs`（公開の受け取り、終了）。
- 実行したもの:
  - `git apply --check`（作業ツリー向けと `--cached`。どちらも何も書きません）
  - 一時フォルダ（scratchpad の `d1review`）に `src`・`tests` の一部・`tools/ContinuationRuntime` を写し、パッチを当てて Release でビルド
  - 写しの上で Tracking.Tests と Desktop.Tests を実行（重みは `D1_MODEL_DIR` で読み取りだけ）
  - 丸めの式を float の値で計算
- 本物の作業ツリーに書いたのは、この文書だけです。

## 指摘

重大度は、高（当てる前に直す）・中（表示を入にする前に直すか、判断が要る）・低（直すと堅くなる）・情報 です。

### 1. [中] 盤面だけの回復でも 7種1巡の追跡を最初に戻している

- 場所: `LiveRecoveryCoordinator.cs` の `@@ -179,6 +187,8 @@` と `@@ -96,6 +102,7 @@`
- 根拠:
  - `@@ -179` の場所は、ピースの流れを残す回復（`PieceFlowEpochPolicy.PreserveConfirmedFacts`）を選べる場所です。直前のコードは `queueLineageMatches`（NEXT の系列がつながっている）を確かめています。

    ```csharp
    _state.PieceFlowHistory?.BeginEpoch(identityChanged ? GameEpochReason.LayoutOrPlayerChanged : GameEpochReason.HistoryLost,
        observation.TimestampTicks, _state.LiveVisionSessionId, _state.LiveLayoutRevision,
        policy: preservePieceFlow ? PieceFlowEpochPolicy.PreserveConfirmedFacts : PieceFlowEpochPolicy.ResetAll);
    +ResetBagTracker(identityChanged ? GameEpochReason.LayoutOrPlayerChanged : GameEpochReason.HistoryLost,
    +    observation.TimestampTicks);
    ```

  - 7種1巡の位置は、盤面の履歴が切れても変わりません。それでも追跡は「位置不明」（候補 127個）に戻ります。
  - v2 計画 3.2 の実測では、途中から見始めた場合、5個見た後も 90.6%、10個見た後も 48.2% が曖昧なままです。候補の平均と本当の値の差は、k=5 で最大 0.33〜0.39 です。
  - `@@ -96` は入力設定の変更による `HistoryLost` です。ここも 7種1巡の位置は変わりません。
  - README の「気をつけること」に書いてあります。仕様 4.2 の手順1（6か所すべてで戻す）どおりの実装です。
- 起きること: 対戦の途中で盤面の再同期が起きるたびに、その後の約10手に「袋?」が付き、値が平均になります。回復の頻度は測っていません。
- 直し方: `preservePieceFlow` が真のとき（と入力設定の変更のとき）は `ResetBagTracker` を呼ばない。追跡は、合わないミノが来れば自分で最初に戻ります（`SevenBagRemainderTracker.ObserveNext`）。回復の間に NEXT が5個以上進んだ場合も、重なりが見つからずに戻ります。

### 2. [中・判断待ち] v2 計画のおすすめと違う側で実装されている点が3つある

- 場所: `ContinuationProbabilityPresentation.cs`（`Create`）、`LiveDecisionSearchBridge.cs`（`GetContinuationWaitReason`）、`LiveRecoveryCoordinator.cs`（`ResetBagTracker`）
- 根拠（v2 計画 4章と、パッチの動き）:

  | v2 計画 4章 | おすすめ | パッチ |
  |---|---|---|
  | 2 残りが曖昧なとき | c: 候補の幅（最大 − 最小）が 0.02 以下なら平均 +「袋?」、超えたら「—」 | a: 候補 8個まで常に平均 +「袋?」 |
  | 3 初手の種付け（`TrySeedFirstTurn`） | 入れる | 呼んでいない（`SevenBagEpochReason` は渡しているが使われない） |
  | 1 ホールド後の T で根が 0 | b: 0.00 に印を付け、ツールチップに「規則上 T を置けません」 | 状態の欄に「行き止まり · HOLD済」。ツールチップの説明はなし |

  - パッチは仕様 11章のおすすめ（v2 より前）に沿っています。README の表にもそう書いてあります。
- 起きること: a のままだと、v2 計画 3.2 の「k=5 で最大 0.33〜0.39 の外れ」が「袋?」つきで出ます。種付けなしだと、最初から見ている対戦でも最初の数手が曖昧です（v2 計画 3.2: 曖昧な判断 5.75%、種付けありで 0%）。
- 直し方: 判断が決まったら入れます。c は `ContinuationProbabilityPresentation.Create` で `PMax − PMin` の最大を見るだけで足ります（入れ物に `PMin`・`PMax` は既にあります）。種付けは、`GameStart`・`Retry` の epoch で、HOLD が空・今のミノが分かった最初の投入の前に `TrySeedFirstTurn(current)` を呼びます。

### 3. [中] ビームの行き止まりで出る 0.00 に印が付かない

- 場所: `ContinuationProbabilityTelemetry.cs`（`Completed`）、`ContinuationProbabilityPresentation.cs`（`Create`）
- 根拠:
  - ライブラリは 05:37 に更新され、行き止まりの修正（`ContinuationRootValueDefinition.DeadEndIsZero` が初期値）と、結果の `BeamDeadEndTargets` が入りました。パッチ（05:05）はその前に作られています。
  - パッチが見る印は `result.IsDeadEnd` だけです。これは「根に子が1つもない」ときだけ真になります。

    ```csharp
    if (k == 0 && ch[0].Count == 0) counters.RootDeadEnd = true;
    ```

  - 「残した筋がすべて次のミノで死ぬ」場合は `IsDeadEnd` が偽のまま値が 0 になり、表示は印なしの「0.00」と「完了」です。v2 計画 5章では、この場合が約 0.5% の状態で起きます。
  - 写しのビルドは 05:37 版のライブラリで通っています（`ContinuationRootResult` の新しい引数は省略できるため）。
- 起きること: P_n ごとに 0.00 が印なしで混ざります。v2 計画 4章の 1 は「ホールドなしの行き止まりも同じ印にそろえる」としています。
- 直し方: `ContinuationProbabilityTelemetry` に `BeamDeadEndTargets` を足し、0 より大きいときに状態の欄へ印を出す。ツールチップに「読んだ範囲で続く手がありません」のような説明を足す。

### 4. [中] 欄が初めて出たときにウィンドウを 36px 伸ばすが、配置を計算し直さない

- 場所: `OverlayWindow.xaml.cs` の `@@ -342,6 +343,35 @@`（`PresentContinuation`）
- 根拠:

  ```csharp
  _continuationRowShown = true;
  OverlayContinuationSection.Visibility = Visibility.Visible;
  MinHeight += ContinuationRowHeight;
  Height += ContinuationRowHeight;
  ```

  - 配置（`PlaceOutsideTarget`）は、表示したときのウィンドウの大きさで1回だけ計算します。候補の1つは対象の真上です（`target.Top - PlacementGapPixels - overlay.Height`、すき間は 12px）。
  - 真上に置かれた後で 36px 伸びると、下の端が対象のクライアント領域に 24px 入ります。右や左に置かれて作業領域の下の端に寄せられた場合は、画面の外に 36px はみ出します。
  - 既存のテスト「overlay placement never intersects the captured client」は、伸びた後の位置を見ていません。
- 起きること: 条件がそろうと、オーバーレイが取り込み対象に重なります。実機では見ていません（README も同じ）。
- 直し方: どちらか。
  - 機能が入のときは、ウィンドウを作るときから行の高さを確保する（表示の前に `Height` を決める）。
  - 伸ばした後に `PlaceOutsideTarget` をもう一度呼ぶ。

### 5. [中] 今の重みのフォルダでは、SHA-256 と `rulesId` の照合が働かない

- 場所: `ContinuationProbabilityFeature.cs`（`LoadEvaluator`）、ライブラリの `ContinuationValueModel.ReadManifest`・`CheckHash`
- 根拠:
  - `benchmarks/results/m2/m5c2-models/A_m5c2_final_seed0-f32/` にあるのは `mlp.json` と層のファイルだけで、`model.json` はありません（一覧で確かめました）。
  - `model.json` がないと、`rulesId` は「学習時の表」と仮定されます。生成器も `AsTrainedM5c2` で固定なので、照合は必ず通ります。
  - `mlp.json` にはハッシュがないので、`CheckHash` は何も比べません（期待値が空なら戻る）。確かめるのは大きさと層のつながりだけです。
- 起きること: 別のモデルの重み（同じ形）や、別の規則で学習した重みを置いても、そのまま値が出ます。ログには `model=<フォルダ名>` と出るだけです。
- 直し方: 仕様 6.2 の `model.json`（`modelId`・`rulesId`・層ごとの SHA-256）を作る。それまでは、`mlp.json` で読んだときにログへ「ハッシュ未照合・rulesId は仮定」と出す。

### 6. [中] 表示の文字列と待ちの条件にテストがない

- 場所: `ContinuationProbabilityPresentation.cs`、`LiveDecisionSearchBridge.GetContinuationWaitReason`
- 根拠: 仕様のテスト T13 は未実施です（README に記載）。パッチのテストは、コーディネータ（T12 相当）と本物の重みでの1局面だけです。
- こちらで確かめたこと（丸めの式を float の値で計算）:

  | 入力 | float の値 | 表示 |
  |---:|---:|---|
  | 0.0049 | 0.004900000058114529 | 0.00 |
  | 0.0051 | 0.005100000184029341 | 0.01 |
  | 0.995 | 0.9950000047683716 | 1.00 |
  | 0.005 | 0.004999999888241291 | 0.00 |
  | 0.125 | 0.125 | 0.13 |

  - T13 の3つの例（0.0049 → 0.00、0.0051 → 0.01、0.995 → 1.00）は合います。
- 直し方: Desktop のテストに、丸め・「—」・「袋?」・行き止まり・「HOLD済」・待ちの理由（流れなし、CURRENT なし、HOLD 不明、候補 0個と 9個、列の先頭のずれ）を足す。どちらも WPF の型を使わないので、ウィンドウを開かずにテストできます。

### 7. [低] `EpochPhase` が `Playing` でなくても今のミノを使う

- 場所: `LiveDecisionSearchBridge.cs` の `GetContinuationWaitReason`
- 根拠:
  - 既存の探索の要求（`CreateRequest`）は、`flow.EpochPhase == GameEpochPhase.Playing` でないと今のミノを null にします。
  - `ScheduleDecisionAnalysis` の入口が弾くのは `OutsideGame` と `Recovering` だけなので、`AwaitingInitialVisualState` は通ります。継続確率の側は、その間も `flow.Current` を使います。
  - この間は HOLD の可否が分からないことが多く、「HOLD確認待ち」で止まる見込みです（未確認）。
- 直し方: `GetContinuationWaitReason` に `flow.EpochPhase != GameEpochPhase.Playing` → 「新epochの初期画像待ち」を足す。

### 8. [低] 重みの読み込みが終わったとき、既存の探索の投入もやり直す

- 場所: `LiveAnalysisController.cs` の `@@ -39,13 +40,25 @@`

  ```csharp
  _continuation.Ready += coordinator =>
  {
      coordinator.Updated += (sender, telemetry) => dispatch(() => search.ApplyContinuationUpdate(sender, telemetry));
      search.ScheduleDecisionAnalysis();
  };
  ```

- 根拠: `ScheduleDecisionAnalysis` は既存の探索のコーディネータにも `Submit` か `Invalidate` を送ります。同じ入力の `Submit` はやり直しになりません（`_latestFingerprint` が同じなら既存の結果を返す）。待ちの状態だと `Invalidate` がもう1回走り、番号が進みます。起きるのは起動後の1回だけです。
- 直し方: 継続確率だけを投入し直す入口（今の確定盤面と流れで `SubmitContinuation` を呼ぶ）を分ける。

### 9. [低] 表示が切でも、追跡が作られて 20Hz で動く

- 場所: `LiveRecoveryCoordinator.cs` の `@@ -28,6 +29,8 @@`、`LiveBoardObservationCoordinator.cs` の `ObserveBagTracker`
- 根拠: `_state.BagTracker = new SevenBagRemainderTracker()` は機能の入・切を見ていません。NEXT の更新（約 20Hz）のたびに UI スレッドで配列の確保と比較が走ります。量は小さく、例外が出る経路はありません（ミノの種類は先に確かめています）。
- 直し方: `_state.Continuation is { Enabled: true }` のときだけ作る。「初期値は切」で既存の動きを変えないことがはっきりします。

### 10. [低] 重みの読み込みは1回だけで、失敗と終了の端に穴がある

- 場所: `ContinuationProbabilityFeature.cs`（`EnsureLoading`）
- 根拠:
  - `_loading is not null` なら何もしないので、失敗した後はアプリを起動し直すまで読み直しません。
  - `OutOfMemoryException` は受けないので、そのときは `_dispatch` が呼ばれず、状態が「モデル読み込み中」のまま残ります。
  - ウィンドウを閉じた後は `dispatch` が処理を捨てます（`MainWindow` の `_viewClosed`）。読み込みがその後に終わると、作ったコーディネータが破棄されません。ワーカーはバックグラウンドのスレッドなので、プロセスの終了は妨げません。
- 直し方: 失敗したら `_loading` を null に戻す（次のセッション開始でやり直す）。`_dispatch` に渡す処理が走らなかった場合に備えて、`DisposeAsync` で `_loading` を待ってから作られたコーディネータを破棄する。

### 11. [低] 計算の失敗の中身がログに出ない

- 場所: `ContinuationProbabilityCoordinator.cs`（`ProcessLoop`）

  ```csharp
  catch (Exception error) when (error is not OutOfMemoryException)
  {
      publication = ContinuationProbabilityTelemetry.Unavailable(item.ContextId, item.Request.SourceBoardRevision,
          item.Request.SourceTimestampTicks, "継続確率の計算に失敗");
  }
  ```

- 根拠: 例外の型もメッセージも捨てています。Engine からは `DiagnosticLog`（Desktop）を呼べません。
- 直し方: 入れ物に診断用の文字列（例外の型とメッセージ）を足し、`ApplyContinuationUpdate` でログに出す。

### 12. [低] `git apply --index` と `--cached` では当たらない。5ファイルで未コミットの変更と混ざる

- 場所: パッチの `TetrioParityOverlay.sln` の部分
- 根拠:
  - `.sln` の部分は行末が CRLF です（作業ツリーの `.sln` は `eol=crlf`、git の中は LF）。`git apply --check --cached` は `.sln` の 53行目で失敗し、`--ignore-whitespace` を付けると通ります。README の手順（`git apply`、作業ツリー向け）は通ります。
  - ほかの 18ファイルは、HEAD の内容にも当たります（`--cached` で失敗が出たのは `.sln` だけ）。
  - パッチが触る既存のファイルのうち、未コミットの変更があるのは `LiveDecisionSearchBridge.cs`・`MainWindow.xaml.cs`・`OverlayWindow.xaml`・`OverlayWindow.xaml.cs`・`TetrioParity.Engine.csproj` の5つです。当てた後は、同じファイルの中に2種類の変更が並びます。
- 直し方: コミットを分けたいなら、未コミットの変更を先にコミットしてから当てる。`--index` を使うなら `--ignore-whitespace` を付ける。

### 13. [情報] 公開の受け取りの照合が、既存の探索より1つ少ない

- 場所: `LiveDecisionSearchBridge.cs` の `ApplyContinuationUpdate`
- 根拠: 既存の `DrainDecisionPublication` は「コーディネータの最新の番号」と「スナップショットにある番号」の両方を見ます。新しい側は前者だけです。投入と無効化はすべてコーディネータの番号を進めるので、古い値が出る経路は見つけていません。
- 直し方: そろえるなら、スナップショットの `CurrentContinuationProbability` が null か同じ番号のときだけ入れる。

### 14. [情報] 置き場所とテストの場所が仕様と違う

- `src/TetrioParity.Engine` が `tools/ContinuationRuntime` を参照します（仕様 2.2 は `Search`・`Tracking` に移す案）。理由は README にあります。循環はなく、ビルドは通ります。
- コーディネータのテストは `Tracking.Tests` にあります（仕様は Realtime のテスト）。
- 本物の重みでの確認は、作業フォルダから上へたどって重みを探します。リポジトリの中で実行すると毎回 13MB を読みます（写しでの実測: 計算 53.6ms、評価 18回）。見つからなければ「NOT RUN」と出て、合格に数えません。

## 問題なしと確かめた点

### スレッドと取り消し

| 見た点 | 結果 |
|---|---|
| 最新の1件だけ | 容量1・`DropOldest` のチャンネル。ワーカーは取り出した後と、取り消しの登録の直前（`_activeGate` の中）で番号を見ます。`Submit` は番号を進めてから `CancelActive` を呼ぶので、「ワーカーが新しい番号を見て捨てる」か「登録済みのトークンが取り消される」のどちらかになります |
| 古い結果を出さない | ワーカーは `_stateGate` の中で番号を見てから結果を入れ、`Publish` でも見ます。UI 側は `ApplyContinuationUpdate` でもう一度見ます |
| UI スレッドを止めない | UI スレッドでするのは、盤面の変換（400マス）、指紋の文字列、チャンネルへの書き込みです。計算は専用スレッド（`LongRunning`、優先度 `BelowNormal`）。重みの読み込みは `Task.Run` |
| 認識スレッド | `ObserveNext` は `_submissionGate` の中で番号を進めて取り消すだけ。公開は鍵の外で、UI へは `BeginInvoke` です |
| 終了 | `DisposeAsync` は番号を進め、チャンネルを閉じ、取り消してからワーカーを待ちます。写しのテスト（計算が止まっている間の終了）が通りました。終了後の `Submit` は「終了中」を返し、`Invalidate` と `ObserveNext` も例外を出しません |
| 破棄の場所 | 機能の破棄は `LiveAnalysisController.CloseAsync`（ウィンドウを閉じるとき）だけです。セッションの停止では破棄しないので、停止 → 開始で使い回せます |
| 取り消しの細かさ | ライブラリが見るのは段の切れ目と候補の切れ目だけです。計算中の取り消しは、最長で1段ぶん待ちます（仕様 5.2 のとおり） |
| ライブ処理への例外 | `SubmitContinuation`・`InvalidateContinuation`・`ObserveBagTracker` から例外が出る経路は見つけていません |

### 入力の対応

| 項目 | パッチ | 確かめた先 |
|---|---|---|
| 盤面 | `BoardCommitGate.CommittedBoard`（既存の探索と同じ確定盤面）。行 y のビット x、y=0 が底 | `SearchBoard.FromBoardSnapshot` と同じ向きの走査。写しのテストで `Rows[0] == 1`、`Rows[1] == 1 << 9` |
| 今のミノ・ネクスト | `(int)CellKind − (int)CellKind.I` | `CellKind` は Empty, Garbage, I, J, L, O, S, T, Z の順。I J L O S T Z → 0〜6 |
| HOLD | `flow.Held` が null なら 7（空）。`flow.HoldUnknown` なら投入しない | `PieceFlowSnapshotProjector`: 全部の仮説で一致したときだけ値が入る |
| HOLD 使用済み | `flow.HoldAvailabilityKnown && !flow.HoldAvailable` | 既存の探索の「HOLD できる」（`HoldAvailabilityKnown: true, HoldAvailable: true`）の裏。HOLD の入力で `HoldAvailable = false`、ロックで true に戻る |
| ネクスト5個 | `flow.Next` の先頭5個（D1 が使うのは1個目） | `TryCreateRoot` が 5個に切る |
| 残りの候補 | 追跡の `RemainingBeforeNext`（`Queue[0]` の直前の残り）。追跡の列と `flow.Next` の重なる部分が同じときだけ使う | 追跡は、履歴が NEXT を受け入れた直後に同じ列を受け取る。ロック後に `flow.Next` が1個ずれている間は `AwaitingNext` で投入されない |
| 追跡の戻し | `BeginEpoch` の6か所すべて | `src/` の検索で、呼び出しは `LiveRecoveryCoordinator.cs` の6か所だけ |

- 対戦の途中でつないだ場合、HOLD の可否は最初のロックまで分かりません（`PieceFlowHoldReducer`: 開始・リトライで空の HOLD を見たときだけ最初から分かる）。その間は「HOLD確認待ち」です。仕様 5.4 のとおりです。

### 表示

| 規則 | 結果 |
|---|---|
| 小数2桁 | `Math.Floor(probability * 100.0 + 0.5) / 100.0` を `"0.00"`・不変カルチャで出す。EdgeVerify の `Disp` と同じ式 |
| 「—」 | 入力待ち・計算中・出せないとき。計算中に前の局面の値は出さない |
| 「袋?」 | 候補が2個以上のとき、完了と計算中の両方で状態の欄に出す。ツールチップに P_n ごとの最小〜最大 |
| 切のとき | 行は `Collapsed` のまま。`Present` の最初の早い戻りより前で呼ぶので、入のときは毎回更新される |
| 既存の欄 | 行の定義を1つ足し、屋根の欄を行3 → 行4 に動かしただけ。コードから行を操作している場所はない |

### 重みの読み込みと失敗

| 場合 | 動き |
|---|---|
| フォルダがない・足りない | 「モデルなし」。ログに理由。ほかの機能はそのまま |
| 大きさ違い・層のつながり違い | ライブラリが `InvalidDataException`（ファイル名つき）→「モデルなし」 |
| 生成器と `rulesId` が違う | `ContinuationRootSearch` の構成で例外 →「モデルなし」 |
| 読み込み中 | 「モデル読み込み中」。終わったら UI スレッドで登録して投入し直す |
| `TETRIO_D1_CONTINUATION=1` だけ | 実行ファイルの隣に重みを自分で置かないと「モデルなし」（README に記載） |

### 未コミットの変更との関係

| 確認 | 結果 |
|---|---|
| 作業ツリーへの `git apply --check` | 19ファイルすべて通る（05:36 時点） |
| パッチの元のハッシュと作業ツリー | 手が入っている5ファイルで一致（例: `LiveDecisionSearchBridge.cs` は `e1abd9b`） |
| ほかのパッチ（`ikick-fix`、`spawn-tspin-fix`） | 触るファイルが重ならない（Core の `RotationRules.cs`・`SpinRules.cs` とそのテスト） |

### 写しでのビルドとテスト

| 項目 | 結果 |
|---|---|
| `TetrioParity.Tracking.Tests` のビルド（Release） | 警告 0、エラー 0 |
| `TetrioParity.Desktop` のビルド（Release） | 警告 0、エラー 0（`assets/skins/mino_skin.png` を写しに足した後） |
| Tracking.Tests の実行 | 43/43 合格。本物の重みでの確認も合格（P = 0.6131 0.5936 0.5914 0.5877 0.5892） |
| Desktop.Tests の実行 | 終了コード 0、PASS 25行、FAIL 0行（上の「報告」のとおり、実行するべきではありませんでした） |

- ライブラリは 05:37 版（行き止まりの修正入り）です。README の確認は、それより前の版で行われた可能性があります。
- **コミット `a20dcf1`（行き止まりは 0 が初期値）との相性**: 09:23 に確かめ直しました。`tools/ContinuationRuntime` の5ファイルは、写しでビルドとテストに使った 05:37 版とバイト単位で同じです。パッチ（コミット `ae3d607`、ハッシュは同じ `eef4d95fce9f93bc`）は、この版でビルドが通り、Tracking.Tests が 43/43 で通っています。作業ツリーへの `git apply --check` も 09:23 時点で通ります。
  - コンパイルが通る理由: `ContinuationRootResult` の新しい引数 `BeamDeadEndTargets` と、`ContinuationSearchOptions` の `ValueDefinition` は、どちらも省略できます。パッチは `ValueDefinition` を指定しないので、出る値は新しい定義（行き止まりは 0）です。
  - 足りない点は指摘 3 だけです（0 になった理由を表示に出していない）。

## そこから言えること

- パッチは、表示が切のままなら既存の動きをほぼ変えません。増えるのは、追跡の更新（指摘 9）とスナップショットの項目1つです。
- 表示を入にしたときの値の正しさは、配線よりも「追跡がどれだけ戻るか」（指摘 1）と「v2 計画の判断」（指摘 2・3）に左右されます。
- 取り込みへの影響がありうるのは、ウィンドウの高さ（指摘 4）と、探索の並列（スレッドプールの 4本、優先度は通常）です。後者は仕様 5.3 に書かれた未計測の点です。

## 残っていること

- 指摘 1・3・4・5 の修正（パッチの作り直し）
- 指摘 2 の3点（判断待ち）
- 指摘 6 のテスト（T13 と待ちの条件）
- 指摘 7〜11 の小さい修正
- 実機での確認（下の「確かめていないこと」）

## おすすめ

| 案 | 起きること |
|---|---|
| A: 今のパッチを当てて、表示は切のままにする | 既存の動きはほぼ変わりません。あとで直すと、直しが未コミットの変更にさらに重なります |
| B: 指摘 1・3・4 を直したパッチを作り直してから当てる | 当てるのが少し遅れます。入にしたときの「袋?」と印なしの 0.00 が減り、ウィンドウが対象に重なる条件がなくなります |
| C: v2 計画の判断（指摘 2）まで決めてから作り直す | 作り直しが1回で済みます。判断を待つ間は進みません |

おすすめは B です。指摘 1・3・4 はどれも数行で、判断を待たずに直せます。指摘 2 は表示の文字列だけの変更なので、後から足しても配線に触りません。

## 次の一手

1. 指摘 1・3・4・9 を直してパッチを作り直す（見積もり 1時間）。
2. 写しの上で Tracking.Tests と、ウィンドウを開かない表示のテスト（指摘 6）を実行する。
3. 撮影のない時間に、表示を入にして実機で見る。

## していないこと・確かめていないこと

- 本物の作業ツリーにはパッチを当てていません。アプリは起動していません。
- オーバーレイの見た目、欄の高さが 36px で足りるか、長い理由の文字列の切れ方は見ていません。
- プレイ中の時間（p95 ≤ 100ms）、画面認識への影響、重みの読み込みの時間とメモリは測っていません。
- 回復（`HistoryLost`）の頻度と、追跡が戻る回数は測っていません。指摘 1 の影響の大きさは v2 計画の数字からの推定です。
- `AwaitingInitialVisualState` の間に今のミノと HOLD の可否がそろう場面があるか（指摘 7）は、コードを追い切っていません。
- 指摘 4 の重なりは、配置の式から出した条件です。実機では再現していません。
- `Realtime.Tests`・`Search.Tests`・`Core.Tests`・`ContinuationRuntime.Tests` は実行していません（README の結果をそのまま読みました）。
- パッチは 05:05 版です。この後にパッチや `src/` が変わった場合、この文書の `git apply --check` の結果は当てはまりません。

## 問い

指摘 1（ピースの流れを残す回復では追跡を戻さない）は、仕様 4.2 の手順1 を変える直しです。この方向でパッチを作り直してよいですか。
