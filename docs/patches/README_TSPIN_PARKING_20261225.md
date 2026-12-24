# 不要なミノの置き場所と次の T-spin（2026-12-25 導入）

## 要約

- **T-spin に要らないミノの置き場所を、次の T-spin まで見て選びます。** 後で置く不要なミノは「あとで決める」と出し、場所は描きません。
- T-spin の下に、次の T-spin（または T を待つ受け皿）を 1 行出します。
- 同じ導入に、P_n の幅の表示（`README_PN_RANGES_20261224.md`）と、探索の素早い中止も入っています。
- パッチは `tspin-parking-20261225.patch`（`src/` と `tests/` を含む写し）です。

## 確かめたこと

| 項目 | 結果 |
|---|---|
| 画面なしのアプリのテスト | Release 92/92、Debug 92/92（作業用の写しでは各 10 回） |
| 探索の中心部分のテスト | 81/81、未実行 0 |
| 模擬対局 240 組（最終のコード、seed 21） | 1 ミノあたりのダブル・トリプル .0710 → .1185（+67.0%）、mini 以外の T-spin +14.9%、T-spin 後の穴 7.75 → 4.05、行き止まり 8 → 2、置き場所の計算 95% 2.83 ms |

- 模擬対局にはお邪魔がなく、相手もいません。実際の画面での表示と、ゲーム中の重さはまだ確かめていません。
- 分かっている小さな残り: 見えているミノを使い切り、T だけが HOLD に残る 6 手の手順で、「次の T-spin」が出ないことがあります（間違った手順は出ません）。

本書では、シミュレーション検証済みの `TSpinParking` をアプリケーションへ統合した際の変更内容、設定方法、およびロールバック手順を説明します。

## 1. 変更内容

- **第一候補への `TSpinParking` の適用とプラン維持**
  - コア探索が最初の完了深さに達した時点で、`TSpinParking` が最初の T-spin と不要ミノ（自由ミノ）の置き場所、およびその次の T-spin を合わせて選択し、オーバーレイと上位3件の先頭に表示します。
  - 盤面が提示手順通りに進んでいる間（HOLD のみの操作を含みます）はターンを跨いで同じプランを維持し、穴を増やさずに明確に上位の種類（例: Mini → TSS → TSD → TST）が見つかった場合にのみ先頭候補を更新します。
  - より深い探索深さの結果が到着して選択が変わる場合には、再度 `TSpinParking` を実行して候補を更新します。

- **自由ミノと必須ミノの表示・盤面描画**
  - **今すぐ置くミノ（1手目）**には、自由ミノであっても常に置き場所が決まり、テキストと盤面の両方に表示されます。
  - **2手目以降の自由ミノ**には置き場所を割り当てず、モデル上で座標を持たない状態（`HasPlace = false`）とし、表示テキストでは「`あとで決める`」と表記して盤面には描画しません。
  - **今回の T-spin および次の T-spin の必須ミノ**は、従来通り盤面にステップ番号付きで描画されます。

- **次の T-spin の1行表示とモデルデータ**
  - T-spin の直下に、次の T-spin に関するシンプルなテキストを1行表示します。
    - 次の T が見えている場合: 具体的な手順（例: `次のT-spin: TSD · ...`）を表示します。
    - 次の T が見えておらず、残りの可視ミノを処理しても受け皿が残る場合: 「`次のT待ち: 受け皿あり（N-M列）`」を表示します。
    - いずれにも該当しない場合: 何も表示しません。
  - 将来 UI の見た目を自由に変更できるよう、モデル層（`TSpinParkingPlan`・`TSpinNextPlan`・`TSpinNextSlot`・`TSpinPlanStep`）に構造化データを保持しています。

- **全 T-spin 一覧（リスト）と選択行のパーキング**
  - 全 T-spin 一覧は従来通り維持されます。一覧で行を選択すると、その行の T-spin に対してもワーカースレッド上で `TSpinParking` による置き場所計算と次 T-spin 判定が適用されます。

- **スレッド・予算・キャンセル・古い `ContextId` の破棄**
  - `TSpinParking` はすべてワーカースレッド（`tspin-list` / `tspin-rows`）でのみ実行され、UI スレッドでは一切実行されません。
  - 1回あたりの実行予算は **25 ms** で、新局面への遷移・クリア・別行の選択・終了時には `CancellationToken` で即座にキャンセルされます。
  - 古い `ContextId` に対する遅延結果は、従来通り受信側（`TSpinSuggestionCoordinator`・`LiveDecisionSearchBridge`・`TSpinRowList`）で破棄されます。

## 2. 設定方法

既定では `TSpinParking` は**有効**になっています。無効化して従来と同一の動作に戻したい場合は、環境変数 `TETRIO_TSPIN_PARKING` に `0` を設定してからアプリケーションを起動してください。

- **PowerShell の場合**
  ```powershell
  $env:TETRIO_TSPIN_PARKING = "0"
  ```
- **コマンドプロンプト（cmd.exe）の場合**
  ```cmd
  set TETRIO_TSPIN_PARKING=0
  ```
- 再び有効化する場合は、環境変数 `TETRIO_TSPIN_PARKING` を削除するか `1` を設定してください。

## 3. ロールバック手順

### 設定のみで即座に切り戻す場合（再ビルド不要）
環境変数 `TETRIO_TSPIN_PARKING=0` を設定してアプリを再起動してください。`TSpinParking` のインスタンス生成および呼び出しが完全に停止し、候補選択・一覧選択・盤面描画・テキスト表示すべてが従来の動作になります。

### ソースコードを元に戻す場合
以下の変更ファイルを統合前の状態へ戻し、追加したテストファイルを削除してください。

- 変更ファイルを元に戻す対象:
  - `src/TetrioParity.Engine/Models/TSpinSuggestions.cs`
  - `src/TetrioParity.Engine/Models/TSpinRows.cs`
  - `src/TetrioParity.Engine/Realtime/TSpinRouteVerifier.cs`
  - `src/TetrioParity.Engine/Realtime/TSpinRowTable.cs`
  - `src/TetrioParity.Engine/Realtime/TSpinSuggestionCoordinator.cs`
  - `src/TetrioParity.Desktop/TSpinSuggestionPresentation.cs`
  - `src/TetrioParity.Desktop/WayCells.cs`
  - `src/TetrioParity.Desktop/TSpinRowList.cs`
  - `src/TetrioParity.Desktop/OverlayWindow.xaml.cs`
  - `src/TetrioParity.Desktop/MainWindow.xaml.cs`
  - `tests/TetrioParity.Continuation.Tests/Program.cs`
- 削除する追加ファイル:
  - `tests/TetrioParity.Continuation.Tests/ParkingTests.cs`
