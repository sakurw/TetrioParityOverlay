# D1 の配線パッチ v2（2026-12-22）

`d1-wiring-v2-20261222.patch` は、P_1〜P_5（T-spin 継続確率）をオーバーレイに出すための配線です。
`d1-wiring-20261215.patch` に見直し（`docs/REVIEW_D1_WIRING_20261215.md`）の指摘を反映した、置き換え版です。**前のパッチは当てずに、これだけを当てます。**

- 土台は 2026-12-22 の作業ツリー（未コミットの変更を含む）です。コミットはしていません。
- 表示は初期値で切です。
- 25ファイル、追加 2,021行、削除 15行です。このうちテストと計測が約 900行です。

## 当て方と戻し方

```
cd E:\TetrioParityOverlay
git apply --check docs\patches\d1-wiring-v2-20261222.patch
git apply docs\patches\d1-wiring-v2-20261222.patch
```

戻すときは `git apply -R docs\patches\d1-wiring-v2-20261222.patch` です。

- `git apply --index` と `--cached` は使えません。`LiveDecisionSearchBridge.cs`・`MainWindow.xaml.cs`・`OverlayWindow.xaml`・`OverlayWindow.xaml.cs`・`TetrioParity.Engine.csproj` に未コミットの変更があるためです。
- コミットを分けたいときは、未コミットの変更を先にコミットしてから当てます。
- `.sln` の改行が原因の失敗は直しました（`.sln` だけなら `--cached` でも通ります）。

## 使い方

アプリを起動する前に環境変数を設定します。どれも設定しなければ、欄は出ず、7種1巡の追跡も動きません。

| 変数 | 内容 |
|---|---|
| `TETRIO_D1_MODEL_DIR` | 重みのフォルダ。設定すると表示が入る。今の重みは `E:\TetrioParityOverlay\benchmarks\results\m2\m5c2-models\A_m5c2_final_seed0-f32` |
| `TETRIO_D1_CONTINUATION` | `1` で、実行ファイルの隣の `assets\models\m5c2-seed0` を使う（重みは自分で置く） |
| `TETRIO_D1_THREADS` | 並列数 1〜8。初期値 4 |
| `TETRIO_D1_PRECISION` | `auto`（初期値）/ `fp32` / `int8` |

## 表示の決まり

| 場合 | 値 | 状態の欄 |
|---|---|---|
| 7種1巡の位置が1つに決まっている | 小数2桁 | 完了 |
| 位置の候補が複数で、P_1〜P_5 の幅（最大 − 最小）がどれも 0.02 以下 | 平均 | 袋? |
| 位置の候補が複数で、幅が1つでも 0.02 を超える | 5つとも「—」 | 袋?（ツールチップに P_n ごとの最小〜最大） |
| HOLD の後の T に置き場所がない | 0.00 | 行き止まり · HOLD済（ツールチップに理由） |
| 今のミノに置き場所がない | 0.00 | 行き止まり（ツールチップに理由） |
| 読みの中で残した筋が全部なくなり、0 と数えた値がある | そのまま | 読みの中で行き止まり |
| 計算中、入力待ち、モデルなし | 「—」 | 理由 |

## 見直しの指摘への対応

| # | 対応 |
|---:|---|
| 1 | NEXT の系列がつながっている回復と、入力設定の変更では、7種1巡の追跡を残します |
| 2 | 上の表のとおりです。最初の手番で位置を決める `TrySeedFirstTurn` を入れました（条件は下） |
| 3 | 読みの中の行き止まりに印と説明を付けました |
| 4 | 表示が入のときは、オーバーレイを出す前に高さを 36px 足します。出した後は大きさを変えません |
| 5 | ハッシュを照合していないとき、`rulesId` が仮定のときは、診断ログに `CONTINUATION model WARNING` を出します。照合するには下の `model.json` を作ります |
| 6 | ウィンドウを開かないテスト `tests/TetrioParity.Continuation.Tests` を足しました（15件） |
| 7 | `EpochPhase` が `Playing` でない間は「新epochの初期画像待ち」にします |
| 8 | 重みの読み込みが終わったとき、継続確率だけを出し直します。既存の探索には触りません |
| 9 | 表示が切のときは追跡を作りません |
| 10 | 読み込みに失敗したら、次のセッション開始でやり直します。メモリ不足も受けます。読み込み中に閉じても、作ったワーカーを破棄します |
| 11 | 計算が失敗したとき、例外の種類とメッセージを診断ログに出します |
| 12 | `.sln` の改行を直しました。未コミットの変更と混ざる点は残ります（上の「当て方」） |
| 13・14 | 情報だけの指摘なので変えていません |

`TrySeedFirstTurn` を使うのは、次の全部を満たすときだけです。

- ゲーム開始かリトライで始まり、その後に回復や設定変更が入っていない。
- まだ1つも置いておらず、確定した盤面が空で、HOLD も空。
- 今のミノが分かっていて、NEXT が追跡の列と合っている。

盤面の回復では手番の番号が 0 に戻ります。「最初の手番」と取り違えないように、開始の番号も比べています。

## 値の出どころを差し替えるとき

コーディネータと画面は `IContinuationProbabilityEvaluator`（`src/TetrioParity.Engine/Ports/`）だけを見ます。今の b8d1 は `BeamContinuationEvaluator` が中身です。

1. 新しいネットで `IContinuationProbabilityEvaluator` を実装します。
2. `ContinuationProbabilityFeature.LoadEvaluator` で、それを返します。

| 向き | 内容 |
|---|---|
| 入力 | 盤面 40行、今のミノ、HOLD、HOLD を使ったか、ネクスト最大5個、7種1巡の残りの候補 |
| 出力 | P_1〜P_5 の平均・最小・最大、行き止まりの印、`ExtraMetrics`（名前・値・書式・説明） |
| 文 | `Definition`（値の定義）。ツールチップの先頭に出ます。「最適に打ったとき」の値に替えるときは、ここも替えます |

- `ExtraMetrics` は、P5 の右とツールチップに「名前 値」で出ます。画面のコードは変えずに済みます。
- 右に使える幅は 220px です。入りきらない分は「…」になり、ツールチップで全部見えます。`ShowInRow = false` にするとツールチップだけに出ます。

## `model.json` の作り方（任意）

重みのフォルダに作ると、読み込みのたびに SHA-256 と `rulesId` を確かめます。作った時点のファイルが正しいことまでは確かめません。

```powershell
$dir = 'E:\TetrioParityOverlay\benchmarks\results\m2\m5c2-models\A_m5c2_final_seed0-f32'
$mlp = Get-Content -Raw (Join-Path $dir 'mlp.json') | ConvertFrom-Json
$layers = foreach ($l in $mlp.layers) {
    [ordered]@{ in = $l.in; out = $l.out; weight = $l.weight; bias = $l.bias
        weightSha256 = (Get-FileHash (Join-Path $dir $l.weight)).Hash
        biasSha256 = (Get-FileHash (Join-Path $dir $l.bias)).Hash }
}
[ordered]@{ modelId = 'm5c2-seed0'; rulesId = 'srsplus-allminiplus-ikick-core20261215'
    encoding = 'A155'; source = $mlp.source; layers = @($layers) } |
    ConvertTo-Json -Depth 4 | Set-Content (Join-Path $dir 'model.json')
```

重みの写しで試し、読み込めることを確かめました。本物のフォルダには作っていません。

## 確かめたこと

本物の `src/`・`tests/` は変えていません。作業ツリーの写しに当てて確かめました。

- 本物の作業ツリーで `git apply --check` が通りました。
- 写しでソリューション全体を Release でビルドし、警告 0、エラー 0 でした。
- テストの結果です。

| テスト | 結果 |
|---|---|
| `TetrioParity.Core.Tests` | 52 合格、0 失敗 |
| `TetrioParity.Search.Tests` | 1,045 合格、0 失敗 |
| `TetrioParity.Tracking.Tests` | 43/43 合格。本物の重みでの確認も合格 |
| `TetrioParity.ParityTracking.Tests` | 15 合格、0 失敗 |
| `tools/ContinuationRuntime.Tests` | 19 合格、0 失敗、未実行 0 |
| `TetrioParity.Continuation.Tests`（新規） | 15/15 合格 |

### 時間

E1 の 546 の開始状態を、コーディネータを通して計算しました。4スレッド、プロセスの優先度は BelowNormal です。値は、投入から結果が出るまでの時間（ms）です。

**測定中、ほかの作業で CPU 全体の負荷が 77〜84% ありました。** 空いているときの値ではありません。

| 場合 | 中央値 | p95 | p99 | 最大 | この計算の CPU（32 論理コア中） |
|---|---:|---:|---:|---:|---:|
| 位置が1つ（fp32）、続けて計算 | 16.1 | 43.5 | 54.9 | 89.6 | 2.86 コア（8.9%） |
| 位置が1つ（fp32）、400ms ごとに1回 | 17.8 | 45.5 | 82.3 | 110.0 | 0.15 コア（0.5%） |
| 途中から見始め、候補が平均 6.6個（int8）、続けて計算 | 41.8 | 121.5 | 174.3 | 201.4 | 2.60 コア（8.1%） |
| 途中から見始め、候補が平均 6.7個（int8）、400ms ごとに1回 | 43.9 | 140.8 | 190.0 | 319.4 | 0.36 コア（1.1%） |

- 位置が1つのときは、基準（p95 ≤ 100ms、p99 ≤ 250ms）に収まりました。
- **途中から見始めたときは、p95 が基準の 100ms を超えました。**
- 起動後の最初の1回は 122.8ms でした。重みの読み込みは 89ms、メモリの増加は約 41MB でした。
- 途中から見始めて候補が複数の 508状態のうち、幅が 0.02 以下で値が出るのは 226（44%）でした。残りは「—」です。

測り直すときは、次を実行します（ウィンドウは開きません）。

```
tests\TetrioParity.Continuation.Tests\bin\Release\net9.0-windows\TetrioParity.Continuation.Tests.exe --latency --model <重みのフォルダ> --states tools\ContinuationRuntime.Tests\Fixtures\e1-states.bin --threads 4
```

## 確かめていないこと

- アプリの起動、オーバーレイの見た目、文字の切れ方、36px 足した後の配置。TETR.IO と OBS が動いていたので、ウィンドウを開くものは実行していません。
- `Desktop.Tests`・`Realtime.Tests`・`Vision.Tests`・`Tetrio.Tests`・`Capture.Windows.Tests`・`Input.Windows.Tests`。ビルドだけ通しました。
- プレイ中の時間と、画面認識への影響。アプリの中では、並列の計算はスレッドプールの普通の優先度で動きます。上の計測より、ほかの処理を押しやすくなります。
- カウントダウン中の NEXT の見え方と、`TrySeedFirstTurn` が実際の対戦で効く割合。

## 気をつけること

- 値は b8d1 のままです。「最適に打ったとき」の確率ではありません（ツールチップの先頭に書いてあります）。
- NEXT の誤認識が1回通ると、合わないミノが来るまで、違う位置のまま計算します。追跡を残すようにしたので（指摘 1）、盤面の回復ではこの誤りは消えません。
- 盤面や NEXT が変わるたびに、値は「—」に戻ってから出ます。
