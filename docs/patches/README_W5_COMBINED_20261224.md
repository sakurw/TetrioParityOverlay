# W5 と修正値のまとめパッチ（2026-12-24）

## 要約

- `w5-combined-20261224.patch` は、次の 4 つを 1 つにしたものです。元のパッチは、別に当てません。
  - `metrics-count-20261223.patch`
  - `refiner-v3-20261223.patch`
  - `w5-shift-20261224.patch`
  - 修正値（先読みの後の値）のための、P_4 の足す数と、値の範囲
- モデルのフォルダーは `final-W5` に替えます。**P_4 と P_5 の最初の値が、はっきりしない高い盤面で平均 0.05〜0.07 上がります。**
- **修正値の計算は切れたままです。** GPU か CPU を使うかは、ユーザーが決めます。
- **修正値を切っていても、「回数」の表示が少し変わります。** P_n と合わないときは「—」になります。古い 380 局面では、実戦の 3.7%（W45）、W5 では 4.6% でした。
- **2026-12-24 に入れました。** 控えは `benchmarks/results/m2/worktree-backup-20261224/` にあります。

## 起動のしかた

PowerShell で、次のように起動します。今までと同じです。

```
$env:TETRIO_D1_CONTINUATION = "1"
E:\TetrioParityOverlay\src\TetrioParity.Desktop\bin\Release\net9.0-windows\TetrioParityOverlay.exe
```

画面のツールチップの「ネット」に `m6-run15-best-30min` と出ます。ネットは W45 と同じなので、この名前では W5 と区別できません。

修正値も試すときだけ、起動の前に次の行を足します。ゲームや OBS への影響は、まだ測っていません。

| 使うもの | 足す行 |
|---|---|
| CPU | `$env:TETRIO_D1_REFINER = "cpu"` |
| GPU | `$env:TETRIO_D1_REFINER = "gpu"` と `$env:TETRIO_D1_REFINER_PYTHON = "<torch が入った python.exe>"` |

## 入れ方

1. アプリを終了します。
2. 触るファイルと、今の `app-model` を控えます。控えは `benchmarks/results/m2/worktree-backup-20261224/` に置きます。
3. パッチを当てて、作り直します。

```
cd E:\TetrioParityOverlay
git apply --check docs\patches\w5-combined-20261224.patch
git apply docs\patches\w5-combined-20261224.patch
dotnet build src\TetrioParity.Desktop\TetrioParity.Desktop.csproj -c Debug
```

4. `benchmarks\results\m2\candidates\next\final-W5` の `model.json` と `reliability.json` を、`benchmarks\results\m2\app-model` に上書きします。ほかのファイルは同じです。

**パッチと作り直しを先に、フォルダーを後にしてください。** 前のアプリは `final-W5` を読まずに、値を出しません。新しいアプリは、前のフォルダーも読めます。

## 戻し方

表示の値だけを W45 に戻すなら、アプリを終了して、2 つのファイルを戻すだけです。作り直しは要りません。

```
cd E:\TetrioParityOverlay\benchmarks\results\m2
Copy-Item worktree-backup-20261224\app-model-W45\model.json, worktree-backup-20261224\app-model-W45\reliability.json app-model
```

プログラムも戻すなら、続けて次を行います。

```
cd E:\TetrioParityOverlay
git apply -R docs\patches\w5-combined-20261224.patch
dotnet build src\TetrioParity.Desktop\TetrioParity.Desktop.csproj -c Debug
```

`git apply -R` が当たらないときは、`worktree-backup-20261224\files` の中身を同じ場所に戻し、`new-files.txt` にあるファイルを消します。**プログラムだけを戻して、フォルダーを W5 のままにしないでください。** 値が出なくなります。

## 値の作り方

| | 最初の値 | 修正値 |
|---|---|---|
| P_1〜P_3 | W45 のまま | 足しません |
| P_4 | W5 の足す数（表示値の 4 区間ごと） | 1・2・4 手先で 0.509・0.507・0.572 |
| P_5 | W5 の足す数 | 最初の値と同じ足す数 |

- 数は logit の目盛りです。0.02 以下と 0.98 以上は動かず、証明の上限も超えません。
- 時間切れで 3 手先が最後になったときは、2 手先の数と範囲を使います。3 手先では合わせていません。
- 候補 2 手の答えは使いません。
- 修正値は、証明があるときのほかは、いつも「大まか」（C）です。

### 修正値の範囲

値と手数で幅が変わる範囲に替えました。先に基準を決め、試験用の局面で 1 回調べて、12 個の条件に全部合格しました（`benchmarks/results/refined-ranges.json`）。打ち手 `B` の勝率が範囲に入った割合です。

| | 1 手先 | 2 手先 | 4 手先 |
|---|---|---|---|
| P_4 | 95.2 ± 0.9% | 92.8 ± 1.2% | 93.2 ± 1.0% |
| P_5 | 96.6 ± 0.6% | 93.4 ± 0.8% | 94.6 ± 0.8% |
| P_4、HOLD の後 | 96.5 ± 1.3% | 92.3 ± 2.8% | 93.9 ± 2.0% |
| P_5、HOLD の後 | 97.4 ± 1.3% | 95.1 ± 1.6% | 95.8 ± 1.4% |

- 幅の平均は 0.28〜0.36 です。前の固定の範囲（0.30〜0.35）と、あまり変わりません。前の範囲も、この局面では 93〜96% でした。
- この試験用の局面は、W5 と修正値の試験でも使ったものです。

## 試したこと

| 試したこと | 結果 |
|---|---|
| 画面なしのアプリのテスト | 42 個中 42 個が合格 |
| ランタイムの全部のテスト（入れた後の実物でも） | 68 個中 68 個が合格 |
| 別の担当による確認 | 止める理由なし。足し方は Python と 10⁻⁷ 以下の差 |
| 同じ局面をもう一度（400 局面、時間の制限なし） | 証明の範囲が同じ 394 局面では、値も完全に同じ。残り 6 局面の差は 0.00005 以下 |
| 同じ局面をもう一度（80 ms の制限あり） | 392 局面が同じ。4 局面で 0.01 を超えて違い、最大 0.114。探索が終わる段が変わるため |
| 最初の値が出る時間 | 前の版 3 回、新しい版 4 回。準備の後の最大は、前が 80.7〜81.3 ms、新しい版が 80.6〜81.3 ms。中央値はどちらも約 47〜54 ms。新しい版の 1 回だけ、袋の候補が複数の局面で 107 ms と 153 ms が出た。ほかの 3 回では出ず、原因は分かっていない |

時間を測ったときは、4 スレッドで、CPU の一部（論理 16〜31）だけを使いました。アプリの普段の時間とは違います。前の版との比較に使ってください。

## 確かめていないこと

- **画面の読み取りの時間の試験（`TetrioParity.Realtime.Tests`）が、このパッチを当てた状態で 1 回失敗しました。** NEXT の変化から表示まで 128 ms で、上限は 100 ms です。遅い CPU だけを使い、優先度も「通常以下」でした。パッチなしでは試していないので、パッチとの関係は分かっていません。窓が開く試験なので、やり直していません。
- **新しい版の時間の測定で、1 回だけ、最初の値に 107 ms と 153 ms かかりました。** 袋の候補が複数の局面です。ほかの 3 回では出ませんでした。原因は分かっていません。
- 実際の画面と、ゲームや OBS が動いているときの時間。
- 修正値を使う設定で、準備が思わぬ失敗をしたとき。値がまったく出なくなる道が 1 つあります（確認で見つかりました）。修正値を使い始める前に直します。
- 足した後の修正値を、実際の GPU エンジンとつないだ動き。エンジンは変えていません。版 3 のパッチのときに、足す前の形で確かめました。
- P_4 と P_5 が、最適に打ったときの値に近づいたか。`B` の勝率も下限です。W5 では、`B` より 0.05 を超えて高い局面が増えました（P_4 0.8% → 2.7%、P_5 1.1% → 4.2%）。

## リポジトリ

- `src/` と `tests/` には、ユーザー自身の変更があります。コミットしません。
- `tools/` でコミットするファイル:
  - `tools/ContinuationRuntime.Tests/AfterMoveTests.cs`
  - `tools/ContinuationRuntime.Tests/Fixtures/queue/value-shift.json`
  - `tools/ContinuationRuntime.Tests/Program.cs`
  - `tools/ContinuationRuntime.Tests/ReliabilityTests.cs`
  - `tools/ContinuationRuntime.Tests/ValueShiftTests.cs`
  - `tools/ContinuationRuntime/ContinuationCertifiedEvaluator.cs`
  - `tools/ContinuationRuntime/ContinuationQueueAfterMove.cs`
  - `tools/ContinuationRuntime/ContinuationReliability.cs`
  - `tools/ContinuationRuntime/ContinuationShownValue.cs`
  - `tools/ContinuationRuntime/ContinuationValueShift.cs`

## 追記（2026-12-24、`refiner-start-20261224.patch`）

- 値を直すプログラムの起動に失敗しても、最初の値が消えないようにしました。記録には最も低い列（`lowest=`）も残します。
- **プログラムを戻すときは、先に `git apply -R docs\patches\refiner-start-20261224.patch` を動かし、その後で W5 のパッチを戻します。**
