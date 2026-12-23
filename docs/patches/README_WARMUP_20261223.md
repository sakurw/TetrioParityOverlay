# 最初の局面だけ遅い問題（2026-12-23）

`first-position-warmup-20261223.patch` は `src/TetrioParity.Desktop/Live/ContinuationProbabilityFeature.cs` だけを変えます。ランタイムの変更は不要です。

```
cd E:\TetrioParityOverlay
git apply docs\patches\first-position-warmup-20261223.patch
```

- 原因: アプリを起動してから最初の局面だけ、初めて使うコードのコンパイル（JIT）を待っていました。探索と証明は読み込み時に準備運転をしますが、その前後（局面の変換、結果の変換、表示の文字）はしていませんでした。
- 変更: モデルの読み込み中に、1局面を表示の文字まで通します。読み込みは画面とは別のスレッドで動きます。優先度や探索の設定は変えません。
- 効果（読み込み後の最初の局面、CPU 使用率 72〜88%、D と W で3回ずつ）: 92〜109 ms → 73〜95 ms。
- 値: 比べた最初の局面では、P_1〜P_5 は変わりませんでした。
- 確認していないこと: 実際のウィンドウの描画（WPF）の最初の1回。
- 戻すときは `git apply -R` を使います。
