# 選んだ行と盤面が食い違わないようにする（2026-12-24）

## 要約

- **行を選んでいる間に、同じ T-spin のもっと良い手順が見つかると、盤面と下の説明も新しい手順に変わります。** 今までは行だけが変わり、盤面と説明は前の手順のままでした。
- どちらの手順も正しいものでしたが、読んだ手順と盤面が違うことがありました。
- 短い手順から先に見つかるので、実際の対局では少ないはずです。回数は測っていません。

HOLD を使うかどうかは、盤面には出ません。行と説明の「HOLD後」「H·」で見てください。

## 入れ方

`tspin-way-20261224.patch` の後に当てます。アプリは終了しておきます。

```
cd E:\TetrioParityOverlay
git apply --check docs\patches\tspin-selection-20261224.patch
git apply docs\patches\tspin-selection-20261224.patch
dotnet build src\TetrioParity.Desktop\TetrioParity.Desktop.csproj -c Release
```

パッチの SHA-256: `b999eb0932cb8d2b6d099359743ba29d992597b39639d6f917856d4219cda432`

**2026-12-24 に入れました。** Release と Debug の両方を作りました。控えは `benchmarks/results/m2/worktree-backup-20261224/before-tspin-selection/` にあります。

## 戻し方

アプリを終了して、次を行います。

```
cd E:\TetrioParityOverlay
git apply -R docs\patches\tspin-selection-20261224.patch
dotnet build src\TetrioParity.Desktop\TetrioParity.Desktop.csproj -c Release
```

## 試したこと

| 試したこと | 結果 |
|---|---|
| 選んだ行に、後から良い手順を足す（61 回、うち 11 回は行が見えない位置） | 選んだ手順と行の手順が、いつも同じ |
| 同じことを、窓を出さずに本物のメイン画面で行う（31 回） | 行、説明、盤面が全部一致。直す前は 31 回とも食い違った |
| 画面なしのアプリのテスト（Release と Debug） | どちらも 74 個中 74 個が合格 |
| 別の担当による確認 | 入れてよい。食い違いを作った 163 回で、違いは 0 回。でたらめな操作 30,000 回でも 0 回 |

## 確かめていないこと

- 実際の画面と、実際に遊んだときの動き。

## リポジトリ

- `src/` と `tests/` だけを変えます。どちらもコミットしません。`tools/` の変更はありません。
