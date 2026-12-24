# 選んだ手順を、盤面に最後まで描く（2026-12-24）

## 要約

- **「一覧」で行を選ぶと、手順の全部のミノを、メイン画面の盤面に描きます。** 今までは最初の 1 つだけでした。
- 数字は置く順番です。色はミノの色です。
- 最後の T はいちばん濃く、白い枠が付きます。要らないミノ（置いておくだけ）は薄く描きます。
- オーバーレイは変わりません。

![途中で列が消える手順](../../benchmarks/results/m2/tspin-way-shots/clear.png)

## 途中で列が消えるとき

列が消えると、上の段は下がります。消えた後に置くミノは、**今の盤面でその段がある高さ**に描きます。

- ミノどうしが重なることや、埋まっているマスに重なることはありません。
- 消える列をまたぐミノは、2 つに分かれて見えることがあります。
- このときは、手順の説明の先頭に「※列消しの後のミノは、今の段に合わせて出しています。」と出ます。

盤面が手順と合わなくなったとき（ミノを置いた直後など）は、何も描きません。

## 入れ方

`tspin-parts-20261224.patch` の後に当てます。アプリは終了しておきます。

```
cd E:\TetrioParityOverlay
git apply --check docs\patches\tspin-way-20261224.patch
git apply docs\patches\tspin-way-20261224.patch
dotnet build src\TetrioParity.Desktop\TetrioParity.Desktop.csproj -c Release
```

パッチの SHA-256: `a43baf74ab531c2e418c9cfabb04424c276224cf66579277483142d737603f86`

**2026-12-24 に入れました。** Release と Debug の両方を作りました。控えは `benchmarks/results/m2/worktree-backup-20261224/before-tspin-way/` にあります。

## 戻し方

アプリを終了して、次を行います。

```
cd E:\TetrioParityOverlay
git apply -R docs\patches\tspin-way-20261224.patch
dotnet build src\TetrioParity.Desktop\TetrioParity.Desktop.csproj -c Release
```

## 試したこと

| 試したこと | 結果 |
|---|---|
| 描く場所が正しいか | 10,184 個の手順で、全部のマスが正しい場所。そのうち約 800 個は、途中で列が消える手順 |
| 画面なしのアプリのテスト（Release と Debug） | どちらも 73 個中 73 個が合格 |
| 別の担当による確認 | 入れてよい。別の方法で 29,611 個の手順を調べ、間違いは 0 個 |

## 分かっている弱い所

- 行を選んでいる間に、同じ T-spin のもっと良い手順が見つかると、盤面と説明が前の手順のまま残ります。次のパッチ（`tspin-selection`）で直します。

## 確かめていないこと

- 実際の画面と、実際に遊んだときの動き。図は、窓を出さずに描いたものです。

## リポジトリ

- `src/` と `tests/` だけを変えます。どちらもコミットしません。`tools/` の変更はありません。
- 図は `benchmarks/results/m2/tspin-way-shots/` にあります。
