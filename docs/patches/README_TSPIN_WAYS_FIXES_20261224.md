# T-spin の手順の修正パッチ（2026-12-24）

## 要約

- **「消す列の最小数」を 2 以上にしたとき、あるはずの TSD が隠れる問題を直しました。** 試した局面では、TSD か TST ができる 91 局面のうち 23 局面で、直した版だけが見つけました。初めの設定（0）では、もともと起きません。
- 探索が使ったメモリーを、5 秒間局面が来ないときに返します。遊んでいる間は、今までと同じだけ使います（遅い CPU で約 190 MB、速い CPU で約 380 MB）。
- 画面の見え方と、初めの設定での結果は変わりません。

## 入れ方

`tspin-ways-20261224.patch` と `hold-ahead-20261224.patch` の後に当てます。

```
cd E:\TetrioParityOverlay
git apply --check docs\patches\tspin-ways-fixes-20261224.patch
git apply docs\patches\tspin-ways-fixes-20261224.patch
dotnet build src\TetrioParity.Desktop\TetrioParity.Desktop.csproj -c Release
```

パッチの SHA-256: `eb169194f7cd7bb7aef44aae09440a9d5c7039e2c1573997f0fa99fe1963c077`

**2026-12-24 に入れました。** Release と Debug の両方を作りました。モデルのフォルダーは触っていません。控えは `benchmarks/results/m2/worktree-backup-20261224/before-tspin-ways-fixes/` にあります。

起動のしかたは今までと同じです（`tools\playtest\Start-Playtest.ps1 -Condition B`）。

## 戻し方

アプリを終了してから行います。ほかの 2 つのパッチより先に戻します。

```
cd E:\TetrioParityOverlay
git apply -R docs\patches\tspin-ways-fixes-20261224.patch
dotnet build src\TetrioParity.Desktop\TetrioParity.Desktop.csproj -c Release
```

`git apply -R` が当たらないときは、控えの `files` の中身を同じ場所に戻します。このパッチが足す新しいファイルはありません。

## 試したこと

| 試したこと | 結果 |
|---|---|
| 画面なしのアプリのテスト（Release と Debug） | どちらも 57 個中 57 個が合格 |
| ランタイムの全部のテスト | 71 個中 71 個が合格（入れた版と同じソースの写しで実行） |
| メモリー（180 局面） | 新しく取った量は 166 MB。遊んでいる間は 189 MB、休みの後は 2 MB |
| 別の担当による確認 | 止める理由なし。787 局面で、メモリーの山は 209 MB。2,099 局面で、絞り込みの見落としは 0 件 |

最初の版は、局面のたびにメモリーを返していました。確認で、使う量の山が約 290 MB から 840〜1,020 MB に増えると分かり、入れる前に直しました。

## 分かっている弱い所

- 「消す列の最小数」を使うと、多くの局面で、探索が 0.4 秒の終わりまで続きます。TSS では終わらなくなるためです。
- 「消す列の最小数」が 2 のとき、T-spin がとても多い局面では、2 列の mini が漏れるかもしれません。試した局面では起きていません。
- P_n の探索だけが見つける 5〜6 ミノの TSD は、絞り込みを使うと、まだ漏れることがあります。
- 実際の画面と、実際に遊んだときの動きは、確かめていません。

## リポジトリ

- `src/` と `tests/` はコミットしません。
- `tools/` でコミットするファイル:
  - `tools/ContinuationRuntime/ContinuationRoutes.cs`
  - `tools/ContinuationRuntime/ContinuationRoutePoses.cs`
  - `tools/ContinuationRuntime.Tests/RouteTests.cs`
  - `tools/ContinuationRuntime.Tests/Program.cs`
