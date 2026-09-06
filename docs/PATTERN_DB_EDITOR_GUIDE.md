# Pattern DB：閲覧・手入力追加の使い方

## まずUIで試す

更新したアプリの「探索設定」にある **「DBを表示・追加…」** を押します。
別ウィンドウに「一覧・詳細」「手入力で追加」「使い方」の3タブが開きます。
認識・キャプチャを開始しなくてもDBの編集を試せます。

1. 内容を読むだけなら「一覧・詳細」で行を選択します。標準DBは従来113形＋本番TSD/TST 1,413形＝1,526形です。暫定2-parking 1,291形は標準DBへ混ぜず、別ファイルとして同梱しています。本番成分の有限scopeと再生成方法は[production DB](PRODUCTION_PATTERN_DB.md)を参照してください。
2. 追加の練習は「空のDBを作成」→「手入力で追加」へ進みます。
3. 初期入力のTSD例をそのまま使い、「手順の成立を確認」を押します。
4. 「成立確認済み：TSD / 1ミノ」と出たら「確認済みパターンを追加」を押します。
5. 「名前を付けて保存…」で、自分の `my-patterns.tspdb` を保存します。
6. 「このDBを探索に適用」を押すと、メイン画面のPattern DBがONになり、保存したDBを使います。

確認・追加ボタンは手入力タブの下側に固定しています。入力補助、例の再入力、
入力JSONの保存・読み込みは、左側の入力欄を下へスクロールすると表示されます。
内蔵DBに最初のTSD例を追加しても、既に収録済みなので件数は増えません。
練習には空のDB、内蔵の内容を残して拡張する場合は「内蔵DBを開く」を使ってください。
TFDBから検証・最小化した83形の追加内容は[TFDB取込ガイド](TFDB_PATTERN_IMPORT.md)を参照してください。

## 一覧と図の読み方

TST / TSD / TSS / Miniで絞り込みできます。TST/TSDは実消去数、TSSはFullの1行消去、
MiniはMini判定全体で絞り込みます。Miniの2行消去は一覧にMini-2と表示します。
行を選ぶと、右側に正規化後の照合形状、PatternId、終端T、配置ID、消去行、
最終回転の証拠、適用規則を表示します。詳細欄は選択・コピーできます。

| 表示 | 意味 |
| --- | --- |
| 灰色の `#` | 現在盤面に必要な既存セルの条件 |
| `×` | 空いていなければならないセル |
| 色付きのミノ | 構築で追加する配置と終端T |
| 無印のセル | この図では占有条件を指定しないセル。「必ず空」ではない |
| 金色の行枠 | 終端Tで実際に消去する行 |
| X / Y | 右方向 / 上方向へ増える局所座標 |

図は元盤面を丸ごと保存したものではありません。平行移動・反転の正規化により、
入力した左右や座標とは変わる場合があります。配置IDや一覧の準備ミノの並びも、
実際に置く順番を保証するものではありません。

「JSONを出力…」では全件の照合条件・セル座標・配置・回転の証拠・規則・メタデータを
閲覧用JSONに書き出せます。テキストエディターでPatternIdなどを検索できます。

## 自分のパターンを入力する

### 盤面

各行10文字、`#` は既存ブロック、`.` は空きセルです。1〜40行、上から下の順で入力し、
末行が床の `y=0` です。Xは左から0〜9です。入力より上は空として扱います。
最初から10セル埋まった行は受け付けません。

入力プレビューのセルをクリックして既存ブロックを塗る・消すこともできます。
色のミノは次の手順欄から描画するプレビューで、クリックによるミノ移動には対応していません。

### ミノを置く手順

1行に1配置、実際に置く順で入力します。最後はT、合計1〜7ミノです。

```text
ミノ 回転 原点X 原点Y [park]
```

ミノは `I J L O S T Z`、回転は `Spawn`（初期）、
`Right`（右90度）、`Reverse`（180度）、`Left`（左90度）です。
X/YはSRSの3×3または4×4枠の原点で、占有セルの左下とは一致しない場合があります。
ミノ・回転の選択欄とX/Yの入力欄から「手順に追記」も使えます。
ここで指定する回転は最終姿勢であり、入力するキー列ではありません。

例1：準備済みのTSD（UIの初期例）

```text
......#...
.....##..#
######...#
#######.##
```

```text
T Reverse 6 0
```

このTの占有セルは `(6,1), (7,1), (8,1), (7,0)` です。
`StrictRelevant` で確認するとTSDになり、床側の2行が消えます。

例2：Zを置いてからTSD

```text
.........#
#####....#
#######.##
```

```text
Z Right 4 1
T Reverse 6 0
```

同じく `StrictRelevant` で登録できます。読み込み可能な入力例は
[1ミノTSD](../tools/TetrioParity.PatternDb.Generator/examples/manual-tsd.json) と
[Z→TのTSD](../tools/TetrioParity.PatternDb.Generator/examples/manual-setup-tsd.json) にあります。

### 待避配置（parking）

通常は `StrictRelevant` を選びます。構築の関連性条件に含まれない配置を待避させる場合は、
その行末に `park` を付け、許可する最大個数に合わせてポリシーを選択します。

| ポリシー | 許可するpark指定 |
| --- | --- |
| StrictRelevant | 0個 |
| ExactOneParking | 最大1個 |
| HeuristicTwoParking | 最大2個。探索の網羅性は未証明 |

待避も盤面に実際にロックするミノです。終端Tにはparkを付けられません。
選択は最大許容数で、保存されるポリシーは入力に含まれるparkの実数に対応します。
たとえば例1の盤面で、`ExactOneParking` を選んで次の手順を確認できます。

```text
O Spawn -1 1 park
T Reverse 6 0
```

### 成立確認と入力の保存

「手順の成立を確認」は、指定順の移動・固定、途中でラインを消さないこと、
終端Tの回転・T-Spin・1〜3行消去と構築条件を検証します。
移動規則はTetrio SRS+、spin規則はAll Mini+です。別規則のDBへの追加は拒否します。
15秒の上限があり、実行中は「確認を中止」でキャンセルできます。
成立確認だけではDBに入りません。「確認済みパターンを追加」が必要です。
入力を変えると確認結果は無効になり、再確認が必要です。

元の盤面・指定順序を後で修正する場合は「入力をJSONに保存…」で下書きを残し、
「手入力JSONを開く…」で読み込んでください。追加は正規化後のIDで重複排除します。
登録済みパターンの直接書き換え・削除には対応していません。

| ファイル | 用途 |
| --- | --- |
| `.tspdb` | 一覧で開く・探索に適用する実際のDB |
| 手入力JSON | 元盤面・手順・ポリシーを再編集する入力形式（64 KiB以下） |
| 閲覧用JSON | 正規化済みDBの全内容を読む出力。手入力JSONとして再読み込みは不可 |

## 保存・探索への反映

内蔵DBそのものは書き換えず、自分の `.tspdb` として保存します。適用時に未保存なら
保存画面が開き、キャンセルした場合は探索設定を変えません。
保存後も「このDBを探索に適用」を押すまでは、探索で使うDBは切り替わりません。

選択は今回のアプリ起動中のみ有効です。再起動後はDBを開いて適用し直してください。
探索プロファイルを切り替えるとPattern DBなどの機能フラグはOFFに戻りますが、
選択ファイルは保持します。使い続ける場合はPattern DBをONにします。
メイン画面の「内蔵DBを使う」で内蔵に戻せます。

手入力の成立確認は1手順の検証で、全パターンの網羅証明ではありません。
新しいパターンを追加したDBは `PatternScopeComplete=false` になります。
実行時にも現在盤面・NEXT/HOLD・移動・spin・発火後状態を再検証します。
DBへの追加は、そのパターンが常に候補や推薦として表示される保証ではありません。

## CLIで読む・追加する

リポジトリのルートでPowerShellから実行します。出力先が存在する場合は
別名にするか、意図して置換する場合だけ `--overwrite` を付けます。

```powershell
# 現在の内蔵DBを閲覧用JSONに出力（--export-json省略時は標準出力）
dotnet run --project tools/TetrioParity.PatternDb.Generator -c Release -- --inspect embedded --export-json artifacts/patterns/embedded-view.json

# 入力例を検証し、空のDBから1件のDBを作る
dotnet run --project tools/TetrioParity.PatternDb.Generator -c Release -- --add-manual tools/TetrioParity.PatternDb.Generator/examples/manual-tsd.json --base-db empty --output artifacts/patterns/my-patterns.tspdb

# 別の手入力例を追加し、2件のDBを別名で保存
dotnet run --project tools/TetrioParity.PatternDb.Generator -c Release -- --add-manual tools/TetrioParity.PatternDb.Generator/examples/manual-setup-tsd.json --base-db artifacts/patterns/my-patterns.tspdb --output artifacts/patterns/my-two-patterns.tspdb

# 保存したDBを読む
dotnet run --project tools/TetrioParity.PatternDb.Generator -c Release -- --inspect artifacts/patterns/my-two-patterns.tspdb --export-json artifacts/patterns/my-two-patterns-view.json
```

`--base-db` は `empty`、`embedded`、既存DBのパスを指定できます。省略時は内蔵DBです。
入力JSONは次の形式です。閲覧用JSONとは別形式で、未知のフィールドは拒否します。

```json
{
  "BoardTopDown": ["......#...", ".....##..#", "######...#", "#######.##"],
  "Steps": ["T Reverse 6 0"],
  "Policy": "StrictRelevant"
}
```

## 登録できない場合

- 各盤面行が10文字か、X/Yと回転がプレビューの意図した配置と合うかを確認してください。
- 浮いたままの配置、他セルとの衝突、途中ライン消去、T-Spinにならない終端は登録できません。
- StrictRelevantで不要と判定される準備ミノは、待避ならparkと対応するポリシーを指定します。
- 15秒で中止した場合は、まず少ない手数で確認してください。タイムアウトは不成立の証明ではありません。
- 同じパターンは件数が増えません。例1は内蔵済みなので、練習時は空のDBを使ってください。
- DBの破損、異なる形式・規則、サイズ上限超過は読み込み・追加時に拒否されます。
  読み込めないDBが選ばれている場合は「内蔵DBを使う」で戻してください。

## 編集機能の初回検証結果

Releaseソリューションビルドは警告0・エラー0。Searchテスト259件、Desktopテスト17グループ、
Realtimeテスト6グループが成功しました。UIで内蔵30件閲覧、実際のTSD検証・追加・重複排除、
不正／変更後入力の拒否、DB・下書き再読込、探索への適用を確認しています。
CLIでも内蔵30件出力、例1→例2の2件DB作成と再読込、上書き指定なしの拒否と元ファイル不変を確認済みです。
一覧・手入力・使い方タブはテスト生成画像で表示確認しました。
これらは機能テストであり、実ゲーム中の推薦率や速度向上を測定したものではありません。
