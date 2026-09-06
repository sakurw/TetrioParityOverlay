# TFDB取込とコンパクト画面

## 結果と使い方

TFDBの50,867ページを検査し、既存形と重複しない **83形** を標準Pattern DBへ追加しました。
既存30形と合わせて **113形** です。新規形はT-Spinの成立確認後に不要セルを除去し、
必要な局所範囲だけを保存しています。標準DBはアプリに埋め込まれているため、
CSVを別途ダウンロードしてから起動する必要はありません。

1. 「探索設定」の「DBを表示・追加…」を開きます。
2. 独自DBを選択していた場合は「内蔵DBを開く」で標準の113形へ戻します。
3. 「一覧・詳細」で形を選び、必要な既存セル・空間・T配置・回転の証拠を確認します。
4. 「このDBを探索に適用」でPattern DBをONにします。
   メイン画面の「内蔵DBを使う」でも標準DBを選択してONにできます。

DBの使用フラグは従来どおり初期OFFです。プロファイル変更時もOFFに戻るため、
使用する場合はONにしてください。独自DBの選択も引き続き利用できます。
手入力追加・JSON閲覧は[Pattern DB操作ガイド](PATTERN_DB_EDITOR_GUIDE.md)を参照してください。

## 元データの正しい読込

出典は [TFDBの指定CSV](https://github.com/sakurw/TFDB/blob/6e4eeae4a60748d9bcb7f38238aa67f655b2d622/table_backup/FumenPage_202407062257.csv) です。
取込対象をコミット `6e4eeae4a60748d9bcb7f38238aa67f655b2d622` に固定しました。

実際の列名は `FumenPage01` です。取込機能では `FumenPageCode01` という別名も受け付けます。
`1` は既存セル、`0` は空きセルで、10文字ずつ上から下へ読みます。

重要な点として、このCSVの **最後の10文字は通常盤面ではなく、Fumenの盤面外ガベージ行
（y=-1）** です。生成コードが `decoded_page.field.string()` を使用し、
ライブラリが既定でガベージ行を末尾に出力することを確認しました。
末尾を通常盤面として扱うと、床が1段ずれます。
[TFDB生成コード](https://github.com/sakurw/TFDB/blob/6e4eeae4a60748d9bcb7f38238aa67f655b2d622/fumen%E4%B8%80%E6%8B%AC%E6%8A%95%E5%85%A5%E7%94%A8%E3%83%84%E3%83%BC%E3%83%AB/FumenInfor_To_FumenPage.py)、
[使用ライブラリのfield実装](https://github.com/sakurw/TFDB/blob/6e4eeae4a60748d9bcb7f38238aa67f655b2d622/AP/venv/lib/python3.10/site-packages/py_fumen_py/field.py) を参照してください。

ガベージ行をちょうど1行分だけ分離し、その直前の行を通常盤面の床y=0として扱います。
ガベージ行にセルがある69ページも、通常盤面部分は検査しました。
通常盤面の下側にある空行まで一律に削ることはしていません。

## 成立確認と最小化

取込は次の順に行います。

1. 元盤面に対して、終端Tを置くと実際に1〜3行が消える配置を列挙します。
2. 共通物理エンジンで、スポーンからの到達性、固定、最後の回転、Mini/Full、実消去行を検証します。
3. 消去行以外の不要な既存セルを削除し、削除するたびに同じ終端姿勢・消去行・Mini/Fullを再検証します。
4. これ以上1セルずつ削除できなくなるまで繰り返します。
5. 成立を証明した回転経路から最小の局所範囲を持つものを選び、外側の不要な行・列を切り落とします。
6. 平行移動・左右反転と、異なる回転証拠だけによる重複を除外します。
   既存の準備済みT形も比較時に最小化し、以前の余分な屋根セルなどの違いだけで新規扱いしません。

T-Spinの角、接地の支持、必要な回転入口まで削ることはありません。Miniの不動判定やkick成立に必要な、角以外のブロックもDB条件へ保持します。
内部の列を詰めて異なる配置にする操作も行いません。
新規83形は2〜5列、3〜7行の局所範囲になり、そのうち16形は3×3です。
回転入口のため、3×3より大きな範囲が必要な形も残しています。

ここでの「最小」は、同じ発火結果を維持できる不要セルと外周を取り除いた
**削除最小形** です。あらゆる複数セルの同時書換えまで比較した数学的な大域最小を主張するものではありません。

元盤面での成立確認中に、空きセルを勝手に埋めてラインを完成させることはしていません。
物理検証では消去行の実セルを保持し、DB化するときだけ局所範囲外の行埋め部分を省略します。
実際の探索では現在盤面のライン全体を再検証するため、局所図が一致するだけでは採用しません。
既存DBの同型比較でのみ、その既存テンプレートから検証用盤面を再構成しています。

## 取込件数

| 段階 | 件数 |
| --- | ---: |
| CSVページ数 | 50,867 |
| 同じ通常盤面の重複ページ | 17,167 |
| 検査した異なる通常盤面 | 33,700 |
| 空盤面 | 1 |
| 既に完成行を含む盤面 | 9,032 |
| 即時のライン消去T-Spinを証明できない盤面 | 11,954 |
| 即時のライン消去T-Spinを証明した盤面 | 12,713 |
| 証明した終端配置・分類の組合せ | 37,201 |
| 既存形に対応する終端結果 | 11,975 |
| 今回の取込内で同型だった終端結果 | 25,143 |
| 新規の最小形 | 83 |
| 既存30形と合わせた標準DB | 113 |

入力形式エラーは0件です。
`33,700 = 1 + 9,032 + 11,954 + 12,713`、
`37,201 = 11,975 + 25,143 + 83` で内訳が一致します。

標準DB全体の内訳は、Full TSS 35形、Full TSD 18形、Full TST 4形、
Mini 1行消去51形、Mini 2行消去5形です。UIではMini 2行消去を `Mini-2` と表示します。
認識規則は既存アプリと同じTetrio SRS+ / All Mini+です。

## 取込範囲と探索への影響

CSVには盤面はありますが、準備ミノの順番はありません。
今回の新規83形は「その盤面に終端Tを置いて発火できる形」であり、
準備手順やNEXT/HOLDを推測して登録したものではありません。
既存30形に含まれる準備ミノ付きの24形は保持しています。

除外理由の `NoImmediateLineClearingTSpin` は、
**その盤面に今Tを置く場合の、1〜3行消去を伴うT-Spinが未成立** という意味です。
将来ほかのミノを積めばT-Spinが可能になる形まで、永久に不可能と判定したものではありません。
0行消去だけのspin、すでに完成行があるページも今回のDB取込対象外です。

実行時は、現在盤面、実際のCURRENT/NEXT/HOLD、到達性、T-Spin、実消去、
既存の探索範囲・発火後評価を再検証します。DB登録は常時推薦される保証ではありません。
収録数の増加は確認していますが、実ゲームでの発見率・速度向上を測定した結果ではありません。
`PatternScopeComplete` はfalseです。

## ファイルと再現コマンド

標準DBは [tfdb-minimal-v1.tspdb](../src/TetrioParity.Search/Patterns/Data/tfdb-minimal-v1.tspdb)、
固定の取込記録は [マニフェスト](../src/TetrioParity.Search/Patterns/Data/tfdb-minimal-v1.manifest.json) です。
旧30形の `test-patterns-v1.tspdb` は再現テスト用として変更せず残しています。

- 入力CSV：7,888,489 bytes
- 標準DB：7,592 bytes
- 実行時インデックスの推定保持量：1,089,280 bytes（プロセス全体のメモリ量ではありません）
- CSV SHA256：`B28289310D9A8E16B20DC8624471EB92FF595222A13A1FDDBF1228DF5E1A91C1`
- DB SHA256：`B1266CD25A16050044E9CFB631BD6700C5CE3DD391BD2340EDCDBAA15D3B0F22`

リポジトリ直下のPowerShellで、保存済みCSVを指定します。

```powershell
dotnet run --project tools/TetrioParity.PatternDb.Generator -c Release -- --import-tfdb artifacts/tfdb/FumenPage_202407062257.csv --base-db src/TetrioParity.Search/Patterns/Data/test-patterns-v1.tspdb --output artifacts/tfdb/reproduced.tspdb --report artifacts/tfdb/reproduced-report.json --source-url https://github.com/sakurw/TFDB/blob/6e4eeae4a60748d9bcb7f38238aa67f655b2d622/table_backup/FumenPage_202407062257.csv

dotnet run --project tools/TetrioParity.PatternDb.Generator -c Release -- --inspect embedded --export-json artifacts/tfdb/current-patterns.json
```

出力先が存在すると拒否します。置換したい場合だけ `--overwrite` を付けてください。
CSV・元DB・出力DB・レポートには異なるパスが必要です。
既定の `--base-db embedded` では拡充済み113形が基準になるため、
初回83形の追加結果を再現する場合は上記の旧30形パックを明示します。

今回の全行の採否・出典対応は `artifacts/tfdb/tfdb-import-verified-report.json`、
全113形の閲覧用JSONは `artifacts/tfdb/patterns-113.json` に保存しました。
レポートの `Pages` からFumenId/FumenPageを検索し、
`PatternIds` を閲覧用JSONと照合できます。元CSV・実行レポートは生成物なので、
クリーンなチェックアウトではCSVを取得してコマンドを実行すると再生成できます。

## CURRENT・HOLDと画面配置

CURRENT・HOLDをNEXTと同じ表示領域にまとめました。
CURRENTは確定したpiece-flow履歴から表示し、画像中のactiveミノから推測しません。
HOLDはミノ・空・未確定を区別します。

主要な判定・盤面・CURRENT/HOLD/NEXTは画面内に残し、
認識設定、操作、ログ、探索設定や詳細をタブで切り替える構成にしています。
各タブの内容は従来の情報・操作を保持しています。

## 検証結果

- Releaseのソリューションビルド：成功、警告0件・エラー0件。
- Search：268項目成功。CSV全50,867行の再取込、新規83形の出典盤面での再証明、必要な支持・回転阻害ブロックの保持、標準搭載113形とのID一致を含みます。
- Desktop：20項目成功。PatternDBの閲覧・編集に加え、CURRENT/HOLD表示と1120×760・1440×900での各タブの配置を検証しています。
- Realtime：6項目成功。

検証ログは `artifacts/benchmarks/tfdb-ui-solution-build-verified.log`、
`tfdb-search-tests-verified.log`、`tfdb-desktop-tests-verified.log`、
`tfdb-realtime-tests-verified.log` に保存しています。
