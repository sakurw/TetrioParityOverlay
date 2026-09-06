# TSD/TST production Pattern DB

## 同梱範囲と保証

`ProductionPatternCorpus`の有限grammar `production-mother-subsets-roof4-v1` を入力とします。
3つの母構造（6/7ミノTSD、7ミノTST）、16通りの屋根、準備配置の部分集合、
その補集合を初期盤面とする構成を列挙します。入力順もscopeの一部です。
全盤面、全tiling、全NEXT順、全7ミノT-Spinを列挙したという意味ではありません。

| 成分 | 入力 | 保存形 | ordered / verified | BFS states | 完全性 |
|---|---:|---:|---:|---:|---|
| StrictRelevant＋ExactOneParking | 5,040 | 1,413 | 3,638 / 3,638 | 4,617,478 | この有限grammarのみ完了 |
| HeuristicTwoParking（別ファイル） | 2,320 | 1,291 | 1,655 / 1,655 | 3,227,307 | 常にProvisional |

本番は総使用2..7×TSD/TST×Strict/Oneの24区分が全て非空です。
7ミノTSTはStrict 16形・One 77形、7ミノTSDはStrict 1形・One 14形です。
標準catalogは既存TFDB/reference 113形を保持して本番1,413形と結合し、計1,526形です。
この合成catalogの`PatternScopeComplete`はfalseです。別の2-parkingは標準catalogに含めません。
runtime全探索のCompleteをDB成分の完了で置換しません。

## 生成と再検証

既存`OfflinePatternGenerator`、`PatternNormalizer`、`PatternDatabaseCodec`、
`TSpinConstructionTemplate`を拡張・共有します。別のKernelモデルは作りません。
各入力の明示した配置順を共有Core BFSで検証し、中間満行を拒否します。
`OrderedConstructionVerifier`でHOLDなしの入力順・到達・終端回転・spin・実消去を検証後、
元の順序を保存した証拠を正規化します。runtimeではユーザーの実piece-flowを再構成して再検証します。
必須空き、支持、追加セル、配置、多重集合、支持部分順序、終端T、実消去行、回転witness、
policy、rule signatureは既存schema v1に保持可能であり、不要なschema移行は行いません。

kick用遮蔽物が静的な屋根範囲から漏れる旧除外を実データで検出しました。
回転alternativeの入口・支持・先行kickの遮蔽物まで関連領域に含め、最後は配置除去＋Coreで
真の冗長性を判定します。この修正で7ミノTSTの必要なO張り出しを正しく保持します。
広がったscopeのため、以前40件で打切りとなった回帰盤面は再びNodeLimitとなります。
候補を隠したり、上限を緩和してCompleteに見せたりはしません。

入力snapshot、入力順・全40行・終端・policyを含むSHA-256、明示revision、
固定work上限、全設定をmetadataに保存します。wall-clock上限は再現性を壊すためこの生成modeでは不可です。
原子的なBFS/ordered検証が上限を超えた場合も実states/peakを計上し、最終入力であっても未完了扱いです。
時間と実行環境はmanifestだけに記録し、決定論的binaryには入れません。

```powershell
dotnet run --project tools/TetrioParity.PatternDb.Generator -c Release -- --production --source-revision 0102dbc+hold7-production-v1 --output artifacts/patterns/production-tsd-tst-v1.tspdb --report artifacts/patterns/production-tsd-tst-v1.manifest.json
dotnet run --project tools/TetrioParity.PatternDb.Generator -c Release -- --production --provisional-two-parking --source-revision 0102dbc+hold7-production-v1 --output artifacts/patterns/provisional-two-parking-v1.tspdb --report artifacts/patterns/provisional-two-parking-v1.manifest.json
```

revision表記はPhase 7入力基準commit＋このPhase 8生成版ラベルです。
`0102dbc`単体に新compilerが含まれるという意味ではありません。
同一設定で出力先を変えた二回の生成で次のファイル全体SHA-256が一致しました。

- 本番: `7d04277eb7990831c61e2a3b9728f65c1ad3934ea618f8a7c12eb800b44890cb`
- 暫定Two: `eafbfce06828ed05f9d24a4180e708f9f0c38b62a3536e9b234a4501b84789a2`
- 本番入力: `b34f6d7c3dbdce5edbe58726395a8d3834279ac4059462aca5264df71262c2c7`

配布DBと全入力のreceiptは`src/TetrioParity.Search/Patterns/Data/`の同名`.tspdb`と
`.manifest.json`です。既存ファイルを置換する場合のみ`--overwrite`を明示します。
経過時間は本番二回目6.63秒、暫定Two初回4.70秒でした（同一マシンの単発値であり一般保証ではありません）。
本番peak retained estimateは50,563,092 bytesです。全プロセスRSSとは区別します。

Phase 12の最終版でも同一revision/configで本番・Twoを各2回、新しい出力先へ生成し、
全4回が配布版の上記SHA-256と一致しました。
[最終生成receipt](../artifacts/benchmarks/hold7-phase12-db-verification.json)と
[最終受入報告](HOLD7_FINAL_ACCEPTANCE.md)に結果を記録しています。
