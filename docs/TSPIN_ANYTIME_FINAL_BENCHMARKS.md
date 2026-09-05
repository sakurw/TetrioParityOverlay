# 継続anytime探索 — Phase K最終benchmark

測定日は2026-09-06（JST）。旧baselineは23a87c6、最終Search binaryは
d506aba + Phase K working treeで測定した。実装内容は[最終レポート](TSPIN_ANYTIME_IMPLEMENTATION_REPORT.md)を参照。

## 結論と測定条件

21ケースのstrict比較では、各反復の2秒時点合計が旧302→新392経路。
新実装は深いTSDを発見する一方、100msの合計中央値は旧61→新45で、常に速く・多くなるわけではない。
1個parkingを許したReviewでは、実操作で検証した7ミノTSTを発見した。
MITM/DB/heuristicは局面依存の損失や未確認の利益があるため、最終既定値はすべてOFF。

- Windows 11 build 26100、.NET 9.0.14、32論理processor、Intel64 Family 6 Model 183 Stepping 1。
- 電源はBalanced（381b4222-f694-41f0-9685-ff5bb260df2e）。Release、各variant 1 warm-up + 3測定。MITM構造microのみ2 + 10。
- 3標本からp95等は推定しない。表は特記なければ標本中央値。micro以外は統計的な高速化保証ではない。
- 旧版は各100/500/1000/2000msでfresh one-shot。100msは1500 states / 40 results / 100 memo entries、長い時点はstate/resultsを時間比で拡大。
- 新版はMaxN=7の単一sessionを累積100/500/1000/2000msまで継続。通常比較はReviewBalancedをstrictに明示override。profile比較は既定policyのまま。
- 観測量子は10ms / 512 states / 8 results / 4 ordered以下。実効profileのslice/cumulative制限も適用する。旧版と同じ仕事量を与えた比較ではない。
- duty sleepと強制GCは入れない。初期化を含むactive-search時間であり、UIのwall-timeではない。最初の候補時刻はslice公開時点の上界。旧版はSearchの戻り時刻。
- 終了したsessionは実終了時点の値を保持し、指定時刻まで架空の待機をしない。atomic BFS/検証は量子を超過し得る。
- 旧APIは中断layerを返さないため候補/workは観測できた下限。ordered呼出し数・session memory等の未取得項目はnullであり、0ではない。
- 新版は内部64経路の保持数で、探索で遭遇した全候補数ではない。旧版の記録集合には同じ保持上限がない。異なる現在手数とは別に集計する。
- board全40行、CURRENT/NEXT/HOLD、180設定、実効予算、rank vector、path key、provenance、work/reuse等はrawに保存した。

旧Search SHA256: 0F160CB1ECA962ECAAA7A36B4616E535A1A253B706D8DC866355119A7F4C1A1F。
最終Search SHA256: 743EBA3ED1CB76FFB50B64D17FD61F23A40190965F40AA3647FECE9449B46C21。
最終主測定harness SHA256: F18539C76539EA38D1612225112595CCA30FB55D01AD82BE3EA7631FDAF2D363。
各rawのEnvironmentに実際のbinary/時刻を記録し、後の資料変更を測定済みbinaryと偽装しない。

## コーパスと候補数

current/held/late T、稀なTSD/TST、多数TSS、重いearly goal、5/6/7ミノ、
1/2 parking、reroot成功/不一致、同multiset別順序、corner共有、高いenvelope、
壁kick、180有効/無効の21ケース。固定井戸を共有する行があるため21独立分布の代表標本とはみなさない。
reroot名の2行は通常のroot探索比較であり、遷移性能は別節で測った。

各セルは「旧 / 新」の保持・観測経路数の中央値。

| ケース | 100ms | 500ms | 1000ms | 2000ms | 2sの異なる現在手 旧/新 | 2s最大検証深度 旧/新 |
|---|---:|---:|---:|---:|---:|---:|
| current-t-immediate | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| held-t | 8/1 | 28/17 | 29/20 | 29/29 | 13/16 | 4/6 |
| late-t | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| rare-tsd | 8/4 | 10/8 | 10/8 | 10/10 | 3/3 | 3/3 |
| rare-tst | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| many-tss | 8/2 | 28/19 | 29/20 | 29/29 | 13/16 | 4/6 |
| difficult-early-goal | 4/0 | 4/8 | 4/14 | 71/31 | 13/8 | 5/7 |
| deep-five-tsd | 0/12 | 48/35 | 67/42 | 67/46 | 8/9 | 4/6 |
| deep-six-tsd | 0/3 | 0/25 | 0/32 | 0/36 | 0/6 | 0/6 |
| deep-seven-tst | 0/0 | 0/36 | 0/36 | 0/36 | 0/6 | 0/6 |
| one-parking | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| two-parking | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| exact-reroot-success | 8/2 | 28/18 | 29/20 | 29/31 | 13/16 | 4/6 |
| reroot-mismatch | 8/3 | 28/20 | 29/20 | 29/30 | 13/16 | 4/6 |
| multiset-order-a | 0/3 | 0/25 | 0/32 | 0/36 | 0/6 | 0/6 |
| multiset-order-b | 0/3 | 0/12 | 0/16 | 0/38 | 0/7 | 0/6 |
| corner-alternatives | 8/2 | 28/18 | 29/20 | 29/29 | 13/16 | 4/6 |
| high-envelope | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/1 |
| wall-kick | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/1 |
| 180-enabled | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/1 |
| 180-disabled | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 1/1 |

消去種別は全21ケース×3反復を時点ごとに合算した比率。異なる時点を合算しない。
品質確定にはExactAffineを含む。旧APIでは同じcertainty内訳を取得していないため、
新ExactAffineの件数だけから旧版との差は断定しない。

| 時点/版 | 合計経路 | TST % | TSD % | Full TSS % | Mini TSS % | 品質確定経路 |
|---|---:|---:|---:|---:|---:|---:|
| 100ms 旧 | 191 | 6.28 | 3.14 | 20.42 | 70.16 | 151 |
| 100ms 新 | 127 | 9.45 | 49.61 | 23.62 | 17.32 | 53 |
| 500ms 旧 | 633 | 1.90 | 0.95 | 10.90 | 86.26 | 468 |
| 500ms 新 | 737 | 1.63 | 64.72 | 19.95 | 13.70 | 396 |
| 1s 旧 | 705 | 1.70 | 2.98 | 9.79 | 85.53 | 495 |
| 1s 新 | 867 | 1.38 | 54.79 | 21.80 | 22.03 | 489 |
| 2s 旧 | 906 | 1.32 | 2.32 | 8.28 | 88.08 | 558 |
| 2s 新 | 1176 | 1.02 | 39.54 | 19.73 | 39.71 | 686 |

新2sのExactAffineは408経路（上記品質確定686の内数）。
2sで深度5以上/6以上/7の候補を実検証できたケース数は、各反復とも旧1/0/0、新11/11/1。
深度へのwork配分だけなら旧の観測下限9/6/4、新17/17/9。
「visited」は初回量子の実行であり、深度の完了・候補発見ではない。
strictの7ミノ候補はdifficult-early-goalのもの。7ミノTSTと混同しない。

rare-tsdのTSD数は旧100msでも新2sでも2で、最善rankも品質確定/Balanced/
hole 0/Full TSS/2ミノで同じだった。新2sは深度6のworkを実行し、旧100msの
公開済みlayer下限は3だが、旧中断layerの未観測workまで比較できるわけではない。
TSD追加発見の明確な例はdeep-six-tsd（旧100ms 0→新2s 15 TSD）、
rare-tstの追加TSTは後述のExactOneParkingで確認した。

## 初回公開・実work・保持量

共通して100ms測定で3/3候補があった例の初回公開中央値は、
current-t-immediateが旧104.37→新12.74ms、held-tが24.40→11.40ms、
rare-tsdが30.24→7.09ms。一方、即時に終わるhigh-envelopeは0.45→0.56ms。
slice公開上界と旧one-shot戻り値の比較であり、同一内部処理のspeedupではない。
新difficult-early-goalの初回は202.57ms、deep-six-tsdは88.39ms（いずれも最終時点で3/3）。

以下はstrict主測定の2s値。allocationは累積一時割当、peak residentは保守的保持量推定であり、
同一単位でも意味が違う。旧版の中断layer state下限から削減率は計算しない。

| ケース | 新states | 新ordered | 旧/新allocation MiB | 新peak resident MiB | 新BFS hit/miss | cursor作成/再開 | 共有で回避したplan solve |
|---|---:|---:|---:|---:|---:|---:|---:|
| current-t-immediate | 17740 | 0 | 2261.92/927.35 | 53.49 | 0/1 | 14/559 | 350 |
| held-t | 33334 | 1034 | 1460.05/1865.46 | 100.72 | 3729/456 | 42/1417 | 0 |
| deep-six-tsd | 11238 | 2059 | 3372.52/3786.31 | 66.41 | 10036/1567 | 129/438 | 1973 |
| difficult-early-goal | 21708 | 1484 | 4294.43/1947.19 | 78.22 | 3099/409 | 109/1317 | 48 |

これらは全て2sでCanContinue=true。legacy互換CompletenessのTimeLimitReachedをsession停止と読まない。
停止判断はCoverageStatus、CanContinue、実際の累積上限で行う。
新主測定process-lifetime peak working setは153,653,248 bytes。各sampleのpeakではない。

## policy/profileと実測に基づく既定値

旧64/128MiB設定のheld-tでは、ある事前測定で約73/135MiBのatomic推定量に達し、
約178/306msでメモリ停止した。最終はLive 128MiB、Balanced 192MiB、Deep 256MiBへ調整。
slice、CPU/state/ordered ceiling、cache 8/16/32MiB、duty 50/65/75%は維持した。
最終15 profileケースではメモリ停止を観測せず、残る資源停止はstate/ordered制限である。
これは全盤面でメモリ停止がなくなる保証ではない。

| ケース / profile | 実観測終了ms | 経路 / TST / TSD | 最大検証深度 | peak推定MiB | 2s時点 |
|---|---:|---:|---:|---:|---|
| held-t / Live | 1522.18 | 29 / 0 / 11 | 6 | 87.25 | ordered上限 |
| held-t / Balanced | 1003.86 | 27 / 0 / 14 | 6 | 148.08 | state上限 |
| held-t / Deep | 2000.16 | 34 / 0 / 14 | 6 | 175.58 | 継続可能 |
| rare-tst / Live | 671.75 | 0 / 0 / 0 | 0 | 52.19 | state上限 |
| rare-tst / Balanced | 1050.61 | 7 / 7 / 0 | 4 | 91.56 | state上限 |
| rare-tst / Deep | 2000.06 | 7 / 7 / 0 | 4 | 93.77 | 継続可能 |
| deep-seven-tst / Live | 2000.15 | 36 / 0 / 36 | 6 | 44.77 | 継続可能 |
| deep-seven-tst / Balanced | 1126.34 | 42 / 1 / 41 | 7 | 77.16 | state上限 |
| deep-seven-tst / Deep | 2000.36 | 46 / 1 / 45 | 7 | 89.91 | 継続可能 |
| one-parking / Live | 1164.38 | 0 / 0 / 0 | 0 | 45.42 | state上限 |
| one-parking / Balanced | 950.54 | 7 / 0 / 7 | 2 | 76.54 | state上限 |
| one-parking / Deep | 2000.29 | 21 / 0 / 7 | 2 | 94.96 | 継続可能 |

LiveはStrictRelevant、ReviewはExactOneParkingであり、同じscopeの性能比較ではない。
主測定の明示one/two policyでは、one-parkingは7 TSD、two-parkingは39 TSDを保持。
両方ともstate上限停止であり、特にtwoのbeam枝刈りから網羅証明は得られない。

手作りwitnessを実Coreで確認した[fixture receipt](../artifacts/benchmarks/persistent-phase-k-fixture-proofs-final.json)は、
N2 TSD、N5/N6 TSDがstrict構造にも適合し、N2/N7 kicked TSTは合法だがstrictのoverhang冗長判定に外れることを記録する。
そのTSTをExactOneParkingで発見することはscope拡張の成果で、strict完全性の証拠ではない。

## optional feature ablation

同じ最終Release、strict、3反復。セルは100/500/1000/2000msの保持経路中央値。

| ケース | 全OFF | MITM ON | DB ON | heuristic ON |
|---|---|---|---|---|
| held-t | 3/17/20/29 | 2/17/20/29 | 2/20/20/30 | 2/12/20/23 |
| rare-tst | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 | 0/0/0/0 |
| deep-six-tsd | 3/25/32/40 | 0/25/29/36 | 2/25/32/36 | 0/19/36/37 |

MITM ONでもこのruntime corpusではplanner採用0 familyであり、MITM本体の勝敗をこの表から判定しない。
DBはheld-tで新規ledger経路7、最終保持数+1だがdeep-sixでは利益なし。
heuristicはheld-tで7ミノ候補を追加する一方、合計23対29、peak164対100MiB。
deep-sixのheuristicは新規ledger41経路だが保持37対40、peak126対67MiB。
別主測定ではdeep-sixの全OFFが36だったことも含め、固定時間打切りの変動を隠さない。
これらから一律ONを支持する再現性のあるend-to-end利益は得られず、手動有効化できるOFF既定とした。

強制MITMの別microは、制約された4/5/6個のO setupについてDFSとの全集合一致を検証した
（各1構造解、2 warm-up + 10測定）。ゲーム全体のbenchmarkではない。

| setup数 | DFS/MITM ms | DFS/MITM割当KiB | DFS/MITM states | MITM half合計 / join試行 |
|---|---:|---:|---:|---:|
| 4 | 0.40/2.43 | 186.24/624.91 | 6/3971 | 290/2320 |
| 5 | 0.66/5.90 | 247.29/1391.16 | 17/18580 | 634/13051 |
| 6 | 1.57/10.97 | 416.06/2183.68 | 81/53827 | 978/44076 |

現測定ではDFSが有利。MITMのexact性と再開性はテストで確認したが、性能改善とは扱わない。

## exact比較・候補監査・reroot

実baseline binary対実PersistentTSpinSearchSessionの21ケース×N1/N2で、
全gameplay path keyとsemantic rankの差分0。26条件がCompleteAutoScope、
16条件がNoReachableTargetT。最大8経路、retention eviction 0で、上位だけの一致ではない。
旧facade同士の比較も別rawに保存したが、それだけをpersistentの証拠にはしない。

調整前後の主測定/profile/ablation計6 JSONに記録された、異なる「scenario/gameplay」581経路を検算した。
生成器とOrderedConstructionVerifierは使わず、既知piece flow/HOLDを再生し、
各実盤面で新規Core BFS、setup占有と途中clear拒否、終端回転・spin・実消去段、
after-boardのparity/holeと全semantic rankを確認した。2595配置、1183 BFS、cache hit 1412、
不正候補0、故意の誤pose/誤消去段/誤hole順位の負例3/3拒否。
これは共通Core規則に照らしたcandidate correctnessであり、別SRS実装による証明や探索網羅性の証明ではない。
初版監査器はT専用lock simulatorを非Tに誤用して532件を誤検出した。
原因修正後に全入力を再検査し、初期失敗raw/logも消さず保存した。Search側の不正候補が532件あったという意味ではない。

reroot遷移では事前に用意した実L→held Tの親から、成功3/3、隠れ行不一致の拒否3/3。
各6条件でfreshと初回現在手/rankが一致した。成功例は初回公開の追加BFS missが再利用0対fresh1。
最終の初回公開時間は3標本中央値で再利用0.73ms対fresh 1.81ms。
親の探索コストは別フィールドであり、遷移時間には含まない。
suffix再検証にordered呼出しが増えることはあり、全workが必ず減るとは言わない。
Reuse.ReusedStructuralStatesは0で、別rootへのstructural frontier再利用は行っていない。
最終reroot rawでは、新sessionが行ったworkをReusedSessionNewStructuralStates /
ReusedSessionNewOrderedCallsと命名し、実際に再利用した状態数と区別する。
命名修正後のbenchmark buildと遷移再測定も合格した。Search binaryは主測定から不変。

## 再現コマンドとraw

すべてrepo rootで実行。Windows物理テストとtimed benchmarkは同時実行しない。
以下は既存の測定ファイルを保持するためreproduce名に出力する。

```powershell
dotnet build .\TetrioParityOverlay.sln -c Release
$benchmarkDll = '.\benchmarks\TetrioParity.Search.Benchmarks\bin\Release\net9.0\TetrioParity.Search.Benchmarks.dll'
$benchmarkRevision = git rev-parse HEAD
dotnet $benchmarkDll --persistent-anytime --samples 3 --warmup 1 --source-revision $benchmarkRevision --output artifacts/benchmarks/reproduce-expanded.json --no-stdout
dotnet $benchmarkDll --anytime-profiles --samples 3 --warmup 1 --source-revision $benchmarkRevision --output artifacts/benchmarks/reproduce-profiles.json --no-stdout
dotnet $benchmarkDll --anytime-ablation --samples 3 --warmup 1 --source-revision $benchmarkRevision --output artifacts/benchmarks/reproduce-ablation.json --no-stdout
dotnet $benchmarkDll --persistent-exact-corpus --samples 1 --warmup 1 --source-revision $benchmarkRevision --output artifacts/benchmarks/reproduce-persistent-exact.json --no-stdout
dotnet $benchmarkDll --anytime-fixtures
dotnet $benchmarkDll --anytime-reroot --samples 3 --warmup 1 --source-revision $benchmarkRevision --output artifacts/benchmarks/reproduce-reroot.json --no-stdout
dotnet $benchmarkDll --anytime-mitm --samples 10 --warmup 2 --source-revision $benchmarkRevision --output artifacts/benchmarks/reproduce-mitm.json --no-stdout
dotnet $benchmarkDll --anytime-audit --samples 3 --warmup 1 --source-revision $benchmarkRevision --audit-input artifacts/benchmarks/reproduce-expanded.json --audit-input artifacts/benchmarks/reproduce-profiles.json --audit-input artifacts/benchmarks/reproduce-ablation.json --output artifacts/benchmarks/reproduce-audit.json --no-stdout
```

旧版は実detached worktree artifacts/baseline-23a87c6でbuildした。
Search/Coreを現行へ置換せず、AnytimeBenchmarkCorpus.cs、AnytimeBenchmarkOutput.cs、
LegacyAnytimeBenchmark.csの3測定用ファイルとProgramのlegacy/exact dispatchだけをbackportした。
既存の測定用worktreeでの再実行:

```powershell
$legacyBenchmarkDll = '.\artifacts\baseline-23a87c6\benchmarks\TetrioParity.Search.Benchmarks\bin\Release\net9.0\TetrioParity.Search.Benchmarks.dll'
dotnet $legacyBenchmarkDll --legacy-anytime --samples 3 --warmup 1 --source-revision 23a87c6 --output artifacts/benchmarks/reproduce-baseline.json --no-stdout
dotnet $legacyBenchmarkDll --exact-corpus --samples 1 --warmup 1 --source-revision 23a87c6 --output artifacts/benchmarks/reproduce-baseline-exact.json --no-stdout
```

新しいcheckoutで再現する場合は23a87c6からdetached worktreeを作成し、上記3ファイルとdispatchのみを加える。
旧binaryのSearch checksumが冒頭の値と一致することを確認する。

| 証跡 | 保存先 |
|---|---|
| 旧21ケース | [baseline-expanded](../artifacts/benchmarks/persistent-phase-k-baseline-expanded.json) |
| 最終21ケース | [final-expanded](../artifacts/benchmarks/persistent-phase-k-final-expanded.json) |
| 最終profile | [final-profiles](../artifacts/benchmarks/persistent-phase-k-final-profiles.json) |
| 最終feature比較 | [final-ablation](../artifacts/benchmarks/persistent-phase-k-final-ablation.json) |
| 旧exact集合 | [baseline-exact](../artifacts/benchmarks/persistent-phase-k-baseline-exact.json) |
| 新legacy facade集合 | [current-exact](../artifacts/benchmarks/persistent-phase-k-current-exact.json) |
| 実persistent exact集合 | [persistent-exact](../artifacts/benchmarks/persistent-phase-k-persistent-exact.json) |
| reroot最終receipt | [reroot-final](../artifacts/benchmarks/persistent-phase-k-reroot-final.json) |
| 強制MITM構造micro | [mitm](../artifacts/benchmarks/persistent-phase-k-mitm.json) |
| 最終候補監査 | [candidate-audit-final](../artifacts/benchmarks/persistent-phase-k-candidate-audit-final.json) |
| witness実操作 | [fixture-proofs-final](../artifacts/benchmarks/persistent-phase-k-fixture-proofs-final.json) |

調整前のcurrent-expanded / profiles / ablation JSON、全build/test/logも同じartifacts/benchmarksに残した。
artifactsはローカル証跡でgit追跡対象外。移送時は必要なJSON/logを別途同梱する。

## 限界と最終テスト

全10 Releaseテストプロジェクトが合格（Search 252）、最終solution buildは警告0/エラー0。
Realtime物理測定のchange-to-publishは40.53 / 7.26 / 60.98 / 31.45ms。
過去Phase Gの100.64/110.83ms失敗は保存し、間欠的SLOリスクは未解消とする。

全N7完了、任意盤面で候補発見、旧版に対する一律高速化、2秒後の最善/Top5証明は保証しない。
unknown queue suffixや途中clear/garbageは依然scope外。TSSを省略しないが、
高品質/消去数/多様性保持のため全小順位経路を保存しない。大きな一時allocationと
非分割BFSの超過は残る。今回は3反復の局所測定であり、長時間のCPU・メモリ・電力のsoak試験ではない。
