# T-Spin goal-directed search benchmark

## 現行: HOLD同期・最大7ミノ探索（Phase 12）

同一21 corpusの変更前後69標本ずつ、実NEXT5と全production catalogの30標本、
未完了positive frontierの分離測定、HOLD ROI/host off-on/60Hz到着、全既存benchmark方式は
[HOLD7最終受入報告の実測比較](HOLD7_FINAL_ACCEPTANCE.md#9-benchmark比較)へ集約しました。
速くなった盤面と遅くなった盤面を共に報告し、初TSD/TST・異なる初手5件・7手経路数・
states/ordered/cache/DAG/reuse・peak推定を区別します。補助レーンは既定OFFを維持します。

再現入口は`--persistent-anytime`、`--hold7-search`、`--hold7-frontier`、`--hold7-vision`です。
`scripts/Compare-Hold7Benchmarks.ps1`はcorpusと既存EffectiveOptionsが一致しない比較を拒否し、
`scripts/Run-Hold7BenchmarkSuite.ps1`は既存9方式を直列実行します。
各JSONにsource label、assembly SHA、環境、実予算、標本数、raw結果を残します。
実画面のGDI取得/WPF描画を含むlive測定ではありません。固定待機をhostや探索へ追加していません。

## 以下は過去の測定記録

HOLD7改修前の継続探索測定（21ケース、旧版比較、再root、profile/機能別比較）は
[Phase Kの最終検証](TSPIN_ANYTIME_FINAL_BENCHMARKS.md)を参照してください。
100msは現在、累積上限と分離したslice上限であり、セッション全体の打ち切りではありません。

以前の`7cecb5a`で同じコードの60ms/100msを各210回比較した結果は
[1手品質・NEXT安全ガードの記録](EVENT_QUALITY_AND_NEXT_SEARCH_GUARD.md)を参照してください。
その当時のone-shot実時間予算は即時T探索の経過時間も含む100msでした。

発火後hole評価追加後の`d1fd23a`・210 sampleの測定は
[hole評価と盤面指定の検証記録](HOLE_RANKING_AND_BOARD_CALIBRATION.md)を参照してください。
現在のJSONはrankとfrontierに`postSpinHoleCount`も記録します。

2026-09-05の再取得・順位変更・memo飽和継続・同型統合の比較は
[最新の改善記録](LIVE_RECOGNITION_SEARCH_FIXES.md) を参照してください。
以下の過去測定（特に1手TSSの `CertifiedBest`）は消去数優先の追加前の挙動であり、
現在の停止保証へそのまま適用できません。現在のJSONはrankとfrontierに `lineClearCount` も記録します。

## 測定対象

この記録は `SearchBenchmarkHarness` 自体のoverheadではなく、代表盤面ごとに新しい `GoalDirectedTSpinSearch` と `GoalDirectedSearchRequest` を作り、`GoalDirectedTSpinSearch.Search` 呼び出しだけをtiming/allocation範囲に入れた実測です。

測定日時は 2026-09-04 13:48:52 UTC です。数値はこの1回の記録runを表し、別マシンや将来版に対する性能保証ではありません。

## 実行環境

| 項目 | 実測値 |
|---|---|
| source | `base:b8c32f668bc530e2c8251a03970c5699d06e72a4;phase9-working-tree` |
| .NET | `.NET 9.0.14` / runtime `9.0.14` |
| OS | `Microsoft Windows NT 10.0.26100.0` |
| architecture | OS `X64` / process `X64` |
| logical processors | 32 |
| CPU identifier | `Intel64 Family 6 Model 183 Stepping 1, GenuineIntel` |
| movement profile | `tetrio:SRS+` |
| spin profile | `all-mini+` |
| Search assembly SHA-256 | `B1EF0C8D32B88A59FDEF6F9062339E198DF49AA1EADD05763FD4A6C7EE41E3AD` |
| Benchmark assembly SHA-256 | `7A6BE5746D267CFD0702D3A98FB3B39A202F996F830FF83B849980B16978F92A` |

sourceはPhase 9差分をcommitする前のworking treeなので、ベースcommitとworking-tree状態を分けて記録しています。binary hashが実際に測定したSearch/benchmark assemblyを一意に識別します。

## protocol

```powershell
dotnet run --project benchmarks/TetrioParity.Search.Benchmarks/TetrioParity.Search.Benchmarks.csproj `
  -c Release `
  --no-build `
  -- `
  --samples 10 `
  --warmup 1 `
  --timeout-ms 250 `
  --max-states 2500 `
  --max-results 100 `
  --max-memo 1000 `
  --source-revision "base:b8c32f668bc530e2c8251a03970c5699d06e72a4;phase9-working-tree" `
  --output E:\phase9-benchmark-final-b8c32f6.json `
  --no-stdout
```

- 3 scene × `MaxTotalPieces=1..7` × 10 sample = 210 timed search calls。
- 各sceneを `MaxTotalPieces=7` で1回warm-upし、3 warm-up callsは集計から除外。
- 各timed callは新しい planner/requestを使う。planner/request構築はtiming外。
- `MaxTotalPieces` は終端Tを含む。各runは1からNまで反復深化。
- 中間line clearは無効。
- structural budgetは各requestで `MaxVisitedStates=2500`、`MaxResults=100`。`MaxMemoEntries=1000` は各structural invocationの上限。
- 各requestのwall-clock limitは250ms。cancellationは協調的なので、経過時間が250msをわずかに超える場合がある。
- 強制GCは行わない。
- elapsed percentileはraw `Stopwatch` ticksにnearest-rankを適用してからmsへ変換。
- allocation percentileは `GC.GetAllocatedBytesForCurrentThread` の呼び出し前後差にnearest-rankを適用。

P50/P95/P99は各Nについて30 sampleを3 sceneからまとめた分布です。JSONにはscene/N別の10 sample集計と全raw sampleも保存します。sceneを混ぜた値なので、単一盤面のtail latencyとして解釈しません。

## corpus

| scene | board hash | occupied | CURRENT | HOLD | NEXT |
|---|---|---:|---|---|---|
| `prepared-current-t` | `300BB195169B056E` | 9 | T | known empty | `IJLOSZIJLO` |
| `three-row-fixed-well-held-t` | `0D658F1DCAB0D4CE` | 27 | L | known T | `IOSZJLIOSZ` |
| `shallow-late-t` | `D923999A0247C956` | 13 | I | known empty | `OJLSZTIOJL` |

全sceneでHOLDは利用可能です。JSONはhashだけでなく、40行すべてのbottom-up row mask、CURRENT/NEXT/HOLDを保持するため、入力盤面を単体で再構成できます。

corpus全体では次のstage exerciseを実測しました。

| counter | observed total |
|---|---:|
| same-current T-Spins | 70 |
| generated goals | 2,035 |
| line-fill states | 8,785 |
| roof states | 185,170 |
| structural candidates | 4,836 |
| ordered candidates | 1,484 |
| reachable terminal Ts | 1,834 |
| represented terminal paths | 3,855 |
| distinct first moves | 674 |
| exact-affine parity candidates | 0 |

`represented terminal paths > 0` と `distinct first moves > 0` によりparity evaluatorとFirstMove集約まで通っています。`exact-affine parity candidates=0` はparity未評価という意味ではなく、このcorpusの候補がdirect recountで品質確定されても、exact affine transitionの一致までは得なかったことを示します。benchmarkはexact-affine候補の発生を必須条件にしていません。

## N別 elapsed / allocation

| N | P50 elapsed (ms) | P95 | P99 | P50 alloc (MiB) | P95 | P99 | maximum allocated/sample (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.2527 | 9.6254 | 13.8721 | 6.097 | 6.443 | 6.443 | 6.443 |
| 2 | 16.5501 | 251.6546 | 259.2312 | 38.873 | 168.438 | 168.439 | 168.439 |
| 3 | 22.5395 | 126.1176 | 127.4344 | 66.012 | 433.031 | 433.031 | 433.031 |
| 4 | 21.8342 | 121.0874 | 121.1411 | 66.016 | 433.033 | 433.034 | 433.034 |
| 5 | 22.5636 | 124.8080 | 125.1877 | 66.024 | 433.039 | 433.039 | 433.039 |
| 6 | 39.6360 | 125.1024 | 133.3781 | 66.037 | 433.050 | 433.051 | 433.051 |
| 7 | 40.0649 | 123.0452 | 123.4223 | 66.058 | 433.071 | 433.071 | 433.071 |

allocationはsample中にcurrent benchmark threadで発生したmanaged allocationの累積量です。保持メモリ、native allocation、RSS、sample peak working setではありません。大量に確保してGC回収した場合、process peak working setより大きくなります。

## N別 stop reason / work

| N | Stop reason counts | work complete/incomplete | SAME | FIRST | PATH | GOAL | states* | structural results* |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `CompleteAutoScope=20`, `NoReachableTargetT=10` | 30/0 | 10 | 10 | 10 | 50 | 100 | 50 |
| 2 | `CompleteAutoScope=19`, `NoReachableTargetT=10`, `TimeLimitReached=1` | 29/1 | 10 | 64 | 145 | 215 | 9,169 | 433 |
| 3 | `MemoryLimitReached=20`, `NoReachableTargetT=10` | 30/0 | 10 | 120 | 740 | 350 | 31,760 | 870 |
| 4 | `MemoryLimitReached=20`, `NoReachableTargetT=10` | 30/0 | 10 | 120 | 740 | 350 | 31,760 | 870 |
| 5 | `MemoryLimitReached=20`, `NoReachableTargetT=10` | 30/0 | 10 | 120 | 740 | 350 | 31,760 | 870 |
| 6 | `MemoryLimitReached=30` | 30/0 | 10 | 120 | 740 | 360 | 44,700 | 870 |
| 7 | `MemoryLimitReached=30` | 30/0 | 10 | 120 | 740 | 360 | 44,700 | 870 |

`states*` と `structural results*` は値を取得できたsampleのrequest-wide合計です。N=2のtimeout sampleでは進行中layerのdiagnosticsが結果へ戻らないため、この2項目をrawで `null` とし、合計から除外しています。

SAME/FIRST/PATH/GOALと各layer counterも、`workMetricsComplete=false` では返却済みlayerだけの観測下限です。N=2のwork合計には、その1 sampleの観測済み部分は含みますが、実行された全workとはみなしません。

全210 sampleのstop reason合計:

| stop reason | count |
|---|---:|
| `CompleteAutoScope` | 39 |
| `NoReachableTargetT` | 50 |
| `MemoryLimitReached` | 120 |
| `TimeLimitReached` | 1 |

現行APIでは `StopReason` は `Completeness` のaliasなので、両集計は同じです。

## process / GC memory

全search protocol完了後、JSON serialization前のスナップショットです。

| metric | bytes | MiB/GiB |
|---|---:|---:|
| process-lifetime peak working set | 70,975,488 | 67.688 MiB |
| managed heap size | 3,962,280 | 3.779 MiB |
| managed committed | 26,148,864 | 24.938 MiB |
| managed total allocated, process lifetime | 29,367,668,776 | 27.351 GiB |

process peakはtimed sample別/N別のpeakではありません。process開始後のJIT、warm-up、全sample、runtimeを含みます。managed total allocatedも現在保持している量ではなく、process lifetimeの累積です。

## 解釈

1. N=1は20/30が自動範囲を完了し、10/30はpiece-flow prepassでT到達不能を証明しました。
2. N=2は20件相当が通常完了/到達不能で、1件だけ250ms制限に達しました。P99 259.2312msは協調的cancellation確認までの遅延を含みます。
3. N=3～5は2 sceneがmemo上限、late-T sceneがpiece-flow prepassで到達不能となりました。
4. N=6～7は3 sceneすべてがmemo上限に達しました。
5. N=3以降の類似したwork/latencyは「探索量が増えない」ことを意味しません。同じ早いresource boundaryで停止した結果です。
6. 全Nで同じ250ms/state/result/memo上限を使うため、この表はbounded operational costの比較であり、unbounded searchの漸近性能ではありません。
7. resource-limited sampleを完了sampleへ混ぜて成功率を算出していません。stop reasonを必ず併読します。

nearest-rankのP95/P99は30 sampleでは上位2番目/最大付近、scene別10 sampleでは実質最大値です。統計的なtail保証ではありません。回帰比較では、同一hardware、同一power状態、同一build、同一protocolでraw分布とstop reasonの双方を比較してください。

## production候補の比較実測（2026-09-04、履歴）

この節はcommit `b8c32f6` 時点の選定履歴です。50 resultsは現在の既定値ではありません。

上の記録runからbudget候補を選ぶため、同じ3 sceneと `MaxTotalPieces=1..7` を使い、次の36条件を
各scene/Nにつき1 sampleでscreeningしました。

- time limit: 60 / 80 / 100 ms
- request-wide states: 1,500 / 2,500
- request-wide structural results: 50 / 100
- memo entries per structural invocation: 100 / 250 / 500

single-sample screeningはtimeoutとの競合でFIRSTが大きく揺れたため、性能値や順位の最終根拠には
していません。shortlist作成だけに使い、検知強化commit `b8c32f6` 後の上記binaryを、他の
`dotnet` build/testが動いていない状態で次の3条件について再測定しました。各scene/Nにつき
10 sample、1 profileあたり210 timed callsです。各profileはsceneごとにN=7を1回warm-upし、
その3 callsを除外しています。finalistのlocal raw JSONは
`E:\phase9-budget-finalists-b8c32f6` に保存しました。

| profile (ms/states/results/memo) | P50 ms | P95 | P99 | max | alloc P50 MiB | P95 | P99 | max | FIRST保持 | PATH保持 | Top5保持 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **60 / 1,500 / 50 / 100（当時採用・履歴）** | 15.364 | 69.228 | 74.264 | 74.891 | 47.217 | 212.145 | 223.476 | 227.996 | 56.18% | 21.96% | 62.16% |
| 80 / 1,500 / 100 / 100 | 15.005 | 87.676 | 92.206 | 93.578 | 47.217 | 267.360 | 267.381 | 267.382 | 60.59% | 23.90% | 68.92% |
| 60 / 1,500 / 100 / 500 | 21.343 | 72.514 | 75.133 | 75.185 | 64.269 | 234.823 | 242.315 | 244.723 | 55.29% | 21.58% | 61.89% |

保持率の分母は、250 ms / 2,500 / 100 / 1,000の10-run記録から各scene/Nについて
`FIRST`、`PATH`、Top候補数の順で最大の観測sampleを選んだものです。10反復分の分母は
FIRST=680、PATH=3,870、Top5 key=370です。Top5保持は
`UsesHoldBeforePlacement/Piece/Rotation/OriginX/OriginY` が一致したkeyの割合です。この参照も
bounded searchの観測値であり、完全解に対するrecallではありません。

| profile | Complete | No target T | Memory limit | Node limit | Time limit |
|---|---:|---:|---:|---:|---:|
| **60 / 1,500 / 50 / 100（当時採用・履歴）** | 31 | 50 | 70 | 0 | 59 |
| 80 / 1,500 / 100 / 100 | 37 | 50 | 107 | 0 | 16 |
| 60 / 1,500 / 100 / 500 | 32 | 50 | 70 | 0 | 58 |

80 ms候補はFIRST/PATH/Top5をより多く保持しましたが、協調的cancellation確認までを含む実時間は
P95=87.676 ms、max=93.578 msで80 msを超え、allocation P95も267.360 MiBでした。当時の採用profileは
今回の210 callsでmax=74.891 ms、allocation P95=212.145 MiBへ下がる代わりに、Top5観測保持率が
68.92%から62.16%へ下がります。memo=500候補は同じ60 msでも当時の採用profileよりelapsed、allocation、
FIRST/PATH/Top5保持の全観測値で優位にならなかったため採用していません。

`NodeLimitReached`、`MemoryLimitReached`、`TimeLimitReached` はすべて**暫定**です。完了済みlayerの
候補は返せますが、未探索範囲に候補がないことは証明しません。特にtimeout sampleのwork counterは
進行中layerを含まない観測下限です。stop reasonを候補数やlatencyから切り離して成功扱いしません。

## MaxResults再比較（2026-09-05、現行working tree）

測定日時は2026-09-05 00:59:40～01:00:05 JSTです。
探索終端もstate予算へ含める最終修正後のSearch assembly
`D46EDB5934803424F4204FD74114AC0B3E45B9CB27AB811ED46DDFDED0874044` とbenchmark assembly
`4465FB8AB68560758A6D029E7A11E2BECBC3287D8BB3D76D31C66D046992FBC1` について、同じ固定3 sceneと
`MaxTotalPieces=1..7` を使い、`60 ms / 1,500 states / 100 memo entries` のままrequest-wide
`MaxResults` だけを50と40で比較しました。各profileは210 timed callsを2回、合計420 callsです。
1回目はsceneごとにN=7を1回、再測定は3回warm-upし、いずれもwarm-upを集計から除外しました。
raw JSONは `E:\phase9-results-budget-compare-20260905-terminal-state` の `results50.json`、`results50b.json`、
`results40.json`、`results40b.json` です。次のpercentileは各profileの420 raw samplesをまとめて
nearest-rankで再集計した値です。

| MaxResults | calls | elapsed P50 ms | P95 | max | alloc P50 MiB | P95 | max | FIRST保持 | PATH保持 | Top5保持 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 420 | 25.587 | 55.444 | 71.447 | 45.787 | 88.807 | 88.829 | 61.91% | 24.48% | 70.95% |
| **40（現行）** | 420 | 22.166 | 39.851 | 69.427 | 45.786 | 64.480 | 64.502 | 61.91% | 24.48% | 70.95% |

保持率は上記2026-09-04比較と同じ250 ms reference、同じ候補keyで計算しています。420 callsの分母は
FIRST=1,360、PATH=7,740、Top5 key=740です。21個のscene/N群をそれぞれ2 run分まとめた比較でも、
40はFIRST/PATH/Top5のどの保持率にも50からの退行がありませんでした。このreferenceも完全解ではなく
bounded searchの最大観測sampleなので、未観測盤面でのrecall保証ではありません。

| MaxResults | Complete | No target T | Memory limit | Node limit | Time limit |
|---:|---:|---:|---:|---:|---:|
| 50 | 77 | 100 | 40 | 189 | 14 |
| **40（現行）** | 77 | 100 | 40 | 200 | 3 |

40では50に対してelapsed P50が13.4%、P95が28.1%、maxが2.8%、allocation P95/maxが27.4%下がり、
timeoutも14件から3件へ減りました。allocation P50は45.787 MiBと45.786 MiBで実質同じです。
FIRST/PATH/Top5保持率は全体でも21個のscene/N群ごとでも一致し、このcorpusでは結果品質の低下を
観測しませんでした。Node limit停止は189件から200件へ増えるため、暫定結果である点は変わりません。

### 実ログ盤面N=3

context 163のcommitted board、`CURRENT=T`、known-empty HOLD、`NEXT=LJSIJ`、
`MaxTotalPieces=3` を固定し、各profileを3回warm-up後、順序を交互にして30 timed callsずつ測定しました。
planner/request構築はtiming外、time limitはproductionと同じ60 msです。

| MaxResults | calls | elapsed P50/P95/max ms | alloc P50/P95/max MiB | stop counts | SAME/FIRST/PATH/Top | layers / completed | states* | goals* | structural results* |
|---:|---:|---:|---:|---|---|---|---:|---:|---:|
| 50 | 30 | 41.194 / 63.667 / 63.713 | 65.345 / 65.352 / 65.353 | `NodeLimitReached=22`, `TimeLimitReached=8` | 1 / 1 / 1 / 1 | 2–3 / 2 | 121–1,063 | 36–76 | 19–50 |
| **40（現行）** | 30 | 35.092 / 63.575 / 65.311 | 56.863 / 56.867 / 56.868 | `NodeLimitReached=22`, `TimeLimitReached=8` | 1 / 1 / 1 / 1 | 2–3 / 2 | 121–952 | 36–67 | 19–40 |

この盤面では40もSAME候補とFIRST/PATHを全callで保持し、elapsed P50を14.8%、allocationを約13.0%
削減しました。P95はほぼ同じで、maxは40の方が1.598 ms大きいため、tail改善の根拠にはしません。
両profileとも完了layerは2までで、最大3手範囲全体の完了証明はありません。
`states*`、`goals*`、`structural results*` の範囲にはtimeout sampleの返却済みlayerだけを数えた観測下限を
含みます。transposition hitは両profileの全callで0でした。

### MaxResults=30/20を採用しない理由

同じ最終binaryと固定corpusで各210 timed callsをscreeningしました。終端state計上後は30/20も
line-fillを含む公式benchmarkの全stage exercise検証を通過したため、stage未到達は不採用理由ではありません。

| MaxResults | calls | elapsed P50/P95/max ms | alloc P50/P95/max MiB | FIRST/PATH/Top5保持 | line-fill states |
|---:|---:|---:|---:|---:|---:|
| 30 | 210 | 13.738 / 57.771 / 64.857 | 38.492 / 45.806 / 45.828 | 45.59% / 21.96% / 70.27% | 1,348 |
| 20 | 210 | 11.242 / 41.571 / 62.403 | 30.292 / 41.830 / 41.851 | 36.76% / 15.76% / 54.05% | 1,006 |

raw JSONは同じ結果ディレクトリの `results30-official.json` / `results20-official.json` です。30は40より
elapsed P50とallocationを下げますが、FIRST保持が61.91%から45.59%へ大きく低下します。20は
FIRST/PATH/Top5すべてがさらに低下します。Top 5表示だけでなく異なる初手の探索幅を維持するため、
この品質差に対して30/20の軽量化は優位と判断せず採用しません。

## piece-specific line-fill上限の比較（2026-09-05）

`PieceSpecificLineFillLowerBound` のcollection entry上限を `8,192` / `4,096` /
`2,048` の3候補で比較しました。対象は実ログ由来の同じ盤面から作った
`one-move` と `logged-n3` の2 sceneです。各候補をsceneごとに3回warm-up後、
交互順で10 timed callsずつ測定しました。requestは
`MaxTotalPieces=3 / 60 ms / 1,500 states / 40 results / 100 memo entries` で固定しています。
raw JSONは
`E:\phase9-lower-bound-cap-compare-20260905\cap8192.json`、
`cap4096.json`、`cap2048.json` です。

| entry上限 | scene | calls | elapsed P50/max ms | alloc P50/max MiB | stop counts |
|---:|---|---:|---:|---:|---|
| 8,192 | one-move | 10 | 3.561 / 13.385 | 2.730 / 2.730 | `CertifiedBest=10` |
| **4,096（現行）** | one-move | 10 | 2.356 / 11.729 | 2.730 / 2.732 | `CertifiedBest=10` |
| 2,048 | one-move | 10 | 3.394 / 4.412 | 2.730 / 2.731 | `CertifiedBest=10` |
| 8,192 | logged-n3 | 10 | 72.926 / 74.902 | 45.493 / 51.774 | `NodeLimitReached=2, TimeLimitReached=8` |
| **4,096（現行）** | logged-n3 | 10 | 61.079 / 74.724 | 32.977 / 44.105 | `TimeLimitReached=10` |
| 2,048 | logged-n3 | 10 | 64.839 / 74.919 | 36.241 / 51.775 | `NodeLimitReached=3, TimeLimitReached=7` |

全callで `SAME=1 / FIRST=1 / PATH=1 / Top=1`、Top候補keyはsceneごとに一致しました。
`one-move` は全候補でlayer 1の `CertifiedBest` となり、1手詰めで深いlayerへ進まないことも
確認しています。`logged-n3` では4,096が8,192に対してelapsed P50を16.2%、
allocation P50を27.5%、allocation maxを14.8%削減しました。

2,048はDP単体の上限は小さいものの、`InconclusiveBudget` からadmissibleな粗い下限へ
fail-openする回数が増え、後段の構造探索が広がります。このcorpusでは4,096よりelapsed P50、
allocation P50/maxのすべてが悪化したため採用しません。sample数は各scene 10と小さく、
tailや別盤面の保証ではありません。三値結果のうち `ProvenImpossible` だけを枝刈りに使い、
予算切れを構築不能として扱わない正当性条件は、上限選択にかかわらず維持します。

## production設定との関係

現行の実時間requestは `DecisionAnalysisExecutionProfiles` で
`60 ms / 1,500 states / 40 results / 100 memo entries` を既定にし、
`DecisionAnalysisRequest` から `LatestDecisionAnalysisCoordinator` の
`GoalDirectedSearchRequest` まで明示的に伝播します。budgetとtime limitはdecision fingerprintにも
含むため、異なるprofileを同一contextとして再利用しません。

60 msは固定待機や表示delayではなく、探索を直ちに開始した上での**計算上限**です。cancellationは
協調的なので、wall-clockが60 ms以内になる保証ではありません。2026-09-05再比較の現行profileでは
search max=69.427 msでした。この値はこのマシン・corpusのsearch呼び出しだけの観測であり、
captureから表示までのend-to-end測定、別盤面、別マシン、または将来版への保証ではありません。
盤面更新とsearchはlatest-only workerで非同期化されているため、別々に測った最大値の単純加算も
end-to-end latencyとして扱いません。

capacity-one/latest-only coordinatorは古い結果の公開とqueue滞留を防ぎ、明示profileは安定した
1 contextの探索workを制限します。ただし、今回も最大64.502 MiB/sampleのmanaged allocationを
観測しており、CPU/GC/latencyが一般に安全だとは証明していません。corpus拡張とlive stressで
raw分布、候補保持、provisional stopの比率を継続監視する必要があります。

## JSON schemaと再実行

生成schemaは `tetrio-parity-goal-directed-search-benchmark-v2` です。主なsection:

- `protocol`: sample数、warm-up、time/state/result/memo上限、rule profile。
- `corpus`: board hash、全row masks、piece flow。
- `corpusExercise`: 全stageの実測通過counter。
- `byMaxTotalPieces`: 3 sceneをまとめたN別percentile、stop reason、work。
- `byScenarioAndMaxTotalPieces`: scene/N別percentile、stop reason、work。
- `samples`: 全raw elapsed/allocation/result/layer metrics/Top 5。
- `searchProtocolMemory`: process/GC memory snapshot。

raw sampleはscenario、N、sample index、time limit、budgetをそれぞれ保持します。`GoalsPrunedByBounds` と `PeakFrontier` は未計測なら `null` のままで、0へ変換しません。Top候補は最大5件で互いに異なる `FirstMoveKey` です。

ベンチの使い方と測定上の注意は [TSPIN_GOAL_DIRECTED_SEARCH.md](TSPIN_GOAL_DIRECTED_SEARCH.md)、自動領域は [TSPIN_AUTO_SEARCH_REGION.md](TSPIN_AUTO_SEARCH_REGION.md) を参照してください。
