# T-Spin goal-directed search benchmark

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

## production候補の比較実測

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
| **60 / 1,500 / 50 / 100（採用）** | 15.364 | 69.228 | 74.264 | 74.891 | 47.217 | 212.145 | 223.476 | 227.996 | 56.18% | 21.96% | 62.16% |
| 80 / 1,500 / 100 / 100 | 15.005 | 87.676 | 92.206 | 93.578 | 47.217 | 267.360 | 267.381 | 267.382 | 60.59% | 23.90% | 68.92% |
| 60 / 1,500 / 100 / 500 | 21.343 | 72.514 | 75.133 | 75.185 | 64.269 | 234.823 | 242.315 | 244.723 | 55.29% | 21.58% | 61.89% |

保持率の分母は、250 ms / 2,500 / 100 / 1,000の10-run記録から各scene/Nについて
`FIRST`、`PATH`、Top候補数の順で最大の観測sampleを選んだものです。10反復分の分母は
FIRST=680、PATH=3,870、Top5 key=370です。Top5保持は
`UsesHoldBeforePlacement/Piece/Rotation/OriginX/OriginY` が一致したkeyの割合です。この参照も
bounded searchの観測値であり、完全解に対するrecallではありません。

| profile | Complete | No target T | Memory limit | Node limit | Time limit |
|---|---:|---:|---:|---:|---:|
| **60 / 1,500 / 50 / 100** | 31 | 50 | 70 | 0 | 59 |
| 80 / 1,500 / 100 / 100 | 37 | 50 | 107 | 0 | 16 |
| 60 / 1,500 / 100 / 500 | 32 | 50 | 70 | 0 | 58 |

80 ms候補はFIRST/PATH/Top5をより多く保持しましたが、協調的cancellation確認までを含む実時間は
P95=87.676 ms、max=93.578 msで80 msを超え、allocation P95も267.360 MiBでした。採用profileは
今回の210 callsでmax=74.891 ms、allocation P95=212.145 MiBへ下がる代わりに、Top5観測保持率が
68.92%から62.16%へ下がります。memo=500候補は同じ60 msでも採用profileよりelapsed、allocation、
FIRST/PATH/Top5保持の全観測値で優位にならなかったため採用していません。

`NodeLimitReached`、`MemoryLimitReached`、`TimeLimitReached` はすべて**暫定**です。完了済みlayerの
候補は返せますが、未探索範囲に候補がないことは証明しません。特にtimeout sampleのwork counterは
進行中layerを含まない観測下限です。stop reasonを候補数やlatencyから切り離して成功扱いしません。

## production設定との関係

現行の実時間requestは `DecisionAnalysisExecutionProfiles` で
`60 ms / 1,500 states / 50 results / 100 memo entries` を既定にし、
`DecisionAnalysisRequest` から `LatestDecisionAnalysisCoordinator` の
`GoalDirectedSearchRequest` まで明示的に伝播します。budgetとtime limitはdecision fingerprintにも
含むため、異なるprofileを同一contextとして再利用しません。

60 msは固定待機や表示delayではなく、探索を直ちに開始した上での**計算上限**です。cancellationは
協調的なので、wall-clockが60 ms以内になる保証ではありません。静穏比較の採用profileでは
search max=74.891 msでした。この値はこのマシン・corpusのsearch呼び出しだけの観測であり、
captureから表示までのend-to-end測定、別盤面、別マシン、または将来版への保証ではありません。
盤面更新とsearchはlatest-only workerで非同期化されているため、別々に測った最大値の単純加算も
end-to-end latencyとして扱いません。

capacity-one/latest-only coordinatorは古い結果の公開とqueue滞留を防ぎ、明示profileは安定した
1 contextの探索workを制限します。ただし、今回も最大227.996 MiB/sampleのmanaged allocationを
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
