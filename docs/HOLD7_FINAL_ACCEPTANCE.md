# HOLD同期・最大7ミノ探索 最終受入報告

対象は `sakurw/TetrioParityOverlay` のmainです。開始時にremote mainを取得し、指定基準
`137ff70cc3c56272ad547375afb75c472ea21086` と一致することを確認しました。
既存のTFDB作業は `7d1bd5d` として保全し、これを変更前benchmarkの基準にしています。
Phase 1〜12を段階的に実装・検証し、論理単位ごとのcommitへ分けました。Phase 12は本報告と同じcommitです。
これは実装・自動試験・合成画面測定の報告であり、実TETR.IOセッションの動作保証ではありません。

## 1. 実装した機能

- 新しい画像認識はHOLD欄の `Unknown / Empty / Piece` だけです。既存BOARD/NEXT5を維持し、
  CURRENT・操作中pose・ghostの新規認識を追加していません。
- HOLD入力を物理press単位のintentとして保存し、画像・NEXT・authoritative lockで解決します。
  CURRENT/HOLD/NEXTは一つのpiece-flow正本から公開し、不一致はunknownのままにします。
- 即時1ミノ、全合法準備1個を使う2ミノ、構造探索・DB・prefix/kernel・複数queue・Beam-Stackで
  総使用7ミノまで探索します。表示経路は共有CoreによるSRS、回転/kick、spin、実消去、parity検証済みです。
- CURRENT＋NEXT5＋既知HOLD Tの7手目は、最後の既知setup lock後・終端T直前盤面で全7種fresh spawnが安全な場合だけ許可します。
  見えていないNEXTを補完する機能ではなく、他の未知分岐はIncompleteのままです。
- 表示は異なる初手の最大5件、candidate poolは上限64経路とTSD/TST/初手多様性reserveを保持します。
  全検証経路を保持するDAG/ledgerとは別の上限です。
  5件発見による停止・Completeへの昇格はしません。
- 検証済みsuffixと、まだ終端を見つけていない正のprefixを、完全一致のlock境界だけでrerootします。
  旧rootのnegative memo・探索完了範囲は持ち越しません。

## 2. 管理性改善前後

単なるpartial分割ではなく、状態・規則・資源の所有者を独立型へ移しました。

| 変更前の所有箇所 | 最終責務と独立型 |
|---|---|
| MainWindowに観測・盤面commit・検索要求・開始失敗処理 | view/composition。`LiveAnalysisController`、`LiveObservationCoordinator`、`LiveDecisionSearchBridge`、`LiveSessionStartup`、`LiveSessionLifecycle`がapplication処理と資源を所有 |
| CausalPieceFlowHistoryと各予測trackerの公開判断 | `CausalPieceFlowHistory`は24行facade。配下の唯一の`PieceFlowReconciler`が正本。buffer/reducer/projectorは内部責務 |
| TemporalBoardTracker 4,793行 | 144行facade。正規化、履歴、queue境界、遷移復元、再bootstrap、仮説集合を独立型に分離 |
| AuthoritativeBoardCommitGate 1,242行 | 591行の調停。commitモデル、spin証拠、visual lineage、buffer、配置復元を分離 |
| VerifiedPlanTrie 717行 | 244行のDAG調停。完全一致境界、models、positive frontierを分離 |
| UI文字列に探索全診断を集積 | `SearchDiagnosticsPresentation`と`PieceFlowDiagnosticsPresentation`に純粋な表示projectionを分離 |

MainWindowの既存calibration/overlay/WPFイベントは残します。Live controllerはWPF Controlを参照しません。
起動途中の失敗・取消・Stopはstartup所有者がrollbackし、正常開始後はlifecycleへ一回だけ所有権を移します。
`LiveSessionCancellation`は両者が共有する取消所有者です。callback・通知・解放の例外を保持し、
全taskのjoin、残り資源の解放、状態resetを継続します。停止例外を成功として隠しません。
新規productionファイルは原則700行未満です。既存巨大ファイルの例外理由と最終行数は
[アーキテクチャ文書](ARCHITECTURE.md)に記録します。独自console test runnerは維持しました。

## 3. 主要ファイル

| 領域 | 実装・試験の入口 |
|---|---|
| application | `src/TetrioParity.Desktop/Live/`、`MainWindow.xaml.cs` |
| HOLD画面 | `src/TetrioParity.Tetrio/Vision/TetrioHoldRecognizer.cs`、`TetrioScreenLayout.cs`、共有vision session |
| 観測port/host | `src/TetrioParity.Engine/Models/HoldObservation.cs`、`Ports/IHoldRecognizer.cs`、`Realtime/RealtimeAnalysisHost.cs` |
| 正本と取引 | `src/TetrioParity.Tracking/PieceFlow/`、`CausalPieceFlowHistory.cs` |
| exact/構造/再利用 | `src/TetrioParity.Search/Planning/`、`Structural/`、`PieceFlow/`、`Goals/` |
| DB | `src/TetrioParity.Search/Patterns/`、`tools/TetrioParity.PatternDb.Generator/` |
| 表示診断 | `SearchDiagnosticsPresentation.cs`、`PieceFlowDiagnosticsPresentation.cs`、`DecisionAnalysisPresentation.cs` |
| 再現手順 | `scripts/Verify-Hold7Phase.ps1`、`Compare-Hold7Benchmarks.ps1`、`Run-Hold7BenchmarkSuite.ps1` |
| 追加測定 | `benchmarks/TetrioParity.Search.Benchmarks/HoldVisionBenchmark.cs`、`Hold7SearchCorpus.cs`、`PositiveFrontierBenchmark.cs` |

## 4. HOLD同期の最終状態機械

epochは `OutsideGame → AwaitingInitialVisualState → Playing` を基本とし、履歴欠落で
`Recovering`、Retry/対象変更/画面離脱で古い取引と系譜を閉じます。これはゲーム内メニューを
新規分類するものではなく、既存NEXT/layoutの継続性による保守的な追跡境界です。

| 入力・証拠 | 処理と公開値 |
|---|---|
| HOLD KeyDown | 新しいPhysicalPressIdだけが取引を作る。CURRENT/HOLD/NEXTを確定変更しない |
| 同じ押下のrepeat、KeyUp前の再Down | 入力診断を残すが、追加HOLDを適用しない |
| 初期spawn未確認の入力 | pre-spawn取引。IRS受理・無視の両方を証拠で照合 |
| Empty→Piece画像とNEXT/lockの整合 | 空HOLD受理仮説を絞り、全生存仮説の一致だけを確定 |
| Piece交換、同種交換 | 画像が同じでも即Rejectedにしない。turn/可否/lock/列を併用 |
| 受理が証明された | `Accepted`。同一lock内のHOLDは以降不可 |
| 無視が証明された | `Rejected`。証明前は`StillPending`または`Ambiguous` |
| authoritative lock | 実配置・action系譜を確定できる時だけ公開し、次turnでHOLD再使用可 |
| 最初の安定画像がHOLD後 | Heldだけ確定できてもCURRENTはunknown。CURRENT確認まで検索Unavailable |
| stale/foreign証拠、epoch変更 | 拒否またはreset。古い画像・入力で新ゲームを補完しない |

source時刻でbounded replayし、同時刻順序は一箇所に定義します。
capture start/completionとinputの重なりを考慮し、重なった画像を都合よく前後証拠へ使いません。
公開NEXTは全仮説の共通prefixです。仮説上限でも任意の一仮説を採用しません。
検索は未解決HOLD/使用可否unknown/未確認lockでも待機します。
複数仮説の共通候補表示は実装せず、誤った単一候補を出さないfail-closed方式です。
HOLDの明暗は種類認識の補助だけで、使用可否を判定しません。
詳細は[HOLDとpiece-flow](HOLD_VISION_AND_PIECE_FLOW.md)を参照してください。

## 5. 各探索レーンと既定状態

| レーン | 実装状況・保証 |
|---|---|
| N1 immediate | CURRENT T／既知HOLD T／空HOLD＋NEXT Tの全合法Tロックを有限列挙 |
| N2 exact | 全合法setupロック→全終端T。構造関連性・DB・beamに依存しない |
| N3..7 structural | 既存line-fill/roof/scaffold、MRV、厳密ordered verifierを拡張。宣言scope内の厳密探索 |
| Pattern DB | 本番1,413形＋既存113形を共有catalog化。実flowから全経路を再検証。補助ONは明示設定 |
| ordered prefix × kernel | 正確な2〜3手prefixと既存suffix templateを結合。独立generator、既定OFF、常にProvisional |
| multi-heuristic | Anchor/TST/TSD/不足/回転/穴/parity/初手/Patternの9 queue。順位付け専用でhard pruneしない |
| Beam-Stack | 4〜7手。深さ/clear/初手/終端向き/pivot band別に幅外境界を保持しbacktrack。既定OFF、常にProvisional |
| verified DAG / positive frontier | 完全一致状態を統合。ordered/HOLD witnessは維持。新rootで終端とparityを再検証 |

Anchorは全深さ巡回と最低割当を維持し、TSSが多数でもTSD/TSTと深いbucketを進めます。
heuristic portfolioのAnchorという名前は完全性証明を意味しません。
prefix/beamの標準補助work上限は各250,000、frontier推定16MiBです。
固定goalを使う成立試験の一部はこの上限を超えており、本番速度の証拠とは分けています。
詳細は[最大7ミノ探索](SEVEN_PIECE_TSPIN_SEARCH.md)を参照してください。

## 6. Hard pruneと安全性

| 判定 | 切れる理由と制限 |
|---|---|
| 既知piece-flowでTへ到達不可 | 上限7以内の全既知HOLD順に終端Tがない。unknownは不可能へ置換しない |
| RequiredEmpty/終端footprint衝突 | 中間clear禁止では占有セルが減らず、後続配置で修復不能 |
| 回転alternative全滅 | 完全列挙した入口の必要空きとの不可逆衝突。将来の支持・先行kick遮蔽は保留 |
| line-fill寄与signature | 完全な幾何domainの緩和DPですら対象行maskに到達できない |
| 必須セル容量max-flow | 過大近似domainの最大flowが必要セル数未満。通過は成立証明ではない |
| 支持順subset DP | 最大6setupの全subset順序に合法接地順がない |
| NEXT/HOLD順subset DP | placed subset、NEXT index、held、可否の全状態に許される順序がない |
| 不可避な中間満行 | 現在占有と終端前必須セルの和が満行。9セルだけでは切らない |
| StrictRelevantの冗長構造 | 配置除去後も支持・回転・到達を実証できる。parkingへ無条件適用しない |
| exact no-good / rank上界 | 完全key一致または証明済み単調失敗、全reserveを含む厳密順位上界だけ |

MRVは完全domain内の分岐順です。高さ、凹凸、穴、屋根、TSS/TSM、入力数、kick難度、
途中parityは優先度だけに使います。判定予算切れ・不完全domainは`Inconclusive`で切りません。
個々の前提・反例・証明は[安全枝切り文書](TSPIN_SEARCH_PRUNING_PROOFS.md)に記載しています。

## 7. 完全探索とProvisionalの境界

1/2手の既知movement/HOLD scopeは独立Core oracleとの全経路集合比較を持ちます。
全scope終了前のtime/state/memory上限、未知CURRENT/HOLD/NEXT分岐、DB・sampling・beamだけの終了は
Complete/Certifiedを証明しません。N3..7のCompleteも宣言した構造scopeに限られます。
NEXT5終端HOLD候補を実証しても、他の未知NEXT分岐は`Incomplete / UnknownQueueSuffix`です。
各候補の合法性が厳密に証明されていることと、全空間の最善候補が確定したことを分離します。

UIは初手、HOLD、総手数/残り手数、Full/Miniと消去数、発火後holes/parity、generator、
Complete/Certified/Provisional、条件付き終端を表示します。詳細表示は9 queue、各枝切り、
prefix/join、beam、DAG/reuseを集計し、HOLD取引は未解決優先の最大8件を表示します。
通常ログへ全frame/全取引を流すことはしません。

## 8. テスト・独立検算

各Phaseのbuild・関連試験・全runner結果と途中の失敗は
[段階別記録](HOLD7_IMPLEMENTATION_LOG.md)に保持しています。テスト削除で成功させていません。

| 必須範囲 | 自動確認 |
|---|---|
| HOLD要件22項目 | 空/占有/同種交換、pre-game/countdown無視、IRS、初期CURRENT unknown、repeat、二回目HOLD、callback順、stale/foreign、Retry、layout/player、dim/animation/欠落ROI/隣接盤面/色付きUI/Empty連続条件 |
| HOLD認識 | 7種×100/70/45/30%輝度、暗転/透明/灰色silhouette、profile/session/refresh/cancellation、追加layout scan 0 |
| 全表示候補 | Core BFSによる到達、最終回転/kick、spin、実clear、40行盤面、parity/rankを再シミュレーション |
| N1/N2完全性 | 21盤面、7種setup×180可否、全HOLD供給、全経路集合/順位/Top5、1-work再開・取消 |
| N5/N6/N7 | TSD、7手TST、実NEXT5、全7種fresh spawn、Iだけがspawn失敗する負例 |
| 各補助レーン | strict/one/two、回転全滅/一つ生存、支持/flow不成立、中間clear、DB再検証失敗、prefix/beam再開・取消 |
| reroot | exact child/transposition/positive prefix、HOLD系譜/rules/盤面/clear/garbage不一致、FIFO退避、旧negativeを継承しない |
| Desktop | immutable状態、presentation、起動失敗rollback、取消/Stop/disposal、callback/通知例外時の全join/解放とfailure保持、既存mock/overlay/calibration/settings回帰 |

旧/新anytime、NEXT5、N1/2全経路、ablation、profilesの計6記録を独立Coreで検算しました。
971の異なるscenario/gameplay、4,082配置、2,247 BFS、負例control 3件を確認し、不正候補は0件です。
これはSRS自体の第二実装ではなく、candidate generator/OrderedConstructionVerifierを使わない
独立したflow・lock・spin・clear・parity再生です。完全性は別の全集合oracleテストで検査します。
結果は[独立candidate audit](../artifacts/benchmarks/hold7-final-candidate-audit.json)です。
`dotnet restore`とRelease buildはexit 0、警告0・エラー0です。
`Verify-Hold7Phase.ps1 -Phase phase12`で次の全実行ファイルをReleaseで実行し、全てexit 0でした。

| runner | PASS行数 |
|---|---:|
| Capture.Windows | 3 |
| Core | 50 |
| Desktop | 25 |
| Input.Windows | 4 |
| ParityTracking | 15 |
| Realtime | 7 |
| Search | 435 |
| Tetrio | 12 |
| Tracking | 83 |
| Vision | 12 |
| 合計 | 646 |

独自runnerには複数scenarioを一つにまとめる行があるため、646はscenario総数ではありません。
ログは`artifacts/benchmarks/hold7-phase12-*.log`、restoreも同じprefixの個別logです。

## 9. Benchmark比較

### 同一21 corpus・同一既存設定

旧 `7d1bd5d` と新 `51b0b0d+hold7-phase12-v1`、.NET 9.0.14、各3標本＋warmup 1、
100/500/1,000/2,000 active-ms checkpointです。23 scenario/variant組、計69標本ずつ。
`Compare-Hold7Benchmarks.ps1`で全corpus receiptと既存EffectiveOptionsの一致を検査しました。
新しい計測fieldが旧版にない場合は不明であり、0と比較しません。
初候補/初TSD/初TST/初手5件の時刻はslice公開時に観測した上界であり、内部発見瞬間の直接計時ではありません。

| corpus / policy | 初候補ms 旧→新（中央値） | 保持経路 旧→新 | うち7手 旧→新 |
|---|---:|---:|---:|
| held-t / strict | 61.22 → 15.18 | 29 → 30 | 0 → 0 |
| deep-five-tsd / strict | 62.11 → 29.92 | 46 → 47 | 0 → 4 |
| deep-six-tsd / strict | 99.27 → 72.74 | 36 → 40 | 0 → 11 |
| deep-seven-tst / strict | 131.21 → 303.83 | 36 → 42 | 0 → 12 |
| difficult-early-goal / strict | 203.50 → 127.06 | 31 → 49 | 4 → 8 |
| current-t-immediate / strict | 14.02 → 16.09 | 1 → 1 | 0 → 0 |
| rare-tsd / strict | 6.56 → 13.79 | 10 → 16 | 0 → 1 |
| rare-tst / strict | 未観測 → 27.66 | 0 → 8 | 0 → 0 |
| late-t / strict | 未観測 → 572.03 | 0 → 6 | 0 → 0 |
| one-parking / one | 94.92 → 20.21 | 7 → 64 | 0 → 0 |
| two-parking / two | 84.86 → 21.41 | 39 → 64 | 0 → 0 |

一律高速化ではありません。初候補は浅いTSS等を含み、初7手候補の時間ではありません。
N2の全物理scopeと末尾HOLD分岐を追加したので、旧版と検証経路集合自体も拡張されています。
構造statesの減少だけで仕事全体が減ったとは判断せず、N2/BFS/ordered/cache/memoryを別計上します。
このCLI測定にHOLD画像認識やWPF/lifecycleは含まれないため、ここでの差は探索側の差です。
全23組、min/max、states/ordered/cache/DAG/memoryの値は
[同条件比較JSON](../artifacts/benchmarks/hold7-paired-summary.json)に残します。

### 実NEXT5・全production catalogのレーン比較

goal shortlistなし、CURRENT＋NEXT5＋既知HOLD T、同じStrictReviewBalanced、3標本＋warmup 1です。
各値は2,000 active-ms checkpointの中央値、7手数は3回の生値です。

| corpus / 追加レーン | 初TSD ms | 初TST ms | 初手5件 ms | 7手経路数 | peak推定 MiB |
|---|---:|---:|---:|---:|---:|
| TSD / strict | 665.98 | 未観測 | 184.03 | 11/23/23 | 82.01 |
| TSD / patterns | 96.06 | 未観測 | 214.93 | 30/23/23 | 105.36 |
| TSD / prefix | 708.28 | 未観測 | 273.42 | 23/23/23 | 106.97 |
| TSD / beam | 1,093.22 | 未観測 | 234.48 | 24/24/26 | 95.44 |
| TSD / 全補助 | 93.65 | 未観測 | 327.97 | 15/17/17 | 134.31 |
| TST / strict | 13.05 | 496.41 | 391.19 | 1/1/1 | 71.46 |
| TST / patterns | 100.97 | 122.79 | 494.63 | 1/1/1 | 95.32 |
| TST / prefix | 81.78 | 385.42 | 537.92 | 1/1/1 | 96.20 |
| TST / beam | 12.81 | 1,212.96 | 957.66 | 1/1/1 | 91.30 |
| TST / 全補助 | 97.56 | 123.90 | 1,180.22 | 1/1/1 | 120.81 |

Pattern有効化はこのTSTの発見を早めますが、初候補/初手多様性/メモリとのtradeoffがあります。
prefix/beamの追加が同じbudgetで常に有利ではないため、標準プロファイルの補助設定を自動でONにしていません。
rawは[全30標本](../artifacts/benchmarks/hold7-next5-lanes.json)です。
peak値はsessionのresident推定であり、プロセスRSSと混同しません。

### 未完了positive frontierの分離測定

旧rootで終端候補がまだない、Coreで実証した2手prefixから実1lockを進めた固定goal試験です。
親準備は計時外、child作成から計時し、fresh childと残り1lock prefixの取り込みを比較します。
各3標本＋warmup 1、全出力を独立Coreで再検証しました。

| 条件 | 初候補ms中央値（min..max） | BFS miss | states | 独立検証済み候補 |
|---|---:|---:|---:|---:|
| fresh child | 71.17（58.18..89.39） | 24 | 13,739 | 各1 |
| positive prefix再利用 | 15.60（5.20..16.64） | 7 | 1,381 | 各1 |

不正候補は0です。固定goalかつpositive subsetの試験であり、本番全goal列挙の速度比・
全探索集合の一致を主張しません。詳細は[frontier測定](../artifacts/benchmarks/hold7-positive-frontier.json)です。

既存のverified suffix reroot試験も3標本で実行しました。exact childの初公開中央値は
fresh 1.0155ms→再利用0.5441ms、追加BFS missは1→0、各回の初手/順位集合は一致しました。
lineage mismatchは再利用を拒否してfresh相当のBFSを1回実行しています。
[既存reroot測定](../artifacts/benchmarks/hold7-final-suite-v2-reroot.json)に生値を残します。

### HOLD・全既存benchmark方式

HOLD認識とhostのoff/onを同じ合成1280×720、実同梱skin PNG、既存recognizerで比較します。
ROI単体、unpaced throughput、sourceだけを60Hzへpacedしたhostを分離します。
全画面GDI取得・WPF描画・探索は計時対象外です。
最終測定は `51b0b0d+hold7-phase12-v5`、3標本＋warmup 1、7種×明/30%dim＋Emptyの15ケースです。
各ケース384回、計5,760 ROI呼出しのraw Stopwatch ticksへnearest-rankを適用しました。

| HOLD分類（ms） | n | 平均 | P95 | P99 |
|---|---:|---:|---:|---:|
| 全15ケース | 5,760 | 0.1723 | 0.2052 | 0.2616 |
| Piece 14ケース | 5,376 | 0.1765 | 0.2058 | 0.2674 |
| Empty | 384 | 0.1130 | 0.1213 | 0.1320 |

全ケースの追加layout scanは0です。分類単体のallocationは約52 bytes/callで、
安定観測のrefresh allocationも含みます。明るいT平均0.1637ms、dim T平均0.1492msで、
どちらも正しい種類を公開し、明暗からHOLD使用可否を推定していません。

hostは各条件120 frame×3 run、計36 run/4,320実frame、うちpacedは2,160 frameです。
全4,320 frameを処理・一回ずつ解放し、実channel evictionは0、context rejectionも0でした。
sourceはStopwatch絶対期限で60Hzを指定し、実平均到着は59.899〜60.073Hzです。
遅延した到着期限はskipし、生成していないframeを仮想dropへ足しません。
初期の固定16.666ms timerはこのruntimeで約62.5Hzへ丸められたため、sourceだけを修正して再測定しました。
host/recognizerへdelayやtimerは追加していません。以前の試行JSONも保持しています。

全処理frameのsource到着→公開後の処理完了時間は次のとおりです。
これは公開時刻そのものと異なる上界で、pre-queue board observerと通常のNEXT-owned layout再探索を含みます。

| paced 60Hz（各off/on n=360） | 平均ms off→on | P95 ms off→on | P99 ms off→on | paired平均差の中央値ms |
|---|---:|---:|---:|---:|
| 明T | 1.6741 → 1.8360 | 5.3683 → 5.4285 | 5.9826 → 6.3597 | +0.1519 |
| dim T | 1.6756 → 1.8364 | 5.1812 → 5.3847 | 6.4715 → 6.0241 | +0.1658 |
| Empty | 1.6721 → 1.7781 | 5.2796 → 5.3635 | 6.0062 → 6.1937 | +0.1068 |

unpacedの同じ平均差中央値は明T +0.2076ms、dim T +0.2141ms、Empty +0.1594msです。
unpacedではHOLD追加でrunの実時間が延び、既存NEXTの時間ベース再探索が各120 frameで1回→2回になります。
pacedでは3run合計が明T 95→96、dim T/Empty 96→96でした。
これはHOLDが別の全画面scanを呼ぶものではなく、通常のNEXT再探索の実回数差です。

以下はhost既存`CaptureToPublishLatency`の直接値です。reducer完了後、Updated呼出直前が終点で、
TimeSpan ticksをStopwatch ticksと分けて保存しました。静的盤面ではBOARDを毎frame再公開しません。

| 60Hzの直接公開 | 実n off→on | 平均ms off→on | P95 ms off→on | P99 ms off→on |
|---|---:|---:|---:|---:|
| 明T / NEXT | 95 → 96 | 5.1606 → 5.1219 | 5.8975 → 6.0065 | 7.0275 → 6.5016 |
| dim T / NEXT | 96 → 96 | 5.1323 → 5.0813 | 6.2250 → 5.8066 | 8.2071 → 6.1320 |
| Empty / NEXT | 96 → 96 | 5.1332 → 5.0806 | 5.9814 → 5.9299 | 6.6991 → 6.2918 |
| 明T / BOARD | 3 → 3 | 0.6669 → 0.7635 | 0.6889 → 0.8266 | 0.6889 → 0.8266 |
| dim T / BOARD | 3 → 3 | 0.6149 → 0.9073 | 0.6417 → 1.1191 | 0.6417 → 1.1191 |
| Empty / BOARD | 3 → 3 | 0.6070 → 0.7649 | 0.6572 → 0.8711 | 0.6572 → 0.8711 |

BOARDのn=3は安定したtail性能を主張できる標本数ではありません。
HOLD公開自体は各pacedケースn=96、平均/P95/P99は明T 2.7729/5.7563/6.3518ms、
dim T 3.4977/5.9671/6.3058ms、Empty 2.0604/5.5231/6.2216msです。
公開されるframeだけの分布なので、種類ごとの値を足してpipeline遅延と解釈しません。

allocationは全プロセス差分でありretained memoryではありません。pacedのbytes/processed-frameは
明T 17,210→17,329、dim T 17,152→17,287、Empty 31,722→17,286でした。
Emptyとunpaced明Tのoff側に約5.2MiBの一回限りの確保差が混ざり、負の差をHOLDによる節約とは扱いません。
既存layout locatorのthread-local ArrayPoolなどの冷えが影響し得るため、warmup後でもrawを除外していません。
host/source/lease等のallocationを含む測定であり、HOLD認識自身の52 bytes/callとは別です。

同梱skin PNGのSHA-256は`13b7e73b2dc9412f83b11737cf5760376030e16fe823a2038695584ed93f166b`です。
fixture専用PNG decoderのBGRAは既存WPF decoderとbyte一致を確認し、production classifier/閾値は変更していません。
全raw・公開種別・到着時刻・scan/allocationは
[最終HOLD測定](../artifacts/benchmarks/hold7-vision-publication-final.json)に残します。

既存の全9方式は以下のとおりexit 0です。単発標本の行は方式の動作確認であり、統計的性能比較ではありません。
各modeが採用する予算はJSONのEffectiveOptions/Protocolを正とし、legacy用250ms等を
persistent/pattern測定へ共通適用したとは解釈しません。

| 方式 | samples / warmup | 全run経過秒 | 記録 |
|---|---:|---:|---|
| goal-directed depth1..7 | 1 / 1 | 3.98 | `hold7-final-suite-goal-directed.json` |
| legacy anytime | 1 / 1 | 52.15 | `hold7-final-suite-legacy-anytime.json` |
| legacy exact | 1 / 1 | 1.04 | `hold7-final-suite-legacy-exact.json` |
| persistent exact | 1 / 1 | 1.23 | `hold7-final-suite-v2-persistent-exact.json` |
| MITM | 1 / 1 | 0.20 | `hold7-final-suite-v2-mitm.json` |
| verified reroot | 3 / 1 | 0.74 | `hold7-final-suite-v2-reroot.json` |
| ablation | 3 / 1 | 73.79 | `hold7-final-suite-v2-ablation.json` |
| profiles | 1 / 1 | 29.57 | `hold7-final-suite-v2-profiles.json` |
| pattern database | 3 / 1 | 64.15 | `hold7-final-suite-v2-patterns.json` |

出力は全て`artifacts/benchmarks/`です。persistent exactは42標本・全304経路、最大112経路を保持し、
全てCompleteAutoScopeまたはNoReachableTargetT、独立Core不正0でした。
旧harnessの「全経路がUI上限64件に収まる」guardが112件の正当なN2拡張で失敗したため、
既存の完全性テスト同様、verified root DAG全経路とledger一致・保持集合の包含を検証するv2へ更新しました。
scopeは旧構造N2のsupersetであり、UI上限やassertを単に緩和したものではありません。
最初の失敗logは`hold7-final-suite-persistent-exact.log`に残し、成功済み先頭3方式を再測定せず再開しました。
さらに既存anytime fixture 5件/5経路も成功しています。

## 10. Pattern DBのscopeとchecksum

有限grammar `production-mother-subsets-roof4-v1`、母構造3種・屋根16通り・setup部分集合です。
本番はStrictRelevant＋ExactOneParking、総2..7手×TSD/TSTの24区分が全て非空です。
既存schema v1に必要な全証拠を保存できるため、不要なschema変更はしていません。

| DB | 入力 → 保存形 | SHA-256（ファイル全体） |
|---|---:|---|
| 本番Strict/One | 5,040 → 1,413 | `7d04277eb7990831c61e2a3b9728f65c1ad3934ea618f8a7c12eb800b44890cb` |
| 別のprovisional Two | 2,320 → 1,291 | `eafbfce06828ed05f9d24a4180e708f9f0c38b62a3536e9b234a4501b84789a2` |

DB成分の完了はこの有限grammarだけです。既存113形との合成catalog 1,526形は
`PatternScopeComplete=false`、Twoは常にProvisionalです。全宇宙の7手構造DBではありません。
同じrevisionと設定による二回生成をPhase 8と最終版の両方で確認しました。
最終版の本番2回・Two 2回すべてが上記SHAと一致しています。
結果は[四回の生成検証receipt](../artifacts/benchmarks/hold7-phase12-db-verification.json)です。
再現コマンドと入力SHAは[production DB文書](PRODUCTION_PATTERN_DB.md)を参照してください。

## 11. 未解決の制約

- 実TETR.IOの開始直前/直後、実skin/倍率/隣接盤面/GDI負荷を含むlive受入は未実施です。
  自動画像fixtureと実hostの合成到着測定をlive実測と呼びません。
- CURRENTやHOLD可否が証拠から一意にならない場面では、候補表示より正確性を優先して待機します。
- 高深度の全盤面・全列の完全探索、全7手候補の短時間発見、Certified Top5を保証しません。
- 原子的なCore BFS一回はsoft time quantumを超え得ます。固定待機による時間調整はしていません。
- 旧35ms recovery fixtureの一時失敗と、Phase 11 Searchの.NET AccessViolationが各1回ありました。
  前者は同コード単独/全体、後者は隔離/全体2回で再現せず、原因は未確定です。
  失敗logを残し、閾値緩和・例外を隠す対処は行っていません。
- 数標本の同一マシン比較です。JIT/GC/OS timerやthread-local poolの影響を含み、一般性能保証ではありません。

## 12. 意図的に実装しなかった項目

CURRENT/active/ghostの新規画像認識、明暗によるHOLD可否推定、未知NEXT/bagの補完、
複数仮説から任意の一つを採用する表示、未検証候補の表示、5件によるComplete表記は行いません。
無制限DB生成、beam幅外の永久破棄、旧root negative memo継承、独立した第二SRS/Kernel体系も導入しません。
不要なapplication project、xUnit全面移行、big-bang rewrite、補助レーンの既定ON化は行っていません。
ソロ/リプレイ/開発・研究用途の確認表示と既存安全制限は維持します。自動操作・対戦支援への範囲拡大はありません。

## 受入記録と再現

最終restore/build・全10runner・独立candidate audit・DB二回生成は全て成功しました。
`Verify-Hold7Acceptance.ps1`はproduction 260ファイル、新規99ファイル（全700行未満）、
Live 12型を検査し、禁止認識、Search逆依存、MainWindowへのdomain/lifecycle逆流、
Desktopのpixel分類実装がないことと利用制限を確認しました。
文書9本の相対リンク・表列数・コードフェンス・見出し後空行、`git diff --check`も成功です。
静的検査は正本統合やflowの意味的正しさを全て証明するものではなく、自動回帰試験と責務レビューを併用します。

| Phase | commit |
|---|---|
| 1 | `63b7a05` |
| 2 | `4ef5552` |
| 3 | `7438be9` |
| 4 | `c39f909` |
| 5 | `13453df` |
| 6 | `82c3872` |
| 7 | `0102dbc` |
| 8 | `8e1b2db` |
| 9 | `5fd8d0f` |
| 10 | `6b91115` |
| 11 | `51b0b0d` |
| 12 | 本報告と同じcommit |

測定revisionの`+hold7-phase12-v1..v5`はPhase 11からの測定harness/UI差分のラベルです。
Phase 11以後のproduction探索algorithm変更はなく、追加のbenchmark friend属性・診断/測定fieldを含みます。
全測定を同一assembly SHAだったと主張せず、各raw receiptのassembly SHAを正とします。
再現する最終検証入口は次のとおりです。

```powershell
dotnet restore TetrioParityOverlay.sln
dotnet build TetrioParityOverlay.sln -c Release
./scripts/Verify-Hold7Phase.ps1 -Phase phase12-repeat
./scripts/Verify-Hold7Acceptance.ps1
./scripts/Run-Hold7BenchmarkSuite.ps1 -Label hold7-repeat -SourceRevision (git rev-parse HEAD)
```

各段階のcommitと試行履歴は[実装ログ](HOLD7_IMPLEMENTATION_LOG.md)を参照してください。
生JSON/logはgitignore対象の`artifacts/`に保持し、再生成可能なコードと測定手順をcommitします。
