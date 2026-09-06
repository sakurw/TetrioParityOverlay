# 最大7ミノT-Spin探索のレーンと完全性

## 入力と共通条件

使用上限は終端Tを含む1..7ミノです。CURRENT、既知NEXT prefix、HOLD内容と
使用可否はpiece-flow正本から受け取り、未知ミノを補完しません。
NEXT末尾の後は通常stateを作らず、既知HOLDのTだけを使う明示的な終端条件を
Phase 11で追加しています。初期CURRENT unknownを探索開始できるようにする変更ではありません。
全候補で実HOLD順、共有CoreのSRS到達性、最終回転とkick証拠、spin/mini分類、
実消去行、消去後盤面、パリティを検証します。準備中のライン消去は禁止です。
候補が5件揃うことと、探索scopeが完了することは別です。

## Phase 6までの実装

| レーン | 範囲 | 完了条件 |
|---|---|---|
| N1 immediate | CURRENT T、既知HOLD T交換、空HOLD経由のNEXT先頭T | 全合法Tロックの有限BFSと全HOLD分岐が既知 |
| N2 exact | 準備1個の全合法ロック → 終端Tの全合法ロック | 既知2ミノ計画のcursor全消費と全HOLD分岐が既知 |
| N3..7 structural | 宣言されたStrictRelevant / ExactOneParking等の構造scope | 全goal・構造・順序が完了し、非厳密な制限がない |

N2は`TwoPieceExactLayer`が所有し、構造的な関連性・固定well・goal sampling・beamを
条件にしません。任意の準備ミノをBFSで実証して盤面へ合成し、満行なら中間clearとして
除外します。`LockedPlacementSimulator`は既存のT専用契約のまま、終端Tにだけ使います。
無関係なOを先に置くTSDや、Oの張り出しを使うkick TSTも対象です。

N2を専用化したため、構造policyの比較テストはN3（O parking、必要なZの屋根、終端T）へ
移しました。元のDFS・MITM・relevance・parking検証は削除していません。
明示的に注入した旧構造explorerは単体契約のテスト用として残しますが、集約器だけの
差し替えでは通常探索のN2物理scopeを狭めません。

## 停止・再開・診断

N1の有限BFSが初期候補を作り、その実時間を同じ要求budgetへ計上します。
N2 cursorはplan、準備lock、終端lockの位置を保持し、sessionではN3..7・DB・heuristicと
round-robinで進みます。BFS一回は原子的な有限処理なのでsoft time quantumを一回分だけ
超える可能性があります。固定待機や100msの人工sleepではありません。
state/ordered/result予算、CPU、cache、resident estimateにN2の実作業を含めます。

`ReviewUnlimited` はレビュー専用の明示的な lifetime policy です。累積CPU時間、累積structural
state、累積ordered verifier call を停止条件にしません（`TimeSpan.MaxValue` や `long.MaxValue` を
意味づけに使いません）。一方で各 `Advance` は既定100ms/1,500 states/40 results/40 ordered の短い
sliceのままなので、停止、盤面・NEXT・HOLD文脈変更、アプリ終了で取消できます。resident estimate の
上限とcache上限は引き続き実際の停止条件であり、診断にも「累積無制限、メモリ上限は維持」と表示します。
既知scopeを自然に全消費した時だけ完全性を報告し、候補5件の発見は完了扱いにしません。

N1の`ImmediateTSpinDiagnostics`は供給元と実消去段数ごとに次を報告します。

- source plans / reachable locks / rotation-ended locks
- spin-valid / clear-valid / parity-evaluated
- candidate-retained / candidate-displayed

物理BFSを共有する供給元のカウンタは論理的な各供給計画の診断であり、合計を
実BFS回数とは解釈しません。未提供の注入診断は0件を捏造せず`?`です。
N2は計画完了数、setup/mid-clear、terminal/rotation/spin/clear/parity、cache/BFS、
表示前の実候補数を別に記録します。候補プールは64件、表示はdistinct first move Top 5です。
全件の完全性検証には表示後の集合ではなく、独立oracleと全検証経路のDAGを用います。

未知HOLD、未知CURRENT、未知NEXTの別分岐、時間・state・memoryの打切りはProvisionalです。
例としてCURRENT Tが既知でも、空HOLDで未知NEXTを取り得るなら全HOLD scopeは未完了です。
既知Tの候補を消さず、未知分岐の不完全性を別に示します。

## 検証と後続範囲

N1はCore BFS＋全行collapseの独立カウンタと照合し、非回転、T-Spin Zero、
非対応movement/spin、3供給元とT/T交換を含めます。
N2は21盤面、7種の準備ミノ×180可否、HOLDの全供給・反復、1 work itemごとの再開、
取消とcallback中断を独立Core oracleで比較します。sessionはN1/N2全21盤面の経路集合・rank・
Top 5を照合し、一括探索の各objectiveと集約器注入も同じ物理scopeを検証します。

Phase 7では回転alternativeと[安全枝切り](TSPIN_SEARCH_PRUNING_PROOFS.md)を追加しました。
Coreの逆回転入口をgoalに保持し、必要空きの単調衝突で全候補が死亡した時だけ除外します。
未来の支持・先行kick遮蔽物・parkingの追加で成立し得る入口は保留します。
行寄与signature cache、被覆max-flow、支持/HOLD順subset DPは必要条件であり、
通過しても表示前のCore reachability・spin・実消去・parity検証を省略しません。

Phase 8では[production DB](PRODUCTION_PATTERN_DB.md)を追加しました。明示した有限構築grammarの
全5,040入力から1,413形を生成し、全2..7深さ×TSD/TST×Strict/Oneの24区分を保持します。
従来113形を残した標準catalogは1,526形です。2-parkingは別の1,291形で常にProvisionalです。
runtimeは(depth, clear)ごとのembedding cursorをround-robinで保持し、浅いTSSへの偏りを避けます。
候補は実CURRENT/NEXT/HOLDから再結合し、全手をCoreで再検証します。

## Phase 9: ordered prefix × terminal kernel

`OrderedPrefixCursor`は共有Core BFSで実際に置ける2〜3手を前向きに列挙します。
各手のCURRENT/HOLD actionとNEXT消費は`PieceFlowTransitions`で確かめ、満行なら準備を続けません。
占有盤面＋完全なpiece-flow stateをcanonical化しますが、異なるミノ分割・配置順・HOLD履歴は
別のordered witnessとして残します。同じmaskの非T姿勢ラベルだけの重複はまとめられます。
正の重複表をFIFOで捨てても再計算が増えるだけで、negative memoにはなりません。

`OrderedPrefixKernelSearch`は残りplanの多重集合で既存DBのsuffix templateを引きます。
prefixが、元rootには足りなかった`RequiredExistingSupport`を実際に補ってよいため、
全構造のDB検索とは異なる結合です。新しいKernelモデルや既存MITMのboolean分岐は導入しません。
prefix盤面で空きと不足セル、実支持順、残りのCURRENT/NEXT/HOLD順、完成後の回転入口を再確認します。
保存された支持辺は元のwitness固有なので、別のprefix支持がある場合の普遍的必須条件にはしません。
prefixにparkingが必要なら許可数内の部分集合を試し、元rootで関連性と配置除去の証明をやり直します。

最後はprefix＋suffixの全配置集合を元rootの`OrderedConstructionVerifier`へ渡します。
同種ミノの交換で検証器が別の合法順序を返す場合も、その実証された全経路を返します。
未検証suffixを手作業で継ぎ足してverified pathにはしません。パリティも実消去後盤面から再評価します。

深さ×TSD/TST×prefix長をround-robinで進め、embedding列挙・prefix DFS・join・parking候補・
未公開の検証済み経路をslice越しに保持します。sessionでは独立generatorの5番目のslotです。
DBレーンと同時ONならindexを共有し、メモリを二重計上しません。BFS cacheから追い出された
列挙結果も、cursorが参照中ならfrontierメモリへ計上します。

既定の補助上限はprefix最大3手、250,000 work states、100,000 join checks、frontier推定16MiB、
正の重複表256 witnessです。BFSは有限の原子処理で、slice/state上限を一回分超える可能性があります。
work/join/memory打切りと有限補助scope完了を区別し、このレーン単独ではComplete/Certifiedを証明しません。
`EnableOrderedPrefixKernel`は現段階で既定OFFです。旧レーンの予算と既定設定を無断で置換しません。

suffixだけのテストDBで、元のDBレーンは7ミノ候補0件、prefix結合はTSD 9経路・TST 1経路を検証しました。
固定planのTSDは432 prefix state、6 joins、13,935 work states、6 ordered calls、
TSTは1,389 prefix state、2 joins、19,342 work states、2 ordered callsです。
これは限定fixtureの作業量で、標準全DBを使う速度比較ではありません。
同じ小さなsuffix DBと従来の実piece-flow fixtureは、Phase 11の条件付き終端も含む32計画となり、
標準補助上限内の52,542 work statesで108経路を検証して有限補助scopeを完了しました。
以下のNEXT5だけのfixtureとは入力が異なるため、経路数・作業量を混同しません。
3-prefix、実HOLD、prefix parking、残りNEXT順不一致、unknown/spawn障害、1-step再開、取消も検査します。
N2用の独立Core oracleは既定の「正確に2手」条件を維持しつつ、明示指定した3/7手の再生にも再利用しました。

## Phase 10: 複数queueとBeam-Stack

`GoalWorkScheduler`は同じ厳密bucket/frontierを、AnchorExact、TstScarcity、TsdScarcity、
MissingFill、RotationAlternatives、PostSpinHole、ParityPotential、FirstMoveNovelty、PatternMatchの
9種の順序で選びます。初回は全到達深さを巡回し、その後もclear別の5:3:1重みと
各clear内のAnchor半数以上を確保します。TSSが多くてもTSD/TSTや深いbucketを飢餓させません。
各queueは個別の主比較値を使い、巨大な総合scoreで枝切りしません。
hole/parityは未完成構造の投影値、回転入口は必要条件、pattern hintは共有済みindexへの実一致です。
indexや証拠がなければunknownであり、0件や最良値を捏造しません。
`HeuristicPortfolioWork`にも複数のbounded reservoirを設け、同じgoalの重複選択を避けます。
こちらはサンプリングなので、Anchorという名称のqueueも完全性の根拠にはなりません。

予約quantumの残量とorigin queueをslice間で保持します。後のsliceで検証された候補も、
元queueのstates/results/ordered/exact-verified/new-paths/new-first-movesへ帰属させます。
sessionの`GoalQueues`と`PortfolioQueues`は別snapshotです。表示順位は実証済みparity rankのままです。

`BeamStackCandidateWork`は総使用4〜7ミノの独立した第6generatorです。
total depth、clear count、実初手、終端orientation、pivotの4行bandでpartitionします。
各partitionの各深さで、全合法な子を「不足セルの少なさ→残る回転入口の多さ→安定順」で並べ、
先頭width件の子孫を試します。幅から外れた範囲は同じlayer内に保持し、子孫が尽きたら
親layerの境界を次のwidth件へ進めます。通常beamのような永久破棄ではありません。
初手partition間と深さ/clear bucket間はround-robinで、sliceによってfrontierを作り直しません。

実順序の全準備配置は共有Core BFSとpiece-flow遷移を使います。終端goalは既存の有限StrictRelevant
envelopeに限定し、空き衝突・中間満行・4セル容量超過・回転入口の全滅だけを除外します。
出力前には元rootから`OrderedConstructionVerifier`を通し、終端回転・spin・関連性除去・実clear・
発火後盤面とparityを再検証します。この補助レーン自身はparking範囲を拡大しません。
厳密1/2ミノ・structural parking・prefix parkingの既存レーンは別に維持します。

既定幅4、250,000 work states、推定frontier 16MiBで、`EnableBeamStack`は既定OFFです。
BFSのscalar状態数と原子操作、cache eviction後も生きる列挙結果を計上します。
時間が残っていても累積work/memory上限で止まれば`WorkLimit`/`FrontierMemoryLimit`です。
有限補助scopeの完了は`FiniteAuxiliaryWorkExhausted`で、いずれもprovisionalのままです。
5候補発見でも止めず、補助レーンの終了を完全探索やCertified Top 5へ昇格させません。

固定の厳密goalを供給したfixtureでは4〜7ミノTSD・7ミノTSTを発見して独立Core再生しました。
初回TSD7は873,667 work states、TST7は1,842,363 work statesであり、標準250,000上限での
深い候補発見を示す数値ではありません。goal列挙を含む実運用速度・既定値の比較は
[Phase 12最終報告](HOLD7_FINAL_ACCEPTANCE.md)と[benchmark文書](TSPIN_SEARCH_BENCHMARKS.md)を参照してください。

## Phase 11: exact DAGと未完了positive frontier

### Verified DAGと共有境界

`VerifiedPlanTrie`は名称を維持した完全状態DAGです。keyは10×40全盤面、元の不変NEXT列と
消費index、CURRENT、HOLD内容・既知性・使用可否、locked piece count、search scope、
movement/spinの完全なrule key、objective、construction policyです。hash一致だけでは統合しません。
同じnodeへ到達しても、異なるミノ分割・順序・初手・HOLD actionのordered witnessと
各terminal suffixを残します。終端clearは子nodeにせず、新rootで再検証するsuffixとして保持します。

`VerifiedDag`診断はcanonical nodes、edges、shared-prefix hits、transposition hits、
duplicate paths、terminal suffix referencesを分けます。shared-prefixは既存の同じedge、
transpositionは既存nodeへ加わる新edgeです。重複した完全経路は保存量を増やしません。
検証済み経路DAGは表示用64件poolとは別で、session全体のresident上限に計上します。

[ExactLockBoundaryMatcher](../src/TetrioParity.Search/Planning/ExactLockBoundaryMatcher.cs)を
検証済みsuffixと未完了prefixで共有します。authoritativeな単一4セルlock、既知hidden cells、
clear/garbageなし、完全一致するbefore/after盤面・幾何・scope・policy・ruleを要求します。
confidenceは未指定、または有限の0.70〜1です。CURRENT/HOLD不明は拒否し、HOLD actionの
省略を補えるのは観測された全flowと一致するactionが1つだけの場合です。同種CURRENT/HOLDの
曖昧さはDAG hitでも解消しません。旧NEXTの残り全prefixは保存し、正当な末尾追加だけを許します。
session/revision/source時刻の系譜は既存coordinatorが先に確認します。
event-axisは物理証明の比較条件にせず、新rootのparityを独立に再計算します。

### 未完了positive frontierの再利用

`PositiveFrontierDag`にはBeam cursorが共有Coreで実証した2手以上の準備prefixだけを登録します。
完了spinがまだなくても保存できますが、そのreceipt自体は候補の証明ではありません。
完全なendpoint盤面/flow、残り深さ・turn列、goalのmask/envelope/終端条件、回転alternativeと
生存bitsetをcanonical化します。元rootのqueue/rules/scopeはindexの存続中に固定されます。
過去のHOLDや順序は別witnessに残し、同じ将来状態の共有を妨げるkeyにはしません。

容量は`PositiveFrontierCapacity`で既定256 witness、0で保存停止、許容上限65,536です。
FIFOは古い正の証拠を忘れるだけで、evictionは再計算へ戻ります。negative memo、未到達・完了
判定、旧beamの非採択・deferred境界、root依存のstructural stackは新rootへ移しません。
live cursorや保持receiptの推定メモリはsessionの上限へ計上します。

同じ共有matcherを通過した実初手だけを1手消費し、残り配置ID・turn・flowを新rootへrebaseします。
新rootでseedから残り探索を進め、出力前には全残り手を`OrderedConstructionVerifier`で再検証します。
検証済みsuffixも、同じ終端直前盤面・実clear行・終端後盤面になったものだけを再利用と数えます。
初手、残りミノ数、holes、parity、rank、candidate集約は新rootの値です。
`ReusedPositiveFrontiers`/`ReusedPrefixLocks`と、その後のordered calls/verified pathsは別に計測し、
従来の`ReusedStructuralStates`を正のprefix再利用数として読み替えません。

新rootに固定well lower-bandの証拠がなくても、既証明suffixをその発見条件だけで除外しません。
その場合はlower-band axisをnullのままにします。scope/policyを変える例外ではなく、
残りのenvelope・relevance/removal・parking・SRS・spin・clear・parity証明は引き続き必要です。
N2の合法な高いkick TSTを、構造goalを初めて発見する条件で再び落とさないための境界です。

### NEXT5＋known-held Tの条件付き最大7手

`PieceFlowPlan.TerminalPrerequisite`の
`UnknownFreshSpawnThenKnownHeldT`は、最後の既知setup lockで既知NEXTをちょうど消費し、
そのlock後のHOLDが既知Tである場合だけ使います。次は未知CURRENTを即HOLDしてTを置く終端で、
未知ミノの配置・追加setup・次の通常stateは作りません。`TryAdvanceAfterLock`の通常契約は未変更です。
既知CURRENT＋NEXT5を6個置き、既知HOLD Tを7個目とする場合が該当します。
空HOLDでの追加消費も実indexで数え、初期HOLD不可でも合法lock後の再有効化は維持します。

最終TのBFSだけでは足りません。`TerminalPrerequisiteRules`は実際の終端直前盤面で、
I/J/L/O/S/T/Z全7種のCore spawnセルが盤内・空きであることを要求します。
例えば(6,22)はTのspawnには含まれませんがIには必要なので、Tが通るだけでは保証できません。
全7種がspawn可能なら、未知kindを選ばずにHOLD→通常のT到達性・回転・spin証明へ進めます。
条件を満たしても`PieceFlowAnalysis`は`Incomplete / UnknownQueueSuffix`のままです。

unknown CURRENTになる最後のsetup endpointはverified DAG/positive DAGに保存せず、
そこより前の完全既知prefixだけを再利用します。suffix再生成では終端条件も保持し、
新しいNEXTでCURRENTが既知になれば新rootのAnalyzerのordinary planへ再bindします。
初期CURRENT/HOLD不明、存在しないT、2個以上の不足setupをこの条件で補完しません。

### 検証状況と残る範囲

Phase 11のcheckpointでは`Verify-Hold7Phase.ps1 -Phase phase11-verified`で全10ランナーがexit 0、
Release buildは警告0・エラー0でした。内訳はSearch 435、Capture 3、Core 50、Desktop 22、
Input 4、ParityTracking 15、Realtime 7、Tetrio 12、Tracking 83、Vision 12件です。
この内訳はPhase 11時点の記録であり、Phase 12の最終受入数ではありません。
NEXT5だけの実7手fixtureではTSD 3経路・TST 1経路を確認し、未知fresh CURRENTを
7種それぞれのconcrete入力にした独立Core再生も通しています。
限定suffix DBと実NEXT5のprefix探索では7計画から9経路、13,967 work statesを確認しました。
これは全DB・live画面の速度保証ではなく、条件付き終端の回帰証拠です。
既存oracleもこの明示条件に対応させ、既存テストを削除せず全体回帰を確認しました。
同種ミノの順序/HOLD違いによるDAG共有、FIFO容量、authoritative境界の拒否、
新rootでのsuffix/positive再証明、1-state再開と取消も含みます。

Beam/prefixとも既定OFF、全深さで補助scopeはprovisionalです。再利用やDAG hitによって
Complete/Certifiedへ昇格させません。独立N1/N2 exactの既存の完了条件は変更しません。
Phase 12のgoal列挙を含む実運用比較、既定値、最終受入状態は
[HOLD7最終報告](HOLD7_FINAL_ACCEPTANCE.md)と[benchmark文書](TSPIN_SEARCH_BENCHMARKS.md)に集約します。
実行結果と段階の状態は[実装記録](HOLD7_IMPLEMENTATION_LOG.md)で追跡します。

## Phase 12: UI診断と最終比較の読み方

`SearchDiagnosticsPresentation`は検索結果・session snapshotの読み取り専用projectionです。
厳密N1/N2のfunnel、全9種のgoal/portfolio queue、safe pruning、pattern DB、prefix/kernelのjoinと
拒否理由、Beam-Stackのdeferred/backtrackとpartition、verified/positive DAG、reroot後の
再検証を個別に表示します。多いpartitionは最大12件と省略数を示し、表示量の上限を探索制限とは扱いません。

conditional terminalは全7種の未知fresh spawn確認後に既知HOLD Tを使うことを表示します。
planned goalより短いearly terminalには、使っていない終端条件を引き継ぎません。
`PieceFlowDiagnosticsPresentation`も未解決と直近の取引を最大8件へ投影するだけで、
HOLD actionを解決したり、不明CURRENT/NEXTを補ったりしません。

比較では固定goalによる機構確認、有限fixtureの成立、実goal列挙・全catalogを含む運用測定を区別します。
候補のCore再検証成功、表示Top 5、探索全体の完全性、速度改善は互いに別の受入項目です。
ここに掲載した過去の限定fixture数値を、最終corpusやlive全盤面への性能保証へ読み替えません。
