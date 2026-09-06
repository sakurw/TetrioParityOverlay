# HOLD画像・最大7ミノ探索の段階別実装記録

## 基準

2026-09-06に `git fetch origin main` を実行し、HEADとorigin/mainが
`137ff70cc3c56272ad547375afb75c472ea21086` で一致することを確認しました。
直前のPatternDB編集、TFDB 113形、画面配置を `7d1bd5d` として独立保存しています。
ユーザー所有の未追跡 `tetrio-parity-tspin-db/` は作業・commit対象外です。

基準のrestore・Releaseビルドは成功（警告0、エラー0）。全10実行ファイルが成功しました。
PASS行数はCore 50、ParityTracking 15、Capture 3、Input 4、Vision 12、
Tetrio 10、Tracking 57、Search 267、Realtime 6、Desktop 20です。
既存runnerには複数scenarioをまとめるPASS行があるため、これはscenario総数ではありません。
CSV全件の追加検証は直前のTFDB作業で268項目成功済みです。

## 段階と完了条件

各段階でReleaseビルド、関連テスト、診断、回帰を確認し、個別commitします。
「未着手」は未実装の完了扱いではなく、後続作業の追跡です。

| Phase | 対象 | 状態 |
|---|---|---|
| 1 | characterization・診断・比較基準 | 完了：全10実行ファイル成功 |
| 2 | WPF非依存のlive controllerとlifecycle/observation抽出 | 完了：Desktop 21 / Realtime 6 / Tracking 59 |
| 3 | piece-flow正本統合、盤面追跡とcommit gateの責務分離 | 完了：全10実行ファイル成功 |
| 4 | HOLDモデル・ROI・recognizer・host | 完了：全10実行ファイル成功 |
| 5 | HOLD transaction、epoch、event-time replay | 完了：全10実行ファイル成功 |
| 6 | 即時T監査、2ミノ完全探索 | 完了：全10実行ファイル成功 |
| 7 | 回転alternative、安全枝切り | 完了：全10実行ファイル成功 |
| 8 | 有限scopeのproduction Pattern DB | 完了：全10実行ファイル成功 |
| 9 | ordered prefix × kernel | 完了：全10実行ファイル成功 |
| 10 | multi-heuristic queue、Beam-Stack | 完了：全10実行ファイル成功 |
| 11 | DAG/transposition/frontier reroot・NEXT5境界 | 完了：全10実行ファイル成功 |
| 12 | UI・診断・全テスト・benchmark・最終文書 | 完了：全10実行ファイル成功、全benchmark方式成功 |

Phase 1のcharacterizationは、現行の「HOLDキーだけでCURRENT/HOLDを変更する」
不具合を明示的に固定しています。これは最終acceptanceではありません。
Phase 5で同じscenarioを「入力のみでは保留、画像等で受理」という期待へ移行します。
診断カウンタ自体は状態判断を行いません。

Phase 1の全検証は `scripts/Verify-Hold7Phase.ps1 -Phase phase1` で実施しました。
TrackingのPASS行数は59、他は基準と同じです。ビルドは警告・エラー0件です。
既存anytime corpusをReviewBalanced、3サンプル、1ウォームアップ、
100/500/1000/2000msの継続計算budgetで測定し、
`artifacts/benchmarks/hold7-baseline-anytime.json` に保存しました。
人工待機は入れていません。比較対象は後続でも同じcorpus/profile/設定とします。

## 既存の責務集中（変更前）

- MainWindow.xaml.cs: 2,131行。viewと入力・capture・盤面commit・piece-flow・検索組立てが混在。
- TemporalBoardTracker.cs: 4,793行。raw history・正規化・queue境界・配置復元・再同期を集約。
- AuthoritativeBoardCommitGate.cs: 1,242行。models・visual lineage・buffer・spin evidence・配置復元を集約。
- AuthoritativeBoardCommitGateTests.cs: 2,081行。32scenarioとfixtureが同居。

ファイル分割だけで責務分離を完了扱いにせず、後続段階で独立型へ実処理を移します。

## Phase 2

`Desktop/Live` のcontrollerが認識・入力の起動を調停し、
`LiveSessionLifecycle` が両taskの終了待機・キャンセル・resource破棄を所有します。
`LiveObservationCoordinator` は認識スレッドでのNEXT中断と、dispatch前後の
host/session/source-timeチェックを行います。`LiveDecisionSearchBridge` は
既存のrequest組立てと厳密なlock境界変換を所有します。
これらはWPF ControlやDispatcherを参照せず、immutableな通知とAction portで接続します。
MainWindowには受理済み観測の反映を残し、piece-flow/commit/recoveryの判断はPhase 3で移します。

即時停止・入力異常終了のいずれでも両consumerの終了後にresourceを一度だけ破棄すること、
キュー済みcallbackがsession変更を越えないこと、UIを止めてもNEXTが検索を中断することを検証しました。
`hold7-phase2-*.log` にbuild（警告・エラー0）と上記3runnerの成功を保存しています。

## Phase 3

`CausalPieceFlowHistory` は唯一の `PieceFlowReconciler` を持つ薄いfacadeです。
event buffer、仮説の遷移、全仮説で一致する値の投影を別責務へ分けました。
`DeterministicBoardTracker` のpose/lock予測は正本の確定値で更新し、
正本がunknownならCURRENT/HOLD/NEXTを予測値から補完しません。
検索requestとピース表示の両経路でfallbackを廃止しました。

MainWindowから盤面commit/input/NEXTの判断を `LiveBoardObservationCoordinator`、
reset/calibration/history recoveryを `LiveRecoveryCoordinator`、
状態投影を `LiveAnalysisStateReducer`、検索調停を `LiveDecisionSearchBridge` へ移しました。
共有状態はapplication所有の `LiveAnalysisRuntime` だけに置き、viewへimmutableな
`LiveViewState` を通知します。新サービスがWPFへ依存しないことを回帰検証します。

Temporal追跡はraw evidence、queue境界、正規化、配置復元、recoveryを独立型へ分離し、
commit gateもmodel・spin/placement証拠・visual lineage・観測bufferを分離しています。
既存75個のTemporalシナリオと32個のcommit gateシナリオは機能別fixtureへ移し、
削除や期待値の緩和はしていません。旧HOLD即時適用のcharacterization変更はPhase 5です。

`scripts/Verify-Hold7Phase.ps1 -Phase phase3` の全10runnerが成功しました。
Trackingは61 PASS行、Desktopは21、他はPhase 1と同数です。
最終ビルドは警告0・エラー0。追加2ファイルのimport不足はこの検証中に修正しました。
詳細な責務対応は [board refactor](HOLD7_BOARD_REFACTOR.md) を参照してください。

## Phase 4

EngineにHOLD内容だけのimmutable observation/portを追加し、
同じframeをNEXT→HOLD→BOARDへ渡すoptionalなhost接続を実装しました。
NEXT/HOLDにはcapture区間とlayout revisionを保持し、HOLDは既存共有layoutだけを参照します。
board-only/manual NEXTなしではROIを推測しません。
Desktopはrecognizerの組立て、観測context確認と状態変化の診断通知のみを行います。

HOLD専用のskin派生・明度正規化・2フレームchallenger・Emptyの肯定的証拠を導入しました。
最初のdim-Z fixtureはdark prototype間の距離低下で不受理となったため、
HOLDサンプルとprototype双方の明度を正規化し、既存NEXT/盤面の閾値は維持しました。
7種類×4輝度=28fixtureと、誤Empty/色付きUI/animation/foreign context等を検証しています。
詳細は [HOLD画像とピース履歴](HOLD_VISION_AND_PIECE_FLOW.md) に記録しています。

`scripts/Verify-Hold7Phase.ps1 -Phase phase4` で全10runner成功、build警告0・エラー0。
Realtime 7、Tetrio 11、Tracking 61、Desktop 21 PASS行で、その他はPhase 3と同数です。
HOLDテスト内のROI中央値は約1.13ms、追加layout探索0回でした。
この単発のsynthetic fixture値はpaired pipeline benchmarkの代用ではありません。
平均/P95/P99・allocation・60Hz drop等の最終比較はPhase 12で測定します。

## Phase 5

HOLDはignored/empty-store/occupied-swapの取引仮説となり、入力だけでは公開状態を進めません。
物理press IDとDown/Up/repeatを記録し、NEXT・HOLD・authoritative lock・初期画像を
一つのsource-time journalへ統合しました。captureが入力に重なる場合の前後判定も
共通のordering policyで扱います。384件上限のcheckpoint replay、共通prefix投影、
仮説collapse時の情報欠落診断を維持し、任意の一仮説へ絞りません。

接続・scene・Retry・layout/player・履歴欠落にepochを導入しました。
HOLDの内容と使用可否を分離し、途中接続の最初の画像から使用可を推測しません。
confirmed lockと同じsession/revision/timeの実HoldActionだけをrerootへ渡します。
UIのHOLD待機・CURRENT未確定表示、検索の不確実性guard、refresh時の再投入抑制を接続しました。
既存Desktop recoveryの約300行fixtureは機能別ファイルへ抽出し、入力だけの予測を
正本の証拠とはしない期待へ移行しました。calibration fixtureの新epochフィールドの
保存/復元漏れは統合検証で見つけ、修正しています。

H1 1–16、capture tie/overlap、自然lock＋遅延authority、collapse、preserve後のNEXT照合、
5境界×Empty/Pieceの10反例を追加しました。既存700 turn×8 refreshの遅延callback回帰も成功。
`Verify-Hold7Phase.ps1 -Phase phase5` 最終runは全10runner成功、build警告0・エラー0です。
PASS行数はCapture 3、Core 50、Desktop 22、Input 4、ParityTracking 15、Realtime 7、
Search 267、Tetrio 12、Tracking 83、Vision 12です。

初回全体runでは既存Realtime burstのchange-to-publicationが101.23msとなり、
100ms基準を1.23ms超えました。capture-start offset 50.37ms、capture-to-publication
50.87msで、このfixtureでは新HOLD recognizerやcanonical flowを実行していません。
Phase 4にも93.95msの例があり、今回の追加処理が原因だと断定できません。
失敗は `hold7-phase5-Realtime-firstattempt.log` に保持しました。
同じ閾値・コードの単独再検証は最大97.39ms、最終全体runは最大82.44msで成功。
閾値の緩和、人工待機、失敗ログの削除は行っていません。
この遅延変動と余裕の小ささは最終paired benchmarkへ引き継ぎます。

## Phase 6

即時Tの3供給元を共有BFSで調べ、供給元・消去段数別の到達/回転/spin/clear/parity/
retained/displayedカウンタを詳細表示と構造化ログへ接続しました。
ゼロ消去spinをclear段階で分離し、非対応ルールは未探索を完全扱いにしません。
既知Tの別HOLD分岐に未知NEXTがある場合の誤ったComplete判定も修正しました。

`TwoPieceExactLayer`が全合法準備ロック→全合法終端Tを直接列挙します。
構造goal・relevance・固定well・beamから独立し、cursorと共有cacheをsessionへ統合しました。
N3以降の探索を飢餓させず、状態・順序・候補・メモリの計上も含めます。
one-shot全objectiveにも統合し、集約器の注入だけではN2を旧strict scopeへ戻しません。

初回統合テストはN2が0候補となる問題を検出しました。T専用のCore simulatorに準備O/L等を
渡したことが原因で、既存ordered verifierと同じ準備盤面合成＋満行拒否へ修正しています。
独立oracleはCore盤面を合成して全行を別に検査し、終端の全rotation証拠・消去・parityまで比較します。
旧strictの全候補が新N2の部分集合であることも維持します。

従来のN2 strict/parking差分は全合法化により同一集合になるため、N3の実O/Z/T反例へ移しました。
構造cursor lifecycleもN3で継続検証します。単に古いテストを削除して通す変更ではありません。
同じ1,500-state要求で5件を表示できてもN2未完了になる実例を追加し、Provisionalを確認しました。
各試行ログは`artifacts/benchmarks/hold7-phase6-*`です。
`Verify-Hold7Phase.ps1 -Phase phase6`は全10runner成功、Release build警告0・エラー0でした。
Searchは326 PASS行（N2専用43条件、即時診断、全objectiveと集約器注入の回帰を含む）、
Capture 3、Core 50、Desktop 22、Input 4、ParityTracking 15、Realtime 7、
Tetrio 12、Tracking 83、Vision 12です。候補通知中の取消でも15種の確定カウンタを
増やさず、再開後は無中断実行と全カウンタ・全候補集合が一致します。

## Phase 7

`FinalRotationAlternativeSet`はCoreのkick順と既存`NormalizedRotationWitness`を使い、
各終端Tの逆回転入口、前後の必須空き、先行kickの遮蔽、床または支持条件を保存します。
goalとfamily完全一致keyへ統合し、DFS・resumable DFS・MITMの各frontierに生存bitsetを保持します。
将来の配置が先行kickを塞ぐ場合や支持を追加する場合は残し、必須空きの衝突など
追加セルで回復しない失敗だけで全滅判定します。parking追加前の構造leafでも同じ規則です。

既存の行寄与signature DPに完全board/mask/multiset cacheを追加しました。
512件FIFOでExact/ProvenImpossibleだけを保存し、予算未完了は不可能と扱いません。
MRVを維持し、物理piece occurrence別容量の過大近似max-flow、支持順subset DP、
正確なNEXT/HOLD遷移を共有するpiece-flow subset DPを接続しました。
途中setup Tが先に発火できるplanは、残り全planの不可能性で除外しません。
予定外の中間満行は拒否しますが、9セル行・高い地形・hole・難しいkickではhard pruneしません。

証明と適用範囲は[安全枝切り](TSPIN_SEARCH_PRUNING_PROOFS.md)に記録しています。
診断は回転全滅、被覆不能、signature cache/不能、支持/flow、未完了、中間clear、
冗長性を分離し、構造cursor・ordered verifier・session/layerへ集約します。
再開可能cursorのStep内は有限の原子的処理として外側で取消を確認し、
取消でenteredだけが残って未探索枝を失う状態を作りません。

追加テストはcapacity 8,192例、支持1,024例、flow 3,024例の独立列挙と11専用条件、
全21盤面のCore BFS回転edge包含、未来kick/支持・単調衝突・全滅・cache条件です。
全滅は旧DFS、単独/共有DFS、単独/共有MITMで検査します。N1/N2の全経路oracle比較も維持します。
回帰で見つかった旧合成fixtureの重なりと空中parkingは、固定NEXT順・hole付きparkingという
目的を保って非重複かつ支持ありの配置へ修正しました。別注入verifierは元の契約を保ちます。
旧40結果で打切りになる盤面は、証明可能な枝を早期に除外して同scopeを完了するため、
SAME候補の保持とwork上限に加え、全layer完了を検査する期待へ変更しました。

各試行の記録は`artifacts/benchmarks/hold7-phase7-*`に保存します。
`Verify-Hold7Phase.ps1 -Phase phase7`は最終差分でも全10runner成功、Release build警告0・エラー0でした。
Search 363 PASS行、Capture 3、Core 50、Desktop 22、Input 4、ParityTracking 15、
Realtime 7、Tetrio 12、Tracking 83、Vision 12です。差分整形検査も成功しました。

## Phase 8

既存template/schema/normalizer/codecを使う有限構築compilerとCLIを追加しました。
Strict/Oneは5,040入力→1,413形、暫定Twoは別の2,320入力→1,291形です。
2..7深さ×TSD/TST×Strict/Oneの24区分を全て保持し、既存113形も標準catalog内に残します。
全設定・入力checksum・source receipt・生成版を保持し、同条件で二回生成してbinary SHAが一致しました。
scope、実測work、再生成コマンド、checksumは[production DB](PRODUCTION_PATTERN_DB.md)に記録します。

実データから7ミノTSTのkick遮蔽物を旧静的relevanceが落とす問題を検出し、
potential rotationの遮蔽・支持領域を関連性へ追加しました。最後のCore removal検証は維持します。
旧40-result盤面はこの拡大で再びNodeLimitとなり、N1/N2完了・SAME保持・上限を確認します。
custom reachabilityの分離テストはN1に限定してBFS一回の契約を保ち、深い再訪とは分離しました。
標準DB拡大に伴い16MiBのindex制限は拒否、LivePreviewのDB割当32MiBでは読込成功です。
手動merge fixtureは本番に既収録となったOneから、標準外の明示Twoへ移し、加算・重複・scopeを維持検証します。

15専用PASSを追加し、全2,704形を生成器・Search verifierとは独立にCoreで再生しました。
6,734 BFS、7,281 cache hit、4,285,849 states、推定cache peak 13,238,272 bytesで全件成功です。
入力順反転、blocked spawn、回転入口が一つだけの構造、同一設定再生成、caller mutation、
最終原子workのbudget超過、取消、culture別checksumも検査しています。

初回Realtime burstの1遷移は108.65msで100ms基準を超えました。
capture-start offset 52.42ms、capture-to-publication 56.23msです。このfixtureはHOLDもDBも実行しません。
失敗は`hold7-phase8-Realtime-firstattempt.log`へ保存し、閾値を変更せず単独再検証の最大54.59ms、
最終全体runの最大85.74msで成功しました。実画面時間変動はPhase 12で引き続き報告します。

`Verify-Hold7Phase.ps1 -Phase phase8-final`は全10runner成功、Release build警告0・エラー0です。
Search 378 PASS行、Capture 3、Core 50、Desktop 22、Input 4、ParityTracking 15、
Realtime 7、Tetrio 12、Tracking 83、Vision 12。相対リンク・fence・差分整形検査も成功しました。

## Phase 9

実Core lockを2〜3手進める`OrderedPrefixCursor`と、残りtemplateへの
`OrderedPrefixKernelSearch`を独立generatorとして追加しました。
実piece-flowと異なるordered witnessを保持し、prefixがrootで不足していた支持を補います。
全深さ/clear/prefix bucketのfrontier、join、parking試行、検証済みoutboxをslice間で保持します。
結合条件と完全性の境界は[7ミノ探索](SEVEN_PIECE_TSPIN_SEARCH.md)と
[安全枝切り](TSPIN_SEARCH_PRUNING_PROOFS.md)へ追記しました。
既定OFFを維持し、DBレーンとの同時使用では同じindexを一度だけ保持・計上します。

16専用PASSを追加しました。小さなsuffixのみのDBを用い、旧DB lookupは7ミノ0件、
prefix結合は7ミノTSD 9経路・TST 1経路です。独立Core oracleで全手、HOLD、全回転証拠、
消去後盤面、パリティを再生しました。3-prefix、実支持・残りNEXT順、prefix parking、
unknown、blocked spawn、positive FIFO eviction、途中BFS取消、1-step/batch一致も検査しています。
実`PieceFlowAnalyzer`の17計画＋標準の補助上限でも9経路を14,067 work statesで検証し、
有限補助scopeを完了しました。これは小さなsuffix DBの結果で、標準全DBの速度保証ではありません。

最初の全体runは全10runner成功（Search 393）。追加した実flowテスト込みの次のrunは
Search 394成功後、既存Tetrioの「2回Hard Dropを1フレームで復元」で一度失敗しました。
当該production経路は今回未変更で、共有35ms wall-clock recovery上限がありますが、
失敗時elapsedを記録していないため時間上限が直接原因だったと断定はしません。
失敗は`hold7-phase9-Tetrio-failedattempt.log`へ保持し、同じコード・閾値の単独再検証と
最終全体runで成功しました。この時間依存fixtureの変動はPhase 12へ引き継ぎます。

`Verify-Hold7Phase.ps1 -Phase phase9-verified`は全10runner成功、Release build警告0・エラー0です。
Search 394 PASS行、Capture 3、Core 50、Desktop 22、Input 4、ParityTracking 15、
Realtime 7、Tetrio 12、Tracking 83、Vision 12。相対リンク・fence・差分整形検査も成功しました。

## Phase 10

9 queueを同じexact bucketの選択viewとして追加しました。初回全深さ巡回、clear別5:3:1、
各clear内のAnchor半数以上を確保し、hintは順序だけに使います。
欠損hintはunknown、PatternMatchは有効時に同じDB indexを共有します。
portfolioも独立reservoirを持ち、予約quantum残量・未検証候補のorigin queueをslice越しに保持します。
SessionMetricsの`GoalQueues`と`PortfolioQueues`にstates/results/ordered/verified/新経路/新初手を分けて記録します。
旧936行のportfolioは調停573行、identity303行、sampling73行、state55行の独立責務へ整理し、
単なるpartial class分割にはしていません。新しいproduction fileは全て700行未満です。

`OrderedBeamStackCursor`と`BeamStackCandidateWork`を独立第6generatorへ追加しました。
深さ4〜7×clear×初手×終端orientation×pivot bandで分け、各layerのwidth外を保持して戻ります。
共有Core BFS、正確なflow、有限Strict envelope、安全な不足/空き/回転/満行条件だけを使い、
候補は元rootのOrderedConstructionVerifierと実消去後parityを通します。
全てprovisionalで、幅4・250,000 work states・16MiB frontierを既定補助上限とし、既定OFFを維持します。

追加16 PASSは9 queueの独立比較、9,000選択の厳密5:3:1、実DB hint、HOLD証明、
pending flush帰属、1-state/batchの全queue counter一致、資源上限・取消を検査します。
Beam-Stackは4/5/6/7ミノTSDと7ミノTSTを発見し、独立Core oracleで再生しました。
5ミノfixtureでは幅1と幅4を最後まで走らせ、全検証済み経路集合が一致します。
幅落ち後の復帰、BFS途中取消、cache eviction後のlive payload計上も確認しました。
固定goal付き初回候補までのworkはTSD7 873,667、TST7 1,842,363で、標準上限内の結果ではありません。
goal列挙を含めた本番速度の比較はPhase 12へ分離します。

初回のBeam追加テスト2件は、後戻りが発生しない4ミノfixture選定と
cache constructorの`0`（entry数）/`0L`（byte数）取り違えが原因でした。
後戻りを実際に必要とする5ミノfixture・正しいbyte overloadへ修正し、検査条件は維持しました。
`Verify-Hold7Phase.ps1 -Phase phase10`は全10runner成功、Release build警告0・エラー0です。
Search 410 PASS行、Capture 3、Core 50、Desktop 22、Input 4、ParityTracking 15、
Realtime 7、Tetrio 12、Tracking 83、Vision 12。相対リンク・fence・差分整形検査も成功しました。

## Phase 11

既存verified trieは717行から244行へ縮小し、境界・flow処理を`ExactLockBoundaryMatcher`と独立modelsへ分離して、
完全一致のboard/flow/rules/scopeを正規化するDAGへ整理しました。共有prefixと別順序からのtransposition、
同種HOLD履歴、重複path、terminal suffix参照を別々に計測し、ordered witnessは保持します。
authoritativeな1ロック・HOLD・全NEXT共通prefixの厳密一致が再利用の必要条件です。

未完了でもCore到達確認済みのprefixを、bounded `PositiveFrontierDag`へ保存する経路を追加しました。
既定256 witness、FIFO退避はpositive evidenceを忘れるだけで、negative memoや探索済み範囲を引き継ぎません。
新rootへ残りprefixを取り込んだbeamは最終Ordered/SRS/消去/関連性/parityを再検証します。
再利用prefix数・省けたprefix lock数・再検証数・重複も含む証明数と、新規経路数を区別します。
既証明suffixに対して旧fixed-wellの発見制限を再適用しないよう修正し、新rootで証明できないaxisはnullにします。

実環境のCURRENT＋NEXT5＋既知HOLDから7手目のTを使う境界も監査しました。
一般`PieceFlowState`に未知CURRENTを作らず、最後のsetupの直後だけに
`UnknownFreshSpawnThenKnownHeldT`という終端前提を付けます。実際の終端直前盤面で全7種のCore spawnが
空いている場合だけHOLDのTへ交換し、通常の厳密終端検証を続けます。全探索のunknown suffixはIncompleteのままです。
この前提をexact/beam/parking/kernel/DAG/reroot/identityへ伝え、新NEXTでCURRENTが判明した場合だけ通常planへ置換します。
未知CURRENTになる境界は正規化DAGへ保存せず、その1手前までのknown stateだけを再利用します。

追加25 PASSは正負のlineage・rule/flow mismatch・異なるordered/HOLD witness・FIFO0/1・取り込み取消と1-state再開、
発見制限外の既証明suffix、NEXT5の7手TSD/TSTと全7種spawn、最終setupが作るI専用spawn障害を検査します。
真にNEXT5だけのfixtureで7手TSD3経路・TST1経路を独立Coreで全再生しました。
小さなsuffix DB＋実flow＋標準補助上限では7 plans、9経路、13,967 work statesです。
旧NEXT6 fixtureにも追加された合法な末尾HOLD経路を含めると32 plans、108経路、52,542 statesであり、
以前の17 plans/9経路との増加は探索対象範囲の拡張です。標準全DBや実画面での速度保証ではありません。

途中の全Search runで.NETのAccessViolationがbeamメモリ集計中に1回発生しました。
`hold7-phase11-Search-recheck.log`に失敗を保存し、同一Releaseの隔離再検証と最終の全体2回で再現しませんでした。
原因は未特定で、例外をcatchして成功扱いにする変更やruntime設定変更はしていません。
旧独立oracleの未知NEXT拒否は、末尾の既知HOLDだけを許す独立flow判定と全7種Core spawn再生へ拡張しました。

`Verify-Hold7Phase.ps1 -Phase phase11-verified`は全10runner成功、Release build警告0・エラー0です。
Search 435 PASS行、Capture 3、Core 50、Desktop 22、Input 4、ParityTracking 15、Realtime 7、
Tetrio 12、Tracking 83、Vision 12。以下でPhase 12のUI・診断・測定・最終受入れを実施しました。

## Phase 12

探索診断を純粋な`SearchDiagnosticsPresentation`へ移し、全exact/queue/pruning/prefix/beam/DAG/reuseを
表示します。HOLDは`PieceFlowDiagnosticsPresentation`が未解決優先の最大8取引をprojectionし、
physical press、epoch/turn、証拠、stale/foreign/repeat、条件付き末尾HOLDとprovisionalを区別します。
既存Top5、overlay、mock、calibration、設定、利用制限を維持しています。

最終責務監査でMainWindowに残っていた取得/rollbackを`LiveSessionStartup`へ移しました。
controller/lifecycleとの資源所有権を一回だけ移譲し、非協力factoryの遅い返却や起動中Stopにも対応します。
さらに`LiveSessionCancellation`がCancel callback例外を保持し、Stopping/Stopped通知・before-release・
Disposeの例外でも全taskをjoinし、残り資源を解放して再起動可能な状態へ戻します。
取得4段階失敗、起動中取消、稼働後single disposal、cleanup複数失敗、公開Stop、通知失敗を追加確認しました。

最終`dotnet restore`とRelease buildは成功（警告0/エラー0）。`Verify-Hold7Phase.ps1 -Phase phase12`は
全10runner成功、Search 435、Capture 3、Core 50、Desktop 25、Input 4、ParityTracking 15、
Realtime 7、Tetrio 12、Tracking 83、Vision 12の計646 PASS行です。まとめscenarioを含むため件数とは区別します。
静的受入は260 productionファイル、追加99ファイル、Live 12型と文書9本を検査し、
新規ファイル700行未満、禁止された依存/認識/責務逆流なし、リンク/表/fence/差分整形に問題なしです。

同じ21 corpus・同じ既存EffectiveOptionsの旧/新69標本ずつを比較し、速い例と遅い例を両方記録しました。
真のNEXT5×全production catalog×5variantの30標本は全条件で7手候補を検証しました。
追加レーンは発見速度・多様性・メモリのtradeoffがあり、既定OFFを維持します。
未完了positive prefix再利用の固定goal測定は初候補中央値71.17→15.60msですが、本番全探索速度比ではありません。
既存9benchmark方式、既存5fixtureも全てexit 0でした。

旧persistent exact benchmarkは拡張N2の112経路に対してUI保持64件のguardで停止しました。
既存の全経路oracle試験と同じverified DAG全体へ検算対象を移し、ledger一致・保持集合包含を必須としました。
修正版42標本/全304経路と他5recordを合わせ、971の異なるscenario/gameplay・4,082配置を独立Coreで再生し、
不正候補0、負例control3件拒否でした。旧失敗logも保持しています。

HOLDは15ケース/5,760 ROI呼出しで平均0.1723ms、P95 0.2052ms、P99 0.2616ms、追加scan0です。
実host36run/4,320 frameは全処理/全解放、実drop0。うち2,160 frameの60Hz sourceは59.899〜60.073Hzでした。
source期限の丸めを修正した再測定と、NEXT/HOLD/BOARD直接公開遅延を追加した最終測定を区別して残しました。
FrameProcessed上界と直接公開時刻、少数BOARD公開と全処理frame、process allocationと認識単体を混同しません。
実GDI/WPF画面でのlive受入ではなく、実skin PNGと既存recognizer/hostによる合成画面測定です。

Pattern DBを本番/Two各2回生成し、全て配布版SHAと一致しました。
詳細な12項目の最終報告、全比較値、DB scope/hash、既知の制約、意図的な非実装範囲は
[HOLD7最終受入報告](HOLD7_FINAL_ACCEPTANCE.md)へ集約しました。Phase 12は本節と同じcommitです。
