# HOLD画像とピース履歴

## 認識対象と保証の境界

新しい画像認識対象はHOLD欄だけです。既存の確定盤面・NEXT 5枠の認識を維持し、
CURRENT、操作中ミノ、ghostの画像認識は追加しません。Desktopは画素を分類しません。
HOLDの使用可否は画像の明暗から分かる事実ではなく、確定取引とロックの履歴で管理します。

`Engine.Models.HoldObservation` は `Unknown / Empty / Piece` のいずれかです。
`Piece` のときだけI/J/L/O/S/T/Zを持てます。その他はnullで、confidence、
source capture start/completion、skin profile、session、layout revisionを保持します。
レコードの内容は生成後に変更できません。

## ROIと色・形状分類

`TetrioLayoutLocator` が選択した盤面と実測NEXT列からのみ、optionalなHOLD ROIを導出します。
NEXT先頭のXを盤面中心で反転し、同じ大きさの枠を使用します。
現在のY補正は0セルです。これは対応レイアウトの幾何仮定であり、
任意のカスタムHUDや全TETR.IO配置を実画面で検証した主張ではありません。
frame境界、盤面/NEXTとの非重複、セル比、NEXT列の相対位置を確認します。
board-only、NEXT未検出のmanual calibration、範囲外の鏡像はfail closedです。

`TetrioHoldRecognizer` は既存 `TetrioVisionSessionState` のlayoutを消費し、
全画面locatorを持ちません。有彩色判定は最大16×12、無彩色の形状判定は同じROI内の最大64×48サンプルです。
HOLD専用のprofileは元skinのprototypeからsRGB倍率
1.0 / 0.85 / 0.70 / 0.55 / 0.40 / 0.30のdimmed variantを派生させます。
HOLD内の有彩色サンプルと派生prototypeの双方でsRGB最大channelを192へ正規化し、
暗くなっただけで色差が縮み、別種類へ尤度が流れる問題を抑えます。
中性・暗色背景は正規化の前に拒否します。
元profileとNEXT/盤面の閾値は変更しません。

種類の判断は複数prototypeとのOKLab色差、十分な色証拠、score marginと
HOLD内の幾何条件を合わせます。輝度は背景・遷移の拒否にも使いますが、
`HoldAvailable` を生成することはありません。
色占有率10〜46%、winning-colorの面積・セル比・周辺余白、太い実色面の支持を検証し、
単色panelや文字strokeを除外します。位置の移動も2フレームの安定条件に含めます。

使用済みHOLDで色が消えた場合は`HoldSilhouetteClassifier`が形状を判定します。
ROI外周の背景輝度を基準に無彩色の前景を取り、共有Coreの7種spawn形状と照合します。
実測cell size、縦横比、4セルの内側の充填、空くセル、ROI余白を確認し、一つの形状だけが
成立した場合に`Piece`を返します。別のSRSやCURRENT認識を実装するものではありません。
灰色T/J/L/S/Zの向きはpreviewのspawn向きで比較します。

形状のある無彩色ROIは、色がないことを理由に`Empty`へ落としません。
低コントラスト、欠けた3セル、文字、クリップ、複数形状一致は判定不能です。
形状確定にも連続2フレームと同じframeの既存NEXTの可視証拠を要求します。
真に空のHOLDは従来の背景・NEXT・安定条件で`Empty`になります。
HOLD内容がEmptyかPieceかと、このturnで再使用できるかは別の状態であり、
使用可否は確定取引・lock境界から更新します。

7種×4灰色輝度、7種×5cell size（8/12/16/20/28px）、Empty→灰色T→有彩色T→Empty、
低コントラスト・欠損形状・不可視NEXTの回帰試験を追加しています。
合成画像による検証であり、任意skinや実画面の全描画を検証した保証ではありません。

## 時系列の受理

通常pieceもEmptyも、新しい異なるsource timestampの連続2フレームが必要です。
種類・色分布が変化したchallengerやanimationは、その場で確定値を上書きしません。
Emptyは「色が見つからない」だけでなく、十分なopaque samples、安定した暗い低彩度背景、
低いミノ色証拠、同じframeの既存NEXT先頭ROIの有効性を要求します。
メニュー暗転やフェードが空HOLDの証拠にならないようにします。

安定状態も既定50ms間隔でrefresh可能ですが、待機timerは追加しません。
届いたframeのsource時刻に応じて公開を選ぶだけです。
session/layout/sampling geometry変更でchallengerを捨て、旧・重複frameでは進めません。
認識の前後とDesktop dispatchの前後でcontextを検証します。

## ホストと正本

同じ `CapturedFrame` をNEXT → HOLD → BOARDの順に処理し、各観測を後段待ちの前に公開します。
HOLDがnullでもBOARDは実行します。各await後にキャンセルを再確認し、
異なる既知session/layoutやHOLDのsource timestamp矛盾は公開しません。
`AnalysisReducer` はHOLDイベントを伝達するだけで、HOLD状態機械を持ちません。

CURRENT/HOLD/NEXTの公開正本は `CausalPieceFlowHistory` 配下の一つの
`PieceFlowReconciler` です。表示・検索は予測trackerへfallbackしません。
入力意図は `PendingHoldTransaction` として、この正本の中で画像・NEXT・確定ロックと照合します。
`DeterministicBoardTracker` のHOLD/Hard Drop予測は公開正本ではありません。
キーだけでafter-CURRENTやafter-HOLDが確定することはありません。

## Game epoch

接続、ゲーム画面の再出現、Retry、layout/player変更、履歴欠落を明示的な境界として扱います。
phaseは `OutsideGame / AwaitingInitialVisualState / Playing / Recovering` です。
実アプリのRetry入力はHOLDが空である証拠ではなく、直後はHOLD・CURRENTともunknownです。
Retryが作る仮の空盤面seedも初期画像とは扱いません。
初回接続・layout切替の最初の安定画像は、途中参加の可能性があるため
HOLD使用可否を確定しません。新ゲーム/Retry境界でも、新しいEmpty画像と
初期状態確認が揃わなければ使用可とはしません。占有HOLD画像だけでは不明のままです。
既に確定したロック・受理HOLDの使用可否は初期確認で上書きしません。

画面の継続性は、既存のNEXT分類とlayout locatorの成否から得ます。
新しい画素分類器や別の全画面scanは追加しません。24枚の異なる連続frameで
既存のgameplay layoutを確認できなくなった場合、追跡対象外として古いepochを閉じます。
これはゲーム内部のメニュー状態を識別した保証ではなく、保守的な追跡境界です。
board-only layoutの有効性もpresence証拠に含みます。
NEXT再出現時にvision sessionを更新し、その境界frameを破棄して次の新しいcaptureを待ちます。
固定delayやタイマーによるsleepはありません。

境界を越えて未解決HOLD取引・入力による予測・turn/action系譜は持ち越しません。
同じsession/layoutのboard-only履歴欠落では、独立に確定したCURRENT/HOLD/NEXTだけを
`PreserveConfirmedFacts` で保持できますが、HOLD使用可否とturn境界は再確認が必要です。
Retry、layout/player変更、追跡対象外への移行は、保持policyを指定しても全resetです。
押下中フラグだけはrepeat防止に継続可能です。新しいPhysicalPressIdは、欠けたKeyUpや
binding交換後でも別の物理押下として識別します。

## HOLD transactionと証拠

取引はintent/physical press ID、input timestamp、epoch/turn、before snapshot、
許される遷移集合、status、解決証拠、更新時刻を持つimmutableな診断値です。
空HOLD受理、既知HOLD交換、ゲーム側の無視を別仮説として保持し、
画像・NEXT・authoritative lockと矛盾した解釈を除外します。
初期spawn未確認の入力はpre-spawn取引です。IRS受理を証明できれば適用し、
無視を証明できればrejectし、どちらも証明できなければ保留します。

HOLD画像が変わらなくても、同種ミノ交換や画像反映前の合法な仮説があります。
単一のunchanged refreshだけで「無視された」と断定しません。
最初の安定画像がHOLD後ならHeldだけ分かってCURRENTがunknownのことがあります。
1ロック内で受理済みHOLDをもう一度適用しません。OS repeatと同じpressの再Downは
追加取引を作らず、次のHOLD使用可否は確定したロックから更新します。

## Event-time replayと公開

順序は `PieceFlowEventOrdering` に一元化し、callback到着順ではなくsource時刻を使います。
同時刻はHOLD画像 → NEXT画像 → authoritative lock → 初期画像確認 → inputです。
capture startがinputより厳密に後でなければ、そのinputが反映された画像とはしません。
逆にbefore画像として使うにはcapture completion（未指定ならstart）がinputより前である必要があります。
inputと重なるcaptureを都合のよい前後証拠にはしません。

journalは384イベントを超えるとcheckpointを作り、原則256件へ縮小します。
同一timestampの組を分断せず、checkpointより古い証拠を拒否します。
保持区間内の遅延callbackは再生し、通常の順序どおりのrefreshは1遷移だけを適用します。
確定値は全生存仮説で一致する値だけ、NEXTは共通prefixだけです。
仮説数の上限到達時も任意の1仮説を選びません。情報欠落を診断し、不一致をunknownにします。

検索は未解決HOLD、未確定の使用可否、CURRENT unknown、未確認lock/NEXT、
新epoch再取得中には待機します。UIもHOLD使用可否unknownを「使用済」とは表示しません。
安定画像のrefreshだけで検索を再投入・再描画せず、鮮度は更新します。
reroot用の実際のHoldActionは、正本のauthoritative session/revision/source timestampが
commit境界と完全一致する場合だけ渡します。同種交換などのaction ambiguityはnullのままです。

## 検索のNEXT5境界（Phase 11）

画像認識は従来どおりNEXT5枠だけです。探索のために6枠目を捏造したり、
CURRENT/ghostの画像認識やbag推測を足したりしません。検索開始時のCURRENTと
HOLD使用可否を正本で確定するgateも変更しません。

既知CURRENT＋NEXT5を6個ロックした後、次のfresh CURRENT自体は未知でも、
HOLDにTが既知で残っていれば、`PieceFlowPlan.TerminalPrerequisite`の
`UnknownFreshSpawnThenKnownHeldT`を持つ最大7手の終端候補を生成できます。
条件は「実際の最後の既知lock後にNEXT消費indexが既知列の末尾と一致し、HOLDが既知T」であり、
未知CURRENTを一般の`PieceFlowState`に作る例外ではありません。空HOLDの追加NEXT消費も数え、
初期`HoldAvailable=false`でも合法lock後には再び使用可能になる従来規則を使います。

表示前には、その候補の実終端直前盤面で全7種のCore spawnが盤内かつ空きであることを
確認します。Tだけがspawn可能でも、未知CURRENTがIなら(6,22)の衝突で始められない
場合があるためです。全7種が安全なら即HOLDで既知Tを取り出し、通常のTのSRS、
最終回転、spin、実clear、消去後盤面とparityを検証します。検索はそこで終わり、
HOLDへ戻った未知kindを使って続行しません。検索証拠を正本のCURRENT/HOLD確定値へ逆流させません。

この1終端を示しても、未知queueの他の分岐は未探索なので
`Incomplete / UnknownQueueSuffix`を維持します。初期CURRENT unknownを許可したり、
未知HOLDにTがあるとみなしたり、2個以上の不足setupを埋めたりする機能ではありません。
新しいNEXTが実際に観測されたら、その正本prefixでplanを再bindし、fresh CURRENTが
既知になった場合だけordinary planへ切り替えます。古い終端条件を落として推測を隠しません。

rerootには検証済みsuffixと未完了positive prefixの共通`ExactLockBoundaryMatcher`を使います。
実単一lock・既知hidden cells・clear/garbageなし・完全一致するflow/rules/scopeを要求し、
正本がHoldActionを確定できない同種交換は、唯一のactionが証明できなければ再利用しません。
未知CURRENTとなるendpointはDAGへ入れず、完全既知の過去prefixだけを移します。
新rootで全残り手を再検証して初手・parityを更新するため、古い推奨の表示を引き継ぐものではありません。

Phase 11時点ではSearch 435件を含む全10ランナーがexit 0、Release警告0・エラー0でした。
このcheckpoint数はPhase 12の最終受入数とは区別します。
NEXT5の実7手TSD 3経路・TST 1経路は、未知fresh CURRENTを7種それぞれへ具体化した
独立Core再生でも検証しています。限定fixtureの成立確認であり、live画面の速度保証ではありません。
Beam/prefixは既定OFF、補助探索の全深さはprovisionalです。最終性能比較・受入結果・残る制限は
[HOLD7最終報告](HOLD7_FINAL_ACCEPTANCE.md)と[benchmark文書](TSPIN_SEARCH_BENCHMARKS.md)に集約します。
共有判定は[TerminalPrerequisiteRules](../src/TetrioParity.Search/PieceFlow/TerminalPrerequisiteRules.cs)、
探索範囲は[最大7ミノ探索](SEVEN_PIECE_TSPIN_SEARCH.md)を参照してください。

## Phase 12の読み取り専用診断と起動責務

`PieceFlowDiagnosticsPresentation`は正本snapshotと累積diagnosticsを文字列へ投影するだけです。
epoch/turn、session/layout、HOLD既知性・使用可否、NEXT/HOLD/lockのsource時刻、仮説数、
authoritative revision、直前lockのHOLD actionを表示します。未知使用可否は「使用済」と解釈しません。

取引は未解決と直近の確定済みをintent IDで重複排除し、未解決優先・新しい順に最大8件表示します。
各件のphysical press、status、pre-spawn、before、expected transitions、解決証拠と更新時刻を含み、
表示を省略した件数も示します。expected候補とNEXT表示にも個別の上限を置きますが、
表示の省略で取引を解決・破棄したり、公開CURRENT/HOLDを推測したりしません。

`SearchDiagnosticsPresentation`は厳密N1/N2、goal/portfolio各queue、prefix/kernel、Beam-Stack、
verified/positive DAGとreroot後の再検証を分けて表示します。条件付き終端は「未知spawn全7種確認後の
既知HOLD T」と明示し、短いearly terminalには未使用の終端条件を付けません。
候補の厳密性と探索全体のcoverage / Provisionalは別の表示です。

`LiveSessionStartup`へ起動資源の部分取得とrollbackを分離しました。capture/input/decisionの取得途中で
失敗・取消したら取得済み資源を逆順に片付け、cleanup失敗があっても他の解放を続けます。
runを引き渡した後のjoin/disposeは既存`LiveSessionLifecycle`だけが所有し、startupはapplication stateの
終了反映を担当します。MainWindowはfactory・設定・dispatch・表示の接続を担い、HOLD正本や資源解放を
独自に再実装しません。

## 計測・検証

使用済み灰色HOLDと無制限レビューの追加検証は[追加修正報告](HOLD_GRAYSCALE_AND_UNLIMITED_REVIEW.md)を参照してください。

HOLD ROI処理は呼出し数、公開数、Empty用NEXT確認数、処理時間を計測します。
ホストもNEXT/HOLD/BOARDの呼出し数・Stopwatch ticks・context拒否数を独立集計します。
通常経路のカウンタ更新は追加record allocationを発生させません。
そのほか正本はepoch数、HOLD観測・確定lock、物理repeat抑制、replay件数、
仮説上限到達を集計します。Desktopは状態が変わったHOLDとepochだけを通常ログへ出し、
refreshごとの詳細取引ログは出しません。
最終性能比較と検証の正本は[HOLD7最終報告](HOLD7_FINAL_ACCEPTANCE.md)と
[benchmark文書](TSPIN_SEARCH_BENCHMARKS.md)です。
HOLD ROI単体と、同一画像・profile・初期layoutでのNEXT+BOARD / NEXT+HOLD+BOARDを別に測ります。
合成画像は実skinと共有Core形状を使い、通常の認識器・host・capture observerを通します。
到着負荷だけをStopwatchの絶対期限に追従させ、実frameの到着・処理・drop・解放を数えます。
hostや認識器へ待機を追加せず、timerが逃した期限を仮想frameやdropとして足しません。
cross-thread allocationはprocess全体の差分で、共有bufferの確保・再利用をHOLD固有の節約とは解釈しません。
合成fixtureの結果はGDI capture、実画面、WPF描画、探索込みのend-to-end保証ではありません。

`HoldHostTests` はモデル不変条件、同一frameの実行/公開順、独立HOLD伝達、
foreign session/layout/time、null HOLD、キャンセル、frame leaseの一回解放を検証します。
既存Realtime/ Desktopのテストは引き続き実行します。
`HoldRecognizerTests` は7種類×100/70/45/30%輝度の28fixture、
Empty/暗転/透明/灰色silhouette、単色panel/太いlabel/周辺色、animation、
layout/neighbor/session/refresh/cancellationと、HOLDによる追加layout探索0回を検証します。
