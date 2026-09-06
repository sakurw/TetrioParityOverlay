# HOLD画像とピース履歴

## 認識対象と保証の境界

新しい画像認識対象はHOLD欄だけです。既存の確定盤面・NEXT 5枠の認識を維持し、
CURRENT、操作中ミノ、ghostの画像認識は追加しません。Desktopは画素を分類しません。
HOLDの使用可否は画像の明暗から分かる事実ではなく、確定取引とロックの履歴で管理します。

`Engine.Models.HoldObservation` は `Unknown / Empty / Piece` のいずれかです。
`Piece` のときだけI/J/L/O/S/T/Zを持てます。その他はnullで、confidence、
source capture start/completion、skin profile、session、layout revisionを保持します。
レコードの内容は生成後に変更できません。

## ROIと色分類

`TetrioLayoutLocator` が選択した盤面と実測NEXT列からのみ、optionalなHOLD ROIを導出します。
NEXT先頭のXを盤面中心で反転し、同じ大きさの枠を使用します。
現在のY補正は0セルです。これは対応レイアウトの幾何仮定であり、
任意のカスタムHUDや全TETR.IO配置を実画面で検証した主張ではありません。
frame境界、盤面/NEXTとの非重複、セル比、NEXT列の相対位置を確認します。
board-only、NEXT未検出のmanual calibration、範囲外の鏡像はfail closedです。

`TetrioHoldRecognizer` は既存 `TetrioVisionSessionState` のlayoutを消費し、
全画面locatorを持ちません。サンプル数は最大16×12です。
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

## 計測・検証

HOLD ROI処理は呼出し数、公開数、Empty用NEXT確認数、処理時間を計測します。
ホストもNEXT/HOLD/BOARDの呼出し数・Stopwatch ticks・context拒否数を独立集計します。
通常経路のカウンタ更新は追加record allocationを発生させません。
そのほか正本はepoch数、HOLD観測・確定lock、物理repeat抑制、replay件数、
仮説上限到達を集計します。Desktopは状態が変わったHOLDとepochだけを通常ログへ出し、
refreshごとの詳細取引ログは出しません。
詳細な最終性能比較は [benchmark文書](TSPIN_SEARCH_BENCHMARKS.md) にまとめます。

`HoldHostTests` はモデル不変条件、同一frameの実行/公開順、独立HOLD伝達、
foreign session/layout/time、null HOLD、キャンセル、frame leaseの一回解放を検証します。
既存Realtime/ Desktopのテストは引き続き実行します。
`HoldRecognizerTests` は7種類×100/70/45/30%輝度の28fixture、
Empty/暗転/透明/灰色silhouette、単色panel/太いlabel/周辺色、animation、
layout/neighbor/session/refresh/cancellationと、HOLDによる追加layout探索0回を検証します。
