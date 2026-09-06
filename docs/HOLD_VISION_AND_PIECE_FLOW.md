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
Phase 4は画像観測の取得・伝達までで、入力意図を証拠により解決するtransactionと
game epochの変更はPhase 5で行います。画像認識だけで同期問題を完了扱いにしません。

## 計測・検証

HOLD ROI処理は呼出し数、公開数、Empty用NEXT確認数、処理時間を計測します。
ホストもNEXT/HOLD/BOARDの呼出し数・Stopwatch ticks・context拒否数を独立集計します。
通常経路のカウンタ更新は追加record allocationを発生させません。
詳細な最終性能比較は [benchmark文書](TSPIN_SEARCH_BENCHMARKS.md) にまとめます。

`HoldHostTests` はモデル不変条件、同一frameの実行/公開順、独立HOLD伝達、
foreign session/layout/time、null HOLD、キャンセル、frame leaseの一回解放を検証します。
既存Realtime/ Desktopのテストは引き続き実行します。
`HoldRecognizerTests` は7種類×100/70/45/30%輝度の28fixture、
Empty/暗転/透明/灰色silhouette、単色panel/太いlabel/周辺色、animation、
layout/neighbor/session/refresh/cancellationと、HOLDによる追加layout探索0回を検証します。
