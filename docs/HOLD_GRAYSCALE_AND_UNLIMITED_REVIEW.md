# 使用済みHOLDの形状認識と無制限レビュー探索

2026-09-06、`28f43cf` 後の追加修正です。過去のPhase 12報告は当時の記録として保持します。

## 修正内容

従来は有彩色を中心にHOLDを判定し、使用済みの灰色ミノを識別できませんでした。
色で確定できない場合に、HOLD ROI内の最大64×48サンプルから共有Coreの7種spawn形状を
照合する経路を追加しました。初回未使用の空欄は `Empty`、灰色の4セル形状は `Piece`、
低コントラスト・欠損・文字・判定の競合は不明とします。色がないだけでは空欄にしません。
連続2フレームの安定性、同一frameのNEXT可視性、session/layout/source時刻の検証を維持します。

「何が入っているか」と「現在のturnでHOLDを使えるか」は別です。灰色から直接使用可否を
確定せず、既存の取引・lock境界による正本を使います。途中接続などで証拠が足りない状態を
使用済みと断定しません。詳細は[HOLD仕様](HOLD_VISION_AND_PIECE_FLOW.md)を参照してください。

探索設定の「プロファイル」から `ReviewUnlimited` を選択できます。累積CPU時間、探索状態数、
順序検証数による終了を無効にします。100msは全体の終了期限ではなく、再開可能なsliceの
時間量です。キャンセル、context変更、探索完了、推定常駐メモリ256 MiBの保護上限は残ります。
cache上限32 MiB、duty 75%、探索範囲と任意機能の既定OFFも維持します。
無制限とは全盤面の完全探索保証や無制限メモリを意味しません。
有限プロファイルの従来動作は変更していません。[探索仕様](SEVEN_PIECE_TSPIN_SEARCH.md)も参照してください。

## 検証結果

- Release build: 警告0、エラー0。
- 全10テストランナー: exit 0、合計648 PASS（Search 436、Tetrio 13を含む）。
- 灰色7種×4輝度、7種×5セル寸法、Empty→灰色T→有彩色T→Empty、欠損・低コントラスト・不可視NEXTを検証。
- 無制限policyで極小のCPU/state/ordered累積上限を超えて探索完了すること、有限policyの終了、メモリ上限、キャンセル、coordinatorのslice保持を検証。
- 構造検証: production source 261、新規production file 100、live type 12。既存9文書の相対リンク105、表43、fence整合PASS。
- `git diff --check`: PASS。

実skinから構成した合成画像ベンチマークは3 samples、1 warmupです。ROIは22シナリオ、
66 batches、8,448 calls。灰色7種は各384 calls、p95は0.1786～0.2706ms、
最大値は0.5022ms、HOLDによる追加layout探索は0でした。
hostは4シナリオ×paced/unpaced×HOLD off/onの48 runs、5,760 framesを生成・処理・解放し、
実drop 0、NEXT公開804、HOLD公開403、BOARD公開48、CURRENT認識呼出し0でした。
これはROI・認識hostの測定であり、GDI capture、WPF描画、探索込みの実画面速度保証ではありません。

証跡は `artifacts/benchmarks/hold-gray-vision.json`、`hold-gray-unlimited-build.log`、
`review-unlimited-quota-final.log`、`hold7-hold-gray-unlimited-*.log` に保存しています。
途中のスケール試験実行では、HOLD試験到達前に既存の時間制約付きtemporal recovery試験が
一度失敗しました。同一バイナリの単独実行と最終全体実行は成功し、該当assertは変更していません。
失敗ログ `hold-gray-scale-tests.log` も保持します。補助実行でも既存Realtimeの時間SLO試験が
失敗しましたが、最終の順次全体実行は成功しました。時間依存試験の安定性は残る制限です。

任意skin・アンチエイリアス・実際のゲーム画面は未検証です。弱い形状証拠は誤確定を避けて不明を返します。
