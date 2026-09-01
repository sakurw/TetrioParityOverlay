# TetrioParity.Tracking

`NextObservation` と `InputSignal` を直列に適用し、ロック済み10x40盤面を決定論的に更新します。

- 最初のNEXT観測だけでは操作中ミノが分からないため、最初の1個シフトで種類を同期します。
- 同期前にロックされた未知ミノは復元できないため、その直後に `SeedBoard` で画像認識盤面を渡します。
- `Down` の反復イベントは1回につき1セル処理します。物理キーのDown/UpだけからDAS、ARR、SDF、重力、lock delayを完全復元することはできません。長押し後や自然落下ロック後は `SeedBoard` を再度呼んでください。
- 90°回転はSRSです。180° kickはルームのkicksetで異なるため、既定は衝突判定付きin-place回転です。`SrsKickProvider` のコンストラクターへ遷移別テーブルを渡すと差し替えられます。
- `ForceLock` は盤面画像など別の観測でロック確定を得た場合の入口です。
