# 1手TSDの品質確定・処理順・100ms予算とNEXT安全ガード

2026-09-05。`b347c59`からの追加改善です。ユーザー確認に従い、最終ランキングの
「確定 → holeが少ない → 発火品質 → 消去数 → Full/Mini → 使用ミノ数」は維持しました。
各修正を関連テスト合格後に個別commitしています。

## 提供画像での品質未確定

画像の固定20マスを、動いているSとghostを除いてテストへ転記しました。下から順に
`OOLIIII.JJ`、`OOLLLZ...J`、`.....ZZ..J`、`......Z...`です。
currentはS、HOLDはT、NEXTはT/O/S/L/J。8列目を軸にHOLDのTで1手TSDが成立します。

発火後は左端列が空になり、通常の最深列・左優先セレクターは1列目を選びます。
この列には左右隣接列がないため「次のTSD用」の基準段を作れません。旧実装は
これだけで品質をUnknownにし、今回のTSDが8列目・1段目をevent frameとして
ExactAffineまで検証済みである事実を評価へ利用していませんでした。

通常のnext frameが得られる場合は従来処理のままです。得られない場合だけ、
共通エンジンが`ExactAffine`として検証したevent frameとcanonical post parityがあれば、
そのframeで消去後盤面を既存のCheckerboardParityAnalyzerで直接再計数します。
左右の受理条件、hole計算、ランキング比較式は変えません。

提供盤面の結果は`ExactAffine / OneSideDisturbed`。HOLD使用とcurrent=Tの両方で
修正前の失敗を再現し、修正後の一致を確認しました。評価frameの根拠は
`ResolvedEventFrame`として詳細と候補ログへ記録します。通常frameがある場合や
不正な遷移証拠を拒否する回帰テストも維持しています。

探索でT-Spinが成立することと、任意の評価frameが証明できることは別です。
next frameも検証済みevent frameもない場合には、軸や基準段を捏造して確定扱いにはしません。

## TST → TSD → TSS・TSMの処理順

使用ミノ数1～Nの反復深化は維持します。その各layerで、すべてのpiece-flow planを
横断して3ライン、2ライン、1ラインの順に構築goalを処理します。TSSとTSMを区別する
最終spin判定は従来どおりですが、単消去goalの処理優先度は同じです。

goalをすべて生成・保持してsortする方式は使いません。指定消去数に該当する
行部分集合だけを遅延生成します。即時Tの有限lock集合は軽量row-mask計算で
実消去数を先に求め、大きいものから検証します。即時候補の評価と、ordered
verifierが返す終端batchの評価も実消去数降順です。同数の向きは下・左右・上です。

テストでclear-priorityの順、分割passを結合したgoal集合の一致、row-maskによる消去数と
共通シミュレーターの一致を検証しました。最終の確定性・hole・品質・消去数・ミノ数の
比較は既存回帰のままです。処理順を理由に順位式や最善手の証明を変更しません。

## 100msとNEXTによる安全ガード

- 実時間計算予算は100ms。即時T探索を先に終えて候補を保持しますが、経過時間も
  同じ100msから差し引き、残りを構築探索へ渡します。即時段階で使い切れば構築へ進みません。
- 構造予算は従来の1,500 states / 40 results / 100 memo entriesを維持します。
- NEXTの認識通知を受けた時点で、UIや盤面履歴の再取得を待たずに探索をcancelします。
  NEXTはboard recognizerの処理より前に通知される既存経路を使用します。
- 新しいNEXTのsource timestampを境界として、古いNEXTのUI callbackが探索を
  再開することも拒否します。新しい入力・盤面timestampを持つだけではこの境界を通れません。
- 同じNEXTの50ms定期更新、古いcapture、低信頼度の観測、別host/sessionでは止めません。
- worker公開時とUI反映時の両方で最新ContextIdを確認します。古い候補は再公開しません。

これは10pps以下という前提に基づく計算予算であり、100msの固定待機や入力間隔の制限では
ありません。次のNEXTが100msより早く来ても即時に中断を要求します。OS、GC、協調的
キャンセルのため、実経過時間が100ms以内に収まる保証ではありません。

実WPF dispatcherをブロックした状態でrecognition callbackを呼び、キャンセルが先に
伝わることを検証しました。並行検索テストではNEXT変更前の候補を公開しないこと、
古いUI要求が新しい検索を取り消さないこと、同一NEXTで再探索しないことを確認しました。

## テスト・比較測定

コードcommitは以下です。

- `293daf1`: TST/TSD優先の処理順。Search全回帰を通過。
- `24d2364`: 提供画像の品質確定と候補診断。Search/Desktop/Coreを通過。
- `7cecb5a`: 100ms予算、認識threadでのNEXTガード。Search/Realtime/Desktopを通過。

統合後はCore、Vision、Tracking、ParityTracking、Search、Tetrio、Realtime、Desktop、
Input.Windows、Capture.Windowsの全10系統をReleaseで再ビルド・実行し成功しました。
新しい実ゲーム操作でのエンドツーエンド認識率は未測定です。

`7cecb5a`の同一コード・同一3盤面で、最大使用ミノ数1～7 × 各10回、各盤面2回warm-up。
60msと100msをそれぞれ210 sample測定しました。下記は単一マシンでの比較runです。

| 終了理由 | 60ms | 100ms |
|---|---:|---:|
| 自動範囲を完了 | 37 | 40 |
| 既知prefixにTなし | 50 | 50 |
| ノード上限 | 94 | 100 |
| 時間上限 | 29 | 20 |

1手探索のP50はそれぞれ2.36ms/2.37ms、P95は2.80ms/3.18ms。即時Tがある
`prepared-current-t`の候補欠落はそれぞれ0/70でした。100ms側でも最大6/7ミノの
P95は110.02ms/109.03msで、時間予算はハードリアルタイム上限ではありません。
予算を増やしてもノード上限や未知情報で暫定終了する場合は残ります。

生データはローカル生成物`artifacts/benchmarks/spin-priority-7cecb5a-60ms-210.json`と
`artifacts/benchmarks/spin-priority-7cecb5a-100ms-210.json`に保持しています。
