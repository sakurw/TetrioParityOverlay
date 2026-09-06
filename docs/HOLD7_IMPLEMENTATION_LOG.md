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
| 3 | piece-flow正本統合、盤面追跡とcommit gateの責務分離 | 未着手 |
| 4 | HOLDモデル・ROI・recognizer・host | 未着手 |
| 5 | HOLD transaction、epoch、event-time replay | 未着手 |
| 6 | 即時T監査、2ミノ完全探索 | 未着手 |
| 7 | 回転alternative、安全枝切り | 未着手 |
| 8 | 有限scopeのproduction Pattern DB | 未着手 |
| 9 | ordered prefix × kernel | 未着手 |
| 10 | multi-heuristic queue、Beam-Stack | 未着手 |
| 11 | DAG/transposition/frontier reroot | 未着手 |
| 12 | UI・診断・全テスト・benchmark・最終文書 | 未着手 |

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
