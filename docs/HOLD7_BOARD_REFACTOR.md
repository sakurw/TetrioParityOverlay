# HOLD7: board reconciliation の責務分離

この変更は Phase 3 の構造整理であり、HOLD の新しい受理条件や active/current/ghost の認識を追加しない。既存の探索上限、タイムスタンプ比較、候補集合、revision 更新順と fail-closed 条件を保持する。

## Temporal board の所有境界

[TemporalBoardTracker](../src/TetrioParity.Tetrio/Vision/TemporalBoardTracker.cs) は session の状態を一つ所有し、入力検証と各ステージの呼出し順を管理する facade になった。`partial` による分割ではなく、各ステージは独立した内部型である。

| 責務 | 独立型 |
| --- | --- |
| capture session の可変履歴 | [TemporalBoardHistory](../src/TetrioParity.Tetrio/Vision/TemporalBoardHistory.cs) |
| NEXT revision と境界イベントのフレーム適用 | [TemporalQueueFrameReconciler](../src/TetrioParity.Tetrio/Vision/TemporalQueueFrameReconciler.cs) |
| 境界の重複排除、遅延入力と推論の照合 | [TemporalBoundaryReconciler](../src/TetrioParity.Tetrio/Vision/TemporalBoundaryReconciler.cs) |
| 曖昧な queue 仮説の合成・射影・rollback | [TemporalQueueHypotheses](../src/TetrioParity.Tetrio/Vision/TemporalQueueHypotheses.cs) |
| 初期化／history rebootstrap のフレーム判定 | [TemporalBootstrapFrameReconciler](../src/TetrioParity.Tetrio/Vision/TemporalBootstrapFrameReconciler.cs) |
| 初期候補の集合演算と consensus | [TemporalBootstrapHypotheses](../src/TetrioParity.Tetrio/Vision/TemporalBootstrapHypotheses.cs) |
| 通常 locked-field フレームの照合順序 | [TemporalLockedFrameReconciler](../src/TetrioParity.Tetrio/Vision/TemporalLockedFrameReconciler.cs) |
| raw history の記録と過去サンプルからの回復 | [TemporalRawFrameHistory](../src/TetrioParity.Tetrio/Vision/TemporalRawFrameHistory.cs) |
| unresolved から明示的 recovery への遷移 | [TemporalHistoryRecovery](../src/TetrioParity.Tetrio/Vision/TemporalHistoryRecovery.cs) |
| accepted board、revision、結果の公開 | [TemporalAcceptedBoardPublication](../src/TetrioParity.Tetrio/Vision/TemporalAcceptedBoardPublication.cs) |

フレームの順序は、入力検証・raw 記録 → queue/boundary 更新 → bootstrap または通常照合 → accepted 結果の公開である。通常照合は accepted seed が存在する場合だけ呼ぶ。この前提を独立ステージでも null guard で明示した。

配置探索は [sequence](../src/TetrioParity.Tetrio/Vision/TemporalSequencePlacementResolver.cs)、[exact no-clear](../src/TetrioParity.Tetrio/Vision/TemporalExactPlacementResolver.cs)、[single placement](../src/TetrioParity.Tetrio/Vision/TemporalSinglePlacementResolver.cs)、[候補列挙](../src/TetrioParity.Tetrio/Vision/TemporalPlacementEnumeration.cs)、[garbage rise](../src/TetrioParity.Tetrio/Vision/TemporalGarbageRiseResolver.cs)、[幾何・scoring](../src/TetrioParity.Tetrio/Vision/TemporalPlacementGeometry.cs) に分離した。各ステージは確定ピースフローの所有者にはならない。

既存の画素除外は [bootstrap 正規化](../src/TetrioParity.Tetrio/Vision/TemporalBootstrapNormalizer.cs) と [rendered extras 正規化](../src/TetrioParity.Tetrio/Vision/TemporalRenderedExtrasNormalizer.cs) に移しただけで、新しい視覚的 CURRENT 判定は追加していない。[内部候補モデル](../src/TetrioParity.Tetrio/Vision/TemporalBoardEvidenceModels.cs)、[immutable provenance／結果](../src/TetrioParity.Tetrio/Vision/TemporalBoardResult.cs)、[寸法・探索上限](../src/TetrioParity.Tetrio/Vision/TemporalBoardLimits.cs) も tracker から独立した。

### HOLD の扱い

`TemporalHoldBoundaryHint` と pending-first-HOLD 関連値は、NEXT 変化を説明するための破棄可能な境界ヒントである。authoritative な held piece、HOLD の受理・確定状態、公開ピースフローを所有しない。後続の HOLD transaction 変更でこのヒントを authority に昇格させてはならない。

## Authoritative commit の所有境界

[AuthoritativeBoardCommitGate](../src/TetrioParity.Tracking/AuthoritativeBoardCommitGate.cs) は、確定盤面、pending lock、generation、history recovery 要求を所有し、commit 可否と更新順を判断する。

| 責務 | 独立型と入力境界 |
| --- | --- |
| placement／spin evidence の検証 | [AuthoritativePlacementEvidence](../src/TetrioParity.Tracking/AuthoritativePlacementEvidence.cs)。確定盤面と lineage 判定を引数で受け、gate を保持しない。 |
| visual lineage と観測順序 | [BoardVisualLineage](../src/TetrioParity.Tracking/BoardVisualLineage.cs)。確定 revision と観測だけで判定する純粋な処理。 |
| buffered observation の所有 | [BoardObservationBuffer](../src/TetrioParity.Tracking/BoardObservationBuffer.cs)。revision 重複排除、順序挿入、先頭操作、commit 済み観測の破棄を行う。 |
| 公開結果・pending・provider 契約 | [BoardCommitModels](../src/TetrioParity.Tracking/BoardCommitModels.cs)。既存公開 API を維持する。 |

buffer は commit や history loss を判断しない。lineage も確定盤面を変更しない。candidate evidence は視覚的に残った全候補を保存し、入力予測から余分な候補を注入しない。これらは分割前の責務境界を明示したもので、判定規則の変更ではない。

## 回帰テスト

既存 runner のシナリオ順と集約方法を維持し、同じテスト本体を独立クラスへ移した。共有 fixture は専用クラスに集約し、`partial` や巨大な継承元テストクラスは使用しない。

- [TemporalBoardTrackerTests](../tests/TetrioParity.Tetrio.Tests/TemporalBoardTrackerTests.cs): 75 シナリオ。bootstrap、placement、garbage rise、boundary、queue hypothesis、delayed boundary、history recovery の 7 クラスと共通 fixture に分離。
- [AuthoritativeBoardCommitGateTests](../tests/TetrioParity.Tracking.Tests/AuthoritativeBoardCommitGateTests.cs): 32 シナリオ。terrain、input evidence、visual evidence、ordering の 4 クラスと共通 fixture に分離。

Tracking のトップレベル `Program` に同名ローカル helper が存在するため、分離した gate テストでは共通 fixture の呼出しを明示修飾する。

確認コマンド:

```powershell
dotnet build tests/TetrioParity.Tetrio.Tests/TetrioParity.Tetrio.Tests.csproj --no-restore
dotnet run --project tests/TetrioParity.Tetrio.Tests/TetrioParity.Tetrio.Tests.csproj --no-build
dotnet build tests/TetrioParity.Tracking.Tests/TetrioParity.Tracking.Tests.csproj --no-restore
dotnet run --project tests/TetrioParity.Tracking.Tests/TetrioParity.Tracking.Tests.csproj --no-build
git diff --check
```

この分離で tracker 本体は 144 行、gate 本体は 591 行となり、今回の独立 production 型はすべて 700 行未満である。構造検証と挙動検証は区別し、最終の solution build と全 runner は Phase 3 全体の統合確認で行う。
