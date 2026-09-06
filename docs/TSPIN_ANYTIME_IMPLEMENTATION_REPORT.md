# 継続anytime T-Spin探索 — 最終実装レポート

この文書はHOLD7改修前のPhase A〜Kの履歴です。現在のHOLD正本、全物理N2、NEXT5からの7手、
production DB、prefix/beam/DAG、既定設定と最新測定は
[HOLD7最終受入報告](HOLD7_FINAL_ACCEPTANCE.md)を参照してください。
以下の旧scope制限や当時の性能値を、そのまま現在の保証として解釈しないでください。

対象baselineは23a87c6。Phase A〜Kで実装・移行・検証を行い、phaseごとにコミットした。
測定値・再現コマンド・生JSONは[最終benchmark報告](TSPIN_ANYTIME_FINAL_BENCHMARKS.md)に集約する。

## Phaseとコミット

| Phase | commit | 実装・検証の要点 |
|---|---|---|
| A | 84324d7 | baseline全テスト・測定、objective/coverage/provenance互換モデル |
| B | 88fe864 | CandidateDiscovery、内部64経路・表示5現在手、最善/5件で止めない |
| C | 939c6c0 | line-fill/roof再開cursor、深度初回量子と重み付き巡回、任意yieldの集合一致 |
| D | 73b2196 | context単位の継続session、slice/累積予算分離、LRU、公開差分・実測 |
| E | 79b29c0 | verified prefix trie/DAG、authoritative lockの厳密reroot、NEXT先行invalidate |
| F | 0fff41d | multiset geometryとplan binding、corner line-fill共有、catalog/index/MRV |
| G | e7f42f0 | 厳密MITMとbackend planner、setup 4〜6を含むDFS/oracle差分検証 |
| H | 98c89c1 | ExactOneParking、限定的HeuristicTwoParking、実順序検証とreroot |
| I | 8a2beba | offline生成器、版・checksum付きDB、正規化、runtime embedding・再検証 |
| J | d506aba | 決定的restart/novelty補助探索、共通検証・重複統合・量子配分 |
| K | 本レポートと同じcommit | Guide/Detail・設定、21ケース、実session N1/2差分、候補検算、全テスト、実測調整 |

各phaseの経過と当時のテスト結果は[phase記録](PERSISTENT_ANYTIME_TSPIN_SEARCH.md)に残した。

## 新旧アーキテクチャ対応

| 領域 | 旧baseline | 新実装 |
|---|---|---|
| 探索寿命 | 予算付きone-shot | 同じcontextでsession/cursor/pending/poolを継続 |
| 順序 | layer反復深化、一つの重い仕事で終了し得る | 全到達深度に初回量子、TST/TSD優先の非飢餓scheduler |
| 構造 | planごとの構築 | 同multiset geometry共有、実際の順序は各planで検証 |
| backend | DFS | 再開DFSと厳密MITM。実測に基づきMITMは既定OFF |
| 追加候補 | strict構築 | 1個parking、任意DB、2個parking/heuristic portfolio |
| 候補保持 | 呼出し単位の集約 | gameplay重複統合、内部64・表示5、消去種別/現在手/生成元の保持 |
| 盤面更新 | 最新要求へ置換 | 最新公開ガードを維持し、確定lock後だけ検証済みsuffixを移管 |
| 規則/順位 | 共通Core・direct parity | 同じ規則と意味上の順位を維持。生成順は順位に影響しない |
| UI | one-shotの状態説明 | 継続中/未証明/残り手数、Top5とcompact Top3+N、実効設定・実測 |

PARITY BESTは現在の配置そのもの。「前回結果」panelや独立した「次の一手」は追加しない。
探索設定は折りたたみ、Guideの品質・継続状態と、Detailのraw PT/coverage/provenance/reuseを分離した。
cursor再開数は実際のAdvance呼出しを数え、scheduler量子数から推測しない。
生成元件数は重複経路の複数provenanceを含むため、合計が保持経路数を上回り得る。

## 正確性と探索範囲

候補は実CURRENT/NEXT/HOLD、SRS+、最終回転、spin、実消去段、after-boardとdirect parityを通す。
FullyVerifiedは候補の正しさであり、完全探索や最善証明ではない。
順位は品質確定、発火後holeの少なさ、品質、消去数、Full優先、使用ミノ数の順を維持する。

- CandidateDiscovery: 候補1件や5件で止めずslice間で継続。BestFoundは未証明。
- CertifiedBest / CertifiedTopFive / ExhaustiveInScope: 明示的なcertificate/exhaustive objective。最善1件の証明はTop5の証明ではない。
- DFS/MITMとExactOneParkingは宣言したモデル内のexact探索。未完了・資源上限は未証明のまま。
- HeuristicTwoParkingとportfolioは探索を省略する。候補はexactでも、それ自体からcomplete/certifiedは得られない。
- DBのPatternScopeCompleteは有限seed grammarの完了だけ。現在盤面の最善・完全性証明には使わない。
- コーパスのkicked TSTは実操作として成立するが、Oのoverhangが旧strict構造ではRedundantPlacementになる。strict適合TSDと区別し、TST追加発見は1個parkingを許した結果として報告する。

## rerootの安全条件

確定した単一・中間消去なしlockに限定し、visual session、parent/child revision、時刻、
全40行、置いた4セル、CURRENT、既知NEXT全suffix、HOLDの知識/可否/遷移、規則・探索scopeを照合する。
NEXT変更時点で旧候補の公開を止め、PendingRerootから確定境界を待つ。
一致するchildまたは完全同一stateのtranspositionだけでsuffixを引き継ぎ、
新root基準の現在手・残りミノ数・spin/after-board/順位を再検証する。
未知、garbage、中間clear、複数配置、不一致、期限切れはfreshへ戻る。
別盤面へroot依存の負のmemo/frontierは移さない。
[安全契約](TSPIN_SEARCH_REROOT.md)を参照。

## 設定と既定値

| 設定 | LivePreview | ReviewBalanced | ReviewDeep |
|---|---:|---:|---:|
| slice時間 / state / result / ordered | 100ms / 1500 / 40 / 40 | 同左 | 同左 |
| 累積CPU | 2秒 | 8秒 | 30秒 |
| 累積state | 30,000 | 120,000 | 450,000 |
| 累積ordered | 800 | 3,200 | 12,000 |
| resident推定上限 | 128MiB | 192MiB | 256MiB |
| reachability / catalog各cache上限 | 8MiB | 16MiB | 32MiB |
| duty | 50% | 65% | 75% |
| policy | StrictRelevant | ExactOneParking | ExactOneParking |
| MITM / DB / heuristic | OFF / OFF / OFF | 同左 | 同左 |

sliceはsession寿命ではない。メモリ上限はヒープ/RSSの実測値ではなく保守的な保持量推定。
atomic処理で上限を跨ぎ得る。profile/policy/feature flagはUIから実行中に変更可能だが、
再起動後の永続設定ファイルは追加していない。手入力のpivot/fill/roof領域は導入しない。
APIの駐車域/beam/restart等の詳細上限は[parking](TSPIN_PARKING_AND_PATTERN_DB.md)と
[portfolio設定表](TSPIN_HEURISTIC_PORTFOLIO.md)を参照。

## 最終検証

Release solution buildは警告0・エラー0。全10テストプロジェクトで合格した。
Searchは252チェック。最終の設定panel折りたたみ差分にもDesktop再実行が合格した。

| テストプロジェクト | 最終Release結果 |
|---|---|
| Core | PASS（50チェック） |
| Vision | PASS（12チェック） |
| Tracking | PASS（39/39の集計、内部PASS表示57行） |
| ParityTracking | PASS（15チェック） |
| Search | PASS（252チェック） |
| Tetrio | PASS（10チェック） |
| Desktop | PASS（16グループ、最終UI差分を再確認） |
| Input.Windows | PASS（4チェック） |
| Capture.Windows | PASS（3チェック） |
| Realtime | PASS（6グループ、実Windows描画/captureを含む） |

グループと内部チェックの粒度が異なるため、これらを単一の総テスト件数へ足し合わせない。
旧binary対現行legacy facadeに加え、実PersistentTSpinSearchSessionでも21ケース×N1/2の
全経路key・意味上のrankが旧baselineと一致した（42条件、差分0、最大8経路、保持破棄0）。
Searchテストにも42条件の実session対exhaustive比較を登録した。
任意slice、scheduler、parking、DB破損/正規化、MITM、reroot、stale公開ガードの回帰も含む。

保存JSONを生成器・OrderedConstructionVerifierを呼ばず再検査した結果、
581の異なる「ケース/経路」、2595配置、1183回の新規Core BFSで不正候補0。
壊れたpose・消去段・hole順位の負例3件はすべて拒否した。
Core規則そのものを別実装で証明したという意味ではなく、探索/保存結果とCoreの整合検査である。

ログは artifacts/benchmarks/persistent-phase-k-<Project>-final.log、
最終UIは persistent-phase-k-Desktop-final-settings.log。
buildログは persistent-phase-k-solution-build-final-settings.log。
物理captureの過去の間欠的100ms超過を、今回の合格で解消済みとは扱わない。

## 対象外・既知の限界・文書

未知の未来ミノ、途中消去/garbageを含む構築、2個parkingの網羅証明、任意盤面のDB完全性、
別rootへの未検証frontier移植は対象外。最大7ミノを常に時間内に解き切る保証はない。
旧版より100ms時点で候補数が減るケースがあり、2秒時点の候補数改善と両方を報告する。
保持上限、allocation、atomic overrun、物理capture変動、機能別性能は最終benchmark報告に示す。

主要文書は本レポート、[benchmark](TSPIN_ANYTIME_FINAL_BENCHMARKS.md)、
[phase記録](PERSISTENT_ANYTIME_TSPIN_SEARCH.md)、[reroot](TSPIN_SEARCH_REROOT.md)、
[構造共有/MITM](TSPIN_STRUCTURAL_SHARING_AND_MITM.md)、
[parking/DB](TSPIN_PARKING_AND_PATTERN_DB.md)、[heuristic](TSPIN_HEURISTIC_PORTFOLIO.md)、
[architecture](ARCHITECTURE.md)、[README](../README.md)、
[DB生成器](../tools/TetrioParity.PatternDb.Generator/README.md)。

## 変更ファイル一覧

baseline 23a87c6から本Phase Kまで。生測定・build出力と、利用者提供の未追跡指示書は含めない。

```text
benchmarks/TetrioParity.Search.Benchmarks/AnytimeBenchmarkCorpus.cs
benchmarks/TetrioParity.Search.Benchmarks/AnytimeBenchmarkOutput.cs
benchmarks/TetrioParity.Search.Benchmarks/AnytimeCandidateAudit.cs
benchmarks/TetrioParity.Search.Benchmarks/AnytimeFixtureVerification.cs
benchmarks/TetrioParity.Search.Benchmarks/LegacyAnytimeBenchmark.cs
benchmarks/TetrioParity.Search.Benchmarks/MitmStructuralBenchmark.cs
benchmarks/TetrioParity.Search.Benchmarks/PatternDatabaseBenchmark.cs
benchmarks/TetrioParity.Search.Benchmarks/PersistentAnytimeBenchmark.cs
benchmarks/TetrioParity.Search.Benchmarks/PersistentExactCorpusBenchmark.cs
benchmarks/TetrioParity.Search.Benchmarks/Program.cs
benchmarks/TetrioParity.Search.Benchmarks/RerootTransitionBenchmark.cs
docs/ARCHITECTURE.md
docs/PERSISTENT_ANYTIME_TSPIN_SEARCH.md
docs/TSPIN_ANYTIME_FINAL_BENCHMARKS.md
docs/TSPIN_ANYTIME_IMPLEMENTATION_REPORT.md
docs/TSPIN_HEURISTIC_PORTFOLIO.md
docs/TSPIN_PARKING_AND_PATTERN_DB.md
docs/TSPIN_SEARCH_BENCHMARKS.md
docs/TSPIN_SEARCH_REROOT.md
docs/TSPIN_STRUCTURAL_SHARING_AND_MITM.md
README.md
src/TetrioParity.Desktop/DecisionAnalysisPresentation.cs
src/TetrioParity.Desktop/MainWindow.xaml
src/TetrioParity.Desktop/MainWindow.xaml.cs
src/TetrioParity.Desktop/OverlayWindow.xaml.cs
src/TetrioParity.Engine/Models/DecisionAnalysisTelemetry.cs
src/TetrioParity.Engine/Realtime/LatestDecisionAnalysisCoordinator.cs
src/TetrioParity.Search/Goals/GoalModels.cs
src/TetrioParity.Search/Goals/SharedGoalModels.cs
src/TetrioParity.Search/Goals/TerminalTGoalGenerator.cs
src/TetrioParity.Search/Heuristics/HeuristicPortfolioModels.cs
src/TetrioParity.Search/Heuristics/HeuristicPortfolioWork.cs
src/TetrioParity.Search/Models/AnytimeSearchModels.cs
src/TetrioParity.Search/Ordering/OrderedConstructionModels.cs
src/TetrioParity.Search/Ordering/OrderedConstructionVerifier.cs
src/TetrioParity.Search/Ordering/ParkingConstructionVerifier.cs
src/TetrioParity.Search/Patterns/Data/test-patterns-v1.tspdb
src/TetrioParity.Search/Patterns/OfflinePatternGenerator.cs
src/TetrioParity.Search/Patterns/PatternCandidateWork.cs
src/TetrioParity.Search/Patterns/PatternDatabaseCodec.cs
src/TetrioParity.Search/Patterns/PatternDatabaseIndex.cs
src/TetrioParity.Search/Patterns/PatternDatabaseModels.cs
src/TetrioParity.Search/Patterns/PatternNormalizer.cs
src/TetrioParity.Search/Patterns/PatternSeedCorpus.cs
src/TetrioParity.Search/Planning/CandidatePool.cs
src/TetrioParity.Search/Planning/GoalDirectedDiscoveryWork.cs
src/TetrioParity.Search/Planning/GoalDirectedSearchLayerExplorer.cs
src/TetrioParity.Search/Planning/GoalDirectedTSpinSearch.cs
src/TetrioParity.Search/Planning/GoalWorkScheduler.cs
src/TetrioParity.Search/Planning/ImmediateTSpinLayer.cs
src/TetrioParity.Search/Planning/PersistentSearchModels.cs
src/TetrioParity.Search/Planning/PersistentTSpinSearchSession.cs
src/TetrioParity.Search/Planning/PersistentTSpinSearchSession.Generators.cs
src/TetrioParity.Search/Planning/PersistentTSpinSearchSession.Reroot.cs
src/TetrioParity.Search/Planning/SearchCoverageMapping.cs
src/TetrioParity.Search/Planning/SearchPlanningModels.cs
src/TetrioParity.Search/Planning/SearchRootAdvanceModels.cs
src/TetrioParity.Search/Planning/SearchSliceBudget.cs
src/TetrioParity.Search/Planning/VerifiedPlanTrie.cs
src/TetrioParity.Search/Ranking/ParityRankingModels.cs
src/TetrioParity.Search/Reachability/SearchBoardReachableLockEnumerator.cs
src/TetrioParity.Search/Reachability/SearchReachabilityCache.cs
src/TetrioParity.Search/Structural/CompactPlacementSet.cs
src/TetrioParity.Search/Structural/ConstructionRelevanceValidator.cs
src/TetrioParity.Search/Structural/GoalFamilySearchCursor.cs
src/TetrioParity.Search/Structural/IndexedStructuralMrv.cs
src/TetrioParity.Search/Structural/LineFillExactCoverSolver.cs
src/TetrioParity.Search/Structural/MeetInTheMiddleStructuralSolver.cs
src/TetrioParity.Search/Structural/MitmGoalFamilySearchCursor.cs
src/TetrioParity.Search/Structural/PlacementCatalogCache.cs
src/TetrioParity.Search/Structural/ScaffoldAndRoofSolver.cs
src/TetrioParity.Search/Structural/StructuralExactSolver.cs
src/TetrioParity.Search/Structural/StructuralModels.cs
src/TetrioParity.Search/Structural/StructuralSearchCursor.cs
src/TetrioParity.Search/Structural/StructuralSearchInfrastructure.cs
src/TetrioParity.Search/Structural/StructuralSolverPlanner.cs
src/TetrioParity.Search/TetrioParity.Search.csproj
tests/TetrioParity.Desktop.Tests/Phase8Tests.cs
tests/TetrioParity.Desktop.Tests/RerootBoundaryTests.cs
tests/TetrioParity.Realtime.Tests/BurstNextPipeline.cs
tests/TetrioParity.Realtime.Tests/PersistentCoordinatorTests.cs
tests/TetrioParity.Realtime.Tests/Phase8Tests.cs
tests/TetrioParity.Realtime.Tests/RerootCoordinatorTests.cs
tests/TetrioParity.Search.Tests/CandidatePoolTests.cs
tests/TetrioParity.Search.Tests/DiscoveryWorkTests.cs
tests/TetrioParity.Search.Tests/FinalAcceptanceTests.cs
tests/TetrioParity.Search.Tests/GoalWorkSchedulerTests.cs
tests/TetrioParity.Search.Tests/HeuristicPortfolioTests.cs
tests/TetrioParity.Search.Tests/HeuristicSessionTests.cs
tests/TetrioParity.Search.Tests/MeetInTheMiddleTests.cs
tests/TetrioParity.Search.Tests/ParkingIntegrationTests.cs
tests/TetrioParity.Search.Tests/ParkingVerifierTests.cs
tests/TetrioParity.Search.Tests/PatternDatabaseCodecTests.cs
tests/TetrioParity.Search.Tests/PatternRuntimeTests.cs
tests/TetrioParity.Search.Tests/PersistentExpandedExactTests.cs
tests/TetrioParity.Search.Tests/PersistentSearchTests.cs
tests/TetrioParity.Search.Tests/PersistentSessionTests.cs
tests/TetrioParity.Search.Tests/Phase5OracleTests.cs
tests/TetrioParity.Search.Tests/Phase5Tests.cs
tests/TetrioParity.Search.Tests/Phase7Tests.cs
tests/TetrioParity.Search.Tests/PlacementCatalogCacheTests.cs
tests/TetrioParity.Search.Tests/Program.cs
tests/TetrioParity.Search.Tests/SearchReachabilityCacheTests.cs
tests/TetrioParity.Search.Tests/SearchRerootTests.cs
tests/TetrioParity.Search.Tests/StructuralCursorTests.cs
tests/TetrioParity.Search.Tests/StructuralSharingTests.cs
tests/TetrioParity.Search.Tests/StructuralSolverPlannerTests.cs
tests/TetrioParity.Search.Tests/TetrioParity.Search.Tests.csproj
tests/TetrioParity.Search.Tests/VerifiedPlanTrieTests.cs
TetrioParityOverlay.sln
tools/TetrioParity.PatternDb.Generator/Program.cs
tools/TetrioParity.PatternDb.Generator/README.md
tools/TetrioParity.PatternDb.Generator/TetrioParity.PatternDb.Generator.csproj
```
