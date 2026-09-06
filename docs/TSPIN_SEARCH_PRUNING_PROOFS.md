# T-Spin探索の安全枝切りと証明境界

## 対象モデル

終端Tを含む最大7ミノ、準備は最大6個、準備中のライン消去は禁止する。
この文書の「不可能」は指定された盤面・配置集合・piece-flow・構造scopeについての証明であり、
任意の別goalや別レーンまで否定するものではない。

`SafeFeasibilityResult` は次の三値を返す。呼出し側は `CanPrune` だけをhard pruneに用いる。

| 状態 | 意味 | hard prune |
|---|---|---|
| `Impossible` | 必要条件を満たす解が存在しないことを完了した有限判定で証明 | 可 |
| `Possible` | 過大近似の必要条件を満たす。SRSや完成構造の成立保証ではない | 不可 |
| `Inconclusive` | 未知入力、不完全domain、非対応の大きさ、途中の予算切れ | 不可 |

初期値も `Inconclusive` であり、未設定値が枝を切らない。
取消は `OperationCanceledException` として伝播し、不可能という結果に置換しない。
探索時間、高さ、穴、凹凸、屋根の複雑さ、TSS/TSM、入力数、kickの難しさ、
途中パリティは、この判定の不可能条件に含めない。

## P1. RequiredEmptyと終端footprintの衝突

準備中に消去しないため、確定済みの占有セルは後続の準備で減少しない。
必ず空であるべきセル、または終端T自身のfootprintへ占有セルが入れば、後から修復できない。
この交差判定は安全なhard pruneとなる。

「現在は空いていないが先に消せる」という経路は、本探索の中間消去禁止scope外である。
逆に、現在空いていることだけで到達性が証明されたとは扱わない。

## P2. 最終回転alternativeの全滅

実装: [FinalRotationAlternatives.cs](../src/TetrioParity.Search/Goals/FinalRotationAlternatives.cs)。
既存 `NormalizedRotationWitness` とCoreの `RotationEndEdge` を再利用し、同一終端poseについて
movement profileが許すCW/CCW/180とkick候補を有限列挙する。

実際に成立する最終回転は、この集合のいずれかに対応し、少なくとも次を満たす。

- 回転前と回転後のfootprintが空いている。
- 選択されたkickより先の、盤内に収まる試行は少なくとも1セルで衝突する。
  壁・床・盤外によって不可能な先行試行は、それ自体で失敗が確定している。
- 終端poseには床または外部セルによる接地がある。

構造探索が消去なしでセルを追加している間、回転前後の必要空きとの衝突は不可逆である。
また、ある先行kickのfootprintが全て必要空きに含まれるなら、その試行を後から塞ぐことができず、
それより後のkickを採用するalternativeは不可能となる。
この不可逆な条件だけで生存bitsetを減らし、全alternativeが死亡した場合だけ切る。

重要な反例: 「先行kickが現在は通る」「現在の盤面に終端Tの支持がない」は、一般には死亡理由にならない。
後続の準備やparkingが、先行試行の障害物または終端の支持になる可能性がある。
構造leafにもparkingが後置され得るため、構造探索の呼出しは `finalBoard: false` を使う。
`finalBoard: true` の厳しい条件は、本当に追加配置がない確定盤面にだけ適用できる。
いずれの生存判定も移動経路そのものは証明せず、最後に共有CoreのSRSで再検証する。

## P3. 対象行寄与signatureとMRV

対象行に各配置が寄与する列maskは、配置catalogの完全な幾何から計算する。
必要セルを満たせる寄与の組合せが存在しない場合、対象行を埋める構造も存在しない。
候補配置間の衝突などを省略した寄与計算を使う場合は過大近似となり、成立側は保証しない。

既存 `PieceSpecificLineFillLowerBound` は、各物理occurrenceの配置を対象行との交差maskに分類し、
交差maskのORと使用個数の最小値をDPで求める。配置間の衝突を省略するため、
`Exact` は緩和問題に対する正確な最小値であり、実構造の必要個数に対する安全な下限である。
全DPを完了しても対象maskへ到達しない場合だけ `ProvenImpossible` となる。

[CachedPieceSpecificLineFillLowerBound.cs](../src/TetrioParity.Search/Goals/CachedPieceSpecificLineFillLowerBound.cs) は、
完全な `SearchBoard`、`requiredLineMask`、`forbiddenMask`、`PieceMultiset` をkeyとし、
`Exact` と `ProvenImpossible` だけを最大512件のFIFOで共有する。
`InconclusiveBudget` は保存せず、hitは既に完了した証明を再利用するため `ConsumedEntries = 0` とする。
取消をlookupより前と計算完了後に確認し、取消された途中計算をcacheへ入れない。
この下限計算は10×40全盤面の静的配置を列挙し、個別envelopeに依存しない広い緩和である。
別の幾何catalog cacheには盤面・piece・envelopeを持ち、goal固有の禁止セルはその上で再filterする。

特にline-fill familyはcorner条件が違うgoal間で共有されるため、line-fill時の必須maskは
`Core.LineRequiredMask` であり、あるcorner条件の `RequiredOccupied` 全体を流用しない。
個別のroof/scaffold段階では、そのgoalの `RequiredOccupied` 全体を使う。

MRVは、未充填の必須セルを覆う完全な候補domainのうち最小のものを次の分岐に選ぶ。
どの完成解も選んだ必須セルを覆う配置を1つは持つため、全候補を展開すれば解は失われない。
単なる分岐順序であり、高い配置や難しいkickを候補表から消す理由にはならない。
実装索引: [PlacementCatalogCache.cs](../src/TetrioParity.Search/Structural/PlacementCatalogCache.cs)、
[IndexedStructuralMrv.cs](../src/TetrioParity.Search/Structural/IndexedStructuralMrv.cs)。

## P4. RequiredOccupiedの容量付き被覆不能

実装: [RequiredCellCapacityFeasibility.cs](../src/TetrioParity.Search/Structural/RequiredCellCapacityFeasibility.cs)。

未充填セル集合を `R = RequiredOccupied - occupied` とする。
残りの物理的なミノoccurrenceごとに、完全または過大近似された配置domainを渡す。
すでに占有された盤面と衝突する配置だけを安全に取り除き、次のネットワークを作る。

| 辺 | 容量 |
|---|---|
| source → occurrence `p` | そのdomainの単一配置が `R` に寄与できる最大セル数。最大4 |
| occurrence `p` → 必須セル `c` | domain中のいずれかの配置が `c` を覆える場合に1 |
| 必須セル `c` → sink | 1 |

実際の有効な完成構造が存在すると仮定する。その構造中で各必須セルを覆ったoccurrenceへ
セルを割り当てると、上のネットワークに `|R|` のフローが作れる。
各配置の実寄与はsource容量以下であり、実際に覆うセルへの辺はdomainの完全性により存在する。
したがって最大フローが `|R|` 未満なら、仮定した完成構造は存在しない。

この逆は成立しない。1つのoccurrenceの異なる配置からセルを混ぜることや、
未来の2ミノが重なることをネットワークは許している。
例として、同じO配置しか選べない2個のOでも、被覆容量上は `Possible` となり得る。
実配置の直積では重複して失敗するが、この偽陽性は意図した安全な緩和である。

同種ミノが2個ならsourceも2個であり、合計容量を1個分に縮めてはならない。
domainの走査やimmutable mask viewを共有しても、物理occurrenceの容量は共有・合算して失わない。
同一occurrence IDの重複は前提不明として `Inconclusive` にする。

`PieceCoverageDomain.IsComplete` は呼出し側の明示的な契約である。
sampling、beam、時間制限、途中のcatalog列挙を完全domainと宣言してはならない。
canonical catalog overloadは宣言された構造scope内で完全なcatalogだけを使う。
部分フローが不足していても、増加路探索を予算途中で止めた場合は `Inconclusive` とする。

## P5. 予定外の満行が不可避

実装補助: `SetupOrderFeasibility.HasForcedIntermediateFullRow`。
既存cursor/catalog/ordered verifierも、準備の確定盤面にある実満行を除外する。

現在占有 `B` と、終端より前に必ず占有されるセル `U` の和 `B ∪ U` が満行を含むなら、
どの準備順でもその行の最後の空きが準備中に埋まる。
消去なしで占有が増えるモデルでは、それを回避した完成順は存在しない。
対象外行だけでなく、終端Tより前に完成する対象行も中間clearとなる。

9セルだけでは最後の1セルを埋める義務がないので、不可避の消去とは証明できない。
「終端Tを置けば完成する行」は正しい終端clearであり、`U` に終端T footprintを含めてはならない。
まだ選んでいない任意の配置を全てORしたmaskも `U` ではない。全選択肢で必須なセルだけを使う。

## P6. 支持順subset DP

実装: [SetupOrderFeasibility.cs](../src/TetrioParity.Search/Structural/SetupOrderFeasibility.cs)。

固定された準備配置が最大6個なので、状態は置いた配置のsubsetで最大 `2^6 = 64` 個である。
各配置の外部直下セルを計算し、次のいずれかを満たすときだけ、その配置をsubsetへ加える。

- 自身が床に接している。
- 初期盤面が外部直下セルを占有している。
- すでに置かれた別の準備配置が外部直下セルを占有している。

自身のセルを自身の支持に数えない。初期盤面との衝突と準備配置同士の衝突は順序で修復できない。
盤面の全10×40セルを使い、低いenvelope外の支持や高い配置を失わない。

任意の実ロック列を考えると、各手は床またはその時点の外部セルで下移動を阻まれている。
その順にsubset遷移できるので、全subsetに到達しないなら実ロック列も存在しない。
DPが成功しても、そのposeまでSRSで移動できる保証はない。
中間満行もこのDPでは判定せず、別の実盤面検証へ残す。

既存 `ConstructionRelevanceValidator.HasStaticSupportOrder` はこの判定へ委譲する。
以前の「接地可能な配置を1個ずつ加える」処理も、非重複・単調支持の条件下では安全だが、
同じ接地条件を実piece順のDPでも共有できるように統合した。

この判定は固定された全準備集合、または独立成立を要求する宣言済み構造scopeに適用する。
未知の追加parkingなどが支持を供給し得る部分集合に対し、その追加分を含めずに
「物理的にどんな完成もない」と解釈してはならない。

## P7. 実piece-flow/HOLD順subset DP

`CheckPlanSupport` は、すでに生成・検証された `PieceFlowPlan` の各手のpiece種を固定してP6を行う。
occurrence IDは置く手番ではなく集合内の識別子であり、同種配置を全て交換可能に扱う。
初期flowを受け取らないこのAPIだけでは、HOLDの実在や使用可否を再証明しない。

`CheckPieceFlow` は初期の正本flowを受け取り、次を全てDP keyへ保持する。

- placed subset
- CURRENT
- NEXT index
- HOLDの既知性と内容
- HOLD availability
- locked piece count

遷移は [PieceFlowTransitions.cs](../src/TetrioParity.Search/PieceFlow/PieceFlowTransitions.cs) に集約し、
既存 `PieceFlowAnalyzer` と共有する。空HOLDはCURRENTを保存してNEXTを1個取り、
ロック後の通常spawnでもNEXTを1個進める。既知HOLD交換はNEXTを進めない。
最初のHOLD使用不可を守り、各ロック後には再び使用可能となる。1ターンに2回交換しない。
`requiredPlan` を指定した場合はpiece種だけでなくHOLD actionも一致させる。

実順序は共有遷移のいずれかをたどり、その手の種と一致する未配置templateをP6の接地条件で追加する。
最後にTを供給できる状態が1個もなく、関連する未知分岐も残っていない場合だけ不可能とする。
CURRENT不明、HOLD不明、必要NEXT欠落から未知ミノを作らず、否定が完了しなければ `Inconclusive` とする。
未知の別HOLD分岐があっても、既知CURRENT Tの必要条件を満たす証拠は `Possible` として残せる。
これは全HOLD scopeの探索完了証明ではない。

### 早いT終端への限定

既存 `OrderedConstructionVerifier` は、予定の終端より前に準備Tがclearした場合も
`EarlyTerminal` として返す契約を持つ。
全準備の支持順やpiece-flowが不可能でも、その前の短いT-Spinまで不可能とは限らない。
したがってsetupにTがある場合、全計画に対するpre-SRS hard pruneを呼出し側で適用しない。
DP API自体は全計画の必要条件として正しいが、早い終端を返す呼出し契約にはこのfail-openが必要である。

## 予算・取消・キャッシュの扱い

容量判定のworkはdomain候補と増加路探索の訪問、支持/flow判定はDP state訪問として数える。
途中のstate/work上限から `Impossible` は作らない。メモリ上限や入力scopeが不明な場合も同様である。
同一入力に対する完了済みの不可能証明だけがnegative cache候補となり、
時間切れ、取りこぼしたcatalog、未知HOLD、途中の増加路をno-goodとして保存しない。
keyは盤面や必要mask等の完全一致を条件にし、hash一致だけを証明として使わない。

通常の再帰探索にはCancellationTokenを渡し、判定途中でも明確に取消する。
resumable cursorは既存の1 Stepを原子的に完了してから取消を反映する。
Step途中でframeのEnteredだけが確定してchoicesが未作成の状態を残さないためであり、
有限のmatching workはそのStepのsoft時間超過として計測する。
これは途中計算を不可能として扱うこととは異なる。

## 有限oracleと反例の回帰

実装: [SafeFeasibilityTests.cs](../tests/TetrioParity.Search.Tests/SafeFeasibilityTests.cs)、
[SafeFeasibilityOracle.cs](../tests/TetrioParity.Search.Tests/SafeFeasibilityOracle.cs)。
oracleはproductionのmax-flow、subset DP、共有HOLD遷移を呼ばない。

| 対象 | 独立比較・反例 |
|---|---|
| 被覆 | 8,192のdomain/必須mask/初期占有ケース。全セル割当とmax-flowが一致し、実配置直積の解を失わない |
| 容量 | union・総容量だけでは発見できないHall不足、2個の同種ミノ、未来配置の重複を許す偽陽性 |
| 支持 | 1,024の盤面/最大6配置集合を全順列と比較。浮遊島、y=38、envelope外支持、逆順occurrence ID |
| HOLD | 3,024の完全既知入力。7種CURRENT、空/7種HOLD、使用可否、3種からなる長さ3のNEXT全組合せ |
| 固定計画 | 独立HOLD再生の各計画について、支持全順列・固定plan DP・実flow DPを比較 |
| 満行 | 0/6/39行の全1,024占有mask×4強制mask、計12,288ケースを全セル走査と比較。9セルは切らない |
| 未知・中断 | 不完全domain、重複ID、未知CURRENT/HOLD/NEXT、各work上限、事前取消、domain列挙中の取消 |

## Phase 8: kick遮蔽物の関連性

実7ミノTSTのO張り出しは先行kickを塞ぐために必要ですが、旧来の静的core/empty近傍だけでは
無関係と誤判定していました。`ConstructionRelevanceValidator.DependencyAnchor`は全potential
alternativeの回転前空き、支持候補、先行kick遮蔽セルを関連領域へ含めます。
この拡大は候補を残す方向だけに作用します。最後のremoval検証はCore reachabilityで
その配置を除いても本当に同じ終端spinを成立できるかを検査します。
独立forward oracleにも同じ規則を独立に組み立て、厳密に必要なkick屋根を残します。
これにより静的scopeが広がるため、旧40-result回帰fixtureは再びNodeLimitで終了します。
N1/N2完了と候補保持、上限遵守は維持し、N3の未探索をCompleteとは表記しません。

## Phase 9: prefix × kernelの結合フィルタ

この補助レーンでprefix前に除外するのは、初期占有とsuffix追加セル/必須空きの衝突、
または「不足支持＋消去行の不足」がprefixの4pセル容量を超える場合です。
初期セルは中間clearなしでは減らず、容量は過大近似なので候補を早まって除外しません。
prefix自身は全合法Core lockの有限DFSであり、高さ・hole・難しいkickを失敗条件にしません。

結合時にはprefix盤面に対する不足被覆、`CheckPlanSupport`、正確な残りflowでの
`CheckPieceFlow`を使います。保存SupportOrderの全辺を必須とはみなしません。
既存辺がなくても新prefixが別支持を提供できるためです。支持/flowのInconclusiveはfail openです。
回転入口の`finalBoard:true`は全suffix配置を加えた盤面でのみ使用し、全滅を除外します。
prefix＋suffixの全体は元rootの関連性・中間満行・SRS・spin・消去・parityで再検証します。
auxiliaryの打切りや重複表のevictionは不可能証明やroot依存negative memoになりません。

## Phase 10: queueとbeam境界は不可能証明ではない

9 queueのmissing-fill、回転数、投影hole/parity、初手新規性、pattern一致は優先順にのみ使います。
値がunknownでも除外せず、AnchorExactの継続を保証します。heuristic reservoirの非採択は
サンプリング範囲の制限であり、正本exact bucketのnegative memoにはしません。

Beam-Stackは各layerの全子を保持し、width区間を順に戻って再訪します。
次の有限StrictRelevant goal条件だけで子を除外します。

- 必須空き・終端footprintとの衝突は中間clearなしでは回復しない。
- 必須占有の未被覆が残りsetup数×4を超えれば、過大近似でも被覆できない。
- 全回転alternativeの単調条件が死亡した場合。支持の最終判定は最後のsetup後だけ行う。
- setup後の満行は、中間ライン消去禁止と矛盾する。
- goal envelope外はこの補助レーンの宣言scope外であり、全合法手順の不可能性は主張しない。

接地・SRSは共有Coreで列挙し、同一ordered親で同種同maskのposeラベルだけを重複排除します。
異なる順序・初手partitionを同一盤面だけで潰しません。高さ、hole、難しいkick、悪いparityは
不可能判定に使わず、資源上限や補助scope完了も完全性証明に変換しません。

## Phase 11: 完全状態DAGとpositive frontier

実装: [VerifiedPlanTrie.cs](../src/TetrioParity.Search/Planning/VerifiedPlanTrie.cs)、
[状態モデル](../src/TetrioParity.Search/Planning/VerifiedPlanTrieModels.cs)、
[PositiveFrontierDag.cs](../src/TetrioParity.Search/Planning/PositiveFrontierDag.cs)。

検証済みDAGのnode一致には10×40全盤面、不変の元NEXT列と消費index、CURRENT、
HOLD内容・既知性・使用可否、locked piece count、scope、完全なrule key、objective、
construction policyの値一致を要求する。hash一致や盤面の下部だけでは共有しない。
同じ将来状態でも、異なるミノ分割・置いた順序・初手・HOLD actionは別のordered witnessである。
これらはrelevance/removal、再利用すべき実初手、経路の集約に関係するため、node共有で失わない。
既存の同じedgeを通るshared-prefix、新edgeで既存nodeへ合流するtransposition、
完全経路の重複を別に数える。どのhitも未到達枝についての否定証拠ではない。

未完了prefixは、Beam cursorの共有Core BFSが実ロックを証明したreceiptに限る。
2手以上の準備prefixを対象とし、endpoint盤面/flow、残り深さ/turn列、goalの全maskと
envelope/終端条件、回転alternativeと生存bitsetを完全keyにする。元queue/rules/scope/policyは
indexの生存中に固定する。消費済みHOLD履歴はwitnessへ残し、同じ未来状態のkeyには混ぜない。
この証拠はprefixの合法性だけであり、未完成terminalが存在するとは証明していない。
容量は既定256 witness、0で無効、上限65,536のFIFOである。正の証拠のevictionは再計算を
許すだけで、不可能、探索済み、beam非採択の証明を作らない。

再利用境界は共通の[ExactLockBoundaryMatcher.cs](../src/TetrioParity.Search/Planning/ExactLockBoundaryMatcher.cs)
へ集約する。authoritativeな単一4セルlock、既知hidden cells、clear/garbageなし、
before/after全盤面とtetromino幾何、CURRENT/HOLDと使用可否、唯一に確定するHOLD action、
scope/policy/objective/rules一致を要求する。confidenceは未指定または有限の0.70〜1だけとする。
同種CURRENT/HOLDでNoneとSwapの両方が同じ観測へ一致するなら、明示actionなしには採用しない。
新NEXTは旧残りprefixを全て保存し、その後への正当な追加だけを許す。
session/revision/source時刻の系譜確認は既存coordinatorの責務である。

実初手とreceiptの最初のlockが一致すれば、それを除いた残りprefixの各直前盤面は元証拠と同じになる。
共有flow遷移でHOLDとqueueも一致するため、残り配置のID/turn/flowをrebaseして正のseedにできる。
ただし新rootの候補としては全残り手をordered verifierで再証明する。検証済みsuffixについても
同じ終端直前盤面、実消去行、終端後盤面を要求し、初手・残り個数・holes・parity・rankを更新する。
既知event-axisは物理node一致の代用品にせず、新rootで独立評価する。
固定well lower-bandの発見条件を失っても、それだけで既証明suffixを拒否しない。
独立に確認できないaxisはnullに保ち、scope/policy、envelope、relevance/removal、parking、
SRS、spin、実clear、parityの必要な再証明は省略しない。

root依存negative memo、structural stack、完了/未到達の結論、旧beamのdeferred境界は移さない。
`ReusedPositiveFrontiers`/`ReusedPrefixLocks`と後続検証結果は独立計測し、
従来の`ReusedStructuralStates`（0）や完全性証明へ読み替えない。

## Phase 11: 未知fresh spawnから既知HOLD Tへの終端条件

実装: [TerminalPrerequisiteRules.cs](../src/TetrioParity.Search/PieceFlow/TerminalPrerequisiteRules.cs)。
`UnknownFreshSpawnThenKnownHeldT`は一般の未知CURRENT stateを作る規則ではない。
既知の準備列を共有piece-flowで再生し、最後の合法setup actionで既知NEXTの末尾をちょうど消費し、
lock後のHOLDが既知Tとなる時だけ、HOLD交換による終端Tを1個付加する。
空HOLDなら追加で消費するNEXTも数え、lockによるHOLD再有効化を使う。
初期CURRENT不明、未知HOLDの内容推測、未知ミノの準備配置、2個以上の不足setupは許可しない。
`TryAdvanceAfterLock`の通常契約は変更せず、末尾の未知CURRENTを返す通常stateも作らない。

この候補を示すための十分条件は、実際の最後のsetup後の盤面を`B`として、
全7種`p`のCore spawnセル`S(p)`が盤内に収まり、`B ∩ S(p) = ∅`となることである。
Coreの`GetAbsoluteCells`とspawn定数から全7種のmaskを作り、候補の終端直前盤面で検査する。
root時点の空きやTだけのspawn判定では足りない。反例として(6,22)はTのspawnに含まれず、
Iのspawnには必要であるため、TのBFSが通っても未知Iの出現で失敗し得る。

全7種がspawnできれば、未知kindを選ばず、HOLDへ移して既知Tを出すことができる。
その後のTのSRS到達性・最終回転・spin・実clearは通常のCore証明を要求し、検索はこの終端で終わる。
これはmovementモデル内の証明であり、実入力の受付時刻や画像上のCURRENT/HOLD確定を新しく主張しない。
全7spawn条件の失敗はこの普遍保証付き終端を採用しない理由にはなるが、
特定の未知kindなら成立する別経路や探索全体の不可能性を証明しない。
`PieceFlowAnalysis`は`Incomplete / UnknownQueueSuffix`を維持し、資源停止や補助scope終了も
Complete/Certifiedへ昇格させない。既知配置だけのplanであることと入力scopeの完全性を分離する。

最後のsetup後の未知CURRENT endpointはverified DAGにもpositive DAGにも登録しない。
そこより前の完全既知prefixは保持できる。新NEXTでfresh CURRENTが既知になれば、
新rootのAnalyzerが生成したordinary planへ再bindし、古い終端条件を黙って削除しない。

回帰は[境界matcher](../tests/TetrioParity.Search.Tests/ExactLockBoundaryMatcherTests.cs)、
[verified DAG](../tests/TetrioParity.Search.Tests/VerifiedPlanDagTests.cs)、
[positive frontier](../tests/TetrioParity.Search.Tests/PositiveFrontierTests.cs)、
[終端条件](../tests/TetrioParity.Search.Tests/TerminalPrerequisiteTests.cs)で確認する。
NEXT5の実7手TSD/TSTを未知7種それぞれへ具体化した独立Core再生、同種HOLD/順序共有、
容量/FIFO、scope/flow/garbage拒否、新root再証明、1-state再開と取消も含む。
Phase 11 checkpointはSearch 435件を含む全10ランナー成功、Release警告0・エラー0だった。
この数はPhase 12の最終受入数ではない。Beam/prefixは既定OFF、全深さの補助scopeはprovisionalを維持する。
最終性能比較・受入状態・既定値は[HOLD7最終報告](HOLD7_FINAL_ACCEPTANCE.md)と
[benchmark文書](TSPIN_SEARCH_BENCHMARKS.md)を参照する。

## Phase 12: 表示・測定の境界

`SearchDiagnosticsPresentation`は全queue、safe pruning、各補助レーン、verified/positive DAGと
new-root再検証の既存snapshotを表示するだけで、新しい枝切り・順位・coverage判定を持たない。
`PieceFlowDiagnosticsPresentation`の最大8取引表示も、正本の取引解決やHOLD状態の変更ではない。
UI上の省略数、queueでの優先度、候補数、DAG hitは、未探索scopeの不可能証明にならない。
条件付き終端の表示は実際に使った終端にだけ付け、短いearly terminalへ未使用条件を引き継がない。

有限fixtureの独立Core再生はそのfixtureの合法性証拠であり、全盤面の完全性や速度保証ではない。
固定goalを注入した再利用機構の比較と、実goal列挙・全catalogを含む運用比較は区別する。
資源上限で未探索ならprovisionalのままにし、良好な実測値を理由にComplete/Certifiedへ昇格させない。

最後のSRS、最終回転証拠、spin分類、実clear、消去後盤面とパリティは、
これらの枝切りを通過した後も従来どおり正規verifierで検証する。
