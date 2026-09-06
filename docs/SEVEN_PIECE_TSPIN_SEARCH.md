# 最大7ミノT-Spin探索のレーンと完全性

## 入力と共通条件

使用上限は終端Tを含む1..7ミノです。CURRENT、既知NEXT prefix、HOLD内容と
使用可否はpiece-flow正本から受け取り、未知ミノを補完しません。
全候補で実HOLD順、共有CoreのSRS到達性、最終回転とkick証拠、spin/mini分類、
実消去行、消去後盤面、パリティを検証します。準備中のライン消去は禁止です。
候補が5件揃うことと、探索scopeが完了することは別です。

## Phase 6までの実装

| レーン | 範囲 | 完了条件 |
|---|---|---|
| N1 immediate | CURRENT T、既知HOLD T交換、空HOLD経由のNEXT先頭T | 全合法Tロックの有限BFSと全HOLD分岐が既知 |
| N2 exact | 準備1個の全合法ロック → 終端Tの全合法ロック | 既知2ミノ計画のcursor全消費と全HOLD分岐が既知 |
| N3..7 structural | 宣言されたStrictRelevant / ExactOneParking等の構造scope | 全goal・構造・順序が完了し、非厳密な制限がない |

N2は`TwoPieceExactLayer`が所有し、構造的な関連性・固定well・goal sampling・beamを
条件にしません。任意の準備ミノをBFSで実証して盤面へ合成し、満行なら中間clearとして
除外します。`LockedPlacementSimulator`は既存のT専用契約のまま、終端Tにだけ使います。
無関係なOを先に置くTSDや、Oの張り出しを使うkick TSTも対象です。

N2を専用化したため、構造policyの比較テストはN3（O parking、必要なZの屋根、終端T）へ
移しました。元のDFS・MITM・relevance・parking検証は削除していません。
明示的に注入した旧構造explorerは単体契約のテスト用として残しますが、集約器だけの
差し替えでは通常探索のN2物理scopeを狭めません。

## 停止・再開・診断

N1の有限BFSが初期候補を作り、その実時間を同じ要求budgetへ計上します。
N2 cursorはplan、準備lock、終端lockの位置を保持し、sessionではN3..7・DB・heuristicと
round-robinで進みます。BFS一回は原子的な有限処理なのでsoft time quantumを一回分だけ
超える可能性があります。固定待機や100msの人工sleepではありません。
state/ordered/result予算、CPU、cache、resident estimateにN2の実作業を含めます。

N1の`ImmediateTSpinDiagnostics`は供給元と実消去段数ごとに次を報告します。

- source plans / reachable locks / rotation-ended locks
- spin-valid / clear-valid / parity-evaluated
- candidate-retained / candidate-displayed

物理BFSを共有する供給元のカウンタは論理的な各供給計画の診断であり、合計を
実BFS回数とは解釈しません。未提供の注入診断は0件を捏造せず`?`です。
N2は計画完了数、setup/mid-clear、terminal/rotation/spin/clear/parity、cache/BFS、
表示前の実候補数を別に記録します。候補プールは64件、表示はdistinct first move Top 5です。
全件の完全性検証には表示後の集合ではなく、独立oracleと全検証経路のtrieを用います。

未知HOLD、未知CURRENT、未知NEXTの別分岐、時間・state・memoryの打切りはProvisionalです。
例としてCURRENT Tが既知でも、空HOLDで未知NEXTを取り得るなら全HOLD scopeは未完了です。
既知Tの候補を消さず、未知分岐の不完全性を別に示します。

## 検証と後続範囲

N1はCore BFS＋全行collapseの独立カウンタと照合し、非回転、T-Spin Zero、
非対応movement/spin、3供給元とT/T交換を含めます。
N2は21盤面、7種の準備ミノ×180可否、HOLDの全供給・反復、1 work itemごとの再開、
取消とcallback中断を独立Core oracleで比較します。sessionはN1/N2全21盤面の経路集合・rank・
Top 5を照合し、一括探索の各objectiveと集約器注入も同じ物理scopeを検証します。

Phase 7では回転alternativeと[安全枝切り](TSPIN_SEARCH_PRUNING_PROOFS.md)を追加しました。
Coreの逆回転入口をgoalに保持し、必要空きの単調衝突で全候補が死亡した時だけ除外します。
未来の支持・先行kick遮蔽物・parkingの追加で成立し得る入口は保留します。
行寄与signature cache、被覆max-flow、支持/HOLD順subset DPは必要条件であり、
通過しても表示前のCore reachability・spin・実消去・parity検証を省略しません。

Phase 8では[production DB](PRODUCTION_PATTERN_DB.md)を追加しました。明示した有限構築grammarの
全5,040入力から1,413形を生成し、全2..7深さ×TSD/TST×Strict/Oneの24区分を保持します。
従来113形を残した標準catalogは1,526形です。2-parkingは別の1,291形で常にProvisionalです。
runtimeは(depth, clear)ごとのembedding cursorをround-robinで保持し、浅いTSSへの偏りを避けます。
候補は実CURRENT/NEXT/HOLDから再結合し、全手をCoreで再検証します。

## Phase 9: ordered prefix × terminal kernel

`OrderedPrefixCursor`は共有Core BFSで実際に置ける2〜3手を前向きに列挙します。
各手のCURRENT/HOLD actionとNEXT消費は`PieceFlowTransitions`で確かめ、満行なら準備を続けません。
占有盤面＋完全なpiece-flow stateをcanonical化しますが、異なるミノ分割・配置順・HOLD履歴は
別のordered witnessとして残します。同じmaskの非T姿勢ラベルだけの重複はまとめられます。
正の重複表をFIFOで捨てても再計算が増えるだけで、negative memoにはなりません。

`OrderedPrefixKernelSearch`は残りplanの多重集合で既存DBのsuffix templateを引きます。
prefixが、元rootには足りなかった`RequiredExistingSupport`を実際に補ってよいため、
全構造のDB検索とは異なる結合です。新しいKernelモデルや既存MITMのboolean分岐は導入しません。
prefix盤面で空きと不足セル、実支持順、残りのCURRENT/NEXT/HOLD順、完成後の回転入口を再確認します。
保存された支持辺は元のwitness固有なので、別のprefix支持がある場合の普遍的必須条件にはしません。
prefixにparkingが必要なら許可数内の部分集合を試し、元rootで関連性と配置除去の証明をやり直します。

最後はprefix＋suffixの全配置集合を元rootの`OrderedConstructionVerifier`へ渡します。
同種ミノの交換で検証器が別の合法順序を返す場合も、その実証された全経路を返します。
未検証suffixを手作業で継ぎ足してverified pathにはしません。パリティも実消去後盤面から再評価します。

深さ×TSD/TST×prefix長をround-robinで進め、embedding列挙・prefix DFS・join・parking候補・
未公開の検証済み経路をslice越しに保持します。sessionでは独立generatorの5番目のslotです。
DBレーンと同時ONならindexを共有し、メモリを二重計上しません。BFS cacheから追い出された
列挙結果も、cursorが参照中ならfrontierメモリへ計上します。

既定の補助上限はprefix最大3手、250,000 work states、100,000 join checks、frontier推定16MiB、
正の重複表256 witnessです。BFSは有限の原子処理で、slice/state上限を一回分超える可能性があります。
work/join/memory打切りと有限補助scope完了を区別し、このレーン単独ではComplete/Certifiedを証明しません。
`EnableOrderedPrefixKernel`は現段階で既定OFFです。旧レーンの予算と既定設定を無断で置換しません。

suffixだけのテストDBで、元のDBレーンは7ミノ候補0件、prefix結合はTSD 9経路・TST 1経路を検証しました。
固定planのTSDは432 prefix state、6 joins、13,935 work states、6 ordered calls、
TSTは1,389 prefix state、2 joins、19,342 work states、2 ordered callsです。
これは限定fixtureの作業量で、標準全DBを使う速度比較ではありません。
同じ小さなsuffix DBで実piece-flow列挙の17計画を使っても、標準補助上限内の14,067 work statesで
9経路を検証して有限補助scopeを完了しました。
3-prefix、実HOLD、prefix parking、残りNEXT順不一致、unknown/spawn障害、1-step再開、取消も検査します。
N2用の独立Core oracleは既定の「正確に2手」条件を維持しつつ、明示指定した3/7手の再生にも再利用しました。

Phase 10以降のmulti-queue、Beam-Stack、未完了frontier rerootは
[段階別記録](HOLD7_IMPLEMENTATION_LOG.md)で追跡します。
現時点のsuffix再利用には旧固定well条件が残り、一部の新N2合法経路が再利用対象から落ちます。
その場合も新rootで再探索し、未検証の候補を引き継ぎません。この制約はPhase 11の対象です。
