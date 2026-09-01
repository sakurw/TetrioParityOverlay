# TETR.IO Parity Overlay — TSD/TST拡張共有資料

**作成日:** 2026-09-01  
**対象リポジトリ:** `sakurw/TetrioParityOverlay`  
**目的:** 現行の単列TSD向けパリティ表示を壊さず、TSTを含む地形候補について、ユーザーが「現在の地形」「候補を選んだ後の状態」「継続可能性」を一目で判断できるようにする。

---

## 0. この資料の扱い

### 既に確定している部分

- 市松パリティ差を左右別に持つ状態 \(p=(p_e,p_o)\)。
- 変換群を \(\mathbb Z^2\rtimes V_4\) として扱うこと。
- 表示用に各成分を mod 4 とし、\(0,1,2,3\) を \(\alpha,\beta,\gamma,\delta\) に対応させること。
- ABABC氏の記事にある偶数段上げTSD・奇数段上げTSDの16状態遷移。
- 二つのPTTグループが
  \[
  q=p_e+p_o\pmod4
  \]
  によって \(q\in\{0,1\}\) と \(q\in\{2,3\}\) に分かれること。
- 一般のPT変換を \(q\) 上の8種類のアフィン作用へ射影できること。
- `rowFlip = 1` の場合に、作用を P/X/E/O の4種類へ分類できること。

### まだ確定していない部分

- 具体的なTST屋根名・屋根画像と P/X/E/O の対応表。
- 全ての合法TSTを少数の屋根クラスへ最小化できるか。
- 7-bag、HOLD、SRS到達性まで含めた「継続保証」。
- TSS、ドネイト、空中TST、井戸移動、180度回転を含む完全版。

したがって、P/X/E/Oを「既知の屋根タイプ」としてハードコードしてはいけない。まず候補ごとにPT変換を算出し、その投影結果としてクラスを出す。

---

# 1. 共有用まとめ

パリティ追跡理論は、盤面を基準列で左右に分割し、左右それぞれの市松模様の二色差を追跡する理論である。

偶数列側・奇数列側の二色差を

\[
p=
\begin{pmatrix}
p_e\\
p_o
\end{pmatrix}
\in\mathbb Z^2
\]

とする。実戦表示では mod 4 を取り、

| 値 | 表示 |
|---:|:---:|
| 0 | α |
| 1 | β |
| 2 | γ |
| 3 | δ |

とする。

「乱れていない」とする公開理論上の基準は、偶数列側が \(0,1,-1\)、奇数列側が \(0,1\) であること。mod 4では次の色分けになる。

- **水色:** 両側とも許容範囲
- **黄色:** 片側だけ許容範囲外
- **赤橙:** 両側とも許容範囲外

この色は「必ず積める／必ず詰む」の判定ではない。市松パリティに基づく地形負担の指標である。

既存のTSD遷移は次の二つ。

\[
T_{\mathrm{even}}(p_e,p_o)=(p_e+1,p_o-1)
\]

\[
T_{\mathrm{odd}}(p_e,p_o)=(1-p_e,-p_o)
\]

これらによって16状態は二つの閉じたグループへ分かれ、TSDだけではグループ間を移動しない。

TSTへ拡張するときは、単に「3ライン消去だから奇数反転」としてはいけない。変換は、基準段・基準列の前後フレームを含めて \(\mathbb Z^2\rtimes V_4\) の元として求める。

---

# 2. 全く知らない人向けの説明

## 2.1 何を数えているのか

盤面のマスを市松模様に塗る。ここでいう空色・黄色はテトリミノの色ではなく、計算用の仮想色である。

井戸として使う1列を基準列にし、その列自体を数えず、左側と右側を別々に見る。各側で、

\[
\text{空色セル上のブロック数}
-
\text{黄色セル上のブロック数}
\]

を計算する。

その値を4で割った余りだけ残す。左右のうち、幅が偶数列の側を先、幅が奇数列の側を後に並べる。

例:

\[
(0,1)\rightarrow\alpha\beta
\]

## 2.2 なぜ4で割るのか

Tミノ1個による市松パリティの変化と、\(+1\) と \(-1\) の違いを残しつつ、状態数を有限の16個にできるため。

## 2.3 何が「良い」のか

パリティが整っているほど、局所的な段差や角を追加で必要としにくい。ただし、パリティだけではミノ順、穴への到達性、SRSキック、地形の高さを判定できない。

そのため、オーバーレイでは次の二つを分離する。

1. **現在のパリティ品質:** 水色／黄色／赤橙
2. **選択した運用内での継続性:** 継続保証／条件付き／既知経路なし／対象外

## 2.4 二つのグループとは何か

\[
q=p_e+p_o\pmod4
\]

とする。

- \(q=0,1\): グループA
- \(q=2,3\): グループB

さらに、グループ内のどちらの状態かを位相として持つ。

| q | 短縮表示 |
|---:|:---:|
| 0 | A0 |
| 1 | A1 |
| 2 | B0 |
| 3 | B1 |

A/Bだけでは一部のTST作用を区別できないため、TST対応時は最低でもA0/A1/B0/B1の4状態が必要になる。

---

# 3. 数学モデル

## 3.1 PT群

変換を

\[
g=(z,r,j)
\]

と書く。

- \(z=(z_e,z_o)\in\mathbb Z^2\): ブロック追加・除去等による平行移動
- \(r\in\mathbb Z_2\): 市松色を反転するか
- \(j\in\mathbb Z_2\): 偶数列側・奇数列側を交換するか

交換行列を

\[
S=
\begin{pmatrix}
0&1\\
1&0
\end{pmatrix}
\]

とすると、状態への作用は

\[
g\cdot p=z+(-1)^rS^jp
\]

である。

積は、`after ∘ before` の順序で

\[
(z,r,j)(w,u,v)
=
\left(
z+(-1)^rS^jw,\;
r+u,\;
j+v
\right)
\]

となる。後ろ二成分は mod 2。

実装では演算順序事故を避けるため、`Then` ではなく `Compose(after, before)` を推奨する。

## 3.2 表示用の有限化

内部の原本は \(\mathbb Z^2\rtimes V_4\) とする。表示と総当たり検証では、

\[
\mathrm{PT}_4=(\mathbb Z/4\mathbb Z)^2\rtimes V_4
\]

を使用する。

現在地形の16状態はPT変換群そのものではなく、\(R,J\) の履歴を捨てた左商集合として理解する。

## 3.3 q射影

\[
q(p)=p_e+p_o\pmod4
\]

\[
\sigma(g)=z_e+z_o\pmod4
\]

とすると、

\[
q(g\cdot p)=\sigma(g)+(-1)^rq(p)\pmod4
\]

となる。成分交換 \(j\) は和に影響しないので消える。

この射影により、mod 4 PT群の64変換を、4点上の符号付きアフィン変換8種類へ圧縮できる。

---

# 4. TSTのP/X/E/O分類

## 4.1 適用条件

P/X/E/Oは、算出済みPT変換の `rowFlip r = 1` に対する別名である。

**TSTだから r=1 と決め打ちしてはいけない。**

\(r\) は、消去ライン数だけでなく、

- 変換前の基準段
- 変換後の基準段
- ライン消去後の落下
- 次の屋根へ基準段を移した量

の組合せで決まる。

候補の変換を求めた結果 `r=1` なら、\(\sigma\) により次の4クラスになる。

| クラス | σ | 作用 | PTTグループ |
|:---:|---:|---|---|
| P | 1 | \(q'=1-q\) | 常に維持 |
| X | 3 | \(q'=3-q\) | 常に交換 |
| E | 0 | \(q'=-q\) | qが偶数なら維持 |
| O | 2 | \(q'=2-q\) | qが奇数なら維持 |

## 4.2 r=0の場合

`rowFlip r = 0` なら、

\[
q'=q+\sigma
\]

であり、P/X/E/Oという名称を流用しない。内部表現は常に

```text
ProjectedTransform(Sign, Offset)
```

とし、

- `Sign = +1` when `r = 0`
- `Sign = -1` when `r = 1`
- `Offset = σ`

を正本にする。

## 4.3 具体的な屋根との対応

屋根タイプ名だけからクラスを決めない。次の組を「屋根遷移」として扱う。

```text
(変換前の局所地形,
 Tの最終配置とキック,
 消去行,
 変換前フレーム,
 変換後フレーム,
 変換後の局所地形)
```

見た目の異なる二つの屋根でも、PT変換と後続遷移が同じなら同じクラスへ統合できる。逆に同じ通称の屋根でも、フレームや残骸が異なれば別クラスになる。

---

# 5. TST候補の固定井戸をどう決めるか

## 5.1 最深列を使わない

現行の `deepest-surface-leftmost-v1` は標準単列TSD用の決定規則である。TSTでは、無関係な低い列を選ぶ可能性があるため、TST候補の軸決定には使わない。

## 5.2 標準TST-v1の幾何学的定義

縦向きTミノの3セルが並ぶ列を `spineColumn = c` とする。3連続行を \(d,d+1,d+2\)、Tの張り出し方向を \(s\in\{-1,+1\}\) とする。

T設置前に、次を満たす候補を列挙する。

- 行 \(d\) の空きは \((c,d)\) だけ
- 行 \(d+2\) の空きは \((c,d+2)\) だけ
- 行 \(d+1\) の空きは \((c,d+1)\) と \((c+s,d+1)\) だけ
- 縦向きTがこの4セルを埋める
- 設置後に正確に3ライン消える
- 候補セルが盤面内にある

このとき、

\[
\boxed{\text{TSTの基準列}=c}
\]

とする。

## 5.3 SRS到達性

静的な穴形だけでTST成立と判定しない。

- 現在のactiveがTなら、追跡中の位置・回転からSRSで到達できるか検証
- 直前ロックの検証なら、最終回転、最後の成功操作、キック番号を保存して確認
- active情報がない静的モードは `GeometryOnly` と明示

180度回転はルーム設定でキックが変わりうるため、初期版では対象外にするか、キック表を設定可能にする。

## 5.4 基準段

標準TSTの消去行を \(d,d+1,d+2\) としたとき、現在地形を上側だけ直接数えるフレームとしては、

\[
r_{\text{roof}}=d+3
\]

が自然である。

ただし、PT変換を抽出するときは、変換前フレームと変換後フレームを明示的に別々に持つ。`d+3`をすべての用途へ暗黙流用しない。

## 5.5 複数候補

候補が複数ある場合は左端を自動採用しない。全候補を評価する。

- 全候補が同じ品質・同じ継続判定: `Confirmed`
- 一部だけ良い: `Conditional`
- 全候補が悪い: `NoKnownRoute`
- 候補の前提が満たせない: `OutOfScope`
- 盤面認識が不十分: `Unknown`

---

# 6. 二つのPTTグループは継続可能か

## 6.1 パリティ遷移グラフ上

既存の偶数段上げTSDと奇数段上げTSDだけなら、グループA・グループBの双方にサイクルがある。したがって、

\[
\boxed{\text{両グループともパリティ遷移上は継続可能}}
\]

である。

ただし、グループAの方が水色状態を多く含む。これは「Bが継続不能」という意味ではない。

## 6.2 TST追加後

- P型だけを許す: A/Bは別々に継続
- X型を許す: A/Bを行き来する継続サイクルを作れる可能性がある
- E/O型を許す: A/Bだけでは不足し、A0/A1/B0/B1が必要
- 具体的な屋根列がサイクルを持つかは、局所地形遷移グラフの強連結成分で検証する

## 6.3 「継続可能」の三段階

混同を避けるため、実装では次を区別する。

1. `ParityClosed`  
   パリティ状態グラフ上で許可集合から出ない。

2. `GeometryViable`  
   実際の局所地形遷移にサイクルまたはサイクルへの到達路がある。

3. `BagRobust`  
   7-bagとHOLDを含む許容ミノ順すべてに対し、継続戦略が存在する。

最初のリリースで保証できるのは1まで。2は屋根オートマトン完成後、3はゲーム探索完成後に追加する。

---

# 7. 現状追跡できない地形

## 7.1 現行アプリで対象外

現行仕様は標準的な下向き単列TSDの直上を直接再計算するモデルであり、次は対象外。

- TST
- TSS
- 特殊オーバーハング
- 空中Tスピン
- ドネイト
- 下穴・ガーベジ穴を基準列として選ぶ処理
- 井戸移動
- TSD・Quad以外を含む複雑なライン消去列
- 一本の基準列で左右へ明確に分割できない地形

## 7.2 提案するTST-v1でも対象外

- 非連続3ライン消去
- 複数のTST候補があり、候補ごとに結果が異なるのに選択根拠がない場合
- TSTより下に複数穴・浮遊セルがあり、局所依存領域を有限に閉じられない場合
- 途中で基準列を変更するTST・ドネイト
- 180度キック規則が未設定
- active/ghost/lockedの分離が不確実
- `HistoryLost`区間をまたぎ、消去前後の対応が証明できない
- TST後の後処理が局所ウィンドウ外へ依存する場合
- 4-wide Ren

## 7.3 パリティだけでは判定できないもの

次はPT群を完全に実装しても、パリティだけでは確定できない。

- Tが穴へ到達できるか
- 必要ミノがNEXT/HOLDにあるか
- 屋根処理の最短手数
- 地形高によるトップアウト危険
- SRSキックの成立
- 7-bag全順列での継続保証

これらは局所地形オートマトンまたは探索器が必要。

---

# 8. リポジトリへの実装方針

## 8.1 現行構造を維持する部分

現行の `CheckerboardParityAnalyzer` は、確定盤面から軸・基準段・左右差を直接再計算している。この方式は同期復旧後にもドリフトしにくいため、既存TSD表示の正本として維持する。

現行挙動を変更せず、新しい解析を並列に追加する。

## 8.2 追加する型

```csharp
public readonly record struct PtVector(int Even, int Odd);

[Flags]
public enum V4Element : byte
{
    Identity = 0,
    RowFlip = 1,
    SideSwap = 2,
}

public readonly record struct PtTransform(
    PtVector Translation,
    V4Element LinearPart);

public readonly record struct ParityFrame(
    int AxisColumn,
    int ReferenceRow);

public readonly record struct ProjectedParity(
    int Q,
    PttGroup Group,
    int Phase);

public readonly record struct ProjectedTransform(
    int Sign,   // +1 or -1
    int Offset  // 0..3
);

public enum TstOddFrameClass
{
    Preserve,            // P
    Exchange,            // X
    PreserveOnEvenPhase, // E
    PreserveOnOddPhase,  // O
}
```

`TstOddFrameClass`への変換は `RowFlip` が立っている場合だけ許可し、それ以外では例外または `null` を返す。

## 8.3 追加するコンポーネント

| コンポーネント | 責務 |
|---|---|
| `FrameAwareParityAnalyzer` | 明示された軸・基準段でraw差とmod4を計算 |
| `PtAlgebra` | 合成、逆元、作用、mod4化 |
| `PttProjection` | q、A/B、位相、符号付きアフィン作用 |
| `ITSpinCandidateDetector` | 候補を一つに決めず列挙 |
| `StandardTstCandidateDetector` | 3連続行・縦Tのv1幾何 |
| `TSpinReachabilityValidator` | SRS到達性 |
| `FrameTransitionResolver` | 前後フレームからR/J成分を決める |
| `PtTransitionExtractor` | シミュレーション前後から平行移動成分を算出 |
| `RoofCanonicalizer` | 平行移動・左右反転等で屋根を正準化 |
| `ContinuationGraph` | 局所地形遷移 |
| `ViabilityAnalyzer` | SCC・生存可能核 |
| `TerrainAssessmentEngine` | UI向けに候補評価を統合 |

## 8.4 追跡モデルの追加情報

`LockResult`には、T-spin判定のため次を追加する。

```csharp
RotationState FinalRotation;
GridPoint FinalOrigin;
bool LastSuccessfulActionWasRotation;
RotationTransition? LastRotation;
int? KickIndex;
```

既存利用箇所を壊さないよう、別record `SpinEvidence` を追加して `LockResult`から参照する設計でもよい。

## 8.5 解析結果

```csharp
public enum AssessmentCertainty
{
    Confirmed,
    Conditional,
    Unknown,
    OutOfScope,
}

public enum ContinuationLevel
{
    ParityClosed,
    GeometryViable,
    BagRobust,
    NoKnownRoute,
    NotEvaluated,
}

public sealed record TerrainAssessment(
    ParityAnalysis CurrentParity,
    ProjectedParity Projection,
    IReadOnlyList<SpinCandidateAssessment> Candidates,
    AssessmentCertainty Certainty,
    ContinuationLevel Continuation,
    string TheoryProfileVersion);
```

## 8.6 UI表示

主表示:

```text
水色  A0
TST候補: P
継続: parity-closed
```

候補不一致時:

```text
黄色  A1
TST候補: E / X
継続: 条件付き
```

制約外:

```text
現在値: αδ
TST判定: 対象外
理由: 複数井戸・候補不一致
```

P型を自動的に緑、X型を自動的に赤にしない。P/XはPTTグループ作用であり、現在の水色／黄色／赤橙とは別軸。

---

# 9. Codexの実装順序

## PR 1: 代数コア

- `PtVector`
- `PtTransform`
- `PtAlgebra`
- `ProjectedParity`
- `ProjectedTransform`
- 64元の総当たりテスト
- 既存TSD16状態表のテスト
- UI変更なし

## PR 2: 明示フレーム解析

- `FrameAwareParityAnalyzer`
- 現行 `CheckerboardParityAnalyzer` と同じフレームを与えたときの一致テスト
- 軸・基準段の候補列挙API
- UI変更なし

## PR 3: TST幾何候補

- `StandardTstCandidateDetector`
- 3連続行の空きセル条件
- 候補を全件返す
- SRS到達性は別フラグ
- デバッグ画面に候補軸・消去行だけ表示

## PR 4: TST変換抽出

- 候補をシミュレーション
- 前後フレームを明示
- `r,j,z`を算出
- q射影を算出
- `r=1`のときだけP/X/E/O表示
- 実屋根名のハードコード禁止

## PR 5: オーバーレイ

- 現在品質色
- A0/A1/B0/B1
- 候補ごとのProjectedTransform
- 確定／条件付き／不明／対象外

## PR 6以降: 継続オートマトン

- 局所依存領域を定義
- 屋根遷移を列挙
- 対称性で正準化
- 強連結成分を計算
- `GeometryViable`を表示
- 最後に7-bag/HOLDゲームを追加

---

# 10. 受け入れテスト

1. `PT4`の64元で閉包・単位元・逆元・結合法則を総当たり確認する。
2. `Apply(Compose(g,h),p) == Apply(g,Apply(h,p))` を全組合せで確認する。
3. q射影が合成を保存することを全組合せで確認する。
4. 偶数段上げTSDの16遷移がJSON表と一致する。
5. 奇数段上げTSDの16遷移がJSON表と一致する。
6. どちらのTSDもA/Bグループを変更しない。
7. P/X/E/Oの4写像がSVG・JSON・コードで一致する。
8. `r=0`の変換にP/X/E/Oを付与できない。
9. TST候補の軸が最深列ではなくTスパイン列になる。
10. 複数候補の結果が異なるとき `Confirmed` を返さない。
11. `HistoryLost`区間をまたぐTSTを確定扱いしない。
12. 既存のTSDテストと表示が無変更で通る。

---

# 11. Codexへ渡すときの禁止事項

- 「3ライン消去 = rowFlip 1」とハードコードしない。
- `deepest-surface-leftmost-v1`をTST軸の決定に流用しない。
- 一つの盤面で複数候補があるのに左端を無条件採用しない。
- P/X/E/Oを地形品質色として扱わない。
- 実在屋根名とP/X/E/Oの対応を検証なしに登録しない。
- raw差を捨ててmod4値だけを内部正本にしない。
- 現行TSD挙動をTST対応と同時に書き換えない。
- `Unknown`と`OutOfScope`を「悪い地形」に丸めない。

---

# 12. 添付ファイル

- `parity_flow_tsd_tst.svg`: 正確なベクター状態遷移図
- `parity_flow_tsd_tst_preview.png`: SVGの確認用PNG
- `parity_transition_tables.json`: 実装・テスト用の状態表
- `CODEX_IMPLEMENTATION_PROMPT.md`: Codexへ直接渡す指示
- `SOURCES.md`: 理論と現行実装の参照元

---

# 13. 参照元

- ABABC, 「パリティ追跡理論 入門」  
  https://note.com/ababc_note/n/n61fe741ecc9d
- Ogonek:Macron, 「パリティ追跡の入り口（パリティ追跡理論 #1）」  
  https://note.com/ogonek_macron/n/n3ba9b36b49ba
- Ogonek:Macron, 「塗り方の定義とライン消去の扱い（#2）」  
  https://note.com/ogonek_macron/n/n46e7a56372a3
- Ogonek:Macron, 「扱いたい操作とアフィン変換（#3）」  
  https://note.com/ogonek_macron/n/n16cb392cd1ab
- Ogonek:Macron, 「パリティ追跡群の剰余（#6）」  
  https://note.com/ogonek_macron/n/n9e6520f80d74
- Ogonek:Macron, 「パリティと群作用（#9）」  
  https://note.com/ogonek_macron/n/n64d434491eee
- Ogonek:Macron, 「czさんのプレーから考えるパリティ追跡理論の運用方法」  
  https://note.com/ogonek_macron/n/nb0c2323e0064
- `sakurw/TetrioParityOverlay`  
  https://github.com/sakurw/TetrioParityOverlay
