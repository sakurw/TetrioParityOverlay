# T-Spin種別非依存の地形遷移理論

## 1. 結論

固定井戸かつ、T-Spinより下の各段が同一基準列だけ空いた9マス準充塡であり、実際に消えるラインが連続している範囲では、TSS・TSD・TSTを別々の遷移公式で処理する必要はありません。

全てのT配置は、次の一式で処理できます。

\[
\boxed{
p_{\mathrm{after}}
=
C_L\!\left(p_{\mathrm{before}}+t\right)
}
\]

ここで、

- \(p_{\mathrm{before}}\)：Tを固定する直前の地形のパリティ
- \(t\)：今回置くTミノ4セルのうち、計数領域に含まれるセルのパリティ寄与
- \(L\)：予定したTSS/TSD/TSTではなく、実際に消えたライン数
- \(C_L\)：連続ライン消去の作用

です。

\[
C_L(p)=
\begin{cases}
p & (L\text{ が偶数})\\[4pt]
-p+\begin{pmatrix}0\\1\end{pmatrix} & (L\text{ が奇数})
\end{cases}
\]

したがって、TSS・TSD・TSTは遷移計算器を選択する入力ではなく、実消去数から得られる表示用メタデータにできます。

---

## 2. 共通入力

一回のロック遷移を次で表します。

\[
E=(B^-,M,C,B^+)
\]

- \(B^-\)：Tを固定する直前の確定locked field
- \(M\)：固定されるTミノの4セル
- \(C\)：実際に消える行集合
- \(B^+\)：T固定、ライン消去、落下後の確定locked field

T-Spin Mini / Full、TSS / TSD / TSTというゲーム上の分類は、パリティ遷移の算出後に付与します。

---

## 3. 標準イベントフレーム

実際の消去行が連続し、

\[
C=\{d,d+1,\ldots,d+L-1\}
\]

であるとします。

Tを置く直前とライン消去後の両方で、標準イベントフレームを

\[
F_{\mathrm{event}}=(c,d)
\]

とします。

- \(c\)：下部準充塡領域に共通する唯一の穴列
- \(d\)：実際に消える最下段

同じ数値の基準段 \(d\) を前後で使うことで、消去前の最下消去段から、消去後に落ちてきた「元の最上消去段の1段上」へ基準を輸送したことになります。

次に追跡する屋根の基準段が \(d\) と異なる場合、その移動をT-Spin発火作用へ混ぜず、後述する `FrameRebaseTransition` として別に合成します。

---

## 4. 市松パリティ写像

フレーム \(F=(c,h)\) に対して、

\[
\Pi_F(B)=
\begin{pmatrix}
p_e\\p_o
\end{pmatrix}
\in\mathbb Z^2
\]

を既存のパリティ追跡と同じ方法で数えます。

1. 基準列 \(c\) は数えない。
2. \(y<h\) は数えない。
3. 左右へ独立した市松模様を置く。
4. 基準段の物理外側端を \(+1\) 色とする。
5. 空色位置の占有セルを \(+1\)、黄色位置を \(-1\) として合計する。
6. 幅が偶数列の側、幅が奇数列の側の順に並べる。
7. raw整数差を保持し、表示時だけmod 4を取る。

---

## 5. T配置の寄与

\[
p_0=\Pi_{c,d}(B^-)
\]

とします。

Tを置いた直後、まだラインを消していない盤面を

\[
B^\star=B^-\cup M
\]

とすると、

\[
t=\Pi_{c,d}(B^\star)-\Pi_{c,d}(B^-)
\]

です。

実装ではTミノ4セルだけを既存の重み関数で評価すれば求められます。

- 基準列上のTセル：0
- 基準段より下のTセル：0
- 空色位置：\(+1\)
- 黄色位置：\(-1\)

---

## 6. 共通遷移式

### 6.1 偶数本消去

\[
L\equiv0\pmod2
\]

なら、

\[
p_1=p_0+t
\]

です。

標準イベントフレーム上のPT変換は、

\[
g_{\mathrm{event}}=(t,0,0)
\]

となります。

TSDはこの一例です。T-Spin Zeroを明示フレーム付きで扱う場合も、ライン消去作用そのものはこの側です。

### 6.2 奇数本消去

\[
L\equiv1\pmod2
\]

なら、

\[
p_1=-(p_0+t)+
\begin{pmatrix}0\\1\end{pmatrix}
\]

です。

したがって、

\[
p_1=-p_0+
\left(
\begin{pmatrix}0\\1\end{pmatrix}-t
\right)
\]

となり、PT変換は、

\[
g_{\mathrm{event}}
=
\left(
\begin{pmatrix}0\\1\end{pmatrix}-t,\;1,\;0
\right)
\]

です。

TSSとTSTはどちらもこの同じ奇数本消去分岐を使います。両者の違いは、T配置 \(M\)、その寄与 \(t\)、実際の消去行、発火後盤面に表れます。

---

## 7. PT群と4状態射影

一般のPT変換を、

\[
g=(z,r,j)
\]

とし、

\[
p'=z+(-1)^rS^jp
\]

とします。

\[
S=
\begin{pmatrix}
0&1\\1&0
\end{pmatrix}
\]

です。

固定井戸の標準イベントフレームでは \(j=0\) ですが、型としては保持します。

\[
q=p_e+p_o\pmod4
\]

\[
\sigma=z_e+z_o\pmod4
\]

とすると、

\[
q'=(-1)^rq+\sigma\pmod4
\]

です。

- \(r=0\)：\(R_\sigma\)
- \(r=1\)：\(F_\sigma\)

T-Spin種別からクラスを決めず、配置と実消去結果から毎回算出します。

---

## 8. 発火作用と次地形へのRebaseを分離する

現在のTSD/TST別コードでは、発火そのものと、次の屋根の高さ・基準段選択が混ざりやすくなります。

これを二つに分けます。

### Event transition

```text
BeforeBoard at frame (c,d)
→ T lock + actual contiguous clear
→ AfterBoard at frame (c,d)
```

### Frame rebase

```text
AfterBoard at frame (c,d)
→ the same AfterBoard at next terrain frame (c,hNext)
```

最終作用は、

```text
total = Compose(rebase, event)
```

です。

`hNext`が複数ある場合は、候補を全て返します。一つへ無条件に決めません。

---

## 9. 直接再計数を正本にする

式による予測値とは別に、シミュレーション済みの消去後盤面から、

\[
p_{1,\mathrm{recount}}=\Pi_{c,d}(B^+)
\]

を直接再計数します。

\[
p_{1,\mathrm{predicted}}
=
C_L(p_0+t)
\]

とraw整数値で一致することを確認します。

- 表示結果の正本：直接再計数
- PT式：遷移クラス抽出、キャッシュ、整合性検証

とします。

盤面全体は最大400セルなので、種別別の複雑な遷移分岐を維持するより、直接再計数の方が安全です。

---

## 10. 共通の手順

```text
1. Tを置く直前の確定盤面を得る。
2. Tの最終4セルを盤面へ置く。
3. 完成した行を実際に検出する。
4. 実際の消去・落下をシミュレーションする。
5. 消去行が連続していることを確認する。
6. d = 最下消去行、L = 実消去数とする。
7. 下部準充塡から唯一の基準列cを得る。
8. EventFrame = (c,d)とする。
9. p0 = Π(BeforeBoard)を数える。
10. t = Tの4セルの寄与を数える。
11. Lの偶奇だけでEventTransformを作る。
12. predicted = Apply(EventTransform,p0)を計算する。
13. recounted = Π(AfterBoard)を直接数える。
14. predictedとrecountedをraw整数で照合する。
15. q、σ、Rk/Fkを求める。
16. 次地形フレーム候補へRebaseし、総変換を得る。
17. 実消去数をSingle/Double/Tripleとして結果へ付与する。
18. T-Spin Mini/Fullは別のSpinEvidenceから結果へ付与する。
```

---

## 11. 共通変換として扱わない条件

次の場合も消去後状態の直接再計数はできますが、初期版では一つの再利用可能なPT変換へ押し込みません。

- 消去行が非連続
- 計数領域内の生存セルが、位置によって異なる偶奇本数だけ落下する
- 基準列が一意でない
- 発火前後で井戸を移動する
- 下部の9マス準充塡条件を満たさない
- 次地形のフレームが一意でない

結果は `DirectRecountOnly`、`Ambiguous`、`OutOfScope`、`Invalid` のいずれかとしてfail closedにします。

---

## 12. 実装上の原則

1. `TssTransitionCalculator`、`TsdTransitionCalculator`、`TstTransitionCalculator`を遷移計算の正本にしない。
2. TSD/TST固有の形状検出器は、候補列挙の最適化として残してよい。
3. 全候補を最終的に同じ `UnifiedTerrainTransitionEngine`へ渡す。
4. `ClearedRows.Count`は表示用種別の導出に使えるが、そのenumで数式を選ばない。
5. 実消去行、置いたTセル、前後盤面、前後フレームを正本にする。
6. 概形と実消去数が違っても同じ経路で処理する。
7. 現行TSD/TSTのgolden結果が一致するまで旧経路を削除しない。
