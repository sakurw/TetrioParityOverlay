# PT群・TST拡張の代数コア

## 実装範囲

この文書は、将来TST候補を評価するために追加したPR 1相当の代数コアを定義する。
現行の`CheckerboardParityAnalyzer`、最深列による軸選択、基準段選択、UI表示は変更しない。
TST候補検出、SRS到達性、実在屋根とP/X/E/Oの対応付けもこの段階では行わない。

実装は`TetrioParity.Core.ParityTracking`名前空間に置く。

## raw状態

基準列を除いた左右領域のうち、幅が偶数の側と奇数の側の市松差を

```text
p = (p_even, p_odd) in Z^2
```

とする。`Even`と`Odd`は盤面列番号の偶奇ではなく、領域幅の偶奇を表す。
`PtVector`はraw整数差を保持し、生成時にmod 4へ丸めない。

表示や有限状態検証だけが明示的に`PtAlgebra.ReduceModulo4`、
`ApplyModulo4`、`ComposeModulo4`を使用する。C#の負剰余をそのまま使わず、
常に`0..3`へ正規化する。

## PT変換

変換を

```text
g = (z, r, j)
z = (z_even, z_odd) in Z^2
r = rowFlip in Z2
j = sideSwap in Z2
```

とする。`V4Element.RowFlip`が`r`、`V4Element.SideSwap`が`j`に対応する。
作用は次の順で行う。

```text
Apply(g, p) = z + (-1)^r * SwapIfNeeded(j, p)
```

未知の`V4Element`ビットは演算時に拒否する。

## 合成順序

APIは適用順を名前だけで誤解しないよう、次の形に固定する。

```csharp
PtAlgebra.Compose(PtTransform after, PtTransform before)
```

戻り値は`after(before(p))`である。`after=(z,r,j)`、
`before=(w,u,v)`とすると、

```text
translation = z + (-1)^r * SwapIfNeeded(j, w)
rowFlip     = r xor u
sideSwap    = j xor v
```

となる。rawの`Compose`はtranslationをmod 4へ丸めない。

線形部分`L=(-1)^r S^j`は自己逆なので、逆元は

```text
Inverse(z,r,j) = (-Lz, r, j)
```

である。

## PT4

表示用有限群は

```text
PT4 = (Z/4Z)^2 semidirect-product V4
```

であり、translation 16通りとV4 4通りの計64元を持つ。
raw PT変換と別の暗黙モードにはせず、名前に`Modulo4`を含むAPIを呼んだ場合だけ
有限化する。

## q射影

二成分を次の4状態へ射影する。

```text
q = (p_even + p_odd) mod 4
q=0 -> A0
q=1 -> A1
q=2 -> B0
q=3 -> B1
```

`ProjectedParity.Group`はq=0/1を`GroupA`、q=2/3を`GroupB`とし、
`Phase`は`q mod 2`とする。

PT変換の射影は次の符号付きアフィン変換になる。

```text
Sign   = rowFlip ? -1 : +1
Offset = (z_even + z_odd) mod 4
q'     = Sign*q + Offset mod 4
```

side swapは成分和を変えないため、この射影では消える。ただし完全なPT変換から
`SideSwap`を削除してよいという意味ではない。

射影変換の合成も`after(before(q))`順である。

```text
sign   = sign_after * sign_before
offset = offset_after + sign_after * offset_before mod 4
```

`ProjectedParity`はq=0..3だけ、`ProjectedTransform`はSign=+1/-1かつ
Offset=0..3だけを受理する。値型の`default(ProjectedTransform)`も安全に使えるよう、
射影の単位元`(+1, 0)`として表現される。

## 既存TSDとの照合

添付状態表の二つのTSDは次のPT変換として表せる。

```text
even-height TSD: z=(1,-1), rowFlip=0, sideSwap=0
                   (p_even,p_odd) -> (p_even+1,p_odd-1)

odd-height TSD:  z=(1,0), rowFlip=1, sideSwap=0
                   (p_even,p_odd) -> (1-p_even,-p_odd)
```

偶数段上げTSDはqをそのまま保存する。奇数段上げTSDは`q'=1-q`となる。
どちらもGroupA/GroupBを保存する。

## P/X/E/O

P/X/E/Oは、明示された変換前後フレームから求めた射影が`Sign=-1`だった場合だけ
利用できる別名である。

| class | Offset | q作用 | PTTグループ作用 |
|---|---:|---|---|
| P | 1 | `q'=1-q` | 常に維持 |
| X | 3 | `q'=3-q` | 常に交換 |
| E | 0 | `q'=-q` | 入力qが偶数なら維持 |
| O | 2 | `q'=2-q` | 入力qが奇数なら維持 |

`PttProjection.TryToTstOddFrameClass`はSign=+1で`false`を返し、
`ToTstOddFrameClass`は同じ条件で例外を投げる。呼び出し側は用途に応じて選択できる。

`TstOddFrameClass`という型名は将来のTST表示境界に合わせたものだが、分類そのものは
任意のSign=-1射影へ適用できる。実際に奇数段上げTSDの射影もPに一致する。

## 重要な制約

- 「TSTは3ライン消去だからrowFlip=1」と決めない。
- rowFlipは変換前後の基準段・基準列を含むフレームから将来のresolverが算出する。
- P/X/E/Oを具体的な屋根名や品質色へ割り当てない。
- Pは良い、Xは悪いという意味ではない。
- raw差を捨ててqやmod 4だけを内部正本にしない。
- TST候補、軸、基準段、到達性はこの代数コアから推測しない。

品質の許容集合は添付JSONではmod 4 residueとして定義されているが、PR 1では
既存UIの品質判定を変更しない。添付JSONは製品実装のruntime設定ではなく、
Core.Testsが数式実装を照合するテスト専用oracleとして使用する。

## 検証

`TetrioParity.Core.Tests`では次を総当たりする。

- PT4 64元の一意性、閉包、単位元、逆元、結合法則
- 64 x 64 x 16通りの合成と作用の一致
- 完全PT作用とq射影の一致、射影合成の保存
- 8種類の射影変換と各8個のPT4原像
- 添付JSONにあるTSD全32遷移とA/B保存
- P/X/E/O全16写像とSign=+1の拒否
