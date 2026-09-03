# パリティ状態・遷移クラスの譜面集

## 1. 読み方と保証範囲

全譜面はFumen v115として生成し、同梱のdecoderによるround-trip検証を行っています。

状態代表譜面は全て次の共通フレームを使います。

```text
基準列：5列目（zero-based x=4）
基準段：5段目（zero-based y=4）
基準段より下の4段：5列目だけ空いた9マス準充塡
```

状態代表のI色セルは市松模様の \(+1\) 位置、O色セルは \(-1\) 位置を見やすく示すために使っています。パリティ計算で重要なのはミノ色ではなく占有位置です。

クラスは単独地形ではなく**前後地形の変換**です。そのため、実クラス例は必ず2ページで示します。

```text
1ページ目：発火前盤面 + Tの最終配置
2ページ目：実際のライン消去・落下後
```

Fumenはパリティの基準列・基準段を保存しないため、この文書のフレーム情報と合わせて読んでください。

---

## 2. 全16状態を一つの譜面で見る

ページ順：

```text
αα, αβ, αγ, αδ, βα, ββ, βγ, βδ, γα, γβ, γγ, γδ, δα, δβ, δγ, δδ
```

- [全16状態をFumen for mobileで開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%409gD8AeI8AeI8AeI8AeE8JeAgH8gwhxeAAA6gwhzeAA%3FA6gQaQpQaxeAAAzgwhGewSyeAAA8gwhxeAAA6gwhzeAAA6g%3FQaQpQaxeAAA1gwhEewSyeAAA8gwhxeAAA6gwhzeAAA6gQaQ%3FpQaxeAAAzgQaQpQaEewSyeAAA8gwhxeAAA6gwhzeAAA6gQa%3FQpQaxeAAA)
- Fumenコード：`v115@9gD8AeI8AeI8AeI8AeE8JeAgH8gwhxeAAA6gwhzeAA?A6gQaQpQaxeAAAzgwhGewSyeAAA8gwhxeAAA6gwhzeAAA6g?QaQpQaxeAAA1gwhEewSyeAAA8gwhxeAAA6gwhzeAAA6gQaQ?pQaxeAAAzgQaQpQaEewSyeAAA8gwhxeAAA6gwhzeAAA6gQa?QpQaxeAAA`

---

## 3. 16状態の個別譜面

| 状態 | (偶数列側, 奇数列側) | q状態 | 地形品質 | 直接リンク | Fumenコード |
|---|---:|---|---|---|---|
| αα | (0,0) | A0 | 整っている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%409gD8AeI8AeI8AeI8AeE8JeAgH) | `v115@9gD8AeI8AeI8AeI8AeE8JeAgH` |
| αβ | (0,1) | A1 | 整っている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%408gwhD8AeI8AeI8AeI8AeE8JeAgH) | `v115@8gwhD8AeI8AeI8AeI8AeE8JeAgH` |
| αγ | (0,2) | B0 | 片側が乱れている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%406gwhAewhD8AeI8AeI8AeI8AeE8JeAgH) | `v115@6gwhAewhD8AeI8AeI8AeI8AeE8JeAgH` |
| αδ | (0,3) | B1 | 片側が乱れている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%407gQpAeD8AeI8AeI8AeI8AeE8JeAgH) | `v115@7gQpAeD8AeI8AeI8AeI8AeE8JeAgH` |
| βα | (1,0) | A1 | 整っている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40zgwhIeD8AeI8AeI8AeI8AeE8JeAgH) | `v115@zgwhIeD8AeI8AeI8AeI8AeE8JeAgH` |
| ββ | (1,1) | B0 | 整っている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40zgwhHewhD8AeI8AeI8AeI8AeE8JeAgH) | `v115@zgwhHewhD8AeI8AeI8AeI8AeE8JeAgH` |
| βγ | (1,2) | B1 | 片側が乱れている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40zgwhFewhAewhD8AeI8AeI8AeI8AeE8JeAgH) | `v115@zgwhFewhAewhD8AeI8AeI8AeI8AeE8JeAgH` |
| βδ | (1,3) | A0 | 片側が乱れている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40zgwhGeQpAeD8AeI8AeI8AeI8AeE8JeAgH) | `v115@zgwhGeQpAeD8AeI8AeI8AeI8AeE8JeAgH` |
| γα | (2,0) | B0 | 片側が乱れている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40zgwhAewhGeD8AeI8AeI8AeI8AeE8JeAgH) | `v115@zgwhAewhGeD8AeI8AeI8AeI8AeE8JeAgH` |
| γβ | (2,1) | B1 | 片側が乱れている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40zgwhAewhFewhD8AeI8AeI8AeI8AeE8JeAgH) | `v115@zgwhAewhFewhD8AeI8AeI8AeI8AeE8JeAgH` |
| γγ | (2,2) | A0 | 両側が乱れている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40zgwhAewhDewhAewhD8AeI8AeI8AeI8AeE8JeAgH) | `v115@zgwhAewhDewhAewhD8AeI8AeI8AeI8AeE8JeAgH` |
| γδ | (2,3) | A1 | 両側が乱れている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40zgwhAewhEeQpAeD8AeI8AeI8AeI8AeE8JeAgH) | `v115@zgwhAewhEeQpAeD8AeI8AeI8AeI8AeE8JeAgH` |
| δα | (3,0) | B1 | 整っている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%400gQpHeD8AeI8AeI8AeI8AeE8JeAgH) | `v115@0gQpHeD8AeI8AeI8AeI8AeE8JeAgH` |
| δβ | (3,1) | A0 | 整っている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%400gQpGewhD8AeI8AeI8AeI8AeE8JeAgH) | `v115@0gQpGewhD8AeI8AeI8AeI8AeE8JeAgH` |
| δγ | (3,2) | A1 | 片側が乱れている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%400gQpEewhAewhD8AeI8AeI8AeI8AeE8JeAgH) | `v115@0gQpEewhAewhD8AeI8AeI8AeI8AeE8JeAgH` |
| δδ | (3,3) | B0 | 片側が乱れている | [開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%400gQpFeQpAeD8AeI8AeI8AeI8AeE8JeAgH) | `v115@0gQpFeQpAeD8AeI8AeI8AeI8AeE8JeAgH` |

---

## 4. R0～R3 / F0～F3の実T-Spin代表例

次の例は、各クラスを実際のT配置とライン消去で実現した代表例です。

検証した条件：

- 基準列は5列目
- 基準段は5段目
- T-Spinより下の4段は同一穴列の9マス準充塡
- Tの3-corner条件を満たす
- 標準SRS四分の一回転でspawnから到達可能
- 最後の有効操作を回転にできる
- R系は実際に連続2ライン、F系は実際に連続1ラインを消去
- 前後盤面のrawパリティ、PT変換、q射影が一致

- [8クラスを一つの譜面で開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40igA8FeC8CeH8AeI8AeI8AeI8AeI8AeE8JeF3IvhAAA%3FAjgA8EeD8CeF8AeA8AeD8xelXBvhAAAAfgA8LeH8AeB8AeE%3F8xelVBvhAAAAhgA8GeB8CeE8AeB8AeF8xelWBvhAAAAjgA8%3FOeB8AeB8AeD8xelXBvhAAAAsgA8AAEeC8AeRLQpC8xeVcBv%3FhAAAAhgA8QeC8AAQpE8xetWBvhAAAAsgQLIeRpE8xe1aBvh%3FAAAA)
- ページ順：`R0前→後, R1前→後, R2前→後, R3前→後, F0前→後, F1前→後, F2前→後, F3前→後`
- Fumenコード：`v115@igA8FeC8CeH8AeI8AeI8AeI8AeI8AeE8JeF3IvhAAA?AjgA8EeD8CeF8AeA8AeD8xelXBvhAAAAfgA8LeH8AeB8AeE?8xelVBvhAAAAhgA8GeB8CeE8AeB8AeF8xelWBvhAAAAjgA8?OeB8AeB8AeD8xelXBvhAAAAsgA8AAEeC8AeRLQpC8xeVcBv?hAAAAhgA8QeC8AAQpE8xetWBvhAAAAsgQLIeRpE8xe1aBvh?AAAA`

| クラス | 実消去 | p0→p1 | q0→q1 | z | T配置 | 直接リンク | Fumenコード |
|---|---|---|---|---|---|---|---|
| R0 | TSD | (-2, 1) → (-1, 0) | 3 → 3 | (1, -1) | reverse @ (4, 5) | [前後2ページを開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40igA8FeC8CeH8AeI8AeI8AeI8AeI8AeE8JeF3IvhAAA%3FA) | `v115@igA8FeC8CeH8AeI8AeI8AeI8AeI8AeE8JeF3IvhAAA?A` |
| R1 | TSD | (0, -1) → (0, 0) | 3 → 0 | (0, 1) | reverse @ (5, 5) | [前後2ページを開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40jgA8EeD8CeH8AeH8AeI8AeI8AeI8AeE8Jel3IvhAAA%3FA) | `v115@jgA8EeD8CeH8AeH8AeI8AeI8AeI8AeE8Jel3IvhAAA?A` |
| R2 | TSD | (3, 0) → (1, 0) | 3 → 1 | (-2, 0) | reverse @ (1, 5) | [前後2ページを開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40fgA8LeH8AeL8AeI8AeI8AeI8AeE8Jel1IvhAAAA) | `v115@fgA8LeH8AeL8AeI8AeI8AeI8AeE8Jel1IvhAAAA` |
| R3 | TSD | (2, 0) → (1, 0) | 2 → 1 | (-1, 0) | reverse @ (3, 5) | [前後2ページを開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40hgA8GeB8CeH8AeJ8AeI8AeI8AeI8AeE8Jel2IvhAAA%3FA) | `v115@hgA8GeB8CeH8AeJ8AeI8AeI8AeI8AeE8Jel2IvhAAA?A` |
| F0 / E | TSS | (0, 0) → (0, 0) | 0 → 0 | (0, 0) | reverse @ (5, 5) | [前後2ページを開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40jgA8OeE8AeH8AeI8AeI8AeI8AeE8Jel3IvhAAAA) | `v115@jgA8OeE8AeH8AeI8AeI8AeI8AeE8Jel3IvhAAAA` |
| F1 / P | TSS | (2, 0) → (-1, 0) | 2 → 3 | (1, 0) | spawn @ (4, 4) | [前後2ページを開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40sgA8FeC8CeH8AeI8AeI8AeI8AeE8JeV8IvhAAAA) | `v115@sgA8FeC8CeH8AeI8AeI8AeI8AeE8JeV8IvhAAAA` |
| F2 / O | TSS | (2, 1) → (-1, 0) | 3 → 3 | (1, 1) | right @ (3, 5) | [前後2ページを開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40hgA8QeC8AeJ8AeI8AeI8AeI8AeE8Jet2IvhAAAA) | `v115@hgA8QeC8AeJ8AeI8AeI8AeI8AeE8Jet2IvhAAAA` |
| F3 / X | TSS | (-2, 1) → (0, 0) | 3 → 0 | (-2, 1) | spawn @ (1, 4) | [前後2ページを開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%40rgA8JeK8AeI8AeI8AeI8AeE8Je16IvhAAAA) | `v115@rgA8JeK8AeI8AeI8AeI8AeE8Je16IvhAAAA` |

### 重要な注意

上表は各クラスを実現する**一つの具体例**です。同じ見た目の屋根が常に同じクラスになることを意味しません。

クラスは毎回、

```text
実際のT配置
実消去行
発火前後のフレーム
発火前後の盤面
```

から算出してください。

---

## 5. 各抽象クラスの全4入力写像

各リンクは8ページです。

```text
1→2：q=0
3→4：q=1
5→6：q=2
7→8：q=3
```

これはクラスの全入力写像を可視化するための代数的代表であり、8ページが一続きの合法T-Spin手順であることを意味しません。

| クラス | 条件 | 4入力の写像 | 直接リンク |
|---|---|---|---|
| R0 | r=0, σ=0 | A0→A0 / A1→A1 / B0→B0 / B1→B1 | [全4入力を開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%409gD8AeI8AeI8AeI8AeE8JeAgHvhAAAA8gwhxeAAAmg%3FwhUeQaxeAAAmgQaSewhAewhxeAAAmgwhAewhQeQaAeQaxeA%3FAAmgQaAeQaReQpyeAAAlgQpUewSyeAAA) |
| R1 | r=0, σ=1 | A0→A1 / A1→B0 / B0→B1 / B1→A0 | [全4入力を開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%409gD8AeI8AeI8AeI8AeE8JeAgHmgwhHfAAAmgQaUewh%3FxeAAAmgwhAewhSeQaxeAAAmgQaAeQaQewhAewhxeAAAlgQp%3FTeQaAeQaxeAAAlgwSUeQpyeAAA7gwSyeAAA) |
| R2 | r=0, σ=2 | A0→B0 / A1→B1 / B0→A0 / B1→A1 | [全4入力を開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%409gD8AeI8AeI8AeI8AeE8JeAgHmgwhAewhFfAAAmgQa%3FAeQaSewhxeAAAlgQpVeQaxeAAAlgwSTewhAewhxeAAA6gQa%3FAeQaxeAAA7gQpyeAAAmgwhTewSyeAAA) |
| R3 | r=0, σ=3 | A0→B1 / A1→A0 / B0→A1 / B1→B0 | [全4入力を開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%409gD8AeI8AeI8AeI8AeE8JeAgHlgQpIfAAAlgwSVewh%3FxeAAA8gQaxeAAA6gwhAewhxeAAAmgwhSeQaAeQaxeAAAmgQ%3FaTeQpyeAAAmgwhAewhRewSyeAAA) |
| F0 / E | r=1, σ=0 | A0→A0 / A1→B1 / B0→B0 / B1→A1 | [全4入力を開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%409gD8AeI8AeI8AeI8AeE8JeAgHzgD8AeE8xeAAAzgDA%3FAeDAwDxeAAAbgQpWeD8AeD8Q4xeAAAbgwSWeDAAeBAwDAAw%3FDxeAAAcgwhAewhTeD8AeB8Q4A8Q4xeAAAcgQaAeQaTeDAAe%3FCAQLAAxeAAAcgwhVeD8AeC8wwA8xeAAA) |
| F1 / P | r=1, σ=1 | A0→A1 / A1→A0 / B0→B1 / B1→B0 | [全4入力を開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%409gD8AeI8AeI8AeI8AeE8JeAgHcgwhVeD8AeE8xeAAA%3FcgQaVeDAAeDAwDxeAAAzgD8AeD8Q4xeAAAzgDAAeBAwDAAw%3FDxeAAAbgQpWeD8AeB8Q4A8Q4xeAAAbgwSWeDAAeCAQLAAxe%3FAAAcgwhAewhTeD8AeC8wwA8xeAAA) |
| F2 / O | r=1, σ=2 | A0→B0 / A1→A1 / B0→A0 / B1→B1 | [全4入力を開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%409gD8AeI8AeI8AeI8AeE8JeAgHcgwhAewhTeD8AeE8x%3FeAAAcgQaAeQaTeDAAeDAwDxeAAAcgwhVeD8AeD8Q4xeAAAc%3FgQaVeDAAeBAwDAAwDxeAAAzgD8AeB8Q4A8Q4xeAAAzgDAAe%3FCAQLAAxeAAAbgQpWeD8AeC8wwA8xeAAA) |
| F3 / X | r=1, σ=3 | A0→B1 / A1→B0 / B0→A1 / B1→A0 | [全4入力を開く](https://knewjade.github.io/fumen-for-mobile/#?d=v115%409gD8AeI8AeI8AeI8AeE8JeAgHbgQpWeD8AeE8xeAAA%3FbgwSWeDAAeDAwDxeAAAcgwhAewhTeD8AeD8Q4xeAAAcgQaA%3FeQaTeDAAeBAwDAAwDxeAAAcgwhVeD8AeB8Q4A8Q4xeAAAcg%3FQaVeDAAeCAQLAAxeAAAzgD8AeC8wwA8xeAAA) |

---

## 6. 機械検証内容

`fumen_examples.json`には譜面コード、リンク、前後盤面、パリティ値、PT変換、SRS最終回転前状態を格納しています。

生成時には次を確認しました。

1. 空盤面コードが既知の`v115@vhAAgH`と一致。
2. 4段9マス井戸が既知の`v115@9gI8AeI8AeI8AeI8KeAgH`と一致。
3. 全生成コードをdecodeし、元の盤面・T操作・発火後盤面と一致。
4. 16状態のrawパリティとmod 4が指定値と一致。
5. 実クラス例の固定井戸、3-corner、標準SRS到達性、最終回転、実消去数を確認。
6. \(p_1=z+(-1)^rp_0\) と \(q'=(-1)^rq+\sigma\) を確認。
