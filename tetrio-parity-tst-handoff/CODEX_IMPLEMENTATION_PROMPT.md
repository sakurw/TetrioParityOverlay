# Codex実装指示: TETR.IO Parity OverlayのPT群・TST拡張

対象: `sakurw/TetrioParityOverlay` の `main`

まず `TETRIO_PARITY_TST_HANDOFF.md`、`parity_transition_tables.json`、
`parity_flow_tsd_tst.svg` を読んでください。

## 目的

現行の単列TSD向け解析を維持したまま、PT群
\(\mathbb Z^2\rtimes V_4\) の代数コアと、TST候補を将来追加できる
フレーム明示型APIを導入してください。

## 今回の実装範囲

PR 1相当だけを実装してください。

1. `TetrioParity.Core`に次を追加する。
   - `PtVector`
   - `V4Element`
   - `PtTransform`
   - `PtAlgebra`
   - `ProjectedParity`
   - `ProjectedTransform`
   - `PttProjection`
2. raw整数差を正本とし、mod 4は明示的な変換でのみ使用する。
3. 作用を
   `z + (-1)^rowFlip * SwapIfNeeded(p)`
   として実装する。
4. 合成APIは適用順を明記した
   `Compose(PtTransform after, PtTransform before)`
   とする。
5. \(q=(p_e+p_o)\bmod4\) を実装し、
   `q=0,1 -> GroupA`, `q=2,3 -> GroupB`,
   `phase=q%2` とする。
6. `ProjectedTransform`は `Sign ∈ {+1,-1}` と `Offset ∈ 0..3` を持つ。
7. P/X/E/Oへの変換は `Sign=-1` の場合だけ許可する。
8. 現行 `CheckerboardParityAnalyzer`、軸選択、基準段選択、UIは変更しない。

## 必須テスト

- PT4の64元に対する閉包・単位元・逆元。
- 全PT4元と全16状態について、合成と作用の整合。
- q射影が作用と一致。
- `parity_transition_tables.json`にあるTSD偶数・奇数の全16遷移。
- 両TSDがPTTグループを保存。
- P/X/E/Oの4写像。
- `Sign=+1`をP/X/E/Oへ変換しようとした場合の拒否。
- 既存全テストが通ること。

## 禁止

- TST候補検出やUIを今回同時に実装しない。
- 「TSTは3段消去だからrowFlip=1」とハードコードしない。
- P/X/E/Oを実在屋根名へ割り当てない。
- 既存TSDロジックの結果を変更しない。

## 完了条件

- `dotnet test`相当の既存テストと新規テストがすべて成功する。
- 公開型へXMLコメントを追加する。
- `docs/PARITY_GROUP_EXTENSION.md`に数式、合成順序、q射影、注意事項を書く。
- 変更ファイル一覧と設計判断を最終報告する。
