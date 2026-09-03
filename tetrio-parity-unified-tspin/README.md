# T-Spin種別非依存・地形遷移成果物

## 読む順序

1. `UNIFIED_TSPIN_TRANSITION_THEORY.md`
2. `CODEX_PROMPT_UNIFY_TSPIN_TRANSITIONS.md`
3. `FUMEN_EXAMPLES.md` または `fumen_examples.html`
4. `fumen_examples.json`
5. `FUMEN_VALIDATION.md`

## 要点

- TSS/TSD/TSTは遷移計算の分岐条件ではありません。
- 共通式は `p_after = C_L(p_before + t)` です。
- 実消去行、Tの4セル、前後盤面、前後フレームを正本にします。
- 発火作用と次地形へのフレーム移動を分離します。
- 譜面の実クラス例は、固定井戸、3-corner、標準SRS最終回転、実消去数、PT式を機械検証済みです。
- クラスは単独地形ではなく、前後地形間の変換です。
