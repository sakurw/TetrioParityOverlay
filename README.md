# TETR.IO Parity Overlay

TETR.IO の表示と設定済み操作キーをリアルタイムに観測し、左右の屋根タイプ
（`α / β / γ / δ`）と解析軸の列番号を表示する Windows 向けツールです。メイン
アプリでは、確定盤面の下向きTSD直上から毎回算出した基準段も確認できます。
確定したT配置では、TSM/TSS/TSD/TSTを実消去数とMini/Fullから表示し、共通遷移エンジンが直接
再計数した発火後の左右状態、R/Fクラス、イベント軸・基準段へ表示を切り替えます。
さらに確定盤面とCURRENT/NEXT/HOLDから、終端Tを含む最大1～7ミノの自動T-Spin構築を
非同期探索し、異なる現在手を発火後パリティで順位付けした`PARITY BEST`を表示します。

> **使用範囲:** TETR.IO の Community Rules は、優位性を与える第三者製
> ユーティリティ／assistance tool を禁止しています。本ツールは、許可された
> ソロ、リプレイ、開発・検証用途だけで使用してください。競技・マルチプレイ
> 対戦中には使用しないでください。起動時にもこの制限の確認を求めます。
>
> 本プロジェクトは非公式であり、TETR.IOおよびoskとは提携していません。

## Pattern DBを読む・手入力で追加する

メイン画面の「探索設定」→「DBを表示・追加…」から、内蔵1,526形（従来113形＋本番1,413形）の図解・詳細表示、
盤面と配置手順の手入力、成立確認、独自DBの保存・探索への適用ができます。
画面内の「使い方」タブと、例・JSON形式・CLI操作を含む
[Pattern DB操作ガイド](docs/PATTERN_DB_EDITOR_GUIDE.md)を参照してください。
TFDBの50,867ページから、成立検証・不要セル削除・既存形との重複除外を経た83形を追加しています。
[TFDB取込の内訳・最小化・画面変更](docs/TFDB_PATTERN_IMPORT.md)に、再現コマンドと対象範囲を記載しています。

## 実装済みのリアルタイム経路

- 復元済みで可視の TETR.IO クライアント領域を GDI `BitBlt` で毎秒60回を
  目標に BGRA32 キャプチャ
- 容量1の `Channel` と `DropOldest` により、処理が追いつかない場合は古い
  フレームを捨てて最新画像を解析
- フル画像を容量1のChannelへ渡す前に、capture observerが可視盤面10 x 20を同期
  サンプリングし、時刻順の小型evidenceを最大360件保持。フル画像が捨てられても
  中間盤面の合法配置復元に必要な証拠は残す
- クライアント画像の全幅から、5個のNEXT列に対応する盤面に加えて、下辺・四辺と
  10 x 20周期格子を独立に証明できる盤面も検出。有効候補が複数ある場合はNEXTの
  有無やconfidenceより画面座標を優先し、最も左の盤面を選択。NEXTらしい色列だけで
  盤面枠がない候補や、内部格子のない長方形UIは除外する。通常は自動検出だけで動作し、
  ずれる環境では認識パネルの「盤面を指定」で画像上の10 x 20領域を固定できる
- 同じ解像度のままリプレイ表示が変わる場合にも、重い全幅探索を毎frame実行せず
  最大20 Hz（約50 ms間隔）で再検証し、後から現れた左側の有効盤面へ切り替える。
  NEXT由来と格子由来の同じ盤面は位置2セル・cell size 0.25セルまでの検出揺れを
  同一視する。別盤面候補は3回連続で同じ候補が得られた時だけ`LayoutRevision`を進め、
  切替前後のNEXT、盤面evidence、内部盤面を分離する。確定した切替時は`HistoryLost`を
  一度通知してvisual lineageを安全に再seed。自動モードのRetry時もlayoutを破棄して再探索。
  周期格子だけでなく最下段の左右壁と床下での格子終了を確認し、隠し段やフッターによる
  1段ずれの候補を除外する。手動指定中は選択した盤面範囲をRetry後も維持する
- 同梱の `assets/skins/mino_skin.png` から7種それぞれの暗部・基調色・ハイライト
  色を学習し、OKLab距離と勝者マージンで色を判別
- キャプチャ開始前に構築する32,768要素のRGB555 LUTで、実行時の画素分類を高速化
- 高信頼度のNEXT変化は最初の取得フレームで採用し、曖昧な場合だけ次フレームで
  整合を確認
- 設定されたゲーム操作だけを、選択したTETR.IOウィンドウが前面にある間だけ取得
- NEXTとキー入力によるSRS盤面は候補に限定し、入力予測からパリティを公開しない
- NEXTシフトでは旧NEXT先頭を新CURRENTとして追跡し、固定ミノは前回確定盤面から
  全7種の合法配置を画像差分へ照合して一意に復元
- 動いているactive/ghostの画像からCURRENTの種類を取得しない。画像側のactive/ghost解析は
  固定盤面へ混入させないためのmask・盤面仮説にだけ使用する。CURRENTは確定済みNEXTの
  1件シフト、受理済みHard Drop、既知のHOLD状態だけから更新する。初回NEXT自体はCURRENTでは
  ないが、Hard Drop後または空HOLD後は、それまでのNEXT先頭を新CURRENTへ因果的に昇格する
- `QueueEpoch`、Hard Drop入力世代、合法画像の`BoardRevision`を別IDで管理し、
  visual lineageが一意な次盤面を証明した時点で入力到着順に依存せず原子的に確定
- commit gateで親`BoardRevision`が欠けた合法観測は順序回復のためbufferするが、4件目でも
  親が来なければ`HistoryLost`へ有限遷移。最新の合法盤面を再seedし、その観測の証明不能な
  ライン消去情報は使わない。reseed後は新盤面から軸と基準段を即時再計算する
- NEXT画像の更新を取り逃してもHard Drop入力境界から合法配置探索を継続し、後着した
  NEXTは既に確定したロックのackとして扱って二重計上しない。NEXTの反復値でシフト数が
  複数成立する場合は、Hard Drop／空HOLDで既に消費した位置と既存pendingを差し引き、
  revisionをまたぐ候補数を直積合成する。各候補要素にはrevisionの観測時刻を保持し、
  後着入力を該当区間へだけ割り当て、画像が一意に証明したprefixだけを確定して残余を保持する
- `SessionId`・単調な`BoundaryId`・入力時刻を保ったままHard Drop/HOLDを順序保存。
  `BitBlt`直前のcapture-startを因果境界に使い、コピー中／後の未来入力を過去画像へ
  割り当てない。NEXT先着後の遅着入力も同じ境界へ統合
- capture-side evidenceを含む直近360 raw frameから中間盤面を1手ずつ履歴優先で復元し、
  中間画像がない場合だけ最大3配置・全体8,192候補の合法配置列を探索。履歴照合と探索は
  1回あたり合計35 msを上限とし、時間・候補上限に達した場合は確定せずfail-closed。
  4手以上の曖昧候補を浅い3手として採用しない。特に配置数が5手違うと2ライン消去後の
  占有数が一致し得るため、未探索の`depth + 5k`候補が残る浅い一致は確定しない。
  複数配置の途中にライン消去があるのに順序付き中間盤面を証明できない場合も、
  最新の消去だけを流用せず`HistoryLost`へ移る
- 可視10 x 20盤面の低彩度な灰色セルを`Garbage`として認識し、各ロック候補へ
  `配置 -> ライン消去 -> せり上がり`の順で適用。画面下端から連続する
  「灰色9セル + 1下穴」の標準ガベージ行を観測し、`n = 0..連続行数`のせり上がりを
  既存盤面の上方シフトと同時に画像照合して、一意な候補だけを確定する。下穴の列、
  追加行数、発生タイミングは入力から予測せず、各frameの画素から取得する
- ロックと同じ完成frameに出たガベージは同じvisual transitionへ含める。描画が
  次frame以降へ遅れた場合は`PlacementCount = 0`の構造遷移として`BoardRevision`
  だけを1つ進め、pending lockは消費しないため、通常ロックを1frame待たせず分割batch
  にも追従できる。複数ロック分が滞留した場合はraw historyの中間画像から
  `1 lock + その直後のせり上がり`を1境界ずつ復元する
- 合法配置を有限回復元できない場合は`HistoryLost`を明示し、永続的な確定待ちにせず、
  同じ向き・同じXに整列したactive/ghostを除外したlocked-field候補が3枚の連続frameで
  一致した時点で盤面を再seed。失われたライン消去履歴は盤面同期へ流用せず、reseed盤面の
  隣接列条件が成立すれば直ちにパリティを再開する。通常のvisual-history断絶が渡す盤面は
  直前のaccepted盤面なので、同一盤面との比較は連続性の証拠に使わない。一方、同じsessionで
  NEXT列が一致し、CURRENTがNEXT/HOLD/入力状態機械から独立に確定している場合は、盤面だけを
  reseedしてpiece-flowを保持する。盤面identity変更、非表示行損失、Retry準備失敗、
  NEXT不一致では不完全なpiece-flowを持ち越さない
- Retryを時刻順に依存しないhard barrierとして扱い、既知の空盤面を即時確定。入力受付は
  `confidence >= 0.70`の準備候補を異なるtimestampで2枚連続確認してから開く。同じtimestampの
  重複frameは数えず、activeとghostを認める場合も同じ向き・同じX位置への整列を必須とする
- Retry直前の可視盤面fingerprintと同一の候補は、完全な空盤面でない限り準備完了に使わない。
  準備frameより先に来たHard Drop/HOLDは通常の配置境界にせずtentative隔離し、freshな
  初手画像からempty V1の合法配置を証明できる場合だけ昇格する。証明できない場合は
  旧fingerprintを新盤面として採用せず、`HistoryLost`から安全に再取得する
- 盤面同期用の配置・ライン消去履歴と、盤面から派生するパリティ基準段を分離。各確定盤面で
  軸の左右隣接列を40段目から1段目へ走査し、同じ段が双方occupiedとなる最上段を下向きTSDの
  下側消去行として検出。その2段上、すなわちTSDの2消去行を含まない最初の段を基準段にする。
  通常盤面の基準段はメインアプリだけに1始まりで表示する。T配置が共通遷移として
  確定した場合に限り、オーバーレイ下部へイベントフレームの軸・基準段を表示する
- 一回の配置として画像から復元できた候補は、ミノ種、最終4セル、実消去行をvisual lineageと
  ともに確定境界まで保持。同じpost盤面へ至る候補が複数あっても一つへ早期決定せず、
  `BoardRevision`を検証したauthoritative commitの後で全候補を同じ地形遷移エンジンへ渡す。
  TSS/TSD/TSTは実消去数から付く結果メタデータであり、種別ごとの計算式は選ばない
- 各配置候補の結果をさらにbatch consensusで集約し、候補間でraw状態まで一致する
  `Confirmed`、群だけ一致する`GroupConfirmed`、候補ごとに異なる`Conditional`、安全に
  決められない`Unknown`を区別。all-T候補の数学的検証が失敗した場合は`Unknown`、
  非T候補を含むbatch、garbage併発、複数配置、Retry、`HistoryLost`、reseedでは
  Tイベント自体を成立させず空にする。確定後テレメトリがある間はメイン画面と
  オーバーレイを発火後表示へ切り替え、全候補がraw一致した場合だけ左右屋根を表示。
  群確定、条件分岐、判定不能では一候補を選ばず左右を`—`にして状態を明示する
- authoritativeな確定盤面、CURRENT、NEXT、HOLDから、終端Tを含む総使用ミノ数1～7を
  継続セッションで探索するgoal-first searchをcapture/vision/UI thread外で実行。途中line clearを
  許可せず、固定井戸goal、自動construction envelope、structural MRV、厳密なNEXT/HOLD順、
  SRS+到達性、共通T-Spin rule、統一地形遷移、発火後direct recountを一つのpipelineで扱う
- 同じcontextではgoal列挙、line-fill/roofの再開可能cursor、検証待ち構造、候補poolを保持。
  全到達可能depthに初回量子を配り、TST → TSD → TSS/TSMを重み付きで巡回する。
  geometryを同multisetのpiece-flow間で共有し、corner alternativeのline-fill、配置catalog、
  完全キー付き到達性LRUも再利用する。厳密DFS/MITM、1個parking、版管理されたpattern DB、
  決定的heuristic portfolioの候補は、公開前に必ず実際のNEXT/HOLD/SRS/spin/after-boardを再検証する。
  2個parkingとheuristicの探索範囲は未証明であり、候補の正しさとは区別する
- `CandidateDiscovery`は最善1件やTop 5発見で終了しない。内部64経路・表示5現在手を保持し、
  最終順位を変更せず消去種別・現在手・生成元の多様性を確保する。`BestFound`は発見済み最善で
  未証明。旧one-shotの`CertifiedBest`/`CertifiedTopFive`/`ExhaustiveInScope`も明示指定できるが、
  最善1件の証明をTop 5の証明として扱わない
- decision searchは最新要求の容量1・`DropOldest`と公開時の`ContextId`照合を維持する。
  NEXT先行変化で旧contextの公開を直ちに止め、旧セッションは`PendingReroot`として保持。
  authoritativeな単一lockと盤面・CURRENT/NEXT/HOLD・規則が厳密に一致した場合だけ、
  検証済みsuffixを新rootの現在手・残りミノ数・順位で再検証して引き継ぐ。
  不一致、未知、garbage、中間clearでは新規探索へ戻り、別盤面の負のmemoは流用しない
- `LivePreview`/`ReviewBalanced`/`ReviewDeep`はsliceと累積CPU・state・ordered・memory上限を
  分離し、slice間に非同期yieldを入れる。100 msはセッション全体の寿命でも表示delayでもない。
  即時T候補は有限移動グラフから先に保存し、協調cancelとatomic処理のため実経過時間の厳密な
  上限は保証しない。同一NEXTのrefreshでは再始動せず、古いNEXTのUI要求は拒否する。
  実測、標準profile、feature flagの判断は[継続探索の最終検証](docs/TSPIN_ANYTIME_FINAL_BENCHMARKS.md)を参照
- 主表示は現在のdecision contextを最優先する。推薦があれば`PARITY BEST`と最善発火後品質を表示し、
  探索中・条件未確定・候補なしでは現在盤面の左右屋根を表示しつつ探索状態を併記する。これと
  独立した`検知`行には、直近の確定T境界のTSM/TSS/TSD/TST、R/F、A/B状態、イベント軸/基準段、
  候補数を次のT境界または明示resetまで保持するため、探索開始で結果が一瞬で消えない。
  地形評価が得られない境界も認識保証水準を表示する。評価順Top 5は`ParityDetail`を開かなくても
  読める常設panelに表示。Guideは品質・継続中/未証明・引き継ぎを簡潔に示し、
  raw PT、coverage、provenance、reuse、slice/depth/消去種別ごとの実測は詳細欄へ分離する
- OBS向けoverlayは960 x 430を既定サイズとし、上から評価順Top 3（1位を最大表示）、
  残り候補の`+N`、CLEAR/CLASS/STATE/イベントFRAME/候補数、検知と探索状態、左右屋根と軸を表示する。
  推薦中も最下段の現在屋根を維持し、予測発火結果と区別する。各候補に発火後の`hole`数を表示。
  評価順は「評価確定 → 発火後holeが少ない → 発火品質 → 消去数が多い → 使用ミノ数が少ない」。
  消去数評価は`TST > TSD > TSS > TSM`（同じ1ラインならFullをMiniより優先）とする。
  [再取得ガード・同型統合・新順位・深掘り案と比較結果](docs/LIVE_RECOGNITION_SEARCH_FIXES.md)、
  [即時探索・NEXT/HOLD履歴・Mini区別の追加改善](docs/LIVE_NEXT_IMMEDIATE_SEARCH.md)、
  [SFinder準拠のhole評価と盤面指定](docs/HOLE_RANKING_AND_BOARD_CALIBRATION.md)、
  [1手TSDの品質確定・100ms予算・NEXT安全ガード](docs/EVENT_QUALITY_AND_NEXT_SEARCH_GUARD.md) を参照。
  発火後に次のTSD基準段が存在しない場合も、今回の発火で軸・段と遷移がExactAffineとして
  検証済みなら、そのevent frameで従来式を直接再計数して品質を確定する。基準を推測しない
- 表面が最も深い列を軸に選び、同じ深さなら最も左の列を選択
- 通常は物理的な `LEFT 屋根`、`RIGHT 屋根`、`軸 n 列目` を常時手前の独立ウィンドウに表示。
  T配置の統一遷移が確定すると、同じ欄を直接再計数した発火後の左右状態とイベント軸へ
  切り替え、下部へ `TSS/TSD/TST · Rk/Fk · A0/A1/B0/B1 · 軸/段 · 候補数` を表示する。盤面がまだ
  確定していない間は`盤面確定待ち`、確定盤面の軸が端列、左右隣接列に共通occupied段がない、
  または検出段の2段上が40段盤面外になる間は`盤面確定 / 基準段なし`と区別する。後者では
  左右タイプと基準段を`—`に保つ一方、
  確定盤面の軸は表示する。Hard Dropの描画確定待ちも直前の確定盤面軸を維持する
- 10 x 40全内部盤面を正方形セルで表示し、40–21段の非表示バッファと
  20–1段の可視盤面を境界線付きで確認できるローカルモックも併設

固定の0.1秒待機や時間ベースのデバウンスはなく、古いフル画像をFIFOで滞留再生する
経路もありません。小型盤面evidenceだけは合法配置復元のため時刻順に照合します。
60 Hzでは取得機会が約16.7 msごとに来ますが、これはOSスケジューリングや認識処理を
含むエンドツーエンド遅延の保証値ではありません。

リプレイ専用のファイルparserや再生機能は実装していません。リプレイ分析時も、
現在TETR.IOクライアントに表示されている盤面と、表示されていればそのNEXTを通常の
実時間経路で読み取ります。

画像認識方式を、提示されたHSV平均＋Random Forest方式と比較した根拠は
[REALTIME_VISION.md](docs/REALTIME_VISION.md) にまとめています。本実装は既知の
固定スキンという条件を利用し、未知色を無理に7種へ分類しない方式です。他の
スキン全般に対する普遍的な優位性を主張するものではありません。

## Release版のダウンロード

- 対応環境: Windows 10/11 x64
- [最新のGitHub Release](https://github.com/sakurw/TetrioParityOverlay/releases/latest)
  から `TetrioParityOverlay-v0.3.0-win-x64.zip` をダウンロード
- ZIPを任意のフォルダーへ展開し、`TetrioParityOverlay.exe` を起動
- 自己完結版のため、.NETランタイムを別途インストールする必要はありません

配布物はコード署名されていないため、Windows SmartScreenが警告を表示する場合が
あります。Releaseに添付した `SHA256SUMS.txt` とZIPのSHA-256を照合できます。

```powershell
Get-FileHash .\TetrioParityOverlay-v0.3.0-win-x64.zip -Algorithm SHA256
```

実時間接続には、復元済みで画面に見えているTETR.IOウィンドウが必要です。

## ソースから起動

- Windows 10/11
- .NET 9 SDK

```powershell
git clone https://github.com/sakurw/TetrioParityOverlay.git
cd TetrioParityOverlay
dotnet run --project .\src\TetrioParity.Desktop\TetrioParity.Desktop.csproj -c Release
```

アプリを起動したら、必要に応じて右側のキー割り当てを変更し、`実時間接続` を
押します。接続対象は、自プロセスを除く可視・非最小化ウィンドウから自動検出
されます。通常の設定項目は各操作のキー割り当てだけで、ROI座標、色閾値、
DAS/ARR等の入力処理値をユーザーに要求しません。

盤面の最下段がずれる場合は、接続後にメイン画面を復元し、左側の認識パネルで
`盤面を指定` → 取得画像の盤面内側を10列×20段でドラッグ → `この範囲で固定`。
隠し段を含めず、表示された格子の最下段がゲームの最下段と一致することを確認します。
画像取得時はメイン画面などでゲーム盤面を覆わないでください。`自動に戻す`で左端の
盤面の自動検出へ戻せます。指定はアプリ終了まで保持し、Retryや同じサイズでの再接続にも
使用します。対象ウィンドウのサイズ変更時は再指定が必要です。画像サイズが変わらない
ゲーム内ズーム・盤面位置変更も自動補正しないため、再指定するか自動モードに戻してください。

接続後は、独立HUDを対象クライアントと重ならない位置へ非アクティブ表示し、
メイン画面を自動で最小化します。同じモニターの空き、別モニター、仮想画面外の順に
安全な配置先を選び、表示済みのHUDも接続時に再配置します。HUDはWindowsの
キャプチャ許可状態`WDA_NONE`に固定されるため、OBSの画面キャプチャにも表示されます。

OBSでHUDだけを合成する場合は、ソースに「ウィンドウキャプチャ」を追加し、固定タイトル
`TETR.IO Parity Overlay`を選択します。キャプチャ方式は「Windows Graphics Capture」
（環境によっては「Windows 10 (1903以降)」表記）を明示してください。「自動」はWPF窓を
BitBltへ振り分ける場合があり、環境によって黒画面になります。HUDはOBSから選択しやすい
独立した不透明ウィンドウとして表示されます。現在のGDI認識もデスクトップ上の可視画素を
取得するため、自動配置後にHUDを手動で動かす場合もTETR.IOクライアントへ重ねないでください。

モックだけを確認する場合は、盤面セルのクリック編集、`自動デモ`、`オーバーレイ`
を利用できます。

## 診断ログ

起動ごとの診断ログを次のフォルダーへ保存します。

```text
%LOCALAPPDATA%\TetrioParityOverlay\logs
```

ファイル名は `session-日時-pプロセスID.log` です。画面内イベントに加えて、ライブ処理の
停止元、完全な例外情報、確定候補の種類・座標、認識された可視20段を記録します。スクリーン
ショットや無関係なキー入力は保存しません。不具合を再現した場合は、アプリを終了してから
更新日時が最も新しいログを確認してください。

## 動作上の制約

- 現在のGDIアダプターはデスクトップ上で**実際に見えている**クライアント画素を
  取得します。対象を最小化したり、盤面／NEXTを別ウィンドウで覆ったりしないで
  ください。最小化・終了はエラーとして停止します。
- キー入力は対象の正確なウィンドウハンドルが前面のときだけ受理します。文字、
  未設定キー、注入イベントは追跡経路へ渡しません。
- 物理キーのDown/Upだけでは、TETR.IO内部のDAS、ARR、SDF、重力、自然ロックを
  完全には再現できません。そのため内部SRS盤面は照合候補にだけ使い、UIとパリティは
  合法配置として一意に確認された画像盤面だけを使用します。曖昧なフレームでは
  誤った値を出さず `判定保留` とし、未検証の安定画素だけで履歴を進めません。
  NEXT境界が欠けてもHard Drop入力とcapture-side evidenceから復元を試み、Retryでは
  旧Sessionを混在させません。履歴が復元不能と判定された場合は現在盤面を安定合意で
  再取得し、その確定盤面から軸・基準段・左右タイプを改めて算出します。
- 配置・ライン消去の履歴は、静止画を正しい固定済み盤面として確定するために必要です。
  パリティ基準段自体は過去の消去行から運ばず、途中接続やreseedを含む各確定盤面から
  再計算します。軸が端列、左右隣接列に同じoccupied段がない、またはその2段上が盤面外の
  場合は基準段を推測せず、軸だけを表示します。
- 最左盤面のNEXTが非表示・遮蔽・Unknownでも、完全表示された10 x 20格子を独立に
  証明できれば盤面画像の取得と安定合意reseedは継続します。既に確定した盤面からの
  `PlacementCount = 0` の純粋なガベージせり上がりも、一意なら画像だけで確定できます。
  一方、NEXTも対応する入力境界もない配置差分からミノ種類やライン消去順序を推測せず、
  有限待ちの後に`HistoryLost`を通知して複数frameの安定盤面から再seedします。
- 下穴対応は、可視盤面下端に連続する標準形のガベージ行に限定されます。せり上がりで
  直前の確定盤面のoccupiedセルが20段目より上へ押し出される候補は、見えないセルを
  切り捨てるとパリティを破壊するため確定しません。この損失が一意に証明された場合は
  可視20段だけで再seedせず、Retry／明示リセットまで判定を保留します。特殊な灰色行や
  一意に照合できないせり上がりも推測しません。
- 180°回転のkicksetはルーム設定により異なります。既定は衝突判定付きin-place
  回転で、90°回転はSRSです。

## パリティ判定

各列の表面高さを求め、最小値、次に列番号の順で軸を決定します。内部の穴は
表面高さを下げません。次に軸の左右隣接列を内部y=39から0へ走査し、同じyが双方
occupiedとなる最初の段を下向きTSDの下側消去行 `d` として検出します。基準段は
`d + 2`、つまりTの横3マスが入る上側消去行も除外したTSD直上です。軸が端列、
一致する段がない、または `d + 2 >= 40` なら基準段と左右タイプは未確定のまま、
軸だけを表示します。

基準段が得られた場合、軸列自体は左右どちらにも含めず、基準段以上の固定済み
セルへ左右それぞれ市松ウェイトを適用します。符号付き差を正規化した `mod 4` を
`0=α, 1=β, 2=γ, 3=δ` に対応させます。ライン消去は確定盤面の同期履歴として扱い、
パリティ基準段は消去行から移動させず、post-collapse盤面から再計算します。

この基準段検出は、元記事と同じくTSD前の下向き単列TSDを対象にします。Tミノの
active/ghostセルは確定盤面から除外されるため、現行の隣接occupied段はTSDの下側
消去行を指します。TST、特殊屋根、浮きは対象外です。標準ガベージの下穴と
せり上がりは盤面同期へ反映しますが、下穴専用の軸選択policyはまだ導入しておらず、
軸は下穴がある盤面でも従来どおり最深列・同深なら最左列で決定します。

上記はTイベントがない通常盤面の左右屋根・軸・基準段表示の規則です。確定した一回のT配置を
評価する共通遷移経路では、固定井戸と実消去行からエンジンが`EventFrame=(c,d)`を導出します。
ここで`c`は一意に検証された井戸列、`d`は最下実消去行であり、UI用の最深列軸や`d + 2`基準段を
流用しません。画像から複数の配置候補が残る場合は全候補を評価してからconsensusを取り、
確定後テレメトリへ格納します。メイン画面とオーバーレイはこのテレメトリを優先し、
`Confirmed`では直接再計数した発火後左右状態、`GroupConfirmed`ではA/B群、
`Conditional`では条件分岐、`Unknown`では判定不能を表示します。表示中の軸と基準段は
イベントフレームの値です。`SpinEvidence`はMini/Full、最終回転、kick等を将来受け渡す
メタデータであり、現状の画像経路がそれらを検出することや、次の屋根を推測することは
意味しません。次のauthoritative commitがTイベントを含まなければ通常盤面表示へ戻ります。

数式、edge/no-match時の扱い、物理左右と標準状態順の違いは
[PARITY_SPEC.md](docs/PARITY_SPEC.md) を参照してください。
将来のTST候補評価に向けたPT群、q射影、P/X/E/Oの代数コアと現在の実装境界は
[PARITY_GROUP_EXTENSION.md](docs/PARITY_GROUP_EXTENSION.md) を参照してください。
TSS/TSD/TSTを実消去行とTの最終4セルから同じ経路で扱う共通遷移仕様は
[UNIFIED_TSPIN_TERRAIN_TRANSITION.md](docs/UNIFIED_TSPIN_TERRAIN_TRANSITION.md) を参照してください。
最大7ミノの探索pipeline、FirstMove順位、完全性・停止証明は
[TSPIN_GOAL_DIRECTED_SEARCH.md](docs/TSPIN_GOAL_DIRECTED_SEARCH.md)、自動goal範囲は
[TSPIN_AUTO_SEARCH_REGION.md](docs/TSPIN_AUTO_SEARCH_REGION.md)、実測benchmarkは
[TSPIN_SEARCH_BENCHMARKS.md](docs/TSPIN_SEARCH_BENCHMARKS.md)、候補別のT-spin検知と診断は
[TSPIN_RECOGNITION_PIPELINE.md](docs/TSPIN_RECOGNITION_PIPELINE.md) を参照してください。

## 拡張ポイント

- **下穴・ガベージ:** 可視20段では標準ガベージ行の画像認識、下穴位置、複数行の
  せり上がりを配置履歴へ同期済みです。今後の拡張候補は、20段より上のセルを証明できる
  キャプチャ情報と、`IAxisSelector`へ差し込む下穴専用の軸選択policyです。
- **追加スキン:** スキンアトラスの領域定義と色プロファイルをデータ化して追加し、
  認識・追跡・パリティを変更せず対応できます。色だけで分離できないスキン向けの
  形状特徴／モデル分類も同じ認識境界へ追加できます。
- **キャプチャ:** `IFrameSource` 境界を保ったままWindows Graphics Captureへ
  差し替えられます。
- **ルールセット:** 180° kick等は `IRotationKickProvider` で差し替えられます。

詳細な責務と同期方法は [ARCHITECTURE.md](docs/ARCHITECTURE.md) を参照してください。

## ビルドとテスト

```powershell
dotnet build .\TetrioParityOverlay.sln -c Release
dotnet run --project .\tests\TetrioParity.Core.Tests\TetrioParity.Core.Tests.csproj -c Release
dotnet run --project .\tests\TetrioParity.Vision.Tests\TetrioParity.Vision.Tests.csproj -c Release
dotnet run --project .\tests\TetrioParity.Tetrio.Tests\TetrioParity.Tetrio.Tests.csproj -c Release
dotnet run --project .\tests\TetrioParity.Tracking.Tests\TetrioParity.Tracking.Tests.csproj -c Release
dotnet run --project .\tests\TetrioParity.ParityTracking.Tests\TetrioParity.ParityTracking.Tests.csproj -c Release
dotnet run --project .\tests\TetrioParity.Capture.Windows.Tests\TetrioParity.Capture.Windows.Tests.csproj -c Release
dotnet run --project .\tests\TetrioParity.Input.Windows.Tests\TetrioParity.Input.Windows.Tests.csproj -c Release
dotnet run --project .\tests\TetrioParity.Realtime.Tests\TetrioParity.Realtime.Tests.csproj -c Release
dotnet run --project .\tests\TetrioParity.Search.Tests\TetrioParity.Search.Tests.csproj -c Release
dotnet run --project .\tests\TetrioParity.Desktop.Tests\TetrioParity.Desktop.Tests.csproj -c Release
```

21ケースの継続探索を100/500/1000/2000 msで確認するbenchmarkコマンド:

```powershell
dotnet run --project .\benchmarks\TetrioParity.Search.Benchmarks\TetrioParity.Search.Benchmarks.csproj -c Release -- `
  --persistent-anytime --samples 3 --warmup 1 `
  --output artifacts/benchmarks/anytime-local.json --no-stdout
```

旧3盤面モードも互換維持しています。記録用runは`--samples 10`以上と`--output <path> --no-stdout`を使い、
stop reasonとraw sampleを保存してください。既定budgetでresource stopしたsampleを
完全探索済みと解釈しないでください。

Windowsのキャプチャ／入力／リアルタイム統合テストは、GUIセッション上で実行して
ください。

継続探索のPhase A〜Kの実装、全テスト、設定、変更ファイル一覧は
[最終実装レポート](docs/TSPIN_ANYTIME_IMPLEMENTATION_REPORT.md)、
旧版比較・深度別候補・profile/機能別測定・raw保存先は
[最終benchmark](docs/TSPIN_ANYTIME_FINAL_BENCHMARKS.md)を参照してください。

## 参考資料

- [TETR.IO Community Rules](https://tetr.io/about/rules/)
- [C#で画像認識を試してみる — Zenn](https://zenn.dev/csdotnet/articles/d4eab84d12b70f)
- [System.Threading.Channels — Microsoft Learn](https://learn.microsoft.com/en-us/dotnet/core/extensions/channels)
- [BitBlt function — Microsoft Learn](https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-bitblt)
- [SetWindowDisplayAffinity function — Microsoft Learn](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowdisplayaffinity)
- [Window Capture Sources — OBS](https://obsproject.com/kb/window-capture-sources)
- [パリティ追跡理論 入門 — ABABC](https://note.com/ababc_note/n/n61fe741ecc9d)
- [塗り方の定義とライン消去の扱い — Ogonek:Macron](https://note.com/ogonek_macron/n/n46e7a56372a3)
- [扱いたい操作とアフィン変換 — Ogonek:Macron](https://note.com/ogonek_macron/n/n16cb392cd1ab)
- [参照したX動画 — dotTIZ](https://x.com/dot_TIZ/status/1884099065874636935)
