# アーキテクチャと設計思想

## 1. ゼロベースで考えた「AI 時代のロボットハードウェア開発」

ソフトウェア開発が速いのは、変更してから「正しいかどうか」が分かるまでのループが短く、しかもそれが自動化されているからである。
既存のオープンハードウェアには、このループが無い。CAD は GUI ツールの中にあり、URDF は手で編集され、BOM はスプレッドシートで管理されている。
そのため人間も AI も、変更の影響を **実機を作るまで** 知ることができない。

本プロジェクトの中心的な主張は次の 1 点である。

> **ロボットハードウェアを「ビルドしてテストできるソフトウェア」として扱う。**
> 設計の正本はテキストのコードとパラメータで持つ。成果物はすべて生成する。設計ルールはテストとして書く。

こうしておけば、AI コーディングエージェントが扱えるのは「ファイルを書き換え、コマンドを実行し、JSON を読む」ことだけでも、ハードウェア設計のループに参加できる。
GUI 操作も、画像の理解も必須ではない。人間にとっても、レビューは git diff で、回帰の確認は CI で行えるようになる。

### 原則

1. **Single source of truth**: `robots/<name>/params.yaml`、`robot.py` と `catalog/*.yaml` が唯一の正本である。
   STEP、STL、URDF、MJCF、BOM、viewer データ、ROS 2 パッケージは **すべて生成物** であり、git には入れない。
2. **Checks as tests**: 製造性、干渉、電源、トルク余裕、シミュレーションの安定性を数値で判定する。
   判定結果は `report.json` に出力する。fail が 1 つでもあれば CI は失敗する。
3. **検証レベルの明示**: 設計 → シミュレーション → 単体ベンチ → 実機、の各段階を区別して記録する（[SAFETY.md](../SAFETY.md)）。
   シミュレーションに通ったことを「動く」とは呼ばない。
4. **データとしての部品**: アクチュエータや電装品はカタログのデータで表す。
   ブラケットやポケットはカタログの寸法から生成する。そのため、アクチュエータを差し替えたときの影響は自動で検出される。
5. **オープンな正本形式**: ジオメトリは build123d（Python、OCCT）で記述する。どの CAD でも開ける STEP を必ず出力する。

## 2. パイプライン

```mermaid
flowchart LR
  P[params.yaml] --> R[robot.py<br/>build123d + kinematics]
  C[catalog/*.yaml<br/>actuators, electronics, materials] --> R
  R --> M[(Robot model<br/>links / joints / parts / collisions)]
  M --> CAD[STEP, print STL]
  M --> MP[B-rep mass properties]
  MP --> URDF[URDF / ROS 2 pkg / Isaac Lab cfg]
  MP --> MJCF[MJCF + scene]
  M --> BOM[BOM csv/md/json + cost]
  M --> V[robot.json → three.js viewer]
  E[electrical.yaml] --> CHK
  MJCF --> SIM[MuJoCo stand / walk]
  M --> CHK{checks}
  SIM --> CHK
  BOM --> CHK
  CHK --> REP[report.json / report.md]
```

| 段階 | 実装 | 補足 |
|---|---|---|
| ジオメトリ | `robots/q1/robot.py`（build123d、mm 単位） | すべての寸法を params とアクチュエータのカタログ寸法から導出する |
| モデル | `src/rhw/model.py` | リンク、関節、印刷部品、購入部品、衝突形状（プリミティブ）、サイト、ポーズ |
| 質量特性 | `build.py` | B-rep から厳密に計算する。印刷部品は「材料密度 × 実効充填率」で求める（推定値）。購入部品はカタログ質量を外形の箱として扱う |
| URDF | `export/urdf.py` | 複数の visual を持つ。ros2_control（mock）ブロックを付けられる |
| MJCF | `export/mjcf.py` | 衝突はプリミティブのみなので MJX/Playground 互換。position アクチュエータ、IMU センサ、keyframe を含む |
| BOM | `export/bom.py` | 配置された部品、宣言された締結部品、追加部品を集計する。フィラメント量と印刷時間を推定する |
| 干渉 | `checks.check_interference` | FCL で広域判定し、B-rep のブーリアン演算で体積を厳密に求める。名前付きポーズ、各関節の上下限、ピッチ×膝のグリッドで評価する |
| シミュレーション | `sim.py` | 起立 3 s と開ループトロット 5 s を実行し、沈み込み、傾き、非足接触、トルクを測る |
| 電源 | `checks.check_power` | 電圧の余裕、ヒューズ定格、レギュレータ容量、稼働時間を確認する |
| 表示 | `viewer/`（three.js、ビルド不要） | 関節スライダ、コスト、チェック結果、BOM を表示する。GitHub Pages で公開する |

所要時間: Q1 の場合、CAD から全チェックまで **約 6 秒**、テストスイート全体で約 12 秒。
「変更 → フィードバック」が秒単位で回ることが、AI エージェントを活用するための前提条件になる。

## 3. 実例: チェックが設計を決めた箇所

初期実装の段階で、すでに次のような設計判断がチェックによって導かれている（git 履歴でも追える）。

- **関節可動域**: 前脚ピッチの上限を +0.5 rad にすると、膝を深く曲げた姿勢で足が胴体にめり込んだ（B-rep 干渉 11 mm³）。
  掃引の結果に基づいて、ピッチを [-1.6, 0.0]、膝を [0, 2.0] に決めた。
- **大腿長**: XL430 に差し替えると、ヒップブラケットと膝サーボスリーブが干渉した（40 mm³）。
  `rhw sweep` で大腿長を変えて評価し、Q1 本体では 2 mm のクリアランスを確保できる 84 mm、XL430 版では 90 mm に決めた。
  Q1 本体の当初値 80 mm は、干渉判定は通ったものの余裕が 0.3 mm しかなかった。そこでロボット固有ルール `q1.pitch_sweep_clearance` を追加した。
- **足の開き**: 開ループトロットで、ロール方向の振動が発散して転倒した。スタンス幅を 20 mm 広げて安定させた。
- **ヒューズ**: 歩行中の平均電流（推定 7.3 A）に対して 10 A は余裕が足りないため、15 A に変更した。
  全サーボが同時にストールした場合（34 A）は、意図的にヒューズで遮断する（warn として表示）。

## 4. モジュール化・共通化の方針

最初から「汎用モジュール規格」を作り込むことはしない。まずデータ駆動の差し替えで価値を示し、実機で検証できた形から規格にしていく。

| 層 | 現在 | 次の段階 |
|---|---|---|
| アクチュエータ | カタログ（寸法、ホーン、性能、電気、sim パラメータ）。Q1 は STS3215 と XL430 を切り替えられる | アクチュエータの「インターフェース記述」（出力フランジの PCD、ハウジングのボルトパターン、コネクタ、バス）を標準化する。QDD（CAN）も同じ枠組みで扱う |
| 脚・関節モジュール | Q1 の脚ジェネレータ（`Q1Geometry`） | 「脚モジュール」を独立したジェネレータにして、四脚、二脚、アームで再利用する |
| 電装 | `electrical.yaml` で電源系統とバスをデータとして記述し、電源チェックと Mermaid 図を生成する | 共通の電源・バスボード（KiCad、kicad-cli による ERC/DRC を CI で実行） |
| ソフトウェア | `FeetechBus`（安全クランプ付き）と MuJoCo backend で同じ関節 API を使う | ros2_control のハードウェアプラグイン。CAN/QDD ドライバ |

## 5. シミュレーション・外部ツールとの連携

- **MuJoCo を第一級にする**: CPU の CI で動き、MJX や MuJoCo Playground で強化学習まで行える。衝突形状はプリミティブだけに限定している。
- **URDF**: ROS 2（生成パッケージ）、Isaac Lab（生成した `isaaclab_cfg.py`、未検証テンプレート）、Pinocchio、PyBullet で使える。
  CI では MuJoCo の URDF インポータと yourdfpy で読み込みを検証している。
- **整合性テスト**: 次の 3 つを CI で照合している。
  - 解析 IK/FK と、モデルの FK と、MuJoCo の FK の位置が一致すること
  - URDF と MJCF の質量が一致すること
  - 出力が決定的であること（同じ入力から同じ出力が得られること）

## 6. リポジトリ構成

```
robot-hardware/
├── AGENTS.md / CLAUDE.md     AI エージェント向けの運用ルール（人間にも有用）
├── catalog/                  購入部品と材料のデータ（CERN-OHL-W）
├── robots/q1/                最初のロボット: params, robot.py, electrical, hardware, variants
├── src/rhw/                  ツールキット（Apache-2.0）: model, build, export/, checks, sim, control/, drivers/
├── viewer/                   three.js 静的ビューア
├── tests/                    単体テストと E2E テスト（CAD → sim → チェック）
├── docs/                     調査、設計、ADR、ロードマップ（CC-BY-4.0）
├── LICENSES/ + REUSE.toml    ライセンス（REUSE で機械検証）
└── .github/workflows/ci.yml  lint, REUSE, test, build, report, Pages
```

モノレポにした理由: ロボット、カタログ、ツールキットは同じ変更の中で一緒に動く（例: カタログに項目を足す → ロボットで使う → チェックを足す）。
分割するのは、外部から再利用されるようになってからで十分である（[ADR-0006](adr/0006-monorepo.md)）。

## 7. sim2real ループ（Phase 1 で追加）

```mermaid
flowchart LR
  B[bench1<br/>1 自由度の振り子] -->|rhw hw log| L[(ログ CSV<br/>source: hardware)]
  E[バスエミュレータ<br/>MuJoCo + 隠された真値] -.->|CI / リハーサル| L2[(ログ CSV<br/>source: emulator)]
  L --> F[rhw sysid fit<br/>MuJoCo 再生 + 最小二乗]
  L2 --> F
  F -->|hardware のみ| S[catalog/sysid/*.yaml]
  S --> CAT[カタログの sim ゲイン]
  CAT --> ALL[全ロボットの MJCF / URDF / Isaac Lab]
```

- **同じコードが実機とエミュレータの両方で動く**: エミュレータは Port（バイト列）の層で差し替える。
  そのため、ドライバ・安全クランプ・CLI・ログ取得のすべてが、CI で実際に実行される。
- **同定はエミュレータの真値で検証している**: エミュレータは、カタログ値から摂動させたパラメータ、遅延、取付オフセットを隠し持つ。
  CI では、校正と同定でそれを回収できることを確かめている。
  開発中には、トルク制限レジスタをモデルに反映していなかったことによる 28% の推定バイアスを、このテストが検出した。
- **出所の管理**: カタログを更新できるのは、`source: hardware` で、かつ held-out の誤差が事前値より改善した結果だけ。
  エミュレータ由来の値が「実測値」として混入する経路を、ツールの側で塞いでいる。
