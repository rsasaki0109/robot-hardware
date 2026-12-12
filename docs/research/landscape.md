# 既存オープンソースロボットハードウェアの調査

調査日: 2026-12。各項目の確度を次の記号で示す。

- **[確認]**: リポジトリ、論文、公式ドキュメントで確認済み
- **[記憶]**: 調査者の既知情報で、今回は再確認していない
- **[?]**: 不確実、または情報源が食い違う

数値は変わりやすいため、採用前に一次情報を確認すること。

## 1. MEVIUS（参考リポジトリ）

- **概要 [確認]**: 東京大学の河原塚らによる約 15.5 kg の四脚ロボット（Humanoids 2024）。
  - 論文: https://arxiv.org/abs/2409.14721
  - リポジトリ: https://github.com/haraduka/mevius
- **構造 [確認]**: 構造部品のほぼすべてを MISUMI meviy（オンデマンド切削・板金）で調達する。
  - 溶接板金を使って部品点数を減らしている。部品種は 10 種（ミラー品を除く）。
  - 3D プリント部品は下腿・足とカメラマウントのみ。
- **アクチュエータ [確認]**: CubeMars AK70-10 × 12（QDD、CAN、MIT モード）。
- **計算機・センサ [確認]**: Intel NUC と RealSense T265（T265 は生産終了品）。
- **ソフトウェア [確認]**:
  - ROS1 (catkin) と、`--sim` フラグで切り替える MuJoCo シミュレーション。
  - 強化学習は legged_gym（Isaac Gym 上）。
  - CAN 遅延に対処するため、アクション遅延をランダム化して学習している。
- **ライセンス [確認]**: リポジトリ全体が MIT。ハードウェア専用のライセンスは無い。
- **リポジトリの構成 [確認]**:
  - 単一の ROS パッケージで、CAD は Google Drive へのリンクとして提供されている（git 管理外）。
  - BOM ファイルはリポジトリに無い。
- **後継 [確認・一部]**: MEVIUS2 (arXiv 2603.22031) は Spot 級の大きさで、A7075 切削部品と A5052 板金で構成される。

**学べる点**

- EC で調達できる部品だけで、研究レベルの四脚ロボットを作れることを実証した。
- 部品点数を減らすために溶接を選ぶ、といった「製造方法から逆算した設計」をしている。

**課題**

- CAD・BOM が git の外にあり、シミュレーションモデルと実機の対応がバージョン管理されていない。
- EOL の依存先がある（ROS1、Isaac Gym、T265）。
- meviy は利用できる地域が限られる [記憶/?]。

## 2. 主要プロジェクト比較

| プロジェクト | 種別 | アクチュエータ | 製造 | CAD の正本 | Sim | ライセンス (HW / SW) | BOM 目安 |
|---|---|---|---|---|---|---|---|
| Stanford Pupper v3 | 四脚 3 kg | Steadywin GIM4305 [確認] | 3D プリント | Onshape/Fusion [確認] | URDF/MJCF [確認] | 記述は MIT、HW は不明確 [?] | ~$2,000 [確認] |
| ODRI Solo-8/12 | トルク制御四脚 | BLDC + ベルト 9:1 | プリント + 切削 | 不明 [?] | URDF [記憶] | BSD-3 [確認] | 数千 € [?] |
| Open Duck Mini v2 | 小型二足 | Feetech STS3215 | 3D プリント | Onshape → onshape-to-robot [確認] | MJCF / MuJoCo Playground [確認] | Apache-2.0 のみ [確認] | <$400 [確認] |
| Berkeley Humanoid Lite | 1 m ヒューマノイド | 3D プリントのサイクロイド減速機 [確認] | FDM | Onshape [確認] | URDF/MJCF/USD, Isaac Lab [確認] | MIT + CC BY-SA [確認] | <$5,000 [確認] |
| ToddlerBot | 30DoF ヒューマノイド | Dynamixel 各種 [確認] | 3D プリント | Onshape [?] | MuJoCo/MJX [確認] | CC BY-NC-SA [?] | <$6,000 [確認] |
| SO-100/101 (LeRobot) | 6DoF アーム | STS3215 [確認] | 3D プリント | STEP+STL [確認] | URDF/MJCF [記憶] | Apache-2.0 [確認] | ~$122/台 [確認] |
| LeKiwi | 移動マニピュレータ | STS3215 [確認] | 3D プリント | Fusion 360 [確認] | URDF [確認] | Apache-2.0 [確認] | ~$250 [?] |
| OpenArm (Enactic) | 7DoF 双腕 | Damiao QDD [確認] | アルミ + PCB | 形式不明 [?] | URDF/MuJoCo/Isaac Lab [確認] | CERN-OHL-S + Apache-2.0 [確認] | ~$6,500 [確認] |
| PAROL6 | 6DoF アーム | ステッピング | 3D プリント | STL のみ [?] | URDF/MuJoCo [確認] | CERN-OHL-S + GPL-3 [確認] | ~$1–1.5k [?] |
| Reachy Mini | 卓上頭部 | サーボ | 射出成形 / プリント [記憶] | 不明 | MuJoCo [確認] | HW CC BY-SA-NC（OSHW 不適合）[確認] | $300–450 [記憶] |
| mjbots moteus | BLDC ドライバ | ― | PCB | KiCad [記憶] | ― | Apache-2.0 (HW/FW) [確認] | $100–150 [記憶] |
| ODrive | BLDC ドライバ | ― | PCB | ― | ― | v3.6 は MIT、新世代は非公開 [確認] | ― |
| K-Scale K-Bot | ヒューマノイド | Robstride 級 [記憶] | 切削 + プリント | 公開済み [確認] | MJCF [記憶] | 表記が矛盾 [確認] | ~$9k。会社は 2025 年に解散し IP を公開 [確認] |

## 3. 共通する課題

1. **CAD の正本がクラウド上の独自形式（Onshape/Fusion）にある**。リポジトリには STL か STEP しか無いことが多く、差分を取れず、パラメトリックな編集もできない。
2. **CAD が git の外にある**（Google Drive、外部リンク）。CAD・ファームウェア・シミュレーションのリビジョンが結び付かず、リンクも腐る。
3. **シミュレーションと実機のずれ**。URDF/MJCF を一度だけ書き出し、その後は手で編集している。CI で CAD から再生成しているプロジェクトはほぼ無い。
4. **BOM が再現できない**。スプレッドシートと店舗リンクで管理され、地域ごとに価格が違う。部品番号や代替品の情報も無い。
5. **ハードウェアの CI が無い**。STEP が生成できるか、URDF が読み込めるか、質量や慣性が妥当か、を自動で確認していない。
6. **ライセンスが曖昧**。ハードウェアに MIT/Apache を流用していたり、OSHW に適合しない NC ライセンスを使っていたり、ライセンスが無かったり、表記が矛盾していたりする。
7. **アクチュエータへのロックイン**。QDD はベンダー独自のファームウェアとプロトコルを使っている。ODrive はファームウェアを非公開にした。
8. **モジュール性が低い**。ロボットごとに一体設計になっている。LeRobot 系の SO-101 再利用は例外的な成功例。
9. **単一の組織に依存するリスク**。K-Scale は解散し、ODRI と Poppy は休止状態にある。

## 4. ツールの状況

- **Code-CAD**
  - build123d と CadQuery はどちらも OCCT ベース・Apache-2.0 で、STEP の入出力に対応する。
  - OpenSCAD はメッシュ CSG なので STEP を出力できない。
  - 板金の展開は code-CAD の弱点。
- **AI と CAD**
  - 研究は「LLM に CadQuery のコードを書かせる」方向に収束しつつある（Text-to-CadQuery、Text2CAD-Bench など）。
  - したがって「ジオメトリを Python コードで持ち、実行できるテストを付ける」構成が、そのまま AI フレンドリーになる。
- **ロボット記述**
  - onshape-to-robot（URDF/SDF/MJCF）、xacro、MuJoCo Menagerie、robot_descriptions.py。
  - Isaac Lab は URDF または USD を読み込む。
- **ブラウザ表示**: three.js（STL/GLTF ローダー）、urdf-loaders、Foxglove、mujoco_wasm。
- **電気 CI**: kicad-cli（ERC/DRC/ガーバー）、KiBot。

## 5. ライセンスの慣行

- **ハードウェア**: CERN-OHL v2 を使う。S（強コピーレフト）、W（弱コピーレフト）、P（寛容）の 3 種がある。
- **ソフトウェア**: Apache-2.0 が主流。特許条項がある点が利点。
- **ドキュメント**: CC BY / BY-SA。
- **OSHWA 認証**: 認証を受けるには次の 2 点が必要。NC 系ライセンスはこの条件を満たさない。
  - 「改変に適した形式」でソースを公開していること
  - OSHW 適合のライセンスを使っていること

## 6. 本プロジェクトへの示唆

[architecture.md](../architecture.md) と [ADR](../adr/) に反映した。要点は以下のとおり。

- 設計の正本を **git 内の code-CAD とパラメータ** にし、成果物はすべて CI で生成する。
- **検証（チェック）を設計と同じリポジトリに置き**、変更のたびに数値でフィードバックする。
- BOM はモデルから生成し、価格には日付を、データには検証状態を付ける。
- アクチュエータは **カタログ（データ）として抽象化** し、差し替えたときの影響もチェックで検出する。
- HW は CERN-OHL-W、SW は Apache-2.0、文書は CC-BY-4.0 とし、REUSE で機械的に検証する。

主な出典: MEVIUS (arXiv 2409.14721)、Pupper v3 docs、Open_Duck_Mini、Berkeley-Humanoid-Lite (arXiv 2504.17249)、ToddlerBot (arXiv 2502.00893)、SO-ARM100、OpenArm、PAROL6、reachy_mini、moteus、ODrive、onshape-to-robot、robot_descriptions.py、KiBot、Text-to-CadQuery (arXiv 2505.06507)、CERN-OHL、OSHWA。
