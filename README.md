# robot-hardware

**Open-source robot hardware, built and tested like software.**
A robot here is code plus parameters. CAD (STEP/STL), URDF, MJCF, BOM with cost, a browser 3D viewer
and a design report are all generated from it, and CI checks every change.

**ロボットのハードウェアを、ソフトウェアのように「ビルドしてテストできる」ものにする。**
誰でも、そして AI エージェントでも、ロボットを設計・製造・組立・改造できるオープンソース基盤です。

> ⚠️ **Status: UNVERIFIED.** No design in this repository has been built or tested on real hardware
> yet. Manufacturability and safety are **not** guaranteed. See [SAFETY.md](SAFETY.md).

**Try it in the browser: <https://rsasaki0109.github.io/robot-hardware/>.** You can turn the robots, move
their joints and run Q1 walking and turning in MuJoCo (WebAssembly). Simulation only: it does not show that the
hardware will walk.

![Q1 in the browser viewer](docs/images/q1-viewer.png)

## なぜ作るのか

既存のオープンハードウェアには、共通する問題があります（[調査](docs/research/landscape.md)）。

- CAD の正本がクラウド上の独自形式にある
- URDF を手で編集している
- BOM がスプレッドシートで管理されている
- CI が無い

そのため、変更が正しいかどうかは **実機を作るまで** 分かりません。
本プロジェクトでは、この「変更 → 検証」のループを秒単位に縮めます。

```
robots/q1/params.yaml ─┐
robots/q1/robot.py   ──┼─ rhw build q1 (~6 s) ─▶ STEP · print STL · URDF · MJCF · ROS 2 pkg · Isaac Lab cfg
catalog/*.yaml       ──┘                          BOM (cost) · 3D viewer · report.json (25+ checks)
```

| Check（例） | 何を見るか |
|---|---|
| `geom.interference` | 関節空間を掃引し、B-rep のブーリアン演算で部品同士の干渉体積を厳密に求める |
| `print.*.bed` | すべての印刷部品が 220 mm 級の FDM に収まるか |
| `elec.*` | 電圧の余裕、ヒューズ、レギュレータ容量、稼働時間 |
| `sim.stand`, `sim.walk` | MuJoCo での起立、開ループトロット、非足接触 |
| `act.stand_torque_margin` | 起立時の連続トルクの余裕 |
| `bom.*` | 全部品に価格と出典があるか、データが検証済みか |

実例: アクチュエータを XL430 に差し替えるとチェックが干渉を検出しました。`rhw sweep` で大腿長を決めて修正しています（[architecture.md §3](docs/architecture.md)）。

## Quick start

```bash
pip install -e ".[dev]"
rhw build q1                      # everything → build/q1/ ; read build/q1/report.md
rhw build q1 --set leg.shank_length=90          # try a change without editing files
rhw sweep q1 leg.thigh_length=80,84,88 --interference
rhw build q1 --variant xl430      # swap actuators: brackets and pockets regenerate
make serve                        # browser viewer at http://localhost:8000
rhw sysid demo                    # hardware bring-up rehearsal on the bus emulator
pytest -q                         # unit + end-to-end tests (~35 s)
```

## 最初のロボット: Q1

12DoF の小型四脚ロボットです。FDM プリント部品と Feetech STS3215 を 12 個使い、計算機は Raspberry Pi 5 です。

- 質量: 約 1.3 kg
- 部品代: 約 $360（推定）

詳細は [robots/q1](robots/q1/README.md)、選定理由は [ADR-0004](docs/adr/0004-first-robot-q1.md) を参照してください。

## 実機への道筋（sim2real）

18 自由度の小型ヒューマノイド [hm1](robots/hm1/README.md)（未検証、立位のシミュレーションまで）もあります。
10 自由度の蛇型ロボット [s1](robots/s1/README.md)（未検証、シミュレーションで横ばい・転がり・尺取りの 3 歩容）もあります。
18 自由度の六脚ロボット [hx1](robots/hx1/README.md)（未検証、シミュレーションで三脚歩容の歩行と旋回。校正治具と、エミュレータのゲートを通った歩行の方策あり）もあります。
2 個のサーボで走る履帯（クローラー）型ロボット [c1](robots/c1/README.md)（未検証、シミュレーションで直進・超信地旋回・15 mm の段差越え）もあります。
Q1 の胴体と脚に、蛇のモジュールで作った首と尾を付けたドラゴン型 [d1](robots/d1/README.md)（未検証、18 自由度、シミュレーションで 0.1 m/s までの歩行と旋回）もあります。
4 個のスラスターで泳ぐ水中ロボット（ROV）[u1](robots/u1/README.md)（未検証、シミュレーションで浮力と水の抵抗を扱い、前進・旋回・深度の保持）もあります。防水はシミュレーションでは確かめられません。
屋内用の 100 g 未満の小型ドローン [f1](robots/f1/README.md)（未検証、1S・40 mm プロペラ 4 枚、シミュレーションで離陸・移動・旋回・外乱からの復帰）もあります。実機は人が Betaflight で操縦し、rhw は動かしません。

1 自由度の試験台 [bench1](robots/bench1/README.md) でサーボの特性を **システム同定** し、その結果をカタログ経由で全ロボットのシミュレーションモデルに反映します。

この経路（ドライバ → 計測 → 同定）は、MuJoCo の上でサーボバスをバイト単位で再現する **エミュレータ** を使い、CI で毎回検証しています。

手順は [docs/bringup.md](docs/bringup.md) にあります。実機で試した結果は Issue の「Build report」で報告してください。

## ドキュメント

- [アーキテクチャと設計思想](docs/architecture.md)
- [既存プロジェクト調査](docs/research/landscape.md)
- [設計判断の記録 (ADR)](docs/adr/README.md)
- [ロードマップ](docs/roadmap.md)
- [実機立ち上げとシステム同定](docs/bringup.md)
- [安全性と検証レベル](SAFETY.md)
- [Contributing](CONTRIBUTING.md) / [AGENTS.md](AGENTS.md)（AI エージェント向け）

## License

| What | License |
|---|---|
| Hardware designs (`robots/`, `catalog/`) and generated CAD/URDF/MJCF | [CERN-OHL-W-2.0](LICENSES/CERN-OHL-W-2.0.txt) |
| Software (`src/`, `tests/`, `viewer/`) | [Apache-2.0](LICENSES/Apache-2.0.txt) |
| Documentation | [CC-BY-4.0](LICENSES/CC-BY-4.0.txt) |

Per-file licensing is declared in [REUSE.toml](REUSE.toml) and checked by `reuse lint` in CI.
See [LICENSE.md](LICENSE.md) and [ADR-0002](docs/adr/0002-licensing.md).
