# ADR-0003: MuJoCo を第一級にし、URDF は互換出力にする

## 決定

- 検証用のシミュレータは **MuJoCo**。MJCF は自前の exporter で生成する。
- **衝突形状はプリミティブのみ**（box、sphere、capsule）とする。メッシュは表示専用。
- URDF は MJCF と同じモデルから生成する。ROS 2 用の description パッケージと Isaac Lab 用の ArticulationCfg も併せて出力する。
- 整合性は CI で次の 3 点を照合する。
  - URDF と MJCF の質量の一致
  - 解析 IK、モデルの FK、MuJoCo の FK の一致
  - 出力の決定性（同じ入力から同じ出力が得られること）

## 根拠

- MuJoCo は CPU だけの CI で数秒で動く。MJX や MuJoCo Playground を使えば、GPU で強化学習まで同じ MJCF で行える。
  Open Duck Mini などの小型ロボットコミュニティも、この経路に移行している。
- Isaac Lab は高性能だが、GPU と Omniverse が必要で CI では回せない。そのため互換出力の扱いにし、「未検証」と明示する。
- プリミティブで衝突を扱うと、MJX 互換になり、高速で安定する。メッシュ同士の正確な干渉は CAD 側（B-rep）で検査する。

## 却下した代替案

- **URDF を正本にして MJCF に変換する**: 変換を挟むとアクチュエータ、センサ、keyframe などの情報が失われる。
- **Gazebo を主にする**: 強化学習のエコシステムが弱く、CI も重い。
