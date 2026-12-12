# Architecture Decision Records

重要な判断と、その根拠・却下した代替案を記録する。判断を覆すときは新しい ADR を追加し、古い ADR を Superseded にする。

| # | 決定 | 状態 |
|---|---|---|
| [0001](0001-code-cad-build123d.md) | 設計の正本を build123d による code-CAD にする | Accepted |
| [0002](0002-licensing.md) | HW は CERN-OHL-W-2.0、SW は Apache-2.0、文書は CC-BY-4.0 とし、REUSE で検証する | Accepted |
| [0003](0003-simulation-and-formats.md) | MuJoCo を第一級にし、URDF は互換出力にする。衝突はプリミティブのみ | Accepted |
| [0004](0004-first-robot-q1.md) | 最初のロボットを STS3215 を使う 12DoF の小型四脚 (Q1) にする | Accepted |
| [0005](0005-generated-artifacts.md) | 生成物は git に入れず、CI の成果物と Pages で配布する | Accepted |
| [0006](0006-monorepo.md) | モノレポにする | Accepted |
| [0007](0007-checks-and-verification-levels.md) | 設計ルールをテストとして書き、検証レベルを明示する | Accepted |
