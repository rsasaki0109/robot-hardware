# ADR-0001: 設計の正本を build123d による code-CAD にする

## 状況

既存のプロジェクトの多くは、CAD の正本を Onshape や Fusion に置いている（[調査](../research/landscape.md)）。
その結果、次の問題が起きている。

- 差分レビューができない
- パラメトリックな再利用ができない
- AI が編集できない
- アカウントやクラウドに依存する

## 決定

- 部品のジオメトリは **build123d（Python、OCCT カーネル、Apache-2.0）** で書く。
- 寸法はすべて `params.yaml` とカタログから導出する。
- STEP（mm）を必ず出力し、他の CAD で開けるようにする。

## 根拠

- **B-rep を扱える**: STEP の入出力ができ、厳密な質量特性と厳密なブーリアン演算（干渉体積）が使える。OpenSCAD はメッシュ CSG なので、これらができない。
- **AI との相性**: Python で書け、テキストで差分が取れ、実行して検証できる。Text-to-CAD の研究も CadQuery 系のコード生成に収束している。
- **CadQuery との比較**: build123d の方が API が素直（algebra mode）で、型も明確。ただしカーネルが同じなので、必要になれば CadQuery の資産も使える。

## 却下した代替案

- **Onshape + onshape-to-robot**: 実績はあるが、正本がクラウド上の独自形式になる。
- **FreeCAD スクリプト**: API が重く、ヘッドレスの CI で扱いにくい。
- **OpenSCAD**: STEP を出力できない。

## 影響・既知の弱点

- 板金の展開、フィレットが複雑な形状、意匠面のモデリングは code-CAD が苦手とする。
  有機的な形状が必要な部品に限り、「STEP をインポートして穴だけ code で追加する」ハイブリッドを許容する（将来の ADR で扱う）。
- GUI で形状を確認するには ocp-cad-viewer（VS Code）か、本リポジトリの web viewer を使う。
