# 実機立ち上げとシステム同定の手順

> この手順はまだ実機で通していない（UNVERIFIED）。必ずエミュレータで一通りリハーサルしてから実機で行うこと。
> 実機でつまずいた点は [ビルドレポート](../.github/ISSUE_TEMPLATE/build-report.yml) で報告してほしい。

## 全体の流れ

```
bench1 を製作 → 校正 → 励起ログ取得 → rhw sysid fit → (ハードウェア由来なら) rhw sysid apply
     → catalog/sysid/<actuator>.yaml → すべてのロボットの MJCF/URDF/Isaac Lab のゲインが自動更新
     → Q1 の sim チェック・RL がより現実に近いモデルで回る
```

最初に bench1（1 自由度の振り子）から始める。理由は次のとおり。

- 負荷（アーム、ボルト、ナット）の慣性と重力トルクが CAD とカタログ（または秤量値）から分かるので、サーボ側のパラメータ（kp、粘性、ロータ慣性、摩擦、遅延）を分離して推定できる。
- トルクを切るとアームが真下に垂れるので、その位置（q=0）をそのまま原点校正に使える。
- 部品代は約 $56、印刷は約 2 時間と小さい。

## 0. エミュレータでリハーサルする（ハードウェア不要）

```bash
rhw sysid demo                        # 校正 → 励起 → ログ → 同定 を通しで実行し、隠された真値と比べる
rhw build bench1
rhw hw scan bench1 --emulate
rhw hw calibrate bench1 --emulate
rhw hw log bench1 --emulate -o rehearsal.csv
rhw sysid fit bench1 rehearsal.csv
```

エミュレータは、MuJoCo モデルの上で Feetech プロトコルをバイト単位で再現する。
同じドライバ、同じ安全クランプ、同じコマンドがそのまま動く。
エミュレータには「隠された真値」が仕込んであり、テスト対象のコードからは見えない。

- サーボパラメータ（カタログの値から摂動させたもの）
- 遅延
- 取付オフセット

CI ではこの真値を同定で回収できること（kp ±10%、遅延 ±6 ms など）を検証している。
**エミュレータで同定した結果はカタログに適用できない**（ツール側で拒否する）。

IMU も同じようにリハーサルできる: `rhw hw imu q1 --emulate`。BNO08x のプロトコル（I2C 上の SHTP）をバイト単位で再現し、
隠された取付誤差とヨードリフトを持つ。静止させて読み、水平時の傾き、ジャイロのバイアス、ヨードリフトを報告する。

## 1. bench1 を製作する

1. `rhw build bench1`。部品と手順は `build/bench1/assembly.md` と `bom.md` に出力される。
2. サーボ 1 個に ID 1 を割り当てる。中心位置（tick 2048）でアームが真下を向くように、ホーンを取り付ける。
3. ベースを机の端に C クランプで固定する。アームは机の外側で振れるようにする。
4. M12 ボルトとナットを **秤で量り**、`robots/bench1/params.yaml` の `load.mass_g` に書く。
   これで負荷モデルが実測値になる。warn `bench1.load_measured` が消えることを確認する。

## 2. 初回通電と校正

1. 電流制限付きの電源（12 V、制限 1 A 程度から）を使い、ヒューズを入れる。
2. `rhw hw scan bench1` で ID 1 が応答することを確認する。
3. トルクオフのままアームを静止させ、真下に垂れた状態で
   `rhw hw calibrate bench1 --write` を実行する。`hardware.yaml` の offset が更新される。
4. `rhw hw read bench1` を実行しながらアームを手で前後に動かし、符号を確認する。
   viewer の `shaft` スライダの正方向と一致しなければ、`sign` を反転する。

## 3. 励起とログ

```bash
rhw hw log bench1 -o logs/bench1_$(date +%F).csv --i-understand-this-moves-hardware
```

- 約 13 秒の動作になる。内訳はステップ応答 → チャープ（0.3〜3 Hz）→ ゆっくりした往復。
- 安全機構: 関節リミットのクランプ、1 指令あたり 0.15 rad の変化量制限、トルク制限（hardware.yaml）。終了時にはトルクを切る。
- **アームの回転範囲に手や物を置かないこと。**

## 4. 同定と適用

```bash
rhw sysid fit bench1 logs/bench1_2027-01-10.csv -o result.yaml
rhw sysid apply result.yaml       # source: hardware で、かつ held-out RMSE が事前値より良い場合のみ
rhw check q1                      # 同定済みゲインで Q1 の sim チェックを再実行
```

- PR には次の 2 つを含めること。
  - `catalog/sysid/<actuator>.yaml`（出所: ベンチ、ログのハッシュ、日付、誤差）
  - 生ログ（`logs/` 配下）
- report の `act.<actuator>.model` が pass に変わる。

## 5. Q1 の立ち上げ

- 生成される組立ガイド（`build/q1/assembly.md`）に従う。
- サーボは中心位置でホーンを付ける。
- 校正の要点:
  - 校正治具 `print/calib_jig_half.stl` を 2 個印刷し、M3×12 ボルト 2 本で接合して平らな机に置く（凸と凹が噛み合う）。
  - トルクを切った状態で、各脚を `calib` 姿勢（ロール 0、膝は外向き）に曲げる。
    胴体底のスロットにピンが入り、側面がレールに収まり、4 本の足先がそれぞれ受けに入るように、真上から載せる。
  - 足先を受けに軽く押し付けたまま、`rhw hw calibrate q1 --pose calib --write` を実行する。
  - 治具の位置決め精度は、印刷誤差 0.2 mm を仮定した見積もりで各関節 1° 以内（`fixture.calib_jig.angle_error`）。
    これは未検証の見積もりなので、校正後に `rhw hw read q1` で、各関節が治具上で `calib` 姿勢の値を示すことを確かめる。
  - 事前にエミュレータで手順を確認できる: `rhw hw calibrate q1 --pose calib --emulate`
- 初回は脚を浮かせ、低いトルク制限で 1 関節ずつ確認する（[SAFETY.md](../SAFETY.md)）。
- IMU の確認（モーターは動かさない）:
  - BNO085 の H_INTN を GPIO に配線し、`hardware.yaml` の `imu.int_gpio` に `"/dev/gpiochip0:<line>"` の形で書く。
    Python パッケージ `gpiod`（v2）が必要。
  - 胴体を水平な机に置き、`rhw hw imu q1 --duration 60` を実行する。`level_roll_deg` と `level_pitch_deg` は、0 に近いはず
    （取付誤差＋推定誤差。データシートの静的な公称値は 1.5°）。大きければ取付か `imu.mount_rpy_deg` を見直す。
  - 軸の確認: 前を下げると重力の x が正に、左側を下げると重力の y が正に増える。上から見て反時計回りに回すと heading が増える。
  - `--duration 600` で静止時のヨードリフトを測る。結果は `build/q1/runs/imu_hardware.csv` に保存され、カタログには書き込まない。

## 6. Q1 をポリシーで歩かせる（未実行の手順）

1. 前提: 電池を満充電にする（3.7 V/セル未満だと始まらない）。§5 の校正（`rhw hw calibrate q1 --pose calib --write`）と IMU の確認が済んでいること。
2. エミュレータで手順を確認する: `rhw run q1 robots/q1/policies/ppo_walk.json --emulate --guided`
3. 前方 2 m を空け、ループキー（電源スイッチ）を手の届く位置に置く。
4. `rhw run q1 robots/q1/policies/ppo_walk.json --i-understand-this-moves-hardware` を実行し、表示に従う。
   各段階で `yes` 以外を入力すると、その場でトルクを切って止まる。Ctrl-C でも止まる。
5. ログは `build/q1/runs/hardware_<時刻>.csv` に保存される（カタログや hardware.yaml には書き込まない）。

## 7. HM1 の校正と立ち上げ（未実行の手順）

- 校正治具: `print/calib_jig_lower.stl` と `print/calib_jig_upper.stl` を印刷し、側壁のほぞを合わせて M3×16 ボルト
  4 本で接合し、平らな机に置く（[robots/hm1/README.md](../robots/hm1/README.md)）。
- トルクを切って、ロボットを `calib` 姿勢にする。座った姿勢（太ももを前に倒し、足裏は水平）で、上腕は後ろ、
  肘は直角にする。真上から下ろすと、2 本のピンが骨盤の床の穴に入り、足裏がポケットに、手先がカップに入る。
  骨盤・足・手を軽く押し付けたまま `rhw hw calibrate hm1 --pose calib --write` を実行する。
- 治具の精度は見積もりで各関節 2.7° 以内（要求 3°）。Q1（1°）より粗い。エミュレータのゲートはこの誤差を乗せて
  方策を試す。見積もりは未検証なので、校正後に `rhw hw read hm1` で、治具上で各関節が `calib` 姿勢の値を示すか確かめる。
- 立ち上げ（`rhw run hm1 <policy> --emulate --guided` で事前に確認する）: 治具 → **胴体を両手で支えて床に立たせる**
  （脚は脱力している）→ 支えたまま起立 → `release` でゆっくり手を離す（自立できなければトルクを切って止まる）→ 歩行。

## 8. HX1 の校正と立ち上げ（未実行の手順）

- 校正治具: `print/calib_jig_plate.stl` を 1 個、`print/calib_jig_arm.stl` を 6 個印刷する。脚が全長で約 0.40 × 0.33 m に
  広がるので、220 mm のベッドに収まる一体の治具は作れない。そこで、ベースプレート（216 mm 角。胴体の下に台座が 2 つ）に、
  6 本の同じアームをそれぞれ溝（ほぞ）と M3×12 ボルト 2 本で固定する。アームの先は足を受けるソケットで、机に接して立つ。
- トルクを切って、6 本の脚を `calib` 姿勢（ヨー 0、太ももを 0.35 rad 上げ、すねは鉛直。立位と同じ）にする。真上から下ろすと、
  台座の 2 本のピンが胴体の床の穴（前は丸穴、後ろは長穴）に入り、6 つの足先がソケットに入る。
  胴体と足を軽く押し付けたまま `rhw hw calibrate hx1 --pose calib --write` を実行する。
- 治具の精度は見積もりで各関節 3.4° 以内（要求 3.5°、`fixture.calib_jig.angle_error`）。Q1（1°）より粗い。
  アームごとに溝のはめあいの誤差があり、それが足先まで約 0.13 m のてこで効くため。エミュレータのゲートはこの誤差を乗せて
  方策を試す。見積もりは未検証なので、校正後に `rhw hw read hx1` で、治具上で各関節が `calib` 姿勢の値を示すか確かめる。
- 立ち上げは Q1 と同じ（`rhw run hx1 robots/hx1/policies/ppo_walk.json --emulate --guided` で事前に確認する）:
  治具 → 床に腹ばいで置く → 起立 → 歩行。

## 9. C1 を走らせる（未実行の手順）

- C1 には校正の姿勢も方策も無い。起動輪のサーボ 2 個を車輪モードにして、スキッドステアの指令（前進、後退、超信地旋回、
  曲進）を 1 つずつ走らせる。事前に `rhw drive c1 --command forward --emulate --guided` で手順を確認する。
- 実機では `rhw check c1` を通した `report.json`（`sim.drive.*` がすべて pass）が要る。
  `rhw drive c1 --command forward --duration 3 --i-understand-this-moves-hardware` を人が実行し、各段階で `yes` と入力する:
  事前確認（サーボの応答、IMU、電池、車輪モードの読み戻し）→ トルクを切ったまま床に置く（水平で静止）→
  周囲 2 m を空けて走らせる（最長 10 s、傾き 30° を超えたら止める）→ 速度 0、トルクオフ。
- 最初は台の上で履帯を浮かせて、左右の回転の向き（`hardware.yaml` の sign）を確かめること（エミュレータは確かめられない）。
- モードのレジスタ（33）は EEPROM にある。ドライバはロックのレジスタ（55）に触れず、毎回モードを書いて読み戻す。
  電源を入れ直した後にどちらのモードになるかは実機で確かめていない。この STS3215 を後で脚（位置の関節）に使い回すなら、
  先に `rhw hw read` などでモードが 0 であることを確かめること。

## 同定モデルの限界

- 現在のモデルは「位置サーボ = 飽和付き P 制御 + 粘性 + クーロン摩擦 + ロータ慣性 + 一定遅延」である。
  STS3215 の内部制御（不感帯、速度制限、電圧依存）は表現できていない。
  実機ログで残差に系統的なずれが出たら、モデルを拡張する（ロードマップ）。
- 摩擦が小さい個体では、摩擦の推定値が不安定になる（感度が低いため）。
