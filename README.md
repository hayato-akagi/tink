# finger（ON/OFF切り替えと回転弾倉型配置の指）

動力モーター1個で前腕の内側のリングギアを回し、前腕の円周に並べた関節モジュール4個（ドグクラッチ＋ノック式ラッチ）のうち、ONのものだけを動かします。どれをONにするかは、書き込みモーター1個が選びます。正転するとゼネバ機構でターレットが隣のモジュールへ進み、逆転するとカムでラッチをノックします。

- 仕様：`spec/onoff_revolver_finger_spec.md`（第2版）
- 以前の方式：`legacy/stepped_gear/`（段付き変速機）、`legacy/freq_mux/`（周波数多重・共振器）。消さずに残してあります。実行の方法は、それぞれの README にあります。

## セットアップ

```
uv venv .venv && uv pip install -p .venv -e ".[sim,dev]"
```

## 構成

- `config/*.yaml`：すべての数値。実在部品には出典を、推定値には「推定」と書いてあります。
  - `parts`：部品
  - `forearm`：前腕と軸方向の並び
  - `writer`：ゼネバ機構、カム、押し棒、戻り止め、逆転止め
  - `module`：リングギア、ドグクラッチ、ラッチ、ベルクランク、ドラム
  - `drive`：減速と目安
  - `finger`：指
- `orf/`：ライブラリ
  - `params.py`、`motor.py`、`finger.py`：前の方式から引き継いだもの
  - `geneva.py`：ゼネバ機構
  - `writer.py`：カム・ラッチの力、書き込みの計画と時間
  - `drive.py`：歯車の寸法と強度、ドグクラッチ
  - `layout.py`：寸法のチェックと断面図
  - `mjcf.py`、`sim.py`、`shapes.py`：MuJoCo の段階Aモデル（仕様5.2）、制御（6章）、表示用の形
- `analysis/checkpoint1.py`：区切り1の計算（仕様4章）
- `results/checkpoint1/`：区切り1の結果と報告（`REPORT.md`）
- `viz/record_web.py`、`viz/web/`：指まで動かすシミュレーションの3D再生（ブラウザ）

## 実行（区切り1）

```
.venv/bin/python -m analysis.checkpoint1     # -> results/checkpoint1/*.csv, *.png, estimates.json（約1分）
.venv/bin/python -m pytest -q
```

## ブラウザで見る（区切り1の報告）

```
.venv/bin/python -m viz.report_html                                          # -> results/checkpoint1/html/
.venv/bin/python -m http.server 8771 --bind 127.0.0.1 -d results/checkpoint1/html   # http://localhost:8771 を開く
```

- `REPORT.md`、図、`estimates.json` からページを作り直します。計算をやり直したら、もう一度実行します。
- VSCode のリモート接続で動かしているときは、ポート 8771 を転送します。フォントは Google Fonts から読み込みます。

## 指まで動かすシミュレーション（MuJoCo、ブラウザで3D再生）

```
.venv/bin/python -m viz.record_web                                   # -> viz/web/data.json（約30秒）
.venv/bin/python -m http.server 8772 --bind 127.0.0.1 -d viz/web     # http://localhost:8772 を開く
```

- 書き込み（ターレットの送りとノック）→ ON → 駆動 → OFF を、グー→パー、指さし、手招き、トントン、左右に振る、指先2Nの保持の順に行います（仕様6.4）。
- 設定は `config/sim.yaml`。区切り1の判断がまだなので、クラッチの後の減速は仕様どおり N2 = 1（`config/module.yaml` の `drum.post_reduction`）、寸法は区切り1の案（カムの持ち上げ4.5、基礎円4.5 など）です。
- N2 = 1 では、OFFのときの関節の止まり位置はケースの爪のピッチで決まり、18.75°おきです。制御はドラム（クラッチの出力）の角度を見て、この位置で止めます。
- 静止画の確認用に `?t=秒&v=oblique|face1|face2|side|finger&pause=1` を付けて開けます。

## 書き込みを速くする検討（区切り2）

```
.venv/bin/python -m analysis.writer_speed       # 書き込みモーターの減速比ごとの時間と力の余裕 -> results/checkpoint2/writer_speed.csv
.venv/bin/python -m analysis.pipeline_compare   # デモ全体の時間（工夫と減速比の組み合わせ）-> results/checkpoint2/pipeline*.csv（約2分）
```

- 工夫は `config/sim.yaml` の `writer.pipeline` で切り替えます（既定はすべて false＝仕様6.2の手順どおり）。
  - 案1 `index_ahead`：指が動いている間にターレットを回しておく
  - 案2 `press_hold`：ボタンを押し込んだまま待ち、止めたときに離すだけにする
  - 案3 `off_on_the_fly`：止めずに遅くして、ケースの爪で止める（仕様6.2の手順2の変更）
- 減速比は `writer.ratio`（`parts.writer_motor_options` の値。既定は298）。

## 区切り2の検討：予約・一斉反映の機構（提案）

ノックはハートカムを切り替えるだけ（予約）にし、モジュールの間の反映プランジャで共通の反映リングを回して、全部のクラッチを一度に切り替える機構。仕様6.2とラッチの変更なので `config/sim.yaml` の `writer.mechanism`（`direct` = 仕様、`preselect` = 提案）で切り替える。寸法と力の見込みは `config/writer.yaml` の `preselect`。

- ターレット：ゼネバ8溝（偶数の駅 = モジュール、奇数 = 反映）、G1:G2 = 36:12 の3:1増速で1駅0.07 s
- 反映：プランジャのピンがリングの窓の縁を押してリングを回し、リング上面の溝がロックピンを引き下げてフォークを放す。予約ばねがフォークを予約の側へ動かす。溝はロックピンを両向きに押すので、ばねなしで勝手に抜けない。フォークの溝は30°の傾き（反映の力 1.6 N、角形なら 17.8 N）
- 形と動き：`orf/preselect_mech.py`（窓と溝の道すじ、カム・ゼネバから全部の部品の位置を計算）。`tests/test_preselect_mech.py` が設計の余裕（押し棒の誤差 ±0.3 mm）と動きの順番を確かめる
- 制御：`RevolverSim.prestage(on)`（止まっている間・動いている間に予約）、`move_to(..., then=...)`（次の動作のONを最後の反映に含める）、`set_pipeline(stage_ahead=...)`
- 部品：`python -m cad.build_preselect` → `cad/out/preselect/*.step, *.stl`、`viz/web/parts/`（`viz/web/parts.html` で動きを見る）。各コマの部品を CAD の実体で置き、重なり（体積 0）と案内とのすきまを確かめる（結果は `results/checkpoint2/preselect_mech.json`）。`--quick` で6コマおき
- 動力の道すじも CAD で描く（`config/module.yaml` の `cad_train`）：リングギア（内歯83）→ 入力歯車（18）→ 入力軸 → 入力の爪 ｜ スリーブ（出力軸のスプライン、キー3本）→ 出力軸 → 遊星（太陽12・遊星12×3・固定の内歯36、N2 = 4、キャリア出力）→ ドラム（半径5）→ ガイド滑車 → 腱。歯車はインボリュート（`orf/involute.py`、バックラッシ 0.1 mm）で、かみ合いの位相は `Mech._train` が決める。腱は `viz/web/train.js` が描き、白い印がドラムの回転といっしょに動く。軸受とエンコーダは描いていない
- 反映の仕組みの解説アニメーション：`python -m cad.commit_explainer` → `viz/web/parts/commit_anim.json`、`viz/web/commit.html`（章ごとに止まる。関係する部品だけ色付き、動く部品に矢印、押す順の表示、リング角度とロックピンのグラフ）
- シミュレーションの再生（`viz/web/index.html#preselect`）も同じ部品で描く：`RevolverSim` は記録の各コマに部品の状態（ターレット・カム・ボタン・ラッチ・スリーブ・入出力の角度）を残し、`viz.record_web --preselect` が `orf.preselect_mech.state_from_sim` で全部の部品の位置にする。予約方式では、シミュレーションの押し棒の上がり方も CAD の平らな先端のもの（`FlatRodCam`）を使う。そのコマで部品が重ならないことは `python -m cad.check_sim`（→ `results/checkpoint2/preselect_sim_check.json`）
- 比較：`python -m viz.record_web --all` のあと `python -m analysis.preselect_compare` → `results/checkpoint2/preselect.csv`。通常のデモでは仕様＋案1・案2 38.4 s、仕様 42.0 s。予約方式のデモ（指が動いている間に書く）では予約方式 35.6 s、同じデモを仕様＋案1・案2 で 36.6 s（指の機構を厳密にした後の値。前は 32.1 s と 36.7 s）
- 同時に直したこと：動力モーターの位置ループの巻き上がり（電流制限中に目標が先に行き、止めるときに引き戻されていた）。仕様の機構でも速くなった

## 指の機構（腱の通り道まで厳密に）

- 形と腱の道すじ：`orf/finger_mech.py`（関節ごとのプーリー・ピンの切り欠き・はとめの位置）。MuJoCo のモデル（`orf/mjcf.py`）も CAD（`cad/build_finger.py`）もここから作る。数値は `config/finger.yaml` の `mech`
- 腱の入口：手首プレート面（`sim.x_wrist`）の、モジュールのガイドプーリーから出るワイヤーの線上。シミュレーションの腱と CAD の動力の道すじ（`config/module.yaml` の `cad_train.tendon`）が同じ線になる
- 関節：各関節の先の節に半径 `finger.r` のプーリー。t は上側を回って曲げ、b は下側を回って伸ばす。先の関節へ行く腱は、手前の関節の回転軸の上を、ピンの切り欠きの縁で曲がって通る（関節どうしの干渉なし。曲げたときの伸びは角の丸みの分だけで、t・b 同じ）。左右振り（ABD）の軸は、曲げの腱が軸線の上を高さを変えて横切る（±20°で1本あたり -0.10 mm）
- 部品：`python -m cad.build_finger` → `cad/out/finger/*.step, *.stl`、`viz/web/finger/`（`viz/web/finger.html` で動かして見る）。腱の溝は、各関節を動かしたときの腱の道すじ（MuJoCo の経路）をそのまま削る。各関節の範囲と 3⁴ の組み合わせで、部品どうし・腱と部品の重なりと腱どうしのすきまを確かめる → `results/checkpoint2/finger_mech.json`（約15分。`--reuse` で削った部品を使い回す）
- `abd_offset` は 6 → 13 mm（MCP のプーリー半径 8 mm が ABD の軸の後ろにはみ出さないように）
