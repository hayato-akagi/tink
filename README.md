# tink

モーター2個で指1本（4関節）を動かすロボットハンドの指の設計です。計算、MuJoCo のシミュレーション、CAD と、ブラウザで見る 3D 表示をまとめています。

## しくみ

- **動力モーター（1個）**：前腕の内側のリングギアを回します。リングギアは、前腕の円周に並んだ関節モジュール4個の入力歯車を、いっしょに回します。
- **関節モジュール（4個）**：MCP の曲げ伸ばし、MCP の左右の振り、PIP、DIP の4関節に1個ずつあります。中にはドグクラッチとノック式ラッチ（ハートカム）があります。
  - ON のモジュールでは、出力のドラムが回って腱を巻き取ります。
  - OFF のモジュールでは、出力がケースに固定され、関節はその位置で止まります。
- **書き込みモーター（1個）**：どのモジュールを ON にするかを選びます。前腕の中心にあります。
  - 正転すると、ゼネバ機構でターレットが隣のモジュールへ進みます。
  - 逆転すると、カムが押し棒を突き出し、ラッチをノックします。
- **指**：腱だけで動き、指の中に電気部品はありません。

仕様は [spec/onoff_revolver_finger_spec.md](spec/onoff_revolver_finger_spec.md)（第2版）です。

## いまの状態

| 段階 | 内容 | 結果 |
|---|---|---|
| 区切り1 | 寸法、書き込みの力、ゼネバ機構、ドグクラッチ、駆動、書き込みの時間、部品表 | [results/checkpoint1/REPORT.md](results/checkpoint1/REPORT.md) |
| 区切り2 | 書き込みを速くする検討。予約・一斉反映の機構（案1）。指の機構を腱の通り道まで作り込む | `results/checkpoint2/` |
| 案2 | 案1を印刷しやすく作り直したもの。肉厚 1.5 mm 以上、鋼の板ばね、歯車をそろえる、N2 = 1 | `results/v2/` |

## セットアップ

Python 3.11 以上と [uv](https://docs.astral.sh/uv/) を使います。

```
git clone <このリポジトリ> tink && cd tink
uv venv .venv && uv pip install -p .venv -e ".[sim,dev,cad]"
.venv/bin/python -m pytest -q
```

- `sim`（MuJoCo）はシミュレーションに、`cad`（CadQuery）は部品の生成に使います。計算だけなら `.[dev]` で動きます。
- `viz/web/` と `results/` には生成済みのデータが入っています。何も計算しなくても、すぐブラウザで見られます。

## ブラウザで見る

`viz/web/` を HTTP で出して開きます（`file://` では読めません）。

```
.venv/bin/python -m http.server 8773 --bind 127.0.0.1 -d viz/web
```

| ページ | 見られるもの |
|---|---|
| `index.html` | 指まで動かすシミュレーションの3D再生（`#preselect` で予約方式） |
| `v2.html` | 案2の部品と動き、重なりの確認。`#parts` で部品と購入品の一覧 |
| `parts.html` | 案1（予約・一斉反映）の部品と動き、肉厚が足りない所 |
| `commit.html` | 一斉反映のしくみの解説アニメーション |
| `finger.html` | 指の部品と腱の通り道 |

- VSCode のリモート接続で動かしているときは、使うポートを転送します。
- フォントは Google Fonts から読み込みます。オフラインでは別のフォントで表示されます。
- 静止画の確認用に、`index.html?t=秒&v=oblique|face1|face2|side|finger&pause=1` の形で開けます。

## よく使うコマンド

| コマンド | 出力 | 時間の目安 |
|---|---|---|
| `python -m analysis.checkpoint1` | `results/checkpoint1/` | 約1分 |
| `python -m viz.record_web` | `viz/web/data.json` | 約30秒 |
| `python -m cad.build_v2` | `cad/out/v2/`、`viz/web/v2/`、`results/v2/check.json` | 約40分（`--quick` で短く） |
| `python -m cad.build_preselect` | `cad/out/preselect/`、`viz/web/parts/` | — |
| `python -m cad.build_finger` | `cad/out/finger/`、`viz/web/finger/` | 約15分（`--reuse` で短く） |
| `python -m cad.export_print` | `print/`（3D プリントする部品の STEP・STL と一覧） | 数秒 |
| `python -m cad.export_print --release` | 上に加えて、Releases に置く `dist/print_parts.zip` と `dist/assembly_v2.step.zip` | 約2分 |

どれも `.venv/bin/python` で、このフォルダから実行します。くわしくは下の「くわしい説明」を見てください。

## フォルダ

| フォルダ | 内容 |
|---|---|
| `config/*.yaml` | すべての数値。実在部品には出典を、推定値には「推定」と書いてあります |
| `orf/` | ライブラリ（orf = on/off revolver finger）。機構の形と動き、力の計算、MuJoCo のモデルと制御 |
| `analysis/` | 区切りごとの計算 |
| `cad/` | CadQuery で部品を作り、各コマで重なりと肉厚を確かめる |
| `viz/` | ブラウザで見るページと、その生成 |
| `results/` | 計算と確認の結果 |
| `print/` | 3D プリントする部品（案2と指）の一覧（[print/README.md](print/README.md)）。STEP と STL は Releases にある |
| `spec/` | 仕様 |
| `tests/` | pytest |
| `legacy/` | 以前の方式（下を見てください） |

## CAD のファイル（STEP・STL）

STEP と STL は大きいので、git には入れていません。[Releases](../../releases) から次の2つをダウンロードできます。

| ファイル | 中身 |
|---|---|
| `print_parts.zip` | 3D プリントする部品（案2と指）の STEP（直す用）と STL（印刷する用）。部品の一覧は [print/README.md](print/README.md) |
| `assembly_v2.step.zip` | 組み立てた位置の STEP。購入品と指を含む全部の部品が入っています（展開すると約 110 MB） |

コードから作るときは、次のコマンドを順に実行します。

1. `cad.build_v2` と `cad.build_finger` を実行すると、全部品の STEP・STL が `cad/out/` にできます（約 220 MB）。
2. `python -m cad.export_print --release` を実行すると、2つの zip が `dist/` にできます。

## 以前の方式

消さずに残してあります。動かし方は、それぞれの README にあります。

- [legacy/stepped_gear/](legacy/stepped_gear/)：段付き変速機（関節ごとの7段の変速機）
- [legacy/freq_mux/](legacy/freq_mux/)：周波数多重（共振器と脱進機）

## ライセンス

まだ決めていません。ライセンスが決まるまでは、見ることはできますが、使うこと・変えること・配ることはできません。

---

# くわしい説明

## config の中身

- `parts`：部品
- `forearm`：前腕と、軸の方向の並び
- `writer`：ゼネバ機構、カム、押し棒、戻り止め、逆転止め。予約方式の寸法と力の見込み（`preselect`）
- `module`：リングギア、ドグクラッチ、ラッチ、ベルクランク、ドラム。動力の道すじの CAD（`cad_train`）
- `drive`：減速と目安
- `finger`：指（`mech` は指の機構の数値）
- `sim`：シミュレーションと制御
- `v2`、`v2_bought`：案2の数値と購入品
- `preselect_bought`：案1の購入品

## orf の中身

- `params.py`、`motor.py`、`finger.py`：以前の方式から引き継いだもの
- `geneva.py`：ゼネバ機構
- `writer.py`：カム・ラッチの力、書き込みの計画と時間
- `writer_speed.py`：書き込みを速くする検討
- `drive.py`：歯車の寸法と強度、ドグクラッチ
- `involute.py`：インボリュート歯車の形
- `layout.py`：寸法のチェックと断面図
- `mjcf.py`、`sim.py`、`shapes.py`：MuJoCo の段階Aモデル（仕様5.2）、制御（6章）、表示用の形
- `preselect_mech.py`：案1（予約・一斉反映）の形と動き
- `finger_mech.py`、`finger_paths.py`：指の形と腱の道すじ、指の運動学
- `v2_mech.py`、`leaf.py`：案2の形と動き、板ばねの計算

## 区切り1

```
.venv/bin/python -m analysis.checkpoint1     # -> results/checkpoint1/*.csv, *.png, estimates.json（約1分）
.venv/bin/python -m viz.report_html          # -> results/checkpoint1/html/
.venv/bin/python -m http.server 8771 --bind 127.0.0.1 -d results/checkpoint1/html   # http://localhost:8771
```

`viz.report_html` は、`REPORT.md`、図、`estimates.json` から報告のページを作り直します。計算をやり直したら、これももう一度実行します。

## 指まで動かすシミュレーション（MuJoCo）

```
.venv/bin/python -m viz.record_web                                   # -> viz/web/data.json（約30秒）
.venv/bin/python -m http.server 8772 --bind 127.0.0.1 -d viz/web     # http://localhost:8772
```

- 書き込み（ターレットの送りとノック）→ ON → 駆動 → OFF を、次の順に行います（仕様6.4）。
  1. グー→パー
  2. 指さし
  3. 手招き
  4. トントン
  5. 左右に振る
  6. 指先 2 N の保持
- 設定は `config/sim.yaml` にあります。
- クラッチの後の減速 N2 は `config/module.yaml` の `drum.post_reduction` です。仕様では 1 ですが、2026-12-08 に 4 を採用しました。
- OFF のときの関節の止まり位置は、ケースの爪のピッチで決まります（N2 = 1 なら 18.75° おき）。制御はドラム（クラッチの出力）の角度を見て、この位置で止めます。

## 書き込みを速くする検討（区切り2）

```
.venv/bin/python -m analysis.writer_speed       # 書き込みモーターの減速比ごとの時間と力の余裕 -> results/checkpoint2/writer_speed.csv
.venv/bin/python -m analysis.pipeline_compare   # デモ全体の時間（工夫と減速比の組み合わせ）-> results/checkpoint2/pipeline*.csv（約2分）
```

- 工夫は `config/sim.yaml` の `writer.pipeline` で切り替えます。false にすると、仕様6.2の手順どおりになります。
  - 案1 `index_ahead`：指が動いている間に、ターレットを回しておく（既定 true）
  - 案2 `press_hold`：ボタンを押し込んだまま待ち、止めたときに離すだけにする（既定 true）
  - 案3 `off_on_the_fly`：止めずに遅くして、ケースの爪で止める（仕様6.2の手順2を変える）
- 減速比は `writer.ratio` で、`parts.writer_motor_options` の中から選びます。既定は 100（前の選定は 298）です。

## 案1：予約・一斉反映の機構

ノックはハートカムを切り替えるだけにします（予約）。モジュールの間の反映プランジャで共通の反映リングを回し、全部のクラッチを一度に切り替えます。仕様6.2とラッチを変えるので、`config/sim.yaml` の `writer.mechanism` で切り替えます（`direct` = 仕様、`preselect` = この案）。寸法と力の見込みは `config/writer.yaml` の `preselect` にあります。

- **ターレット**：ゼネバ8溝です。偶数の駅はモジュール、奇数の駅は反映です。G1:G2 = 36:12 の3:1増速で、1駅 0.07 s です。
- **反映**：
  1. プランジャのピンが、リングの窓の縁を押してリングを回します。
  2. リング上面の溝がロックピンを引き下げ、フォークを放します。
  3. 予約ばねが、フォークを予約の側へ動かします。
  
  溝はロックピンを両向きに押すので、ばねがなくても勝手に抜けません。フォークの溝は 30° の傾きです（反映の力 1.6 N。角形なら 17.8 N）。
- **形と動き**：`orf/preselect_mech.py` です。窓と溝の道すじ、カムとゼネバから、全部の部品の位置を計算します。`tests/test_preselect_mech.py` は、設計の余裕（押し棒の誤差 ±0.3 mm）と、動きの順番を確かめます。
- **制御**：
  - `RevolverSim.prestage(on)`：止まっている間や動いている間に予約する
  - `move_to(..., then=...)`：次の動作の ON を、最後の反映に含める
  - `set_pipeline(stage_ahead=...)`
- **部品**：`python -m cad.build_preselect` で、`cad/out/preselect/*.step, *.stl` と `viz/web/parts/` を作ります。動きは `viz/web/parts.html` で見ます。各コマの部品を CAD の実体で置き、重なり（体積 0）と案内とのすきまを確かめます（結果は `results/checkpoint2/preselect_mech.json`）。`--quick` で6コマおきにします。
- **肉厚**：`python -m cad.thickness` で、`results/checkpoint2/thickness.json` と `viz/web/parts/thin.json` を作ります。機構の部品をボクセルにして、印刷部品 1.2 mm、鋼のピン φ1.0 より細い所を探します（約1分）。
  - `cad.build_preselect` は `viz/web/parts/*.json` を消して作り直します。そのあと `cad.thickness` と `cad.commit_explainer` も実行します。
  - `parts.html` では部品ごとに表示を切り替えられます（最初は予約・一斉反映の機構だけ）。細い所は赤で出せます。
- **動力の道すじ**も CAD で描きます（`config/module.yaml` の `cad_train`）。道すじは次の順です。
  1. リングギア（内歯83）
  2. 入力歯車（18）
  3. 入力軸
  4. 入力の爪 ｜ スリーブ（出力軸のスプライン、キー3本）
  5. 出力軸
  6. 遊星（太陽12・遊星12×3・固定の内歯36、N2 = 4、キャリア出力）
  7. ドラム（半径5）
  8. ガイド滑車
  9. 腱
  
  歯車はインボリュート（`orf/involute.py`、バックラッシ 0.1 mm）です。かみ合いの位相は `Mech._train` が決めます。腱は `viz/web/train.js` が描き、白い印がドラムの回転といっしょに動きます。軸受とエンコーダは描いていません。
- **解説アニメーション**：`python -m cad.commit_explainer` で、`viz/web/parts/commit_anim.json` を作ります。見るのは `viz/web/commit.html` です。
  - 章ごとに止まる
  - 関係する部品だけ色が付く
  - 動く部品に矢印が出る
  - 押す順を表示する
  - リング角度とロックピンのグラフを出す
- **シミュレーションの再生**（`viz/web/index.html#preselect`）も、同じ部品で描きます。
  - `RevolverSim` は記録の各コマに、部品の状態（ターレット・カム・ボタン・ラッチ・スリーブ・入出力の角度）を残します。`viz.record_web --preselect` が、`orf.preselect_mech.state_from_sim` でそれを全部の部品の位置にします。
  - 予約方式では、シミュレーションの押し棒の上がり方も、CAD の平らな先端のもの（`FlatRodCam`）を使います。
  - そのコマで部品が重ならないことは、`python -m cad.check_sim` で確かめます（→ `results/checkpoint2/preselect_sim_check.json`）。
- **比較**：`python -m viz.record_web --all` のあと、`python -m analysis.preselect_compare` で `results/checkpoint2/preselect.csv` を作ります。

  | デモ | 方式 | 時間 |
  |---|---|---|
  | 通常のデモ | 仕様＋案1・案2 | 38.4 s |
  | 通常のデモ | 仕様 | 42.0 s |
  | 予約方式のデモ（指が動いている間に書く） | 予約方式 | 35.6 s |
  | 予約方式のデモ（指が動いている間に書く） | 仕様＋案1・案2 | 36.6 s |

  指の機構を厳密にした後の値です。前は 32.1 s と 36.7 s でした。
- **同時に直したこと**：動力モーターの位置ループの巻き上がりです。電流制限中に目標が先に行き、止めるときに引き戻されていました。仕様の機構でも速くなりました。

## 指の機構（腱の通り道まで厳密に）

- **形と腱の道すじ**：`orf/finger_mech.py` です。関節ごとのプーリー、ピンの切り欠き、はとめの位置を持ちます。MuJoCo のモデル（`orf/mjcf.py`）も CAD（`cad/build_finger.py`）も、ここから作ります。数値は `config/finger.yaml` の `mech` にあります。
- **腱の入口**：手首プレート面（`sim.x_wrist`）の上の、モジュールのガイドプーリーから出るワイヤーの線上です。シミュレーションの腱と、CAD の動力の道すじ（`config/module.yaml` の `cad_train.tendon`）が同じ線になります。
- **関節**：
  - 各関節の先の節に、半径 `finger.r` のプーリーがあります。t は上側を回って曲げ、b は下側を回って伸ばします。
  - 先の関節へ行く腱は、手前の関節の回転軸の上を、ピンの切り欠きの縁で曲がって通ります。関節どうしは干渉しません。曲げたときの腱の伸びは角の丸みの分だけで、t と b で同じです。
  - 左右振り（ABD）の軸は、曲げの腱が軸線の上を、高さを変えて横切ります（±20° で1本あたり −0.10 mm）。
- **部品**：`python -m cad.build_finger` で、`cad/out/finger/*.step, *.stl` と `viz/web/finger/` を作ります。動きは `viz/web/finger.html` で見ます。
  - 腱の溝は、各関節を動かしたときの腱の道すじ（MuJoCo の経路）を、そのまま削ったものです。
  - 各関節の範囲と、3⁴ の組み合わせで、次の3つを確かめます（→ `results/checkpoint2/finger_mech.json`）。約15分かかり、`--reuse` で削った部品を使い回します。
    - 部品どうしの重なり
    - 腱と部品の重なり
    - 腱どうしのすきま
- `abd_offset` は 6 mm から 13 mm にしました。MCP のプーリー（半径 8 mm）が、ABD の軸の後ろにはみ出さないようにするためです。

## 案2：印刷しやすく作り直した予約・一斉反映の機構（N2 = 1）

メカの検討で出た条件（2026-12-09）に合わせた別案です。案1はそのまま残してあります。条件は次の4つです。

- 印刷部品の肉厚は 1.5 mm 以上にする
- ただ太くするのでなく、形を変える
- 部品を少なくする
- 歯車をそろえる

```
.venv/bin/python -m cad.build_v2          # 部品・動き・全コマの重なりと案内の確認 -> cad/out/v2/、viz/web/v2/、results/v2/check.json（約40分。--quick で9コマおき。指は MuJoCo を使う）
.venv/bin/python -m cad.prebuild          # 部品の形だけを並列で作る（約2分）。先に実行すると、上と cad.axial・cad.thickness がこれを使う
.venv/bin/python -m cad.axial             # 軸の上の部品が上下へ何 mm 動けるか・何に当たって止まるか -> results/v2/axial.json（約15秒。cad/out/v2/*.stl を使う）
.venv/bin/python -m cad.thickness --v2    # 肉厚 -> results/v2/thickness.json、viz/web/v2/thin.json
.venv/bin/python -m http.server 8773 --bind 127.0.0.1 -d viz/web      # http://localhost:8773/v2.html
```

- **ファイル**：数値は `config/v2.yaml`、形と動きは `orf/v2_mech.py`（`V2`、`Timeline`）、部品は `cad/build_v2.py` です。
- **押し棒とリングの歯**：
  - 押し棒は1部品です。先は半径3の半円で、角は R1.2 です。この押し棒が、ボタンも反映リングの歯も直接押します。
  - 歯の面は、押し棒の先の通り道から削り出します。リングの角度は 3.33°/mm × (押し込み − 1.0) で、押し込み 4.5 で 11.7° です。
  - 歯とリングへの壁は、1つのなめらかな塊です。足し合わせで作るので、薄いくさびができません。押し棒の上で歯の輪郭を 45° で絞り、角を丸めた −12〜+16° の扇形の壁へつなぎます（内側の r 13.2 までは −28〜+19°）。リングとの角には 45° のリブがあります。
  - リングを下にして印刷します。ただし、戻しの板ばねのピンが先に台に着くので、リングの下にはサポートが要ります。
- **ばね**は鋼の板ばねです（メカの検討、2026-12-09）。
  - 予約：C 形（SUS301-CSP 0.25、半径 6.6、幅 3.5、270°）×4 を、スライダ（根元）とフォーク（先）の間に入れます。
  - リングの戻し：まっすぐな板ばね（0.2×3×18、縦）×1 を、隔壁の上に置きます。
  - 計算は `orf/leaf.py` です。C 形は、曲げとねじりのはりとして計算します。
  - スライダの行程は 3.5 + 2×0.75（予圧）= 5.0 mm で、ケースは 41 mm です。
  - フォークを押す力は 1.52 N から 0.27 N になりました。ノックの力は約 7.5 N（ボタン）です。
  - 確認では、板ばねをそのコマのたわみで曲げた形（薄い切片の集まり）で置きます。ブラウザでは、頂点ごとの重みでたわませます。
- **ドラムから指まで**：ドラム（N2 = 1）→ 腱 → 指、の順につながります。
  - 腱は案1と同じガイド滑車を通ります。滑車は 0.9 mm 外へ、腱の半径の分だけ上へずらしました。手首の板は z 37（指の x −65）です。
  - 指は `cad/build_finger.py` の部品と、`orf/finger_paths.py` の運動学を使います。
  - 関節の角度は、ドラムの角度 × 5/8 です。
  - デモでは、まず MCP・PIP を曲げ、次に MCP を止めて PIP・DIP を曲げ、最後に3つで伸ばします。
- **腱の止め**（`tendon_anchor`）：
  - ドラムに φ0.9 の穴が2つあります。巻き終わりから 60° 内向きに入り、r 2.75 で上へ曲がって、上のつばの上面に出ます。壁はどこでも 1.5 mm 以上です。
  - 上面で、かしめ管 #2 で止めます。
  - ブラウザでは、巻いている長さがドラムの角度で変わり、穴とかしめ管がドラムといっしょに回ります（`viz/web/train.js` の `wrap`）。
- **購入品**：
  - 案2は `config/v2_bought.yaml`（リンクの種類つき）です。`cad.build_v2` が manifest に入れます。
  - 案1は `config/preselect_bought.yaml` です。`same_as_v2: true` の指定で、動力・電気・指の組を案2のファイルから足します。`cad.build_preselect` が manifest に入れます。
- **ページ**：表示は「動きと確認」と「部品と購入品」（`#parts`）の2つです。部品の表示は `viz/web/catalog.js`（部品ごとの絵と 3D、購入品の表）です。印刷する部品の STEP と STL は、`cad.build_v2` と `cad.build_finger` のあと `python -m cad.export_print --release` で zip にし、Releases に置きます（上の「CAD のファイル」）。
- **腱の干渉の確認**（`tendon_check`）：
  - 腱の軸の折れ線（`tendon_line`）を、各コマの部品の実体に当てます。折れ線は、かしめ管の上 → ドラムの穴 → 巻き → 滑車 → 手首の板、の順です。
  - 判定の基準は次のとおりです。
    - 部品との距離が、腱の半径 0.25 − 0.02 より近いと当たり
    - 腱どうし、自分の巻きどうしは 0.5 以上
    - かしめ管は、部品から 0.05 以上
  - さらに、ドラムを可動域（関節の範囲 ÷ 0.625 = −32〜160°）で 4° おきに回して確かめます（`tendon_range`）。
  - これで見つけて直したもの：
    - ドラムの穴の曲がりに、面が残っていた。穴を1つずつ削るように変えた。
    - 滑車が腱に 0.25 食い込んでいた。滑車を腱の半径の分だけ上へずらした。
    - t の腱の巻き 300° が、ドラム 60° 以上で自分に重なっていた。巻きの初めを b 290°、t 150° にした。
- **動力の部品**：
  - 出力軸とスリーブは、円弧三角形の断面です（キーなし）。
  - クラッチの爪は、印刷で作る10枚です（鋼のピンなし）。
  - 出力軸とドラムは一体、入力歯車と入力の爪も一体です。
- **歯車**はすべて m1.0、圧力角 25° です。リングギアは64歯です。入力歯車 ×4 とピニオンは、同じ12歯の部品です。64/4 が整数なので、爪の位相が4つともそろいます。
- **寸法の変更**：
  - ロックの溝の間に 1.5 mm の壁を入れるため、スリーブの行程を 3.5 mm にしました。
  - 押し棒の先のばねをなくすため、ノックの窓（切り替わり 16.0〜底 17.0）を広げました。
- **すきま**（2026-12-31）：印刷した部品どうしがすべる面は片側 約 0.3 mm、丸い軸の穴は片側 0.15 mm です。スリーブと出力軸（円弧三角形）は、回転のガタを抑えるため 0.1 mm のままです。
- **カラー**（2026-12-31）：軸の上で摩擦だけで止まっていた部品を、`input_collar` ×4・`pinion_collar`・`lay_collar` と、G1 のハブで止めます。止まっているかは `cad.axial` で確かめます。
- **肉厚の確認**：`cad/thickness.py` は、`--v2` を付けると案2を見ます。歯車の歯の帯は、ピッチ円の歯の厚さ（1.57 mm）で判定し、ボクセルの確認からは外します。
- **強度の確認**：`python -m cad.fem` は、印刷部品の STL（`cad/out/`）を有限要素法（四面体2次、線形、PETG の等方材）で解き、`results/v2/fem.json` に書きます。部品の名前を付けると、その部品だけを解いて表示します。
  - 使う前に `uv pip install -p .venv -e ".[fem]"` を実行します。
  - 荷重は `cad/fem.py` の `cases()` にあります。通常の最大（service）、詰まり・モーターの拘束（jam）、組み立ての手の力 5 N（handling、仮定）の3種類です。
  - 判定は、全体で 15 MPa、印刷の層をはがす向きで 9 MPa（15 の 0.6 倍：仮定、実測なし）です。応力は半径 0.25 mm の平均で、荷重と支えの面から 0.6 mm 以内は除きます。
- **張り出しの確認**：`python -m cad.overhang` は、印刷の向き（`cad/export_print.py` の `BUILD_DIR`）で層を1つずつ下の層と比べ、45° を超える張り出しを、両端で支えられたブリッジと片持ちに分けて `results/v2/overhang.json` に書きます。片持ちにはリブか 45° の支えを付けます。使う前に、上の `fem` の追加が要ります。
