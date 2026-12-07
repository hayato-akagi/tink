# finger（段付き変速機で駆動する指）

1つのモーターで共通の軸を回し、関節ごとの変速機（7段：正転3段・停止ロック・逆転3段）で、指の関節を動かします。この方式の解析、MuJoCoでのシミュレーション、CADをまとめています。

- 仕様：`spec/stepped_gear_finger_spec.md` と `spec/answers_1.md`（付け根の左右の振りを足して4関節）
- 以前の方式（周波数多重・共振器）：`legacy/freq_mux/`（消さずに残してある。下の「以前の方式」を参照）

## セットアップ

```
uv venv .venv && uv pip install -p .venv -e ".[sim,dev]"
```

## 構成

- `config/*.yaml`：すべての数値（部品 `parts`、駆動 `drive`、変速機 `gearbox`、出力 `output`、指 `finger`、書き込み係 `writer`、5本指 `hand`）。実在部品には出典を、推定値には「推定」と書いてある
- `fmf/`：ライブラリ（`params.py` 設定の読み込み、`motor.py` DCモーターと最短の往復、`finger.py` 4関節の静力学と腱、`transmission.py` 出力の案）
- `analysis/checkpoint1.py`：区切り1の見積もりと機構案の比較
- `results/checkpoint1/`：区切り1の結果と報告（`REPORT.md`）

## 実行（区切り1）

```
.venv/bin/python -m analysis.checkpoint1     # -> results/checkpoint1/*.csv, estimates.json, reciprocation.png（約1分）
.venv/bin/python -m pytest -q
```

## ブラウザで3D再生（仮モデル）

```
.venv/bin/python -m viz.record_web                       # MuJoCo で動作を計算 -> viz/web/data.json（数秒）
.venv/bin/python -m http.server 8770 --bind 127.0.0.1 -d viz/web   # http://localhost:8770 を開く
```

- VSCode のリモート接続で動かしているときは、ポート 8770 を転送する
- three.js は CDN から読み込むので、ブラウザ側にネット接続と WebGL が要る
- ファイルの役割：モデルは `fmf/mjcf.py`、動かし方は `fmf/sim.py`、動作の台本は `viz/record_web.py`、表示は `viz/web/index.html`

### 見えるもの

- 前腕側：モーター、共通軸、変速機4個、腱を巻くドラム、書き込み係の台車とダイヤル
- 指：4関節（ABD 左右の振り、MCP、PIP、DIP）と腱（赤＝曲げる側、緑＝伸ばす側）
- 動作（約21秒）：グー → パー（左右に広げる）→ 手招き → トントン
- 変速機の箱の色で今の段がわかる（青＝正転、灰＝停止、橙＝逆転。濃いほど速い）
- 右の欄：各関節の段・角度・腱の張力、モーターの回転数・電圧・電流。「動作の流れ」の行をクリックするとその場面に飛ぶ
- 操作：再生速度（0.1〜1倍）、シーク、視点（全体／指／変速機と書き込み係／真横）、前腕の枠とドラムの巻き付け円柱の表示切り替え

### 仮モデルの注意（区切り1の報告との違い）

- 形は箱と円柱。印刷部品の形は区切り3で CAD に差し替える
- 画面のドラムは半径12mm（実際は5mm）。MuJoCo は腱の巻き付きが180°未満でないと扱えないため。その分ゆっくり回るので、腱の速さ・行程・力は実寸と同じ
- 先の関節の腱は、手前の関節の軸の線の上を通している（連成0）。仕様どおり半径2mmで通すと曲がりの内側の腱が近道をしてループが縮む（MCP 90°で約2mm、張力 +約28N）。`analysis/` の見積もりは 2mm・連成25% のまま。内側の腱の案内は区切り2で決める

## 以前の方式（legacy/freq_mux）の実行

パッケージ名が同じ `fmf` なので、`legacy/freq_mux` に移動して `PYTHONPATH=.` を付けて実行します。

```
cd legacy/freq_mux
PYTHONPATH=. ../../.venv/bin/python -m pytest -q -p no:cacheprovider tests
```

## legacy に移したあとの実行

パッケージ名が同じ `fmf` なので、このフォルダに移動して `PYTHONPATH=.` を付けて実行します。

```
cd legacy/stepped_gear
PYTHONPATH=. ../../.venv/bin/python -m pytest -q -p no:cacheprovider tests
```
