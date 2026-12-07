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
- `analysis/checkpoint1.py`：区切り1の計算（仕様4章）
- `results/checkpoint1/`：区切り1の結果と報告（`REPORT.md`）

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
