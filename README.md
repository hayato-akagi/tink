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

## 以前の方式（legacy/freq_mux）の実行

パッケージ名が同じ `fmf` なので、`legacy/freq_mux` に移動して `PYTHONPATH=.` を付けて実行します。

```
cd legacy/freq_mux
PYTHONPATH=. ../../.venv/bin/python -m pytest -q -p no:cacheprovider tests
```
