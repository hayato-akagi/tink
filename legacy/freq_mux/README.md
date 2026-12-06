# freq_mux_finger

周波数多重駆動の指（脱進機方式）の解析・シミュレーション・CAD。仕様は `../freq_mux_finger_spec.md` と、その後の回答（区切り1・2）。

## セットアップ

```
uv venv .venv && uv pip install -p .venv -e ".[sim,dev]"
```

## 構成

- `config/*.yaml` … すべての数値（部品、共振器、脱進機、指、制御、シミュレーション）
- `fmf/` … ライブラリ（仕様書8章の `sim/` に相当）
  - `params.py` パラメータと派生量（設計張力、引きずり、リング慣性、ばねの再調整、軸回転の下限）
  - `linear.py` 周波数応答・モード・駆動計画
  - `eventsim.py` 段階Aのイベントモデル（numpy）
  - `mjcf.py` MJCF生成、`mjsim.py` MuJoCoでの段階A
  - `finger.py` 指の静力学と腱の運動学
- `analysis/design.py` 設計値の計算
- `experiments/` 実験スクリプト
- `results/checkpoint1/`, `results/checkpoint2/` 各区切りの結果と報告（`REPORT.md`）

## 実行（区切り2）

```
.venv/bin/python -m fmf.mjcf                          # MJCF -> model/freq_mux_{1,6}ch.xml
.venv/bin/python -m analysis.design                   # 設計値 -> results/checkpoint2/design.json
.venv/bin/python -m experiments.checkpoint2_summary   # 単独・2ch同時 -> summary.json
.venv/bin/python -m experiments.stop_test             # 止め方 -> stop_test.csv
.venv/bin/python -m experiments.calibration           # ばね±5%と較正 -> calibration.{csv,json}（約5分）
.venv/bin/python -m experiments.mujoco_1ch            # MuJoCo 1ch と numpy の一致 -> mujoco_1ch.{json,csv,png}
.venv/bin/python -m pytest -q tests
```

区切り1のスクリプト（`analysis/budget.py` など）は、パラメータの構造を変えたため削除した。コミット a66d4e6 に残っている。
