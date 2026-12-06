# freq_mux_finger

周波数多重駆動の指（脱進機方式）の解析・シミュレーション・CAD。仕様は `../freq_mux_finger_spec.md` と回答第1回。

## セットアップ

```
uv venv .venv && uv pip install -p .venv -e ".[sim,dev]"
```

## 実行（区切り1）

```
.venv/bin/python -m analysis.budget                  # 収支計算  -> results/checkpoint1/budget.json, frf.png
.venv/bin/python -m experiments.checkpoint1_events   # イベントモデル -> results/checkpoint1/*.csv
.venv/bin/python -m experiments.compare_options      # 慣性比・駆動の比較 -> results/checkpoint1/options.csv
.venv/bin/python -m pytest -q tests
```

数値はすべて `config/*.yaml`。結果のまとめは `results/checkpoint1/REPORT.md`。
