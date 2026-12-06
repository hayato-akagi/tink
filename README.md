# finger（段付き変速機で駆動する指）

1つのモーターで共通の軸を回し、関節ごとの変速機（7段：正転3段・停止ロック・逆転3段）で、指の関節を動かします。この方式の解析、MuJoCoでのシミュレーション、CADをまとめています。

- 仕様：`spec/stepped_gear_finger_spec.md` と `spec/answers_1.md`（付け根の左右の振りを足して4関節）
- 以前の方式（周波数多重・共振器）：`legacy/freq_mux/`（消さずに残してある。下の「以前の方式」を参照）

## セットアップ

```
uv venv .venv && uv pip install -p .venv -e ".[sim,dev]"
```

## 以前の方式（legacy/freq_mux）の実行

パッケージ名が同じ `fmf` なので、`legacy/freq_mux` に移動して `PYTHONPATH=.` を付けて実行します。

```
cd legacy/freq_mux
PYTHONPATH=. ../../.venv/bin/python -m pytest -q -p no:cacheprovider tests
```
