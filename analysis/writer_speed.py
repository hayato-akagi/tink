"""Writer motor gear ratio: time per turn against torque margins (see orf/writer_speed.py).

    python -m analysis.writer_speed   -> results/checkpoint2/writer_speed.csv
"""
import csv

from orf.writer_speed import OUT, analyse


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = analyse()
    with open(OUT / "writer_speed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print(f"{r['ratio']:>4}:1  fwd {r['t_forward_s']:.3f}s knock {r['t_knock_s']:.3f}s  "
              f"Tfwd {r['T_forward_peak_mNm']:.1f} / stall {r['stall_mNm']:.0f} mNm (x{r['margin_forward']:.1f})  "
              f"knock x{r['margin_knock']:.1f}  I_lim {r['I_limit_min_A']:.2f}-{r['I_limit_max_A']:.2f} A  ok={r['ok']}")


if __name__ == "__main__":
    main()
