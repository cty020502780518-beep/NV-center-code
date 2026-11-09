# -*- coding: utf-8 -*-
"""Reproduce Fig. 5 (empirical error CDF on the 110-spectrum real validation set).
Reads results/真实数据对比结果_110谱.csv; outputs Figure5.pdf/png."""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "..", "..", "results", "真实数据对比结果_110谱.csv")
OUT = os.path.join(HERE, "..", "..", "Figure5")

COLS = [("Single L.", "Single L.", "#E69F00"),
        ("Double L.", "Double L.", "#56B4E9"),
        ("Blind", "Blind AI", "#009E73"),
        ("LaserOnly", "Laser only", "#CC79A7"),
        ("MWOnly", "MW only", "#F0E442"),
        ("Full_true_aux", "Full (recorded)", "#999999"),
        ("VirtualCascade", "Full (virtual)", "#D55E00")]

rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
errs = {c: [] for c, _, _ in COLS}
for r in rows:
    true = float(r["True_T_C"])
    for c, _, _ in COLS:
        errs[c].append(abs(float(r[c]) - true))

for c, lbl, _ in COLS:
    print(f"{lbl:18s} MAE = {sum(errs[c])/len(errs[c]):.2f} °C")

fig, ax = plt.subplots(figsize=(5.2, 3.0))
grid = [i / 200 * 2.0 for i in range(201)]
for c, lbl, color in COLS:
    es = sorted(errs[c]); n = len(es)
    ys = [100.0 * sum(1 for e in es if e <= g) / n for g in grid]
    ax.plot(grid, ys, color=color, lw=1.3, label=lbl)
ax.axhline(90, color="gray", ls="--", lw=0.8)
ax.axvline(0.6, color="gray", ls="--", lw=0.8)
ax.text(0.62, 12, "90% pass threshold", fontsize=6.5, color="gray")
ax.set_xlim(0, 2.0); ax.set_ylim(0, 100)
ax.set_xlabel("Error tolerance threshold (°C)", fontsize=8.6)
ax.set_ylabel("Cumulative percentage of samples (%)", fontsize=8.6)
ax.tick_params(labelsize=8)
ax.legend(fontsize=6.3, loc="lower right", framealpha=0.9)
ax.set_title("Error CDF on real validation set", fontsize=9.5)
fig.tight_layout()
fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=300)
print("saved:", OUT + ".pdf")
