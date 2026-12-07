# Figure 12 of the corrected article, in the published four-panel layout: training and validation accuracy of the CNN
# (original images, learning rate 0.0001, seed 42) for each training/test partition. Each panel title gives the mean
# test accuracy of the three runs of that partition (from Supplementary Table S2).
# Usage: python make_figure_12_four_panels.py <h90_10> <h80_20> <h70_30> <h60_40> <Table_S2_all_runs.csv> <out_dir>
import sys, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

h = dict(zip(["90_10", "80_20", "70_30", "60_40"], sys.argv[1:5]))
s2, out = sys.argv[5:7]
os.makedirs(out, exist_ok=True)
d = pd.read_csv(s2)
prefix = {"90_10": "FIG12_CNN_ORIGINAL_p90_10", "80_20": "CNN_ORIGINAL", "70_30": "FIG12_CNN_ORIGINAL_p70_30",
          "60_40": "FIG12_CNN_ORIGINAL_p60_40"}
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})

fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.0), sharey=True)
for ax, (p, f) in zip(axes.flat, h.items()):
    g = d[d.run.str.startswith(prefix[p]) & d.run.str.endswith("_lr0.0001") & (d.model == "CNN") & (d.images == "ORIGINAL")]
    if p == "80_20":
        g = g[~g.run.str.startswith("FIG12")]
    assert len(g) == 3
    t = pd.read_csv(f); ep = t.epoch + 1; best = int(t.val_loss.idxmin()) + 1
    ax.plot(ep, t.accuracy, color=BLUE, lw=1.8, label="Training accuracy")
    ax.plot(ep, t.val_accuracy, color=ORANGE, lw=1.8, label="Validation accuracy")
    # no selected-epoch line: the published caption is kept unchanged
    a, b = p.split("_")
    ax.set_title(f"{a}%–{b}% partition: test accuracy {g.accuracy.mean():.3f}", fontsize=9, color=INK)
    ax.set_xlabel("Epoch"); ax.set_ylim(0.3, 1.0)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
axes[0, 0].set_ylabel("Accuracy"); axes[1, 0].set_ylabel("Accuracy")
axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig(os.path.join(out, "Figure12_four_panels_article.png"), dpi=300); plt.close()
print("saved", os.path.join(out, "Figure12_four_panels_article.png"))
