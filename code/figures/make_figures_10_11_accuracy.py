# Figures 10 and 11 of the corrected article: training and validation accuracy, matching the published captions.
# Usage: python make_figures_10_11_accuracy.py <vgg_history_csv> <cnn_history_csv> <out_dir>
#   Figure 10: VGG19_CLAHE_lr0.0001/training_history.csv
#   Figure 11: CNN_CLAHE_lr0.0001/training_history.csv
import sys, os
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
vgg_csv, cnn_csv, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
def curves(csv, fname):
    h = pd.read_csv(csv); ep = h.epoch + 1
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(ep, h.accuracy, color=BLUE, lw=2, label="Training accuracy")
    ax.plot(ep, h.val_accuracy, color=ORANGE, lw=2, label="Validation accuracy")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.0)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    plt.tight_layout(); plt.savefig(os.path.join(out, fname), dpi=300); plt.close()
curves(vgg_csv, "Figure10_VGG19_accuracy.png")
curves(cnn_csv, "Figure11_CNN_accuracy.png")
print("saved to", out)
