# Figure 9 of the corrected article: confusion matrix (image counts) of the SVM with SURF features and CLAHE,
# corrected protocol, drawn from the re-run output file.
# Usage: python make_figure_9.py <SVM_corrected_SURF_CLAHE/confusion_matrix_counts.csv> <out_dir>
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

cm_csv, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"COVID": "COVID-19", "Lung_Opacity": "Lung opacity", "Normal": "Normal", "Viral_Pneumonia": "Viral pneumonia"}

# Figure 9: confusion matrix in image counts, rows = true class, columns = predicted class
cm = pd.read_csv(cm_csv, index_col=0)
labels = [NAMES[c.replace("true_", "")] for c in cm.index]
m = cm.values
fig, ax = plt.subplots(figsize=(5.6, 4.6))
ax.imshow(m / m.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        share = m[i, j] / m[i].sum()
        ax.text(j, i, f"{m[i, j]}\n({share:.0%})", ha="center", va="center", fontsize=8.5,
                color="white" if share > 0.55 else INK)
ax.set_xticks(range(4), labels, rotation=20, ha="right"); ax.set_yticks(range(4), labels)
ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
ax.spines[:].set_visible(False)
ax.set_title("SVM with SURF features and CLAHE: test images (n = %d)" % m.sum(), fontsize=9.5, color=INK)
plt.tight_layout(); plt.savefig(os.path.join(out, "Figure9_confusion_SVM_SURF_CLAHE.png"), dpi=300); plt.close()

print("saved to", out)
