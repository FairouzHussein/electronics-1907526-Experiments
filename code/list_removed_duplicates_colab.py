# Colab cell for repository version 1.2: list the 59 exact duplicate copies removed in Notebook 1.
# It only reads files that Notebook 1 saved to Google Drive; no image is read and nothing is re-run.
import os, pandas as pd
from google.colab import drive
drive.mount("/content/drive")
OUT_DIR = "/content/drive/MyDrive/rerun_electronics"
NEW = os.path.join(OUT_DIR, "repo_v1.2_data"); os.makedirs(NEW, exist_ok=True)

splits = pd.read_csv(os.path.join(OUT_DIR, "splits.csv"))
groups = pd.read_csv(os.path.join(OUT_DIR, "duplicate_groups.csv"))
counts = pd.read_csv(os.path.join(OUT_DIR, "class_counts_vs_article.csv"), index_col=0)
excl_path = os.path.join(OUT_DIR, "excluded_label_conflicts.csv")
excluded = pd.read_csv(excl_path) if os.path.exists(excl_path) else pd.DataFrame(columns=["rel_path"])

kept = set(splits["rel_path"])
removed = groups[~groups["rel_path"].isin(kept) & ~groups["rel_path"].isin(set(excluded["rel_path"]))].copy()
keep_by_md5 = splits.set_index("pixel_md5")["rel_path"]
removed["kept_copy"] = removed["pixel_md5"].map(keep_by_md5)
removed = removed[["rel_path", "class", "pixel_md5", "kept_copy"]].sort_values("rel_path")

print("Class counts in the download vs the article:\n", counts, "\n")
print("Excluded for label conflict:", len(excluded))
print("Removed exact copies:", len(removed))
print(removed["class"].value_counts().reindex(["COVID", "Lung_Opacity", "Normal", "Viral_Pneumonia"]).fillna(0).astype(int))
print("Every removed copy has a kept copy with the same checksum:", bool(removed["kept_copy"].notna().all()))
print("Kept images:", len(splits), "| download total:", int(counts.iloc[:, 0].sum()))
assert len(removed) == 59, "Expected 59 removed copies - stop and send this output to Claude."
assert removed["kept_copy"].notna().all()

removed.to_csv(os.path.join(NEW, "removed_exact_duplicates.csv"), index=False)
counts.rename(columns={"found_in_download": "found_in_download", "stated_in_article": "stated_in_article"}) \
      .to_csv(os.path.join(NEW, "class_counts_download.csv"))
print("\nSaved to", NEW, ":", sorted(os.listdir(NEW)))
