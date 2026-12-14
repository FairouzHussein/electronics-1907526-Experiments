# Re-run of "Hybrid CLAHE-CNN Deep Neural Networks for Classifying Lung Diseases from X-Ray Acquisitions"

Code, data split, run outputs and supplementary tables for the re-run of

> Hussein, F.; et al. Hybrid CLAHE-CNN Deep Neural Networks for Classifying Lung Diseases from X-Ray Acquisitions. *Electronics* **2022**, *11*, 3075.

The re-run repeats every experiment of the article on the public COVID-19 Radiography Database, with one fixed and documented data split, model selection on validation data only, and repeated runs with different random seeds. All 79 runs are included, whether or not they trained successfully.

## Contents

| Folder / file | What it holds |
|---|---|
| `DECISIONS_LOG.md` | The protocol, fixed before the first training run, and every dated decision made during the re-run |
| `data/splits.csv` | The fixed split: one row per image (file name, class, partition, near-duplicate group, pixel checksum) |
| `code/` | Notebooks and scripts used for every run, in the order below |
| `results/deep_learning_runs.zip` | Output of the 54 CNN and VGG-19 runs (one folder per run) |
| `results/svm_matlab/` | Output of the 25 SVM runs in MATLAB: the 24 planned runs, and the extra run with plain histogram equalization (2 December; see the decisions log) |
| `supplementary_tables/` | Tables S1–S4 as CSV files, S3b, and the document `Supplementary_Tables_S1-S5.docx` (S5: source of each reported value); see the README in that folder |

## Data

- **Dataset:** COVID-19 Radiography Database, Kaggle (`tawsifurrahman/covid19-radiography-database`). It is not redistributed here; Notebook 1 downloads it.
- **Cleaning:** 59 exact duplicate copies within the same class were removed, leaving 21,106 images (COVID 3,565; Lung opacity 6,012; Normal 10,191; Viral pneumonia 1,338).
- **Split:** stratified and duplicate-aware, random seed 42, with every near-duplicate group kept within one partition. Training 15,199, validation 1,695, test 4,212 images.
- The same split is used for every model. `splits.csv` lists every image, so the split can be checked or reused without running Notebook 1.

## Code, in the order it was run

| Step | File | Platform |
|---|---|---|
| 1. Data preparation, duplicate check, split | `code/Notebook1_data_prep.ipynb` | Google Colab |
| 2. CLAHE with the archived MATLAB settings (clip limit 0.02, Rayleigh, 8 × 8 tiles) | `code/Notebook1b_CLAHE_matlab_settings.ipynb`, `code/clahe_matlab.py` | Google Colab |
| 3. Figures 3 and 4 redrawn from the dataset | `code/Notebook1c_reproduce_Figures_3_4.ipynb` | Google Colab |
| 4. CNN and VGG-19 training and testing | `code/Notebook2_VGG19_CNN.ipynb`, `code/Notebook2b_VGG19_noGPU.ipynb`, `code/NotebookK_Kaggle_GPU_runs.ipynb` | Google Colab, Kaggle |
| 5. Figure 12 partitions | `code/Notebook4_Figure12_rerun.ipynb`, `code/NotebookK_Kaggle_GPU_runs.ipynb` | Google Colab, Kaggle |
| 6. SVM bag of features | `code/matlab/` (see `README.txt` there) | MATLAB Online R2026b |
| 7. Statistics: confidence intervals, McNemar tests, summary tables | `code/Notebook3_statistics.ipynb` | Google Colab |
| 8. Article figures and computation count | `code/figures/` | Python 3 |

Notebook 1 also saves a first CLAHE version made with OpenCV. It was replaced by the MATLAB settings of step 2 before any CLAHE run and is not used in any result.

## Protocol in brief

- **Model selection:** the checkpoint is the epoch with the lowest validation loss, and the learning rate is chosen by validation accuracy, under rules recorded in the decisions log before the runs they governed. Test accuracy was printed at the end of each run and, from 23 November, logged after each epoch for an explanatory analysis; it was never used by a selection rule (see the clarification of 10 December in the decisions log).
- **Learning rate:** chosen per model on validation accuracy from 0.001 and 0.0001. 0.0001 was selected for both the CNN and VGG-19, and results at both rates are reported.
- **Training:** batch size 32, 30 epochs, Adam optimizer.
- **Repeats:** each configuration was run with several seeds (42, 1, 2, and for some 3–5).
- **Collapsed runs:** a run counts as collapsed if its validation accuracy at the selected checkpoint is no higher than the share of the largest class (0.482). Five runs collapsed, all CNN runs at learning rate 0.001. They are reported, not removed.
- **Log-only test accuracy:** for the deep-learning runs, `test_by_epoch_LOG_ONLY.csv` records test accuracy after each epoch. It was never used to select a checkpoint.
- **2022-procedure runs:** runs labelled `STYLE2022_*` reconstruct the procedure described in the 2022 article. They are explanatory only (Table S4).

## Run outputs

Each deep-learning run folder contains:
- `settings.json`: platform, GPU, software versions, seed, learning rate, split, checkpoint rule, date
- `training_history.csv` and `training_curves.png`
- `metrics.json` and `per_class_metrics.csv`
- `confusion_matrix_counts.csv`: rows are the true class, columns the predicted class
- `test_predictions.csv`: one row per test image, so every reported value can be recomputed
- `test_by_epoch_LOG_ONLY.csv`: in 47 of the 54 runs. The seven runs started before this log was added on 23 November (CNN on original images, seeds 42 and 1–5; VGG-19 on original images, seed 42) do not have it.
- depending on the notebook: `confusion_matrix.png`, `model_summary.txt`, `pipeline.txt`, and `partition_file_list.csv` (for the Figure 12 and 2022-procedure runs, whose partitions differ from the fixed split)

Model weight files are not included because of their size.

SVM run folders contain the same metrics, confusion matrix and prediction files, plus the MATLAB log. In the corrected SVM protocol, the visual vocabulary and the classifier use the training and validation partitions (16,894 images) and the test partition is excluded; the header comment of `svm_runs.m`, which says "vocabulary from TRAINING images", refers to this combined partition. For the two archived-protocol SVM runs (`SVM_original_*`, `SVM_original_8020_*`), the evaluation images of each run are listed in its `test_predictions.csv`; the training images were drawn by `svm_runs.m` with a fixed random seed (42) and can be regenerated by running it.

Macro F1 is the arithmetic mean of the per-class F1-scores; balanced accuracy is the mean per-class recall. McNemar p-values are unadjusted.

## Trained models

The selected checkpoints of the 12 principal runs (CNN and VGG-19, original images and CLAHE, learning rate 0.0001, seeds 42, 1, 2) are archived separately because of their size (about 2.2 GB): https://doi.org/10.5281/zenodo.25182419 (with a README and SHA-256 checksums). 11 of the 12 are included; the checkpoint of `VGG19_CLAHE_seed1_lr0.0001` was not saved (the file written to Google Drive is empty), and its predictions and confusion matrix are in `results/deep_learning_runs.zip`.

## Main results (test set, learning rate 0.0001, mean ± SD of three runs)

| Model | Original images | With CLAHE |
|---|---|---|
| CNN (Section 4.3 of the article, reconstructed) | 0.898 ± 0.006 | 0.910 ± 0.002 |
| VGG-19, frozen ImageNet base | 0.916 ± 0.004 | 0.915 ± 0.003 |
| SVM, SURF, corrected protocol (one run) | 0.721 | 0.714 |

All other values, including balanced accuracy, 95% confidence intervals and McNemar tests, are in the supplementary tables.

## Reproducing a table or figure

```
python code/figures/make_figure_9.py <SVM_corrected_SURF_CLAHE/confusion_matrix_counts.csv> <out_dir>
python code/figures/make_figures_10_11_accuracy.py <VGG19_CLAHE_lr0.0001/training_history.csv> <CNN_CLAHE_lr0.0001/training_history.csv> <out_dir>
python code/figures/make_figure_12_four_panels.py <training_history.csv for 90/10, 80/20, 70/30, 60/40> supplementary_tables/Table_S2_all_runs.csv <out_dir>
python code/figures/model_computation.py
python code/figures/svm_table.py <folder containing results/SVM_*> <out_dir>
```

## Licence

Code: MIT. Run outputs, split file and tables: CC BY 4.0.
