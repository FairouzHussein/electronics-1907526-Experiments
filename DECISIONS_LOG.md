# Re-run of electronics-1907526: protocol and decisions log

This log records the protocol of the re-run and every change made to it, each dated and written down before the runs it affected were started. It records that every selection rule (checkpoint, learning rate, SVM vocabulary) used training or validation data only, and that no run was dropped or repeated to improve a result. Test accuracy was printed at the end of each run and, from 23 November, also logged after each epoch, so earlier test results were available when later amendments were made; no amendment or selection rule used them (see the clarification of 10 December).

Times are Australian Eastern Daylight Time (UTC+11). Independent timestamps for the runs are in each run's `settings.json`, in the Kaggle notebook version history, and in the file dates of the shared outputs.

## 1. Protocol fixed before the first training run

**Data**
- COVID-19 Radiography Database (public, Kaggle): 21,165 images found.
- 59 exact duplicate copies within the same class were removed, leaving 21,106 images.
- 590 images in 261 groups of exact or near-duplicate images were identified. After the exact copies were removed, 488 images in 218 near-duplicate groups remain; each group is kept within a single partition. Sixteen of these groups (34 images) carry two different class labels in the public dataset; the dataset's labels are kept. The dataset has no patient identifiers, so patient-level separation is not possible.

**Split**
- Stratified and duplicate-aware, random seed 42: training 15,199 / validation 1,695 / test 4,212 images (72 / 8 / 20%).
- The same split is used for every model. The exact file list is in `splits.csv`.

**Model selection and testing**
- The checkpoint is the epoch with the lowest validation loss.
- The test set is evaluated once, with the selected checkpoint. It is never used for vocabulary learning, tuning or checkpoint selection. *(Amended 23 November, see Section 2: test accuracy is also logged after each epoch for an explanatory analysis; the log is never used for selection.)*

**Models**
- CNN: the five convolutional layers of Section 4.3 of the article; input 299 × 299 × 1; Adam, learning rate 0.001; batch size 32; 30 epochs.
- VGG-19: ImageNet weights, frozen convolutional base; head Flatten – Dense 256 – Dropout 0.5 – Dense 4; Adam, learning rate 0.001; batch size 32; 30 epochs.
- SVM bag of features: SURF, and MSER, BRISK and Harris detectors with HOG descriptors, reconstructed from the archived extractor. Three protocols:
  - *original*: the archived 2022 pipeline (class balancing; 20% training / 80% evaluation; vocabulary from all images);
  - *original_8020*: the same pipeline with the 80/20 split stated in the article;
  - *corrected*: the fixed split above, vocabulary from the training partition only, all images. *(Clarified 10 December: as implemented in `svm_runs.m`, the vocabulary and the classifier use the training and validation partitions together, 16,894 images; the test partition is excluded from fitting.)*

**Preprocessing**
- CLAHE with the settings of the archived MATLAB scripts: clip limit 0.02, Rayleigh distribution, 8 × 8 tiles, the same for every class.
- Validated against the archived MATLAB figures (correlation r = 0.991–0.995) before any CLAHE run.

**Reporting**
- Every run is reported, including unsuccessful ones.

## 2. Dated decisions

**23 November 2026 — repeat seeds** (after CNN seed 2 collapsed; before any result of seeds 3–5)
- Repeat runs increased to seeds 1–5 for every model and image type, in addition to the main run (seed 42).
- Every run is reported; no run is repeated or replaced.
- A run counts as collapsed if, at its selected checkpoint, its validation accuracy is no higher than the share of the largest class in the validation set (0.482).
- Summaries are given over all runs and separately over runs that trained, with the number of collapsed runs stated.

**23 November 2026, 10:50 — learning-rate check, original-procedure analysis, SVM reproduction, Figure 12** (before any of these runs)
1. Learning-rate check, because Section 4.3 of the article states that the learning rate was tuned. Rates 0.001 and 0.0001, seeds 42, 1 and 2. The rate is chosen per model by mean validation accuracy only, and test results at both rates are reported.
2. Each run also logs test accuracy after every epoch (`test_by_epoch_LOG_ONLY.csv`). This log is never used to select a checkpoint. It is used only to measure how optimistic the article's selection on test images would have been.
3. The archived SVM pipeline is reproduced on the public dataset, and the corrected SVM protocol is run.
4. The Figure 12 partitions (90/10, 70/30, 60/40) are re-run with validation-based selection.

**23 November 2026, 13:40 — learning-rate check reduced** (before any learning-rate run)
- Reduced to the CNN on original images (0.0001; seeds 42, 1, 2) because of limited GPU time.
- The VGG-19 part was restored on 30 November (see below).

**23 November 2026, 14:00 — learning-rate check extended to CLAHE** (CNN CLAHE seed 42 collapsing; before any other CLAHE result)
- The collapsed run was completed and reported as it is.
- The learning-rate check was extended to the CNN with CLAHE (0.0001; seeds 42, 1, 2), with the same selection rule.

**24 November 2026, 12:03 and 12:06 — VGG-19 fine-tuning run planned, then withdrawn before it was run**
- An additional VGG-19 run with the last convolutional block trainable was planned and its settings fixed (12:03).
- It was withdrawn at 12:06, before it was started. No result of it exists.
- The frozen-base VGG-19 remains the only VGG-19 configuration reported.

**25 November 2026 — VGG-19 original images, seed 4: training repeated by mistake**
- The first training finished on 24 November, but the session reset before the test step.
- On 25 November the training cell was re-run by mistake. This overwrote the saved checkpoint before any test evaluation, so no test result of the first training was ever seen.
- The retraining was completed and tested once.
- As a reproducibility check, the first epoch of the two trainings is identical to four decimals (0.7564 / 2.2797 / 0.8938 / 0.3188). It is reported here for completeness.

**26 November 2026, 10:15 — remaining GPU runs moved to Kaggle** (before any of them was run)
- Same code, split, preprocessing, models, settings and selection rule. The platform is recorded in each `settings.json`.
- At 10:33 Part A was committed as Kaggle Version 1, which is the run used.
- A second commit (Version 2), started by mistake at about 10:41, was stopped within about two minutes, before any test evaluation. Its output is not used.

**26 November 2026, 11:50 — reconstruction of the 2022 deep-learning procedure** (before any such run)
- The CNN is run with the procedure described in the article: random stratified 80/20 split ignoring duplicate groups, no validation set, and the epoch with the best test accuracy kept.
- Original images and CLAHE, seeds 42, 1 and 2.
- These runs are explanatory only. They are labelled `STYLE2022_*` and are never presented as corrected results.

**26 November 2026, 12:00 — Figure 12 repeat seeds** (Figure 12, 90/10, seed 42, stuck at "all Normal"; before any other Figure 12 result)
- The seed-42 runs are completed and reported as they are.
- Seeds 1 and 2 are added for each partition.

**26 November 2026, 12:35 — Figure 12 repeats at the selected learning rate** (before any result of the learning-rate check)
- The Figure 12 repeats run at the learning rate selected by the learning-rate check: seeds 1 and 2 if 0.001 is selected; seeds 42, 1 and 2 if 0.0001 is selected.
- The seed-42 runs at 0.001 remain reported.

**26 November 2026, 12:45 — learning-rate check split between platforms** (before any of it was run)
- CNN on original images at 0.0001 on Colab; CNN with CLAHE at 0.0001 on Kaggle.
- Same code, settings, split and TensorFlow version. No run is done on both platforms.

**30 November 2026, 10:15 — learning rate selected; VGG-19 fairness check**
1. By the rule above (mean validation accuracy, seeds 42, 1, 2), 0.0001 is selected for the CNN: 0.906 against about 0.74 at 0.001. The Figure 12 repeats therefore run at 0.0001 with seeds 42, 1 and 2.
2. So that both models are tuned the same way, VGG-19 is also run at 0.0001 (original images and CLAHE; seeds 42, 1, 2) and its rate is selected by the same rule. This was decided before any VGG-19 run at 0.0001.
   - Result: 0.0001 is also selected for VGG-19 (validation 0.924 / 0.919 against 0.910 / 0.903 at 0.001).
   - Results at both rates are reported for both models.

**2 December 2026 — "SURF with histogram equalizer" row of Table 2**
- 12:45: a re-run of this row with plain histogram equalization (MATLAB `histeq`, default settings) was planned: two runs (archived 2022 pipeline, corrected protocol). Started at 12:51.
- 13:08: withdrawn. The article uses "with the histogram equalizer" to mean CLAHE throughout (see the Figure 9 caption, "using CLAHE and SURF features"), so the row is SURF with CLAHE. That configuration had already been re-run on 24 November under all three protocols.
- By then the first run had finished: SURF with plain histogram equalization, archived 2022 pipeline, accuracy 0.7208. It is reported as an extra run; it is not a configuration of the article and does not replace any published row. The second run was stopped during feature extraction and produced no result.

**10 December 2026 — clarifications after a co-author's review** (no run, setting or result changed)
- Test-set use: for the principal re-runs, checkpoints were selected by validation loss and learning rates by validation accuracy, under the rules recorded above before the runs they governed. Test accuracy was printed at the end of each run and, from 23 November, logged after each epoch for an explanatory analysis; it was never used by a selection rule. Each amendment above was prompted by training or validation behaviour, available computing time, or the article's own description. The one amendment made after earlier test results were available (30 November, VGG-19 at the lower learning rate) strengthened the comparison model rather than the proposed one.
- SVM, corrected protocol: vocabulary and classifier from the training and validation partitions (16,894 images), as implemented; the test partition (4,212 images) was excluded from fitting. In the tables, HOG denotes HOG descriptors at Harris corners; MSER and BRISK denote these detectors with HOG descriptors.
- The fixed 72/8/20 split is used for all principal comparisons. The Figure 12 runs use their own duplicate-aware partitions (original images; 10% of each training partition for validation); the archived-SVM and 2022-procedure runs use the partitions of those procedures.
- Macro F1 is the arithmetic mean of the per-class F1-scores. McNemar p-values are unadjusted for multiple comparisons.

## 3. What was run

| Experiment | Runs |
|---|---|
| SVM: 4 features × 3 protocols × with and without CLAHE | 24 |
| CNN, learning rate 0.001: seeds 42, 1–5 × with and without CLAHE | 12 |
| CNN, learning rate 0.0001: seeds 42, 1, 2 × with and without CLAHE | 6 |
| VGG-19, learning rate 0.001: seeds 42, 1–5 × with and without CLAHE | 12 |
| VGG-19, learning rate 0.0001: seeds 42, 1, 2 × with and without CLAHE | 6 |
| Figure 12 partitions, seed 42, 0.001 | 3 |
| Figure 12 partitions, seeds 42, 1, 2, 0.0001 | 9 |
| 2022 procedure reconstructed (explanatory only) | 6 |
| SVM, SURF with plain histogram equalization, archived pipeline (extra run, 2 Dec) | 1 |
| **Total** | **79** |

Every one of the 79 runs is included in the shared outputs. Five runs collapsed (the network predicts Normal for every image), all of them CNN runs at learning rate 0.001: two main runs, two Figure 12 runs and one 2022-procedure run. No run at 0.0001 collapsed, and VGG-19 never collapsed.

**21 December 2026 — corrections after a co-author's final check** (no run, setting, prediction or result changed)
- Correction to the entry of 10 December. That entry says that only one amendment (30 November) was made after earlier test results were available. This is not accurate: test accuracy was printed at the end of every run, so earlier test results were available when each later amendment was made. This applies to the additional seeds and the extension of the learning-rate check to CLAHE (23 November, after collapsed runs), the additional Figure 12 repeats (26 November), the VGG-19 runs at the lower learning rate (30 November) and the extra plain histogram-equalization SVM run (2 December). The time and stated reason of each amendment are as recorded above, and each was recorded before the runs it governed; we cannot exclude that visible test results influenced which runs were added. No selection rule used test results. The four SVM configurations of the corrected protocol were ranked on test accuracy for reporting.
- 27 Wilson intervals of Table S2 and two differences and six p-values of Table S3b were recomputed from integer counts and corrected in the last digit; no significance decision changes.
- The README statement that the archived-protocol SVM training lists can be regenerated is withdrawn: this has not been checked against the saved predictions.
- The list of the 59 exact duplicate copies removed before the split is added to `data/`.
