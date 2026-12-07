# Supplementary tables (re-run of electronics-1907526)

All values are computed from the per-run output files in the repository (`results/<run>/`).

| File | Content |
|---|---|
| `Table_S1_confusion_matrices.csv` | Confusion matrices in image counts (rows: true class) for the 20 runs behind the corrected Tables 1-6: the 12 deep-learning runs at learning rate 0.0001 and the 8 SVM runs of the corrected protocol. Test set: 704 COVID-19, 1203 lung opacity, 2038 normal, 267 viral pneumonia (4212 images). |
| `Table_S2_all_runs.csv` | All 79 runs: experiment, model, images (original, CLAHE, or plain histogram equalization for the one extra run), seed, learning rate, protocol, number of test images, accuracy with its 95% Wilson confidence interval, balanced accuracy, macro F1, and whether the run collapsed (predicted the normal class for every image). |
| `Table_S3_McNemar_tests.csv` | All 39 paired McNemar exact tests (same test images): CLAHE vs original images, and VGG-19 vs CNN. Pairs that include a collapsed run are flagged and are not interpreted. |
| `Table_S4a_2022_procedure_reconstruction.csv` | Explanatory reconstruction of the 2022 deep-learning procedure (random 80/20 split ignoring duplicates, checkpoint chosen on the test images): the test-selected accuracy, the last-epoch accuracy and the final training accuracy of each run. Not a valid performance estimate. |
| `Table_S4b_test_based_selection_effect.csv` | For each trained run with a per-epoch log: the valid result (validation-selected checkpoint) and the accuracy that selecting the best test epoch would have reported, and the difference. |

Macro F1 is missing for the three Figure 12 runs at learning rate 0.001, whose summary did not record it; their confusion matrices are in their run folders.
