MATLAB scripts exactly as run in MATLAB Online (R2026b Update 2), 23-24 Nov 2026.
svm_runs.m: run twice - first with VARIANTS = {'ORIGINAL'} (23 Nov, 12 runs), then with VARIANTS = {'CLAHE'} (23-24 Nov, 12 runs;
restarted 24 Nov after the session stopped overnight; finished runs were skipped automatically). This copy shows the final
setting {'CLAHE'}; nothing else was changed between the two.
prepare_svm_data.m / check_svm_data.m: unzip and verify images (variant set to 'ORIGINAL', then 'CLAHE'). Both checks: 21,106 listed, 0 missing.
Outputs: results/svm_matlab/svm_results_MATLAB_24runs.zip (repository root). Note: in the 'corrected' protocol the vocabulary and classifier use the training and validation partitions (16,894 images); the test partition is excluded.
