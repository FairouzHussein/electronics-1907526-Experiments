%% check_svm_data.m - check that every image in splits.csv is present
base = fullfile(matlabdrive, 'rerun_electronics');
variant = 'CLAHE';      % later: 'CLAHE'

T = readtable(fullfile(base, 'splits.csv'), 'TextType', 'char', 'Delimiter', ',');
files = fullfile(base, ['images_' variant], strrep(T.rel_path, '/', filesep));
fprintf('Variant %s | listed: %d | missing: %d\n', variant, height(T), sum(~isfile(files)));
disp(groupcounts(T, {'class', 'split'}));