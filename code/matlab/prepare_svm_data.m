%% prepare_svm_data.m - unzip the images for the SVM runs and check them
base = fullfile(matlabdrive, 'rerun_electronics');
variant = 'CLAHE';      % later: 'CLAHE'

zipFile = fullfile(base, ['images_' variant '.zip']);
imgDir  = fullfile(base, ['images_' variant]);

% 1. Unzip (only if not done yet)
if ~isfolder(imgDir)
    fprintf('Unzipping %s ... (this takes several minutes)\n', zipFile);
    unzip(zipFile, imgDir);
end

% 2. Check: every image listed in splits.csv must exist
T = readtable(fullfile(base, 'splits.csv'), 'TextType', 'char', 'Delimiter', ',');
files = fullfile(imgDir, strrep(T.rel_path, '/', filesep));
missing = sum(~isfile(files));
fprintf('Images listed in splits.csv: %d | missing: %d\n', height(T), missing);

% 3. Images per class and split (should match the Notebook 1 table)
disp(groupcounts(T, {'class', 'split'}));

% 4. Delete the zip to save MATLAB Drive space, but only if nothing is missing
if missing == 0 && isfile(zipFile)
    delete(zipFile);
    fprintf('All images present - zip file deleted to save space.\n');
end