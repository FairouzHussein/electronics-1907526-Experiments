%% SVM run for the "SURF with histogram equalizer" row of Table 2 -- electronics-1907526
% Added 2 Dec 2026 (decision recorded before running): this row has no surviving 2022 log, so it is re-run
% and the row in the corrected Table 2 is REPLACED BY THESE RESULTS, WHATEVER THEY SHOW.
% Identical to svm_runs.m except:
%   - images: images_ORIGINAL, with MATLAB's standard histogram equalization histeq(I) (default settings)
%     applied to each grayscale image inside the feature extractor (the 2022 histeq settings are not recorded);
%   - feature: SURF only; protocols: 'original' (archived 2022 pipeline, compare with the published ~0.672)
%     and 'corrected' (fixed split, vocabulary from training images only).
% Run in MATLAB Online from the same folder as svm_runs.m. Each finished run is skipped if run again.

PROTOCOLS = {'original', 'corrected'};                    % which protocols to run
FEATURES  = {'SURF'};
VARIANTS  = {'HISTEQ'};                                 % histogram-equalized original images
SEED      = 42;
VOCABULARY_SIZE = 700;                           % as in the archived scripts
CLASSES   = {'COVID', 'Lung_Opacity', 'Normal', 'Viral_Pneumonia'};

try
    BASE = fullfile(matlabdrive, 'rerun_electronics');   % MATLAB Online / MATLAB Drive
catch
    BASE = 'C:\rerun_electronics';                        % desktop MATLAB without MATLAB Drive
end
T = readtable(fullfile(BASE, 'splits.csv'), 'TextType', 'char', 'Delimiter', ',');
summary = table();

for p = 1:numel(PROTOCOLS)
for v = 1:numel(VARIANTS)
for f = 1:numel(FEATURES)
    protocol = PROTOCOLS{p}; variant = VARIANTS{v}; feature = FEATURES{f};
    runName = sprintf('SVM_%s_%s_%s', protocol, feature, variant);
    runDir  = fullfile(BASE, 'results', runName);
    if exist(fullfile(runDir, 'metrics.json'), 'file')
        fprintf('Skipping %s (already finished)\n', runName); continue
    end
    if ~exist(runDir, 'dir'), mkdir(runDir); end
    diary(fullfile(runDir, 'matlab_log.txt')); diary on
    fprintf('\n===== %s  (%s) =====\n', runName, char(datetime('now')));
    rng(SEED);

    files  = fullfile(BASE, 'images_ORIGINAL', strrep(T.rel_path, '/', filesep));   % histeq applied in the extractor
    labels = categorical(T.class, CLASSES);
    extractor = @(I) histeqExtractor(I, feature);

    if startsWith(protocol, 'original')
        imds = imageDatastore(files, 'Labels', labels);
        tbl = countEachLabel(imds); disp(tbl)
        imds = splitEachLabel(imds, min(tbl.Count), 'randomize');        % balance to smallest class
        if strcmp(protocol, 'original')
            trainFraction = 0.2;                                           % 20% training / 80% testing (as logged)
        else
            trainFraction = 0.8;                                           % 80% training / 20% testing (as stated)
        end
        [trainSet, testSet] = splitEachLabel(imds, trainFraction, 'randomize');
        vocabSet = imds;                                                   % vocabulary from ALL images (as in 2022)
    else
        isTrain = ismember(T.split, {'train', 'val'});
        trainSet = imageDatastore(files(isTrain), 'Labels', labels(isTrain));
        testSet  = imageDatastore(files(~isTrain), 'Labels', labels(~isTrain));
        vocabSet = trainSet;                                               % vocabulary from training only
    end
    disp(countEachLabel(trainSet)); disp(countEachLabel(testSet));

    bag = bagOfFeatures(vocabSet, 'CustomExtractor', extractor, 'VocabularySize', VOCABULARY_SIZE, 'Verbose', true);
    classifier = trainImageCategoryClassifier(trainSet, bag);

    labelIdx  = predict(classifier, testSet);
    predicted = categorical(classifier.Labels(labelIdx), CLASSES); predicted = predicted(:);
    actual    = testSet.Labels;
    cm = confusionmat(cellstr(actual), cellstr(predicted), 'Order', CLASSES);   % counts, rows = true

    tp = diag(cm);
    precision = tp ./ max(sum(cm, 1)', 1);
    recall    = tp ./ max(sum(cm, 2), 1);
    f1 = zeros(size(tp)); ok = (precision + recall) > 0;
    f1(ok) = 2 * precision(ok) .* recall(ok) ./ (precision(ok) + recall(ok));
    accuracy = sum(tp) / sum(cm(:));                                       % corrected Equation (6)

    % The 2022 calculation (row-normalised matrix; F1 expression with the precedence error), for comparison
    cmn = cm ./ sum(cm, 2); cmt = cmn';
    P2022 = mean(diag(cmt) ./ sum(cmt, 2)); R2022 = mean(diag(cmt) ./ sum(cmt, 1)');
    A2022 = mean(diag(cmn)); F2022 = 2*((P2022*R2022)/P2022+R2022);

    cmTable = array2table(cm, 'VariableNames', strcat('pred_', CLASSES), 'RowNames', strcat('true_', CLASSES));
    perClass = table(CLASSES', round(precision, 4), round(recall, 4), round(f1, 4), sum(cm, 2), ...
        'VariableNames', {'class', 'precision', 'recall', 'f1', 'support'});
    disp(cmTable); disp(perClass);
    fprintf('Corrected metrics: accuracy (Eq. 6) %.4f | balanced accuracy %.4f | macro P %.4f | macro F1 %.4f\n', ...
        accuracy, mean(recall), mean(precision), mean(f1));
    fprintf('2022-style metrics: Accuracy %.4f | Precision %.4f | Recall %.4f | f1_score (2022 expression) %.4f\n', ...
        A2022, P2022, R2022, F2022);

    writetable(cmTable, fullfile(runDir, 'confusion_matrix_counts.csv'), 'WriteRowNames', true);
    writetable(perClass, fullfile(runDir, 'per_class_metrics.csv'));
    writetable(table(testSet.Files, cellstr(actual), cellstr(predicted), 'VariableNames', {'file', 'class', 'predicted'}), ...
        fullfile(runDir, 'test_predictions.csv'));
    metrics = struct('run', runName, 'protocol', protocol, 'feature', feature, 'variant', variant, ...
        'train_images', numel(trainSet.Files), 'test_images', sum(cm(:)), 'vocabulary_images', numel(vocabSet.Files), ...
        'overall_accuracy_eq6', round(accuracy, 4), 'balanced_accuracy_macro_recall', round(mean(recall), 4), ...
        'macro_precision', round(mean(precision), 4), 'macro_f1', round(mean(f1), 4), ...
        'style2022_accuracy', round(A2022, 4), 'style2022_precision', round(P2022, 4), ...
        'style2022_recall', round(R2022, 4), 'style2022_f1_expression', round(F2022, 4), ...
        'preprocessing', 'histeq (MATLAB default) on grayscale original images', 'vocabulary_size', VOCABULARY_SIZE, 'seed', SEED, 'matlab_version', version);
    fid = fopen(fullfile(runDir, 'metrics.json'), 'w'); fprintf(fid, '%s', jsonencode(metrics, 'PrettyPrint', true)); fclose(fid);
    summary = [summary; struct2table(metrics, 'AsArray', true)]; %#ok<AGROW>
    diary off
end
end
end
if ~isempty(summary)
    disp(summary(:, {'run', 'overall_accuracy_eq6', 'balanced_accuracy_macro_recall', 'style2022_accuracy', 'style2022_f1_expression'}));
    writetable(summary, fullfile(BASE, 'results', sprintf('SVM_HISTEQ_summary_%s.csv', char(datetime('now', 'Format', 'yyyyMMdd_HHmm')))));
end

%% ---------------------------------------------------------------------
function [features, featureMetrics] = archivedExtractor(I, type)
% Reconstruction of the archived exampleBagOfFeaturesExtractor_3.m: the detector was changed by hand
% between runs (the alternatives are the commented lines of the archived file).
if size(I, 3) > 1, I = rgb2gray(I); end
switch type
    case 'SURF',   features = extractFeatures(I, detectSURFFeatures(I), 'Upright', true);
    case 'MSER',   features = extractHOGFeatures(I, detectMSERFeatures(I));
    case 'BRISK',  features = extractHOGFeatures(I, detectBRISKFeatures(I));
    case 'HARRIS', features = extractHOGFeatures(I, detectHarrisFeatures(I));
    otherwise, error('Unknown feature type %s', type);
end
features = single(features);
if isempty(features)
    featureMetrics = zeros(0, 1, 'single');
else
    featureMetrics = var(features, [], 2);          % as in the archived extractor
end
end

function [features, featureMetrics] = histeqExtractor(I, type)
% Standard histogram equalization, then the same archived extractor as all other SVM runs.
if size(I, 3) > 1, I = rgb2gray(I); end
[features, featureMetrics] = archivedExtractor(histeq(I), type);
end
