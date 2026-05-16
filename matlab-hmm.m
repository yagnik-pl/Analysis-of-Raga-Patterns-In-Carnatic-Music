%% =========================================================
%  main.m  –  Carnatic Raga Classification using HMMs
%  Dataset: Indian Art Music Raga Recognition Dataset (Zenodo 7278506)
%  Feature files used: .pitch, .tonic  (raw pitch contour + tonic)
%
%  Dataset structure assumed:
%    <DATASET_ROOT>/
%      Carnatic/
%        features/
%          <raga_uuid>/
%            <artist>/
%              <album>/
%                <song>/
%                  <song>.pitch          % [time(s), freq(Hz)] tab-separated
%                  <song>.tonic          % single Hz value
%                  <song>.pitchSilIntrpPP  % (optional) silence-interpolated
%        _info_/
%          ragaId_to_ragaName_mapping.txt   % <uuid> TAB <ragaName>
%          path_mbid_ragaid.txt             % path TAB mbid TAB raga_uuid
%
%  .pitch file format (tab-separated, one row per frame, ~4.4 ms hop):
%    col1 = timestamp (seconds)
%    col2 = pitch frequency in Hz  (0 = silence/unvoiced)
%
%  .tonic file format: single float (Hz) – the singer's Sa (tonic)
% =========================================================

clc; clear; close all;


MAX_RAGAS = 20;

% Minimum recordings a raga must have to be included
MIN_RECORDINGS_PER_RAGA = 3;


TRAIN_RATIO = 0.75;


NUM_STATES  = 12;   % 12 semitones in an octave – musically meaningful
NUM_GAUSSIANS = 3;  % Gaussian mixture components per state emission


SEMI_MIN = -12;
SEMI_MAX =  24;

% Silence threshold: pitch values below this Hz are treated as silence
SILENCE_HZ = 60;

rng(42);
% Path on your laptop
DATASET_ROOT = 'C:\Users\yagni\Downloads\Carnatic-project\indian_art_raga_workbench\dataset\Indian Art Music Raga Recognition Dataset (features)\RagaDataset\Carnatic';




features_root = fullfile(DATASET_ROOT, 'features');
info_dir      = fullfile(DATASET_ROOT, '_info_');

mapping_file  = fullfile(info_dir, 'ragaId_to_ragaName_mapping.txt');
ragaid_file   = fullfile(info_dir, 'path_mbid_ragaid.txt');
%% ==========================================================================
% Load raga UUID → name mapping
%% ==========================================================================
fprintf('=== STEP 1: Loading raga metadata ===\n');

fid = fopen(mapping_file, 'r', 'n', 'UTF-8');
assert(fid ~= -1, 'Cannot open ragaId_to_ragaName_mapping.txt');
raw = textscan(fid, '%s %s', 'Delimiter', '\t');
fclose(fid);

uuid2name = containers.Map(raw{1}, raw{2});
fprintf('  Total ragas in mapping: %d\n', numel(raw{1}));

%% ==========================================================================
%  Discover recordings per raga from the features folder
%  Structure: features/<raga_uuid>/<artist>/<album>/<song>/
%% ==========================================================================
fprintf('=== STEP 2: Scanning features directory ===\n');

raga_uuids = dir(features_root);
raga_uuids = raga_uuids([raga_uuids.isdir] & ~startsWith({raga_uuids.name}, '.'));

% recordings_db: struct array with fields: raga_uuid, raga_name, pitch_file, tonic_file
recordings_db = struct('raga_uuid', {}, 'raga_name', {}, ...
                       'pitch_file', {}, 'tonic_file', {});

for r = 1:numel(raga_uuids)
    uuid = raga_uuids(r).name;
    if ~isKey(uuid2name, uuid)
        continue;
    end
    raga_name = uuid2name(uuid);
    raga_dir  = fullfile(features_root, uuid);

    % Recursively find all .pitch files under this raga folder
    pitch_files = dir(fullfile(raga_dir, '**', '*.pitch'));

    for p = 1:numel(pitch_files)
        pitch_path = fullfile(pitch_files(p).folder, pitch_files(p).name);
        song_dir   = pitch_files(p).folder;

        % Look for the .tonic file in the same folder as the .pitch file
        tonic_candidates = dir(fullfile(song_dir, '*.tonic'));
        if isempty(tonic_candidates)
            % Fall back to .tonicFine
            tonic_candidates = dir(fullfile(song_dir, '*.tonicFine'));
        end
        if isempty(tonic_candidates)
            fprintf('  [WARN] No tonic file for: %s – skipping\n', pitch_path);
            continue;
        end
        tonic_path = fullfile(tonic_candidates(1).folder, tonic_candidates(1).name);

        idx = numel(recordings_db) + 1;
        recordings_db(idx).raga_uuid  = uuid;
        recordings_db(idx).raga_name  = raga_name;
        recordings_db(idx).pitch_file = pitch_path;
        recordings_db(idx).tonic_file = tonic_path;
    end
end

fprintf('  Total recordings found: %d\n', numel(recordings_db));

%% ==========================================================================
% Select ragas with enough recordings, pick top MAX_RAGAS
%% ==========================================================================
fprintf('=== STEP 3: Selecting ragas ===\n');

all_uuids  = {recordings_db.raga_uuid};
unique_uuids = unique(all_uuids);

raga_counts = zeros(1, numel(unique_uuids));
for i = 1:numel(unique_uuids)
    raga_counts(i) = sum(strcmp(all_uuids, unique_uuids{i}));
end

% Filter by minimum recordings
valid_mask = raga_counts >= MIN_RECORDINGS_PER_RAGA;
valid_uuids  = unique_uuids(valid_mask);
valid_counts = raga_counts(valid_mask);

% Sort descending by count, pick top MAX_RAGAS
[~, sort_idx] = sort(valid_counts, 'descend');
num_ragas = min(MAX_RAGAS, numel(valid_uuids));
selected_uuids = valid_uuids(sort_idx(1:num_ragas));

fprintf('  Ragas selected: %d\n', num_ragas);
for i = 1:num_ragas
    uuid = selected_uuids{i};
    cnt  = sum(strcmp(all_uuids, uuid));
    name = uuid2name(uuid);
    fprintf('    [%2d] %-30s  %d recordings\n', i, name, cnt);
end

% Filter recordings_db to selected ragas only
keep = ismember({recordings_db.raga_uuid}, selected_uuids);
recordings_db = recordings_db(keep);

% Assign integer raga labels (1..num_ragas)
raga_label_map = containers.Map(selected_uuids, num2cell(1:num_ragas));
raga_labels = zeros(1, numel(recordings_db));
for i = 1:numel(recordings_db)
    raga_labels(i) = raga_label_map(recordings_db(i).raga_uuid);
end

%% ==========================================================================
% Load and preprocess all pitch sequences -
%           Pipeline:
%           1. Read .pitch file  (time, Hz)
%           2. Read .tonic file  (single Hz)
%           3. Remove silence frames (pitch == 0 or < SILENCE_HZ)
%           4. Convert Hz → semitones relative to tonic (Sa)
%              semitone = 12 * log2(pitch_hz / tonic_hz)
%           5. Clip to [SEMI_MIN, SEMI_MAX] and quantise to nearest integer
%           6. Store as column vector of int semitone values
%% ==========================================================================
fprintf('=== STEP 4: Loading and preprocessing pitch sequences ===\n');

sequences = cell(1, numel(recordings_db));  % each cell: column vector of semitones

for i = 1:numel(recordings_db)
    pitch_file = recordings_db(i).pitch_file;
    tonic_file = recordings_db(i).tonic_file;

    % --- Load tonic ---
    fid_t = fopen(tonic_file, 'r');
    tonic_hz = fscanf(fid_t, '%f', 1);
    fclose(fid_t);

    if isempty(tonic_hz) || tonic_hz <= 0
        fprintf('  [WARN] Invalid tonic in %s – skipping\n', tonic_file);
        sequences{i} = [];
        continue;
    end

    % --- Load pitch file (two columns: time, Hz) ---
    data = load_tsv(pitch_file);  % helper defined at bottom

    if isempty(data) || size(data, 2) < 2
        sequences{i} = [];
        continue;
    end

    pitch_hz = data(:, 2);

    % --- Remove silence ---
    voiced = pitch_hz >= SILENCE_HZ;
    pitch_hz = pitch_hz(1:10:end);

    if numel(pitch_hz) < 50
        fprintf('  [WARN] Too few voiced frames in %s\n', pitch_file);
        sequences{i} = [];
        continue;
    end

    % --- Convert to semitones relative to tonic ---
    % This normalises for different singers/instruments (different Sa)
    semitones = 12 * log2(pitch_hz / tonic_hz);

    % --- Clip to 3-octave range ---
    semitones = max(SEMI_MIN, min(SEMI_MAX, semitones));

    % --- Round to nearest integer semitone ---
    % This gives 37 discrete pitch classes (SEMI_MIN:SEMI_MAX)
    semitones = round(semitones);

    sequences{i} = semitones;  % column vector of integers

    if mod(i, 20) == 0
        fprintf('  Processed %d / %d recordings...\n', i, numel(recordings_db));
    end
end

% Remove empty sequences
valid_seq = ~cellfun(@isempty, sequences);
sequences   = sequences(valid_seq);
raga_labels = raga_labels(valid_seq);
recordings_db = recordings_db(valid_seq);

fprintf('  Valid sequences after preprocessing: %d\n', numel(sequences));

%% ==========================================================================
%  Train / Test Split (stratified per raga)
%% ==========================================================================
fprintf('=== STEP 5: Train/test split (%.0f%% train) ===\n', TRAIN_RATIO*100);

train_idx = [];
test_idx  = [];

for r = 1:5   % only 5 ragas
    idx_r = find(raga_labels == r);
    idx_r = idx_r(randperm(numel(idx_r)));  % shuffle

    n_train = max(1, round(TRAIN_RATIO * numel(idx_r)));
    train_idx = [train_idx, idx_r(1:n_train)];          %#ok<AGROW>
    test_idx  = [test_idx,  idx_r(n_train+1:end)];      %#ok<AGROW>
end

train_seqs   = sequences(train_idx);
train_labels = raga_labels(train_idx);
test_seqs    = sequences(test_idx);
test_labels  = raga_labels(test_idx);

fprintf('  Training samples: %d\n', numel(train_seqs));
fprintf('  Test samples:     %d\n', numel(test_seqs));

%% ==========================================================================
%  Feature representation for Gaussian -
%           We use a 1-D continuous observation: the semitone value.
%           Each sequence is a (1 x T) row vector (MATLAB HMM convention).
%           We use MATLAB's Statistics Toolbox HMM functions:
%             hmmtrain  → for discrete HMMs
%           Since we want Gaussian emissions, we implement a simple
%           Gaussian HMM via EM (Baum-Welch) from scratch (see helpers).
%           NOTE: If you have the Statistics & ML Toolbox, you can use
%           fitgmdist + custom Baum-Welch. Here we use discrete HMM
%           (quantised semitones as symbols) with MATLAB's built-ins,
%           which requires no additional toolboxes.
%
%  DISCRETE HMM approach (no toolbox dependency):
%    Symbol alphabet: integers from SEMI_MIN to SEMI_MAX (37 symbols)
%    Shift so symbols are 1-indexed: symbol = semitone - SEMI_MIN + 1
%    NUM_SYMBOLS = SEMI_MAX - SEMI_MIN + 1  (= 37)
%% ==========================================================================

NUM_SYMBOLS = SEMI_MAX - SEMI_MIN + 1;  % = 37 discrete pitch classes

% Convert sequences to 1-indexed symbol sequences
sym_train = cellfun(@(s) s - SEMI_MIN + 1, train_seqs, 'UniformOutput', false);
sym_test  = cellfun(@(s) s - SEMI_MIN + 1, test_seqs,  'UniformOutput', false);

% Clamp to valid range (safety)
sym_train = cellfun(@(s) max(1, min(NUM_SYMBOLS, s)), sym_train, 'UniformOutput', false);
sym_test  = cellfun(@(s) max(1, min(NUM_SYMBOLS, s)), sym_test,  'UniformOutput', false);

%% ==========================================================================
%  Train one HMM per raga (Baum-Welch)
%% ==========================================================================
fprintf('=== STEP 6/7: Training HMMs (%d states, %d symbols) ===\n', ...
        NUM_STATES, NUM_SYMBOLS);

hmm_models = struct('TRANS', cell(1, num_ragas), 'EMIS', cell(1, num_ragas), ...
                    'name', cell(1, num_ragas));

for r = 1:5   % only 5 ragas
    raga_name = uuid2name(selected_uuids{r});
    raga_seqs = sym_train(train_labels == r);

    fprintf('  Training raga %d/%d: %-25s  (%d sequences)\n', ...
            r, num_ragas, raga_name, numel(raga_seqs));

    if isempty(raga_seqs)
        fprintf('    [WARN] No training sequences – skipping.\n');
        hmm_models(r).TRANS = [];
        hmm_models(r).EMIS  = [];
        hmm_models(r).name  = raga_name;
        continue;
    end

   
    TRANS_init = initialise_transition(NUM_STATES);
   
    EMIS_init  = ones(NUM_STATES, NUM_SYMBOLS) / NUM_SYMBOLS;

    try
        % Convert each sequence to row vector (hmmtrain convention)
        obs_cell = cellfun(@(s) s(:)', raga_seqs, 'UniformOutput', false);

        % Create matrices of the same size as your initial guesses
        pseudo_T = ones(size(TRANS_init)) * 1e-6;
        pseudo_E = ones(size(EMIS_init)) * 1e-6;
        
        [TRANS_est, EMIS_est] = hmmtrain(obs_cell, TRANS_init, EMIS_init, ...
                                         'Tolerance', 1e-4, ...
                                         'Maxiterations', 20, ...
                                         'Pseudoemissions', pseudo_E, ... 
                                         'Pseudotransitions', pseudo_T);
    catch ME
        % Fallback: manual single-sequence Baum-Welch (no toolbox)
        fprintf('    hmmtrain failed (%s). Using manual BW.\n', ME.message);
        [TRANS_est, EMIS_est] = manual_baumwelch(raga_seqs, TRANS_init, EMIS_init, ...
                                                  200, 1e-4);
    end

    hmm_models(r).TRANS = TRANS_est;
    hmm_models(r).EMIS  = EMIS_est;
    hmm_models(r).name  = raga_name;
end

fprintf('  Training complete.\n');

%% ==========================================================================
%   Classification: assign test sequence to raga with max log-likelihood
%% ==========================================================================
fprintf('=== STEP 8: Testing ===\n');

n_test = numel(test_seqs);
predicted_labels = zeros(1, n_test);

for i = 1:n_test
    obs = sym_test{i}(:)';  % row vector

    best_ll = -Inf;
    best_r  = -1;

    for r = 1:5   % only 5 ragas
        if isempty(hmm_models(r).TRANS)
            continue;
        end
        % hmmdecode returns log-likelihood of obs given model
        try
            ll = hmm_log_likelihood(obs, hmm_models(r).TRANS, hmm_models(r).EMIS);
        catch
            ll = -Inf;
        end

        if ll > best_ll
            best_ll = ll;
            best_r  = r;
        end
    end

    predicted_labels(i) = best_r;
end

fprintf('=== STEP 9: Evaluation ===\n');

correct  = sum(predicted_labels == test_labels);
accuracy = correct / n_test * 100;

fprintf('\n  Test samples:  %d\n', n_test);
fprintf('  Correct:       %d\n', correct);
fprintf('  Accuracy:      %.2f%%\n', accuracy);

% Build confusion matrix
raga_names_list = cellfun(@(u) uuid2name(u), selected_uuids, 'UniformOutput', false);

C = confusionmat(test_labels, predicted_labels, 'Order', 1:num_ragas);
fprintf('\n  Confusion Matrix (rows=true, cols=predicted):\n');
fprintf('  %-20s', '');
for r = 1:5   % only 5 ragas
    fprintf('  %-6s', raga_names_list{r}(1:min(6, end)));
end
fprintf('\n');
for r = 1:5   % only 5 ragas
    fprintf('  %-20s', raga_names_list{r}(1:min(20, end)));
    for c = 1:num_ragas
        fprintf('  %6d', C(r,c));
    end
    fprintf('\n');
end

try
    figure('Name', 'Confusion Matrix', 'NumberTitle', 'off');
    short_names = cellfun(@(n) n(1:min(10,end)), raga_names_list, 'UniformOutput', false);
    heatmap(short_names, short_names, C, ...
            'Title',  sprintf('Confusion Matrix  (Accuracy: %.1f%%)', accuracy), ...
            'XLabel', 'Predicted Raga', ...
            'YLabel', 'True Raga', ...
            'Colormap', parula);
catch
    fprintf('  (Heatmap display skipped – no graphics)\n');
end

%% ==========================================================================
%  SAVE RESULTS
%% ==========================================================================
save('carnatic_hmm_results.mat', 'hmm_models', 'selected_uuids', ...
     'raga_names_list', 'accuracy', 'C', 'predicted_labels', 'test_labels');
fprintf('\n  Results saved to carnatic_hmm_results.mat\n');

fprintf('\n=== DONE ===\n');

function data = load_tsv(filepath)
%LOAD_TSV  Load a 2-column tab-separated file as a numeric matrix.
    fid = fopen(filepath, 'r');
    if fid == -1
        data = [];
        return;
    end
    raw = textscan(fid, '%f %f', 'Delimiter', '\t', 'CollectOutput', true);
    fclose(fid);
    if isempty(raw) || isempty(raw{1})
        data = [];
    else
        data = raw{1};
    end
end


function TRANS = initialise_transition(N)

    TRANS = zeros(N, N);
    for i = 1:N
        % Self-loop: 0.5, forward: 0.3 (to next state), rest spread uniformly
        TRANS(i, i)             = 0.5;
        if i < N
            TRANS(i, i+1)       = 0.3;
        end
        % Distribute remaining probability uniformly across all states
        remaining = 1 - sum(TRANS(i,:));
        TRANS(i,:) = TRANS(i,:) + remaining/N;
    end
    % Normalise rows to ensure stochastic matrix
    row_sums = sum(TRANS, 2);
    TRANS = TRANS ./ row_sums;
end


function ll = hmm_log_likelihood(obs, TRANS, EMIS)

    N = size(TRANS, 1);
    T = numel(obs);

    % Prior: uniform over initial states
    pi_vec = ones(N, 1) / N;

    % Forward algorithm with scaling
    alpha = pi_vec .* EMIS(:, obs(1));
    scale = sum(alpha);
    if scale == 0; ll = -Inf; return; end
    alpha = alpha / scale;
    log_scale_sum = log(scale);

    for t = 2:T
        alpha = (TRANS' * alpha) .* EMIS(:, obs(t));
        scale = sum(alpha);
        if scale == 0; ll = -Inf; return; end
        alpha = alpha / scale;
        log_scale_sum = log_scale_sum + log(scale);
    end

    ll = log_scale_sum;
end


function [TRANS, EMIS] = manual_baumwelch(seq_cell, TRANS, EMIS, max_iter, tol)
%MANUAL_BAUMWELCH  Simple Baum-Welch for discrete HMM without toolbox.
%  seq_cell: cell array of 1-indexed symbol sequences (column or row vectors)
%  Returns updated TRANS (N x N) and EMIS (N x M).

    N = size(TRANS, 1);
    M = size(EMIS,  2);
    pi_vec = ones(N, 1) / N;

    prev_ll = -Inf;

    for iter = 1:max_iter
        % Accumulators
        A_num  = zeros(N, N);
        A_den  = zeros(N, 1);
        B_num  = zeros(N, M);
        B_den  = zeros(N, 1);
        total_ll = 0;

        for s = 1:numel(seq_cell)
            obs = seq_cell{s}(:)';  % row
            T   = numel(obs);
            if T < 2; continue; end

            % --- Forward ---
            alpha      = zeros(N, T);
            scale_vec  = zeros(1, T);

            alpha(:,1) = pi_vec .* EMIS(:, obs(1));
            scale_vec(1) = sum(alpha(:,1));
            if scale_vec(1) == 0; continue; end
            alpha(:,1) = alpha(:,1) / scale_vec(1);

            for t = 2:T
                alpha(:,t) = (TRANS' * alpha(:,t-1)) .* EMIS(:, obs(t));
                scale_vec(t) = sum(alpha(:,t));
                if scale_vec(t) == 0; scale_vec(t) = eps; end
                alpha(:,t) = alpha(:,t) / scale_vec(t);
            end

            total_ll = total_ll - sum(log(scale_vec));

            % --- Backward ---
            beta = zeros(N, T);
            beta(:,T) = ones(N,1) / scale_vec(T);

            for t = T-1:-1:1
                beta(:,t) = TRANS * (EMIS(:, obs(t+1)) .* beta(:,t+1));
                beta(:,t) = beta(:,t) / scale_vec(t);
            end

            
            gamma = alpha .* beta;
            gamma_sum = sum(gamma, 1);
            gamma_sum(gamma_sum == 0) = eps;
            gamma = gamma ./ gamma_sum;

            
            for k = 1:M
                frames_k = obs == k;
                B_num(:, k) = B_num(:, k) + sum(gamma(:, frames_k), 2);
            end
            B_den = B_den + sum(gamma, 2);

           
            for t = 1:T-1
                denom = sum(sum(alpha(:,t) .* (TRANS .* (EMIS(:, obs(t+1)) .* beta(:,t+1))') ));
                if denom == 0; continue; end
                xi_t = (alpha(:,t) * (EMIS(:, obs(t+1)) .* beta(:,t+1))') .* TRANS / denom;
                A_num = A_num + xi_t;
                A_den = A_den + sum(xi_t, 2);
            end
        end

        % --- M-step ---
        A_den(A_den == 0) = eps;
        TRANS = A_num ./ A_den;
        
        TRANS = TRANS + 1e-8;
        TRANS = TRANS ./ sum(TRANS, 2);

        B_den(B_den == 0) = eps;
        EMIS = B_num ./ B_den;
        EMIS = EMIS + 1e-8;
        EMIS = EMIS ./ sum(EMIS, 2);

        % --- Convergence ---
        if abs(total_ll - prev_ll) < tol
            fprintf('      Converged at iteration %d\n', iter);
            break;
        end
        prev_ll = total_ll;
    end
end
