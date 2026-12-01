function run_search_cost_imm904_worker(workerId, nWorkers, cbm, runName)
% run_search_cost_imm904_worker  One shard of the genome-scale (iMM904) search-cost sweep.
%
%   run_search_cost_imm904_worker(workerId, nWorkers)            % iMM904, run 'leaveout'
%   run_search_cost_imm904_worker(workerId, nWorkers, cbm, runName)
%
% The full job list is built in memory from the leave-out score table, for every target:
%   - 'unrestricted'  all genes allowed (B = 100%)
%   - 'HGPRGDel'      top-B% of the HGPRGDel ranking, B = 20 and 50
%   - 'Random'        random B% of the genes, B = 20 and 50, shuffles 1..3
% (9 jobs per target). Worker k of N processes the jobs with mod(job_id-1, N) == k-1, where
% job ids follow the order above (all unrestricted jobs, then HGPRGDel jobs by target and
% budget, then Random jobs by target, shuffle and budget). Each job runs
% gDel_minRN_opt_gs.m (Optimization Toolbox solver) with a per-call wall-clock cap.
%
% Inputs
%   workerId  1..nWorkers.
%   nWorkers  number of shards (default 16).
%   cbm       GEM name (default 'iMM904'); <cbm>.mat must exist in GDEL_MINRN_DIR.
%   runName   run name (default 'leaveout').
%
% Environment variables (see ../search_setup.m)
%   GDEL_MINRN_DIR, HGPRGDEL_RUNS_ROOT, COBRA_TOOLBOX_DIR
%
% Input   <runs>/<cbm>/<runName>/scores/all_metabolites_predictions.csv
% Output  <runs>/<cbm>/<runName>/assessment/search_cost/genome_scale/
%           worker_NN.csv   results of this shard (appended per job; a restarted worker resumes)
%           worker_NN.log   MATLAB diary
%           worker_NN.DONE  marker written when the shard is complete
% Concatenate the worker_NN.csv files for the full table.
%
% Compatible with MATLAB R2019b (no writetable WriteMode).

if nargin < 1 || isempty(workerId)
    error('workerId required (1..nWorkers)');
end
if nargin < 2 || isempty(nWorkers), nWorkers = 16; end
if nargin < 3 || isempty(cbm),      cbm = 'iMM904'; end
if nargin < 4 || isempty(runName),  runName = 'leaveout'; end
workerId = double(workerId);
nWorkers = double(nWorkers);

cfg = search_setup(cbm, runName, 'intlinprog');
outDir = fullfile(cfg.outDir, 'genome_scale');
if ~isfolder(outDir); mkdir(outDir); end

S = load(fullfile(cfg.gdelDir, [char(cbm) '.mat']));
model = S.(char(cbm));
N_GENES = size(model.genes, 1);

T = readtable(cfg.predFile, 'TextType', 'string');
predGenes = unique(T.Gene);
modelGenes = string(model.genes);
nMatched = sum(ismember(modelGenes, predGenes));
if nMatched ~= N_GENES
    error('Gene-ID mismatch: %d/%d', nMatched, N_GENES);
end

% ---- build the job list ----
BUDGETS = [20 50];
N_SHUFFLES = 3;
targets = unique(T.Metabolite);
nT = numel(targets);
jobId = (1:(nT + nT*numel(BUDGETS) + nT*N_SHUFFLES*numel(BUDGETS)))';
jTarget = strings(numel(jobId), 1);
jRank = strings(numel(jobId), 1);
jBudget = zeros(numel(jobId), 1);
jShuffle = nan(numel(jobId), 1);
k = 0;
for ti = 1:nT
    k = k + 1; jTarget(k) = targets(ti); jRank(k) = "unrestricted"; jBudget(k) = 100;
end
for ti = 1:nT
    for B = BUDGETS
        k = k + 1; jTarget(k) = targets(ti); jRank(k) = "HGPRGDel"; jBudget(k) = B;
    end
end
for ti = 1:nT
    for sh = 1:N_SHUFFLES
        for B = BUDGETS
            k = k + 1; jTarget(k) = targets(ti); jRank(k) = "Random"; jBudget(k) = B; jShuffle(k) = sh;
        end
    end
end
jobs = table(jobId, jTarget, jRank, jBudget, jShuffle, ...
    'VariableNames', {'job_id','target','ranking_source','budget_pct','shuffle_idx'});
keep = mod(double(jobs.job_id) - 1, nWorkers) == (workerId - 1);
jobs = jobs(keep, :);
fprintf('[worker %02d/%d] %d jobs assigned\n', workerId, nWorkers, height(jobs));

MAXLOOP = 10;
PRLB = 0.001;
GRLB = 0.001;
MAXTIME = 600;  % seconds per intlinprog call

outCsv = fullfile(outDir, sprintf('worker_%02d.csv', workerId));
logFile = fullfile(outDir, sprintf('worker_%02d.log', workerId));
diary(logFile);
diary on;

header = ['job_id,ranking_source,target,budget_pct,n_genes_allowed,' ...
          'shuffle_idx,success,it,gr,pr,n_deleted,n_recovered,' ...
          'n_reference,recall,jaccard,wall_s,status'];

doneIds = containers.Map('KeyType', 'double', 'ValueType', 'logical');
if isfile(outCsv)
    prev = readtable(outCsv, 'TextType', 'string');
    if height(prev) > 0 && any(strcmp(prev.Properties.VariableNames, 'job_id'))
        for i = 1:height(prev)
            doneIds(double(prev.job_id(i))) = true;
        end
    end
    fprintf('[worker %02d] resume: %d rows already on disk\n', workerId, doneIds.Count);
else
    fid = fopen(outCsv, 'w');
    fprintf(fid, '%s\n', header);
    fclose(fid);
end

for ji = 1:height(jobs)
    jid = double(jobs.job_id(ji));
    if isKey(doneIds, jid)
        continue;
    end
    targetMet = char(jobs.target(ji));
    ranking = char(jobs.ranking_source(ji));
    B = double(jobs.budget_pct(ji));
    nB = ceil(B/100 * N_GENES);
    shuffleNum = double(jobs.shuffle_idx(ji));

    sub = T(T.Metabolite == string(targetMet), :);
    if height(sub) ~= N_GENES
        error('Target %s has %d gene rows (expected %d)', targetMet, height(sub), N_GENES);
    end
    referenceGenes = cellstr(sub.Gene(sub.True_Label == 0));
    nReference = numel(referenceGenes);

    if strcmp(ranking, 'unrestricted')
        allowedGenes = {};
    elseif strcmp(ranking, 'HGPRGDel')
        [~, order] = sort(sub.Prediction, 'ascend');
        rankedGenes = cellstr(sub.Gene(order));
        allowedGenes = rankedGenes(1:nB);
    elseif strcmp(ranking, 'Random')
        allGenes = cellstr(sub.Gene);
        seedStr = sprintf('%s|%d', targetMet, shuffleNum);
        seedVal = mod(sum(double(seedStr)) * 2654435761, 2^31 - 1);
        rng(seedVal, 'twister');
        shuffled = allGenes(randperm(N_GENES));
        allowedGenes = shuffled(1:nB);
    else
        error('Unknown ranking_source: %s', ranking);
    end

    jobTag = sprintf('w%02d_j%04d', workerId, jid);
    fprintf('[worker %02d] start job %d/%d id=%d %s %s B=%g n=%d\n', ...
        workerId, ji, height(jobs), jid, ranking, targetMet, B, nB);
    t0 = tic;
    status = 'ok';
    try
        [gvalue, gr, pr, it, success, n_deleted] = ...
            gDel_minRN_opt_gs(model, targetMet, MAXLOOP, PRLB, GRLB, allowedGenes, jobTag, MAXTIME);
    catch ME
        status = sprintf('error:%s', ME.message);
        gvalue = {};
        gr = NaN; pr = NaN; it = NaN; success = 0; n_deleted = NaN;
        warning('Job %d failed: %s', jid, ME.message);
    end
    wall_s = toc(t0);

    [nRecovered, recall, jaccard] = scoreAgainstReference(gvalue, referenceGenes, nReference);

    fid = fopen(outCsv, 'a');
    fprintf(fid, '%d,%s,%s,%g,%g,%s,%g,%g,%g,%g,%g,%g,%g,%g,%g,%.3f,%s\n', ...
        jid, ranking, targetMet, B, nB, nanstr(shuffleNum), ...
        success, it, gr, pr, n_deleted, nRecovered, nReference, ...
        recall, jaccard, wall_s, csvEscape(status));
    fclose(fid);
    doneIds(jid) = true;
    fprintf('[worker %02d] done job %d success=%d it=%g wall=%.1fs status=%s\n', ...
        workerId, jid, success, it, wall_s, status);
end

doneMarker = fullfile(outDir, sprintf('worker_%02d.DONE', workerId));
fid = fopen(doneMarker, 'w');
fprintf(fid, 'worker=%d finished_at=%s jobs=%d\n', workerId, datestr(now, 31), height(jobs));
fclose(fid);
diary off;
fprintf('[worker %02d] ALL DONE\n', workerId);
end

function s = nanstr(x)
if isnan(x)
    s = '';
else
    s = sprintf('%g', x);
end
end

function s = csvEscape(s)
s = strrep(char(s), ',', ';');
s = strrep(s, newline, ' ');
end

function [nRecovered, recall, jaccard] = scoreAgainstReference(gvalue, referenceGenes, nReference)
if isempty(gvalue)
    deletedGenes = {};
else
    isDeleted = ~[gvalue{:,2}];
    deletedGenes = gvalue(isDeleted, 1);
end
nRecovered = numel(intersect(deletedGenes, referenceGenes));
nUnion = numel(union(deletedGenes, referenceGenes));
if nReference > 0
    recall = nRecovered / nReference;
else
    recall = NaN;
end
if nUnion > 0
    jaccard = nRecovered / nUnion;
else
    jaccard = NaN;
end
end
