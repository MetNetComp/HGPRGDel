function run_search_cost_baselines(cbm, runName, solver, baselineCsv, baselineName, maxLoop)
% run_search_cost_baselines  Repeat the search-cost sweep (see run_search_cost.m) with
% baseline gene rankings, to test whether the budget-vs-coverage curve is specific to the
% HGPRGDel ranking.
%
%   run_search_cost_baselines('e_coli_core', 'leaveout', 'intlinprog', ...
%                             'path/to/baseline_scores.csv', 'GraphGDel')
%
% Two baseline rankings are used:
%   - An external method's scores (optional), read from baselineCsv. The file must have the
%     same columns and polarity as the HGPRGDel score table (Gene, Metabolite, Prediction;
%     higher = retain, lower = deletion priority) and cover the same genes and targets.
%     Skipped if baselineCsv is empty (then only the random baseline is run).
%   - Random: for each target, 5 independent random gene-order shuffles. Each shuffle uses a
%     deterministic seed derived from the target string and the shuffle index, so a run is
%     reproducible (the stream is not identical to the Python random-order control in
%     assessment/forward_selection.py, which uses a different language, PRNG and search).
%
% HGPRGDel's own results come from run_search_cost.m and are not recomputed here.
%
% Inputs
%   cbm           GEM name (default 'e_coli_core').
%   runName       run name (default 'leaveout'); the reference labels and the gene/target
%                 roster come from its score table.
%   solver        'intlinprog' (default) or 'cplex' (see run_search_cost.m).
%   baselineCsv   path to the baseline score table (default: env HGPRGDEL_BASELINE_SCORES,
%                 or empty).
%   baselineName  label written to the ranking_source column (default: env
%                 HGPRGDEL_BASELINE_NAME, or 'Baseline').
%   maxLoop       maximum search iterations (default 10).
%
% Output  <runs>/<cbm>/<runName>/assessment/search_cost/search_cost_results_baselines.csv
%         with columns ranking_source, target, budget_pct, n_genes_allowed, shuffle_idx
%         (Random only), success, it, gr, pr, n_deleted, n_recovered, n_reference, recall,
%         jaccard.

if nargin < 1 || isempty(cbm),     cbm = 'e_coli_core'; end
if nargin < 2 || isempty(runName), runName = 'leaveout'; end
if nargin < 3 || isempty(solver),  solver = 'intlinprog'; end
if nargin < 4 || isempty(baselineCsv), baselineCsv = getenv('HGPRGDEL_BASELINE_SCORES'); end
if nargin < 5 || isempty(baselineName)
    baselineName = getenv('HGPRGDEL_BASELINE_NAME');
    if isempty(baselineName), baselineName = 'Baseline'; end
end
if nargin < 6 || isempty(maxLoop), maxLoop = 10; end
baselineCsv = char(baselineCsv); baselineName = char(baselineName);

cfg = search_setup(cbm, runName, solver);
S = load(fullfile(cfg.gdelDir, [char(cbm) '.mat']));
model = S.(char(cbm));

N_GENES = size(model.genes,1);
BUDGETS = [5 10 20 30 50 100];
MAXLOOP = maxLoop;
PRLB = 0.001;
GRLB = 0.001;
N_RANDOM_SHUFFLES = 5;

% ---- HGPRGDel score table (gene/target roster and reference set) ----
Thgp = readtable(cfg.predFile, 'TextType', 'string');
modelGenes = string(model.genes);
hgpGenes = unique(Thgp.Gene);
if numel(hgpGenes) ~= N_GENES || sum(ismember(modelGenes, hgpGenes)) ~= N_GENES
    error('Score table gene roster does not match model.genes (%d genes expected).', N_GENES);
end
targets = unique(Thgp.Metabolite);
nTargets = numel(targets);

useBaseline = ~isempty(baselineCsv);
if useBaseline
    if ~isfile(baselineCsv)
        error('Baseline score table not found: %s', baselineCsv);
    end
    Tgg = readtable(baselineCsv, 'TextType', 'string');
    ggGenes = unique(Tgg.Gene);
    if numel(ggGenes) ~= N_GENES || sum(ismember(modelGenes, ggGenes)) ~= N_GENES
        error('Baseline score table gene roster does not match model.genes (%d genes expected).', N_GENES);
    end
    ggTargets = unique(Tgg.Metabolite);
    if numel(targets) ~= numel(ggTargets) || any(sort(targets) ~= sort(ggTargets))
        error('Baseline score table target roster does not match the HGPRGDel score table.');
    end
end
fprintf('Gene/metabolite roster check passed: %d genes, %d targets.\n', N_GENES, nTargets);

resultRows = {};

% ======================= external baseline ranking =======================
if useBaseline
    for ti = 1:nTargets
        targetMet = char(targets(ti));
        subHgp = Thgp(Thgp.Metabolite == targets(ti), :);
        subGg = Tgg(Tgg.Metabolite == targets(ti), :);

        referenceGenes = cellstr(subHgp.Gene(subHgp.True_Label == 0));
        nReference = numel(referenceGenes);

        [~, order] = sort(subGg.Prediction, 'ascend');  % ascending retention = descending deletion priority
        rankedGenes = cellstr(subGg.Gene(order));

        for bi = 1:numel(BUDGETS)
            B = BUDGETS(bi);
            nB = ceil(B/100 * N_GENES);
            allowedGenes = rankedGenes(1:nB);

            fprintf('[%s %d/%d] target=%s B=%d%% (n=%d)\n', baselineName, ti, nTargets, targetMet, B, nB);

            [gvalue, gr, pr, it, success, n_deleted] = ...
                runGdel(cfg.solver, model, targetMet, MAXLOOP, PRLB, GRLB, allowedGenes);

            [nRecovered, recall, jaccard] = scoreAgainstReference(gvalue, referenceGenes, nReference);

            resultRows(end+1,:) = {string(baselineName), targetMet, B, nB, NaN, success, it, gr, pr, ...
                n_deleted, nRecovered, nReference, recall, jaccard}; %#ok<AGROW>
        end
    end
end

% ======================= random ranking =======================
for ti = 1:nTargets
    targetMet = char(targets(ti));
    subHgp = Thgp(Thgp.Metabolite == targets(ti), :);
    allGenes = cellstr(subHgp.Gene);

    referenceGenes = cellstr(subHgp.Gene(subHgp.True_Label == 0));
    nReference = numel(referenceGenes);

    for shuffleIdx = 1:N_RANDOM_SHUFFLES
        % Deterministic seed per (target, shuffle index).
        seedStr = sprintf('%s|%d', targetMet, shuffleIdx);
        seedVal = mod(sum(double(seedStr)) * 2654435761, 2^31 - 1);
        rng(seedVal, 'twister');
        shuffledGenes = allGenes(randperm(N_GENES));

        for bi = 1:numel(BUDGETS)
            B = BUDGETS(bi);
            nB = ceil(B/100 * N_GENES);
            allowedGenes = shuffledGenes(1:nB);

            fprintf('[Random shuffle %d/%d, target %d/%d] target=%s B=%d%% (n=%d)\n', ...
                shuffleIdx, N_RANDOM_SHUFFLES, ti, nTargets, targetMet, B, nB);

            [gvalue, gr, pr, it, success, n_deleted] = ...
                runGdel(cfg.solver, model, targetMet, MAXLOOP, PRLB, GRLB, allowedGenes);

            [nRecovered, recall, jaccard] = scoreAgainstReference(gvalue, referenceGenes, nReference);

            resultRows(end+1,:) = {"Random", targetMet, B, nB, shuffleIdx, success, it, gr, pr, ...
                n_deleted, nRecovered, nReference, recall, jaccard}; %#ok<AGROW>
        end
    end
end

resultT = cell2table(resultRows, 'VariableNames', ...
    {'ranking_source','target','budget_pct','n_genes_allowed','shuffle_idx','success','it','gr','pr', ...
     'n_deleted','n_recovered','n_reference','recall','jaccard'});
writetable(resultT, fullfile(cfg.outDir, 'search_cost_results_baselines.csv'));
fprintf('Wrote search_cost_results_baselines.csv (%d rows) to %s\n', height(resultT), cfg.outDir);

end

function varargout = runGdel(solver, model, targetMet, maxLoop, PRLB, GRLB, allowedGenes)
% Dispatch to the CPLEX or the Optimization Toolbox implementation (same signature).
if strcmp(solver, 'cplex')
    [varargout{1:nargout}] = gDel_minRN_budget(model, targetMet, maxLoop, PRLB, GRLB, allowedGenes);
else
    [varargout{1:nargout}] = gDel_minRN_opt(model, targetMet, maxLoop, PRLB, GRLB, allowedGenes);
end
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
