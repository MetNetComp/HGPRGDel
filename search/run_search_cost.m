function run_search_cost(cbm, runName, solver, maxLoop)
% run_search_cost  Search-cost experiment: restrict the gDel-minRN candidate pool to the
% top-B% of the HGPRGDel deletion-priority ranking.
%
%   run_search_cost                       % e_coli_core, run 'leaveout', intlinprog
%   run_search_cost('iMM904', 'leaveout')
%   run_search_cost('e_coli_core', 'leaveout', 'cplex')
%
% For every target metabolite in the leave-out score table, the deletion-candidate genes are
% limited to the top-B% of the ranking (deletion priority = 1 - Prediction; B = 5, 10, 20,
% 30, 50, 100), gDel-minRN is run on that restricted pool, and the number of search
% iterations (cost) and the recovery of the MetNetComp reference set (recall, Jaccard) are
% recorded.
%
% Inputs
%   cbm      GEM name (default 'e_coli_core'); <cbm>.mat must exist in GDEL_MINRN_DIR.
%   runName  run name (default 'leaveout').
%   solver   'intlinprog' (default, no CPLEX needed; gDel_minRN_opt.m) or 'cplex'
%            (gDel_minRN_budget.m, needs the CPLEX MATLAB API).
%   maxLoop  maximum number of MILP/LP iterations per search (default 10).
%
% Environment variables (see search_setup.m)
%   GDEL_MINRN_DIR, HGPRGDEL_RUNS_ROOT, COBRA_TOOLBOX_DIR
%
% Input   <runs>/<cbm>/<runName>/scores/all_metabolites_predictions.csv
% Output  <runs>/<cbm>/<runName>/assessment/search_cost/
%           search_cost_sanity_check.csv   restriction-disabled vs. restriction-covering-all-genes
%           search_cost_results.csv        one row per (target, budget)
%
% The sanity check is an internal consistency check of the restriction logic: a run with
% allowedGenes = {} must agree exactly with a run that passes every gene as allowed.
% With solver 'intlinprog' it does not validate the solver substitution against CPLEX.
%
% Requires: MATLAB, COBRA Toolbox, the gDel-minRN code, and either the Optimization Toolbox
% or CPLEX.

if nargin < 1 || isempty(cbm),     cbm = 'e_coli_core'; end
if nargin < 2 || isempty(runName), runName = 'leaveout'; end
if nargin < 3 || isempty(solver),  solver = 'intlinprog'; end
if nargin < 4 || isempty(maxLoop), maxLoop = 10; end

cfg = search_setup(cbm, runName, solver);
S = load(fullfile(cfg.gdelDir, [char(cbm) '.mat']));
model = S.(char(cbm));

N_GENES = size(model.genes,1);
BUDGETS = [5 10 20 30 50 100];
MAXLOOP = maxLoop;  % if the B=100% truncation QC below fails, re-run ALL budgets with a larger value
PRLB = 0.001;
GRLB = 0.001;

T = readtable(cfg.predFile, 'TextType', 'string');

% ---- gene-ID match check (required before anything else runs) ----
predGenes = unique(T.Gene);
modelGenes = string(model.genes);
nMatched = sum(ismember(modelGenes, predGenes));
if nMatched ~= N_GENES
    error(['Gene-ID mismatch: only %d/%d model.genes found in the score table. ' ...
           'Check gene-ID prefix/case/suffix conventions.'], nMatched, N_GENES);
end
fprintf('Gene-ID match check passed: %d/%d\n', nMatched, N_GENES);

targets = unique(T.Metabolite);
nTargets = numel(targets);
fprintf('Found %d target metabolites.\n', nTargets);

outDir = cfg.outDir;
allGeneIDs = cellstr(modelGenes);

% ---- Part 1: internal consistency check ----
sanityRows = {};
for ti = 1:nTargets
    targetMet = char(targets(ti));
    fprintf('[sanity %d/%d] %s\n', ti, nTargets, targetMet);

    [gvalue_a, gr_a, pr_a, it_a, success_a] = ...
        runGdel(cfg.solver, model, targetMet, MAXLOOP, PRLB, GRLB, {});

    [gvalue_b, gr_b, pr_b, it_b, success_b] = ...
        runGdel(cfg.solver, model, targetMet, MAXLOOP, PRLB, GRLB, allGeneIDs);

    delSetA = deletedGeneSet(gvalue_a);
    delSetB = deletedGeneSet(gvalue_b);
    setsMatch = isequal(sort(delSetA), sort(delSetB));

    match = (success_a == success_b) && (it_a == it_b) && ...
            (abs(gr_a - gr_b) < 1e-9) && (abs(pr_a - pr_b) < 1e-9) && ...
            setsMatch;

    sanityRows(end+1,:) = {targetMet, success_a, success_b, ...
        it_a, it_b, gr_a, gr_b, pr_a, pr_b, setsMatch, match}; %#ok<AGROW>

    if ~match
        warning('Sanity check MISMATCH for target %s: investigate before trusting budget results.', targetMet);
    end
end
sanityT = cell2table(sanityRows, 'VariableNames', ...
    {'target','success_unrestricted','success_allgenes','it_unrestricted','it_allgenes', ...
     'gr_unrestricted','gr_allgenes','pr_unrestricted','pr_allgenes','deleted_sets_match','full_match'});
writetable(sanityT, fullfile(outDir, 'search_cost_sanity_check.csv'));
nFullMatch = sum(sanityT.full_match);
fprintf('Internal consistency check: %d/%d targets match (no restriction vs. all %d genes allowed).\n', ...
    nFullMatch, nTargets, N_GENES);
if nFullMatch < nTargets
    warning(['Consistency check failed for %d/%d targets. Do NOT trust the ' ...
             'budget-restricted results below until this is resolved.'], ...
            nTargets - nFullMatch, nTargets);
end

% ---- Part 2: budget sweep ----
resultRows = {};
for ti = 1:nTargets
    targetMet = char(targets(ti));
    sub = T(T.Metabolite == targets(ti), :);

    % deletion priority = 1 - Prediction; rank descending by priority == ascending by Prediction.
    [~, order] = sort(sub.Prediction, 'ascend');
    rankedGenes = cellstr(sub.Gene(order));

    referenceGenes = cellstr(sub.Gene(sub.True_Label == 0));
    nReference = numel(referenceGenes);

    for bi = 1:numel(BUDGETS)
        B = BUDGETS(bi);
        nB = ceil(B/100 * N_GENES);
        allowedGenes = rankedGenes(1:nB);

        fprintf('[budget %d/%d] target=%s B=%d%% (n=%d)\n', bi, numel(BUDGETS), targetMet, B, nB);

        [gvalue, gr, pr, it, success, n_deleted] = ...
            runGdel(cfg.solver, model, targetMet, MAXLOOP, PRLB, GRLB, allowedGenes);

        deletedGenes = deletedGeneSet(gvalue);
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

        resultRows(end+1,:) = {targetMet, B, nB, success, it, gr, pr, ...
            n_deleted, nRecovered, nReference, recall, jaccard}; %#ok<AGROW>
    end
end

resultT = cell2table(resultRows, 'VariableNames', ...
    {'target','budget_pct','n_genes_allowed','success','it','gr','pr', ...
     'n_deleted','n_recovered','n_reference','recall','jaccard'});
writetable(resultT, fullfile(outDir, 'search_cost_results.csv'));
fprintf('Wrote search_cost_results.csv (%d rows) and search_cost_sanity_check.csv to %s\n', ...
    height(resultT), outDir);

% ---- maxLoop truncation QC ----
b100 = resultT(resultT.budget_pct == 100, :);
truncated = (b100.success == 0) & (b100.it >= MAXLOOP);
fprintf('B=100%% truncation QC: %d/%d targets hit maxLoop=%d without success.\n', ...
    sum(truncated), height(b100), MAXLOOP);
if mean(truncated) > 0.1
    warning(['More than 10%% of B=100%% runs were truncated at maxLoop=%d. ' ...
             'Increase maxLoop and re-run ALL budgets with the same value before ' ...
             'interpreting the results as search cost.'], MAXLOOP);
end

end

function varargout = runGdel(solver, model, targetMet, maxLoop, PRLB, GRLB, allowedGenes)
% Dispatch to the CPLEX or the Optimization Toolbox implementation (same signature).
if strcmp(solver, 'cplex')
    [varargout{1:nargout}] = gDel_minRN_budget(model, targetMet, maxLoop, PRLB, GRLB, allowedGenes);
else
    [varargout{1:nargout}] = gDel_minRN_opt(model, targetMet, maxLoop, PRLB, GRLB, allowedGenes);
end
end

function s = deletedGeneSet(gvalue)
% Extract the set of deleted gene IDs (gvalue{:,2}==0) from a gDel_minRN-style gvalue cell
% array. Returns {} if gvalue is empty (no strategy found).
if isempty(gvalue)
    s = {};
    return;
end
isDeleted = ~[gvalue{:,2}];
s = gvalue(isDeleted, 1);
end
