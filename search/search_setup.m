function cfg = search_setup(cbm, runName, solver)
% search_setup  Resolve paths and prepare the MATLAB path for the search-cost scripts.
%
%   cfg = search_setup(cbm, runName, solver)
%
% Inputs
%   cbm      GEM name, for example 'e_coli_core' or 'iMM904'.
%   runName  run directory name under runs/<cbm>/ (default 'leaveout').
%   solver   'intlinprog' (default; MATLAB Optimization Toolbox) or 'cplex' (CPLEX MATLAB API).
%
% Environment variables
%   GDEL_MINRN_DIR        folder with the gDel-minRN code (modelSetting.m, geneReactionMILP.m,
%                         calculateGR.m, readGeneRules.m and <cbm>.mat). Required.
%   HGPRGDEL_RUNS_ROOT    runs root (default: <repository>/runs).
%   COBRA_TOOLBOX_DIR     COBRA Toolbox folder. If set, it is initialised here; if unset,
%                         initCobraToolbox must already be on the MATLAB path.
%
% Output fields of cfg
%   gdelDir     gDel-minRN folder
%   searchDir   folder of the search scripts (this folder)
%   runDir      <runs root>/<cbm>/<runName>
%   predFile    <runDir>/scores/all_metabolites_predictions.csv
%   outDir      <runDir>/assessment/search_cost (created if missing)
%   solver      'intlinprog' or 'cplex'

if nargin < 1 || isempty(cbm),     cbm = 'e_coli_core'; end
if nargin < 2 || isempty(runName), runName = 'leaveout'; end
if nargin < 3 || isempty(solver),  solver = 'intlinprog'; end
cbm = char(cbm); runName = char(runName); solver = char(solver);

cfg.searchDir = fileparts(mfilename('fullpath'));
cfg.solver = solver;

% ---- gDel-minRN code ----
cfg.gdelDir = getenv('GDEL_MINRN_DIR');
if isempty(cfg.gdelDir) || ~isfolder(cfg.gdelDir)
    error(['GDEL_MINRN_DIR is not set or is not a folder (%s).\n' ...
           'Point it at the gDel-minRN code directory (modelSetting.m, geneReactionMILP.m, ' ...
           'calculateGR.m, readGeneRules.m, %s.mat).'], cfg.gdelDir, cbm);
end

% ---- solver ----
switch solver
    case 'intlinprog'
        if isempty(ver('optim'))
            error('MATLAB Optimization Toolbox (intlinprog/linprog) not found.');
        end
    case 'cplex'
        if isempty(which('cplexlp')) || isempty(which('cplexmilp'))
            error('CPLEX MATLAB API (cplexlp/cplexmilp) is not on the MATLAB path.');
        end
    otherwise
        error('Unknown solver "%s" (use "intlinprog" or "cplex").', solver);
end

% ---- COBRA Toolbox ----
cobraDir = getenv('COBRA_TOOLBOX_DIR');
if ~isempty(cobraDir)
    if ~isfolder(cobraDir)
        error('COBRA_TOOLBOX_DIR is not a folder: %s', cobraDir);
    end
    here = pwd;
    cd(cobraDir);
    initCobraToolbox(false);
    cd(here);
elseif isempty(which('initCobraToolbox'))
    error('COBRA Toolbox not found. Set COBRA_TOOLBOX_DIR or add it to the MATLAB path.');
elseif isempty(which('findMetIDs'))
    initCobraToolbox(false);
end

% Add AFTER initCobraToolbox: COBRA ships its own, incompatible readGeneRules.m (under
% src/design/TrimGdel/) and addpath() prepends, so the last call wins. The gDel-minRN copy
% and the scripts in this folder must shadow COBRA's same-named functions.
addpath(cfg.gdelDir);
addpath(cfg.searchDir);
addpath(fullfile(cfg.searchDir, 'genome_scale'));
fprintf('readGeneRules resolves to: %s\n', which('readGeneRules'));

% ---- run directory ----
runsRoot = getenv('HGPRGDEL_RUNS_ROOT');
if isempty(runsRoot)
    runsRoot = fullfile(fileparts(cfg.searchDir), 'runs');
end
cfg.runDir = fullfile(runsRoot, cbm, runName);
cfg.predFile = fullfile(cfg.runDir, 'scores', 'all_metabolites_predictions.csv');
if ~isfile(cfg.predFile)
    error(['Missing leave-out scores: %s\n' ...
           'Run `python -m evaluation.score_leaveout --CBM %s --run-name %s` first.'], ...
           cfg.predFile, cbm, runName);
end
cfg.outDir = fullfile(cfg.runDir, 'assessment', 'search_cost');
if ~isfolder(cfg.outDir), mkdir(cfg.outDir); end
end
