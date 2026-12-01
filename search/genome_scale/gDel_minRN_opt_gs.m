function [gvalue gr pr it success n_deleted] = gDel_minRN_opt_gs(model,targetMet,maxLoop,PRLB,GRLB,allowedGenes,jobTag,maxTimeSec)
% gDel_minRN_opt_gs  budget-capable gDel_minRN that uses MATLAB's Optimization Toolbox instead of CPLEX.
%
% Same search as gDel_minRN.m (solve a MILP for a candidate deletion strategy, verify it by
% LP, add a no-good cut on failure, repeat), but with intlinprog/linprog in place of
% cplexmilp/cplexlp, so only MATLAB + Optimization Toolbox + COBRA Toolbox are needed. Genes
% not listed in allowedGenes are fixed to "remain" before the search loop, as in
% gDel_minRN_budget.m. Pass allowedGenes = {} to disable the restriction.
%
% Solver-substitution caveats:
%  - Recent intlinprog releases have no IntegerTolerance option, so integer feasibility
%    cannot be tightened to CPLEX's integrality tolerance of 1e-12. RelativeGapTolerance
%    is tightened to 1e-9 as the closest available setting.
%  - On numerically marginal instances intlinprog may therefore return a different
%    feasible/infeasible verdict than CPLEX. exitflag > 0 (1 = optimal, 2 = feasible but not
%    proven optimal) is treated as "solver succeeded", exitflag <= 0 as "no solution",
%    mirroring the stat > 0 / stat <= 0 branching of the CPLEX code.
%  - If CPLEX is available, spot-check a few targets against gDel_minRN_budget.m.
%
% INPUTS/OUTPUTS: identical to gDel_minRN_budget.m.
% Additional inputs (genome-scale variant):
%   jobTag      label of the job (kept for logging; default 'job')
%   maxTimeSec  wall-clock cap in seconds for each intlinprog call (default 600); a call that
%               hits the cap returns its best feasible point if one exists.
%
% Derived from gDel_minRN.m (Jun. 21, 2022, Takeyuki TAMURA).
%

if nargin < 7 || isempty(jobTag)
    jobTag = 'job';
end
if nargin < 8 || isempty(maxTimeSec)
    maxTimeSec = 600;  % wall-clock cap (seconds) per intlinprog call
end

tic;
ori_model=model;
n=size(model.rxns,1);
for i=1:n
   if model.ub(i)>9999
       model.ub(i)=1000;
   end
   if model.lb(i)<-9999
       model.lb(i)=-1000;
   end
end

gvalue=[];
gr=-1;pr=-1;it=0;success=0;n_deleted=0;

lpOpts = optimoptions('linprog', 'Display', 'off');
milpOpts = optimoptions('intlinprog', 'Display', 'off', ...
    'RelativeGapTolerance', 1e-9, 'MaxTime', maxTimeSec);


[ori_model,targetRID,extype] = modelSetting(ori_model,targetMet);
[model,targetRID,extype] = modelSetting(model,targetMet);

m=size(model.mets,1);
n=size(model.rxns,1);
g=size(model.genes,1);
vg=zeros(g,1);
gid=find(model.c);
pid=targetRID;
model2=model;
model2.c(gid)=0;
model2.c(targetRID)=1;

[optPre.x, optPre.f, optPre.exitflag, optPre.output] = ...
        linprog(-model2.c, [],[], model2.S, zeros(m,1),model2.lb, model2.ub, lpOpts);
if optPre.exitflag<=0
    display('no solution 1')
    time=toc;
    return;
elseif -optPre.f < PRLB
    display('TMPR < PRLB')
    time=toc;
    return;
end

model2=model;
model.lb(pid)=PRLB;
model.lb(gid)=GRLB;

[opt0.x, opt0.f, opt0.exitflag, opt0.output] = ...
    linprog(-model.c, [],[], model.S, zeros(m,1),model.lb, model.ub, lpOpts);
TMGR=-opt0.f;
big=TMGR;
[term,ng,nt,nr,nko,reactionKO,reactionKO2term] = readGeneRules(model);
 [f,intcon_local,A,b,Aeq,beq,lb,ub,xname] = geneReactionMILP(model,term,ng,nt,nr,nko,reactionKO);

 lp.Aeq=[model.S zeros(m,ng+nt+nko);
               zeros(size(Aeq,1),n) Aeq];
lp.beq=[zeros(m,1); zeros(size(Aeq,1),1)];
j=1;
for i=1:size(model.grRules,1)
    if isempty(model.grRules{i,:})==0
        ind(1,j)=i;
        j=j+1;
    end
end
z1=-diag(model.ub);
z2=diag(model.lb);
z3=eye(n);

lp.A=[zeros(size(A,1),n) A;
           z3(ind,:) zeros(size(ind,2),ng+nt) z1(ind,ind);
               -z3(ind,:) zeros(size(ind,2),ng+nt) z2(ind,ind)];
lp.b=[b; zeros(2*nko,1)];
lp.lb=[model.lb; lb];
lp.ub=[model.ub; ub];
lp.f=[-model.c; zeros(ng+nt,1); big*ones(nko,1)];

% binary/integer columns are the gene+term+ko block: global indices
% n+1 : n+ng+nt+nko (continuous flux variables 1:n stay continuous).
intcon = (n+1):(n+ng+nt+nko);

% ---- search-budget restriction (same semantics as gDel_minRN_budget.m) ----
if ~isempty(allowedGenes)
    allowedSet = containers.Map(allowedGenes, num2cell(true(size(allowedGenes))));
    for i=1:ng
        if ~isKey(allowedSet, model.genes{i})
            lp.lb(n+i) = 1;
            lp.ub(n+i) = 1;
        end
    end
end
% ---- end search-budget restriction ----

it =1;
while it<=maxLoop
    it
    gr=-1;pr=-1;
    [opt.x, opt.f, opt.exitflag, opt.output] = ...
        intlinprog(lp.f, intcon, lp.A, lp.b, lp.Aeq, lp.beq, lp.lb, lp.ub, milpOpts);

    if opt.exitflag>0
        for i=1:n
            vx(i,it)=opt.x(i);
            result{i,it+1}=opt.x(i);
            result{i,1}=model.rxns{i};
        end
        for i=1:ng
            vg(i,it)=opt.x(n+i);
            result{n+i,1}=xname{i};
            result{n+i,it+1}=vg(i,it);
            gvalue{i,1}=xname{i};
            gvalue{i,2}=vg(i,it)>0.1;
        end
        for i=1:nt
            vt(i,1)=opt.x(n+ng+i);
            result{n+ng+i,1}=xname{ng+i};
            result{n+ng+i,it+1}=opt.x(n+ng+i);
        end
        for i=1:nko
            vko(i,it)=opt.x(n+ng+nt+i);
            result{n+ng+nt+i,1}=xname{ng+nt+i};
            result{n+ng+nt+i,it+1}=opt.x(n+ng+nt+i);
        end
    else
        if it==1
            display('no solution 2')
            time=toc;
            return;
        end
        display('no more candidates')
        time=toc;
        return;
    end
    [grRules] = calculateGR(ori_model,gvalue);

    lb2=ori_model.lb;
    ub2=ori_model.ub;
    for i=1:nr
        if grRules{i,4}==0
            lb2(i)=0;
            ub2(i)=0;
        end
    end
    [opt2.x, opt2.f, opt2.exitflag, opt2.output] = ...
        linprog(-ori_model.c, [],[], model.S, zeros(m,1),lb2, ub2, lpOpts);
    grprList(it,:)=[opt2.x(gid) opt2.x(pid)];
    gr=opt2.x(gid); pr=opt2.x(pid);
    result2(:,it)=opt2.x;

    if (opt2.x(gid)>=GRLB) &&  (opt2.x(pid)>=PRLB)
        [opt2.x(gid) opt2.x(pid)]
        vg(:,it)
        success=1;
        time=toc;
        n_deleted = sum([gvalue{:,2}] == 0);
        return;
    end

    zeroList(:,it)=vko(:,it)<0.01;
    dA=[zeros(1,nr+ng+nt) -(zeroList(:,it))'];
    db=-1;
    lp.A=[lp.A; dA];
    lp.b=[lp.b; db];

    it=it+1;
end
vg=vg>0.1;
time=toc;
if ~isempty(gvalue)
    n_deleted = sum([gvalue{:,2}] == 0);
end
end
