function [gvalue gr pr it success n_deleted] = gDel_minRN_budget(model,targetMet,maxLoop,PRLB,GRLB,allowedGenes)
% gDel_minRN_budget  gDel_minRN with a restricted deletion-candidate pool (CPLEX version).
%
% Only the genes listed in allowedGenes may be deleted; every other gene is fixed to
% "remain" in the MILP before the search loop starts. Passing allowedGenes = {} (or a cell
% array containing ALL of model.genes) reproduces the unrestricted gDel_minRN search.
%
% This file is a derivative of gDel_minRN.m (Takeyuki TAMURA, Jun. 21, 2022): the only change
% is the restriction block inserted right after lp.lb/lp.ub are built. It needs the gDel-minRN
% code on the MATLAB path (modelSetting.m, geneReactionMILP.m, calculateGR.m,
% readGeneRules.m) and the CPLEX MATLAB API (cplexlp, cplexmilp). For a solver that does not
% need CPLEX see gDel_minRN_opt.m.
%
% [gvalue gr pr it success n_deleted] = gDel_minRN_budget(model,targetMet,maxLoop,PRLB,GRLB,allowedGenes)
%
% INPUTS
%   model, targetMet, maxLoop, PRLB, GRLB   same as gDel_minRN.m
%   allowedGenes   cell array of gene IDs (entries of model.genes) that may be deleted.
%                  Pass {} to disable the restriction.
%
% OUTPUTS
%   gvalue, gr, pr, it, success   same as gDel_minRN.m
%   n_deleted   number of genes with gvalue{:,2} == 0 (size of the deletion strategy found);
%               0 if no strategy was found.
%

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
options=cplexoptimset('cplex');
options.mip.tolerances.integrality=10^(-12);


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

[optPre.x, optPre.f, optPre.stat, optPre.output] = ...
        cplexlp(-model2.c, [],[], model2.S, zeros(m,1),model2.lb, model2.ub);
if optPre.stat<=0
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

[opt0.x, opt0.f, opt0.stat, opt0.output] = ...
    cplexlp(-model.c, [],[], model.S, zeros(m,1),model.lb, model.ub);
TMGR=-opt0.f;
big=TMGR;
[term,ng,nt,nr,nko,reactionKO,reactionKO2term] = readGeneRules(model);
 [f,intcon,A,b,Aeq,beq,lb,ub,xname] = geneReactionMILP(model,term,ng,nt,nr,nko,reactionKO);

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
for i=1:n
    s1=repelem('C',n);
    s2=repelem('B',ng+nt+nko);
    lp.ctype=sprintf('%s%s',s1,s2);
end

% ---- search-budget restriction (added relative to gDel_minRN.m) ----
% Gene i's deletion variable occupies global index n+i in lp.lb/lp.ub
% (xname{1:ng} == model.genes, as built by geneReactionMILP.m, and
% lp.lb/lp.ub are [model.lb/ub (n entries); gene+term+ko vars]).
% Fixing lp.lb(n+i)=lp.ub(n+i)=1 forces gene i to remain (not deletable).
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

A2=lp.A;
b2=lp.b;

it =1;
while it<=maxLoop
    it
    gr=-1;pr=-1;
    [opt.x, opt.f, opt.stat, opt.output] = ...
        cplexmilp(lp.f, lp.A, lp.b, lp.Aeq, lp.beq,[],[],[],lp.lb, lp.ub,lp.ctype,[],options);

    if opt.stat>0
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
        system('rm -f clone*.log');
        if it==1
            display('no solution 2')
            time=toc;
            return;
        end
        display('no more candidates')
        system('rm -f clone*.log');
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
    [opt2.x, opt2.f, opt2.stat, opt2.output] = ...
        cplexlp(-ori_model.c, [],[], model.S, zeros(m,1),lb2, ub2);
    grprList(it,:)=[opt2.x(gid) opt2.x(pid)];
    gr=opt2.x(gid); pr=opt2.x(pid);
    result2(:,it)=opt2.x;

    if (opt2.x(gid)>=GRLB) &&  (opt2.x(pid)>=PRLB)
        [opt2.x(gid) opt2.x(pid)]
        vg(:,it)
        success=1;
        time=toc;
        n_deleted = sum([gvalue{:,2}] == 0);
        system('rm -f clone*.log');
        return;
    end

    zeroList(:,it)=vko(:,it)<0.01;
    dA=[zeros(1,nr+ng+nt) -(zeroList(:,it))'];
    db=-1;
    lp.A=[lp.A; dA];
    lp.b=[lp.b; db];

    it=it+1;
    system('rm -f clone*.log');
end
vg=vg>0.1;
time=toc;
if ~isempty(gvalue)
    n_deleted = sum([gvalue{:,2}] == 0);
end
end
