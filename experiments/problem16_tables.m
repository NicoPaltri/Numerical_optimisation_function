function problem16_tables(out)
% Export the report columns. Detailed diagnostics remain in the run logs.
read = @(name) readtable(fullfile(out,name),'TextType','string');
A = read('problem16_fd_attempts.csv');
R = read('problem16_random_details.csv');
C = read('problem16_table2.csv');
E = A(A.kind=="E",:);
D = A(A.kind~="E" & (isnan(A.hg) | A.hg==1e-4) & ...
    (isnan(A.hh) | A.hh==1e-4),:);
assert(height(E)==6 && height(C)==6 && height(D)==12 && height(R)==18);
assert(all(D.exitflag==1 & D.exactGradnorm<=D.tolgrad));
assert(isequaln(E(:,C.Properties.VariableNames),C));
for k = 1:height(R)
    r = R(k,:);
    match = A.n==r.n & A.method==r.method & A.kind==r.kind & ...
        ismember(A.runID,r.runID) & (A.hg==r.hg | (isnan(A.hg)&isnan(r.hg))) & ...
        (A.hh==r.hh | (isnan(A.hh)&isnan(r.hh)));
    assert(nnz(match)==1 && isequaln(A(match,1:17),r(:,1:17)));
end
write_results(E,1,out);
write_results(D,3,out);
write_results(R,4,out);
end

function write_results(T,id,out)
% Match the PDF ordering within each dimension, including the FR A row.
[~,T.caseIndex] = ismember(T.kind,["E","A","B"]);
T.methodIndex = double(T.method=="Fletcher-Reeves");
T = sortrows(T,{'n','caseIndex','methodIndex'});
rate = string(compose('%.6g',T.order));
rate(isnan(T.order)) = "N/A";
P = table(T.method,T.n,T.gradnorm,T.iterations,T.kmax,T.result,rate,T.seconds, ...
    'VariableNames',{'method','n','grad.norm','iters','max.iters', ...
    'result (brief.desc.)','rate of conv. (exp.)','time'});
if id~=1
    grad = replace(T.gradLabel,"exact","true");
    hess = replace(T.hessLabel,"exact","true");
    hg = string(compose('%.0e',T.hg)); hg(isnan(T.hg)) = "-";
    hh = string(compose('%.0e',T.hh)); hh(isnan(T.hh)) = "-";
    hh(hess=="N/A") = "N/A";
    P = addvars(P,grad,hg,hess,hh,'After','n', ...
        'NewVariableNames',{'∇f','h∇','Hf','hH'});
end
writetable(P,fullfile(out,sprintf('problem16_table%d.csv',id)));
end
