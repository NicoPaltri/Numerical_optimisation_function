function problem16_random(out)
% Assignment 1.1.5. Reconstruct only the missing vectors from accepted steps.
cache = fullfile(out,'problem16_random_checkpoints');
if ~isfolder(cache), mkdir(cache); end
old = fullfile(out,'problem16_fd_checkpoints');
runs = readtable(fullfile(out,'problem16_fd_attempts.csv'),'TextType','string');
seed = 370609;
previous = rng;
restore = onCleanup(@() rng(previous));
rng(seed,'twister');
summary = table();
for n = [2 1000 100000]
    [f,g,~,xbar,d,change] = assignment_function2(n);
    exact = runs(runs.n==n & runs.kind=="E" & runs.exitflag==1,:);
    [~,best] = min(exact.gradnorm);
    source = exact.runID(best);
    ref = load(fullfile(old,source+".mat"));
    [xhat,~] = recover(ref,xbar,g,d);
    assert(norm(g(xhat))==ref.stats.gradnorm && f(xhat)==ref.stats.fval);
    assert(all(d(xhat)>0),'Selected stationary point has nonpositive curvature.');
    variance = norm(xbar-xhat)/3;
    xrand = xbar + sqrt(variance)*randn(n,1);
    save(fullfile(cache,"start_"+n+".mat"),'seed','source','xbar','xhat','variance','xrand');
    fprintf('n=%d, source=%s, variance=%.12g\n',n,source,variance);
    for kind = ["E","A","B"]
        for method = ["Modified Newton","Fletcher-Reeves"]
            isNewton = method=="Modified Newton";
            rows = runs(runs.n==n & runs.kind==kind & runs.method==method,:);
            row = rows(1,:); % Table 3 prioritizes h=1e-4 for each active stencil.
            assert(row.exitflag==1 && row.exactGradnorm<=row.tolgrad);
            assert((isnan(row.hg)||row.hg==1e-4) && (isnan(row.hh)||row.hh==1e-4));
            grad = g; diagonal = d;
            if kind=="B"
                if isNewton
                    [grad,~,diagonal] = problem16_fd(n,row.hg,row.hh,g,true);
                else
                    grad = problem16_fd(n,row.hg,row.hg,g,true);
                end
            elseif kind=="A" && isNewton
                [~,diagonal] = problem16_fd(n,row.hh,row.hh,g,true);
            end
            % The exact-gradient FR row has the same runID in E and A.
            file = fullfile(cache,row.runID+".mat");
            if isfile(file)
                saved = load(file);
                assert(isequal(saved.start,xrand) && isequaln(saved.config,row(:,1:11)));
                r = saved.r; seconds = saved.seconds;
            else
                fprintf('Random start: %s\n',row.runID);
                assert(row.alpha0==1);
                timer = tic;
                if isNewton
                    r = modified_newton_diag_bcktrck(xrand,f,grad,diagonal, ...
                        row.kmax,row.tolgrad,row.c1,row.rho,row.btmax,row.delta,n==2);
                else
                    oracle = [];
                    if row.armijo=="stable", oracle = change; end
                    r = fletcher_reeves_bcktrck(xrand,f,grad,row.kmax, ...
                        row.tolgrad,row.c1,row.rho,row.btmax,n==2,oracle);
                end
                seconds = toc(timer);
                start = xrand; config = row(:,1:11);
                tmp = fullfile(cache,'pending.mat');
                save(tmp,'r','seconds','start','config');
                movefile(tmp,file,'f');
            end
            if n==2
                original = load(fullfile(old,row.runID+".mat"));
                [last,suggested] = recover(original,xbar,grad,diagonal);
                assert(norm(grad(last))==original.stats.gradnorm);
                random = r.history.xseq;
                save(fullfile(cache,"paths_"+row.runID+".mat"),'suggested','random');
            end
            row.iterations = r.iterations;
            row.gradnorm = r.gradnorm;
            row.exactGradnorm = norm(g(r.x));
            row.exitflag = r.exitflag;
            row.result = r.terminationReason;
            row.fval = r.fval;
            row.seconds = seconds;
            [q,status] = experimental_order(r.history.stepnorm,norm(r.x,inf));
            if r.exitflag~=1, q = NaN; status = "solver did not converge"; end
            row.order = q; row.orderStatus = status;
            row.positiveCurvature = all(d(r.x)>0);
            summary = [summary; row];
            fprintf('%s %s: %d steps, flag %d, exact norm %.5g\n', ...
                method,kind,r.iterations,r.exitflag,row.exactGradnorm);
        end
    end
end
writetable(summary,fullfile(out,'problem16_random_details.csv'));
end

function [x,path] = recover(data,x,grad,diagonal)
% No line searches: replay the recorded Newton shifts or FR coefficients.
s = data.history;
path = [];
if numel(x)==2, path = x; end
for k = 1:numel(s.alpha)
    gx = grad(x);
    if isfield(s,'tau')
        b = diagonal(x);
        if s.tau(k)>0, b = (b-min(b))+data.config.delta; end
        p = -gx./b;
    elseif k==1 || s.restart(k)
        p = -gx;
    else
        p = -gx+s.beta(k)*p;
    end
    x = x+s.alpha(k)*p;
    if numel(x)==2, path(:,k+1) = x; end
end
end
