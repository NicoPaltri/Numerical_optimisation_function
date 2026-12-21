% TEST_FDGRAD_FDHESS_PROBLEM83
% Problem 83: both gradient and Hessian are approximated by finite differences.
% The same h is used in the centered FD gradient and in the centered FD
% Hessian of that approximate gradient.

clear; clc;

% Select experiment
dim = 100000;                     % Choose 2, 1000, or 100000
hvalues = [1e-4]; %1e-12, 1e-8, 1e-4
startPoint = 'perturbed';    % 'suggested' or 'perturbed'

% Optimization parameters (same baseline as previous experiments)
kmax = 300;
tolgrad = 1e-10;
c1 = 1e-4;
rho = 0.5;
btmax = 30;
delta = 1e-10;
beta = 1e-10;
fterms = @(k,g) min(0.5, sqrt(norm(g)));
cgmaxit = min(dim,100);
precond = 'ichol';

% Check required files and obtain objective / suggested initial point
required = {'assignment_function1','findiff_grad_problem83', ...
    'findiff_Hess_sparse','modified_newton_bcktrck', ...
    'truncated_newton_bcktrck','find_Bk','truncated_cg'};
for i = 1:numel(required)
    if exist(required{i},'file') ~= 2
        error('Missing required MATLAB file: %s.m',required{i});
    end
end

[f,gradExact,~,x0] = assignment_function1(dim);
switch lower(startPoint)
    case 'suggested'
        xstart = x0;
    case 'perturbed'
        pointName = sprintf('problem83_perturbed_n%d.mat',dim);
        here = fileparts(mfilename('fullpath'));
        candidates = {fullfile(pwd,pointName), ...
            fullfile(pwd,'tests',pointName), ...
            fullfile(here,pointName), ...
            fullfile(here,'tests',pointName), ...
            fullfile(fileparts(here),'tests',pointName)};
        pointFile = '';
        for ip = 1:numel(candidates)
            if exist(candidates{ip},'file') == 2
                pointFile = candidates{ip};
                break;
            end
        end
        if isempty(pointFile)
            error('Cannot find %s. Keep the saved perturbed point file available.',pointName);
        end
        loaded = load(pointFile,'xtilde');
        if ~isfield(loaded,'xtilde') || numel(loaded.xtilde) ~= dim
            error('%s does not contain a valid xtilde of length %d.',pointFile,dim);
        end
        xstart = loaded.xtilde(:);
    otherwise
        error('startPoint must be ''suggested'' or ''perturbed''.');
end

fprintf('\nProblem 83: FD gradient + FD Hessian, n=%d\n',dim);
fprintf('Start: %s; f(x0)=%.12e; tolgrad=%.1e\n', ...
    startPoint,f(xstart),tolgrad);
fprintf('Same h used for both FD approximations.\n\n');
fprintf('%-10s %-10s %6s %5s %13s %13s %13s %9s %5s %7s %7s\n', ...
    'h','Method','iters','conv','final f','||gFD||','||gExact||', ...
    'time(s)','BT','CG it.','negCurv');
fprintf('%s\n',repmat('-',1,112));

results = struct('h',{},'method',{},'iterations',{},'convergedFD',{}, ...
    'finalf',{},'gradnormFD',{},'gradnormExact',{},'seconds',{}, ...
    'BT',{},'cgIterations',{},'nonposCurvature',{},'status',{});

outfile = sprintf('problem83_fdgrad_fdhess_%s_n%d.mat', ...
    lower(startPoint),dim);
save(outfile,'results','dim','hvalues','startPoint','kmax','tolgrad', ...
    'delta','beta','cgmaxit');

for ih = 1:numel(hvalues)
    h = hvalues(ih);
    gradFD = @(x) findiff_grad_problem83(x,h);
    Hfd = @(x) findiff_Hess_sparse(gradFD,x,h,dim);

    for imethod = 1:2
        if imethod == 1
            methodName = 'MNM';
        else
            methodName = 'TNM+ichol';
        end
        k = 0; fk = NaN; gradnormFD = NaN; gradnormExact = NaN;
        elapsed = NaN; btTotal = 0; cgTotal = 0; negCurv = 0;
        status = 'ERROR';

        fprintf('\nStarting %s, h=%.1e ...\n',methodName,h);
        drawnow;
        timer = tic;
        try
            if imethod == 1
                [xk,fk,~,k,~,btseq] = modified_newton_bcktrck( ...
                    xstart,f,gradFD,Hfd,kmax,tolgrad,c1,rho,btmax,delta,beta);
                btTotal = sum(btseq);
            else
                [xk,fk,~,k,~,btseq,cgseq,cgflagseq] = ...
                    truncated_newton_bcktrck(xstart,f,gradFD,Hfd, ...
                    kmax,tolgrad,c1,rho,btmax,fterms,cgmaxit,precond);
                btTotal = sum(btseq);
                cgTotal = sum(cgseq);
                negCurv = sum(cgflagseq == 1);
            end
            elapsed = toc(timer);
            gradnormFD = norm(gradFD(xk));
            gradnormExact = norm(gradExact(xk));
            if isfinite(gradnormFD) && gradnormFD < tolgrad
                status = 'CONV-FD';
            elseif k >= kmax
                status = 'MAXITER';
            else
                status = 'STOP';
            end
        catch ME
            elapsed = toc(timer);
            warning('%s, h=%.1e failed: %s',methodName,h,ME.message);
        end

        row.h = h;
        row.method = methodName;
        row.iterations = k;
        row.convergedFD = strcmp(status,'CONV-FD');
        row.finalf = fk;
        row.gradnormFD = gradnormFD;
        row.gradnormExact = gradnormExact;
        row.seconds = elapsed;
        row.BT = btTotal;
        row.cgIterations = cgTotal;
        row.nonposCurvature = negCurv;
        row.status = status;
        results(end+1) = row; %#ok<SAGROW>

        % Checkpoint after every method so completed runs survive a later
        % timeout, interruption, or very long experiment.
        save(outfile,'results','dim','hvalues','startPoint','kmax','tolgrad', ...
            'delta','beta','cgmaxit');

        fprintf('%-10.1e %-10s %6d %5d %13.6e %13.6e %13.6e %9.3f %5d %7d %7d', ...
            h,methodName,k,row.convergedFD,fk,gradnormFD,gradnormExact, ...
            elapsed,btTotal,cgTotal,negCurv);
        if ~row.convergedFD, fprintf('  [%s]',status); end
        fprintf('\n');
    end
end
fprintf('\nResults saved in: %s\n',outfile);
