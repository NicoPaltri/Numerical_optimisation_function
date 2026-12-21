% TEST_EXACTGRAD_FDHESS
% Assignment 1.1 - Problem 83
% Compare Modified Newton (MNM) and Truncated Newton + ichol (TNM):
%   A) exact gradient + exact Hessian (reference)
%   B) exact gradient + sparse centered-FD Hessian, for each h.
%
% Put this script in tests/. The algorithms, assignment_function1.m,
% find_Bk.m, and findiff_Hess_sparse.m must be in the project root.
% No optimizer function is changed by this experiment.

clear; clc;

% Paths
scriptDir = fileparts(mfilename('fullpath'));
if exist(fullfile(scriptDir, 'assignment_function1.m'), 'file') == 2
    projectRoot = scriptDir;
elseif exist(fullfile(fileparts(scriptDir), 'assignment_function1.m'), 'file') == 2
    projectRoot = fileparts(scriptDir);
else
    error(['Cannot locate assignment_function1.m. Place this script ', ...
           'in the project root or its tests/ subfolder.']);
end
addpath(projectRoot, '-begin');

% EXPERIMENT SETTINGS - change these values
% Run one dimension at a time (in particular for n = 100000).
dim = 100000;                     % Choose 2, 1000, or 100000
hvalues = [1e-4]; %1e-12, 1e-8, 1e-4
startPoint = 'perturbed';    % 'suggested' or 'perturbed'
plotHistory = (dim <= 1000); % Avoid extra history processing for n=100000
saveResults = true;

% Same external parameters used for the exact-derivative baseline.
kmax = 300;
tolgrad = 1e-10;
c1 = 1e-4;
rho = 0.5;
btmax = 30;

% Modified Newton: sparse-Cholesky implementation.
delta = 1e-10;
beta = 1e-10;

% Truncated Newton: truncated CG with incomplete Cholesky.
fterms = @(k, g) min(0.5, sqrt(norm(g)));
cgmaxit = min(dim, 100);
precond = 'ichol';

% Check dependencies and distinguish the MNM implementations
needed = {'assignment_function1', 'findiff_Hess_sparse', ...
          'find_Bk', 'modified_newton_bcktrck', ...
          'truncated_newton_bcktrck', 'truncated_cg'};
for j = 1:numel(needed)
    if exist(needed{j}, 'file') ~= 2
        error('Missing function: %s.m (expected in the project root).', needed{j});
    end
end

% Our current MNM takes 11 inputs (..., delta, beta) and uses sparse
% Cholesky. An older project version takes 12 (..., delta, pcgtol, pcgmaxit).
if nargin('modified_newton_bcktrck') ~= 11
    error(['The modified_newton_bcktrck.m found on the MATLAB path is ', ...
           'not the current 11-input sparse-Cholesky version. ', ...
           'Check with: which modified_newton_bcktrck -all']);
end

% Function 1: original objective and exact derivatives
[f, gradf, Hessf, xbar] = assignment_function1(dim);

switch lower(startPoint)
    case 'suggested'
        xstart = xbar;
    case 'perturbed'
        % Created by tests/test_perturbed_comparison.m (exact derivatives).
        pointFile = fullfile(scriptDir, ...
            sprintf('problem83_perturbed_n%d.mat', dim));
        if exist(pointFile, 'file') ~= 2
            error(['Missing %s. First run the exact-derivative ', ...
                   'perturbed-start comparison for this n.'], pointFile);
        end
        loaded = load(pointFile, 'xtilde');
        xstart = loaded.xtilde(:);
        if numel(xstart) ~= dim
            error('The saved perturbed point has the wrong dimension.');
        end
    otherwise
        error('startPoint must be ''suggested'' or ''perturbed''.');
end

fprintf('\n==============================================================\n');
fprintf('PROBLEM 83 - EXACT GRADIENT + FD HESSIAN - n = %d\n', dim);
fprintf('==============================================================\n');
fprintf('Start: %s | f(xstart) = %.12e\n', startPoint, f(xstart));
fprintf('tolgrad = %.1e | kmax = %d | cgmaxit = %d\n', ...
        tolgrad, kmax, cgmaxit);
fprintf('Hessian FD: centered differences of the EXACT gradient, sparse\n');

% Each row is one method/run; the first two rows are exact references.
results = struct('method', {}, 'h', {}, 'caseName', {}, ...
                 'iterations', {}, 'converged', {}, 'finalf', {}, ...
                 'gradnorm', {}, 'seconds', {}, 'BT', {}, ...
                 'tauSteps', {}, 'cgIterations', {}, ...
                 'nonposCurvature', {}, 'icholSteps', {}, ...
                 'status', {});
histories = {};
historyLabels = {};

fprintf('\n%-10s %-10s %6s %5s %13s %13s %10s %5s %7s %7s %7s\n', ...
    'Hessian', 'Method', 'iters', 'conv', 'final f', ...
    '||grad f||', 'time(s)', 'BT', 'tau>0', 'CG it.', 'negCurv');
fprintf('%s\n', repmat('-', 1, 108));

% Exact reference first, then FD Hessians
for ih = 0:numel(hvalues)
    if ih == 0
        h = NaN;
        caseName = 'exact';
        Hused = Hessf;
    else
        h = hvalues(ih);
        caseName = sprintf('%.0e', h);
        % MATLAB takes the first output: sparse approximate Hessian.
        % The exact Hessian is NEVER used inside these FD runs.
        Hused = @(x) findiff_Hess_sparse(gradf, x, h, dim);
    end

    for imethod = 1:2
        if imethod == 1
            methodName = 'MNM';
        else
            methodName = 'TNM+ichol';
        end

        % Defaults for a run that fails with a MATLAB error.
        k = 0; fk = NaN; gradnorm = NaN;
        elapsed = NaN; btTotal = 0; tauSteps = 0;
        cgTotal = 0; nonposCurvature = 0; icholSteps = 0;
        status = 'ERROR';
        xseq = [];

        timer = tic;
        try
            if imethod == 1
                [xk, fk, ~, k, xseq, btseq, tauseq] = ...
                    modified_newton_bcktrck(xstart, f, gradf, Hused, ...
                    kmax, tolgrad, c1, rho, btmax, delta, beta);

                btTotal = sum(btseq);
                tauSteps = nnz(tauseq);
            else
                [xk, fk, ~, k, xseq, btseq, cgiterseq, ...
                 cgflagseq, precusedseq] = ...
                    truncated_newton_bcktrck(xstart, f, gradf, Hused, ...
                    kmax, tolgrad, c1, rho, btmax, ...
                    fterms, cgmaxit, precond);

                btTotal = sum(btseq);
                cgTotal = sum(cgiterseq);
                nonposCurvature = sum(cgflagseq == 1);
                icholSteps = sum(precusedseq);
            end

            elapsed = toc(timer);
            % Important: always evaluate the TRUE/EXACT gradient for
            % comparison, even though the Hessian is approximated.
            gradnorm = norm(gradf(xk));
            if isfinite(gradnorm) && gradnorm < tolgrad
                status = 'CONV';
            elseif k >= kmax
                status = 'MAXITER';
            else
                status = 'STOP'; % E.g. Armijo, direction or inner-CG failure.
            end
        catch ME
            elapsed = toc(timer);
            warning('Run %s, h=%s failed: %s', methodName, caseName, ME.message);
        end

        row.method = methodName;
        row.h = h;
        row.caseName = caseName;
        row.iterations = k;
        row.converged = strcmp(status, 'CONV');
        row.finalf = fk;
        row.gradnorm = gradnorm;
        row.seconds = elapsed;
        row.BT = btTotal;
        row.tauSteps = tauSteps;
        row.cgIterations = cgTotal;
        row.nonposCurvature = nonposCurvature;
        row.icholSteps = icholSteps;
        row.status = status;
        results(end+1) = row; %#ok<SAGROW>

        fprintf('%-10s %-10s %6d %5d %13.6e %13.6e %10.4f %5d %7d %7d %7d', ...
            caseName, methodName, k, row.converged, fk, gradnorm, ...
            elapsed, btTotal, tauSteps, cgTotal, nonposCurvature);
        if ~strcmp(status, 'CONV')
            fprintf('  [%s]', status);
        end
        fprintf('\n');

        if plotHistory && ~isempty(xseq)
            history = zeros(1, size(xseq,2));
            for i = 1:size(xseq,2)
                history(i) = norm(gradf(xseq(:,i)));
            end
            histories{end+1} = history; %#ok<SAGROW>
            historyLabels{end+1} = sprintf('%s - %s', methodName, caseName); %#ok<SAGROW>
        end

        % Do not retain potentially very large n-by-(k+1) histories.
        clear xseq xk btseq tauseq cgiterseq cgflagseq precusedseq;
    end
end

fprintf('\nMeaning: CONV = exact gradient norm < %.1e; ', tolgrad);
fprintf('MAXITER = %d steps; STOP = terminated early; ERROR = MATLAB exception.\n', kmax);
fprintf('MNM: tau>0 = number of corrected-Hessian steps.\n');
fprintf('TNM: CG it. = total inner CG iterations; negCurv = curvature stops.\n');

% Gradient-convergence plot (optional)
if plotHistory && ~isempty(histories)
    figure('Name', sprintf('Problem 83 - FD Hessian comparison, n=%d',dim));
    hold on;
    for i = 1:numel(histories)
        ys = max(histories{i}, realmin);
        semilogy(0:(numel(ys)-1), ys, 'LineWidth', 1.2, ...
                 'DisplayName', historyLabels{i});
    end
    yline(tolgrad, '--k', 'Tolerance');
    xlabel('Outer iteration k');
    ylabel('||grad f(x_k)||_2 (exact gradient)');
    title(sprintf('Problem 83, n=%d: exact gradient + FD Hessian',dim));
    grid on;
    legend('Location', 'best');
end

% Save only compact diagnostics (not large xseq matrices)
if saveResults
    outfile = fullfile(scriptDir, ...
        sprintf('problem83_exactgrad_fdhess_%s_n%d.mat', ...
                lower(startPoint), dim));
    save(outfile, 'results', 'dim', 'hvalues', 'startPoint', ...
         'kmax', 'tolgrad', 'delta', 'beta', 'cgmaxit', ...
         'histories', 'historyLabels');
    fprintf('Results saved in: %s\n', outfile);
end
