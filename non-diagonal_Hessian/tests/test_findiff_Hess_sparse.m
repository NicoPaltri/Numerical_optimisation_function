% TEST_FINDIFF_HESS_SPARSE  Problem 83: exact vs sparse centered FD Hessian.
% Place findiff_Hess_sparse.m and assignment_function1.m in the project
% root, and this script in the tests/ subfolder.

clear; clc;

% Path: project root is the parent of tests/
scriptDir = fileparts(mfilename('fullpath'));
projectRoot = fileparts(scriptDir);
addpath(projectRoot);

% CHANGE ONLY THIS VALUE to test all assignment dimensions:
dim = 100000;  

% Assignment 1.1: specified values of the finite-difference step.
hvalues = [1e-12, 1e-8, 1e-4];

% Problem 83: objective and EXACT derivatives
[~, gradf, Hessf, x0] = assignment_function1(dim);
x = x0;
H_exact = Hessf(x);  % Already sparse: do NOT call full() for large dim.

fprintf('\n--- Problem 83: sparse Hessian from exact gradient ---\n');
fprintf('dim = %d, nnz(H_exact) = %d\n', dim, nnz(H_exact));
fprintf('%12s %20s %20s %12s %12s %12s\n', ...
        'h', '||H_FD-H||_F', 'Relative error', 'nnz(H_FD)', ...
        'grad evals', 'time(s)');
fprintf('%s\n', repmat('-', 1, 100));

absErrors = zeros(size(hvalues));
for j = 1:numel(hvalues)
    h = hvalues(j);
    tic;
    [H_fd, nGradEval] = findiff_Hess_sparse(gradf, x, h, dim);
    elapsed = toc;

    absErrors(j) = norm(H_fd - H_exact, 'fro');
    relError = absErrors(j) / max(1, norm(H_exact, 'fro'));

    fprintf('%12.1e %20.10e %20.10e %12d %12d %12.6f\n', ...
            h, absErrors(j), relError, nnz(H_fd), nGradEval, elapsed);
end

% Inspect the best finite-difference step among those requested
[~, jbest] = min(absErrors);
hbest = hvalues(jbest);
H_best = findiff_Hess_sparse(gradf, x, hbest, dim);
fprintf('\nBest tested h: %.1e\n', hbest);
fprintf('Symmetry error: %.3e\n', norm(H_best - H_best', 'fro'));
fprintf('Is H_best sparse? %d\n', issparse(H_best));

if dim <= 10
    fprintf('\nExact Hessian:\n');
    disp(full(H_exact));
    fprintf('Sparse FD Hessian at best h:\n');
    disp(full(H_best));

    % Compare with the previously implemented dense centered FD function,
    % when that function is present in the project root.
    if exist('findiff_Hess', 'file') == 2
        H_dense_fd = findiff_Hess(gradf, x, hbest);
        fprintf('Difference from earlier dense FD Hessian: %.3e\n', ...
                norm(H_best - H_dense_fd, 'fro'));
    end
end

% Error plot (optional for all three dimensions)
figure('Name', sprintf('Problem 83 - sparse FD Hessian, n=%d',dim));
loglog(hvalues, absErrors, '-o', 'LineWidth', 1.5);
grid on;
xlabel('Finite-difference step h');
ylabel('||H_{FD}(x) - H_{exact}(x)||_F');
title(sprintf('Problem 83 (n = %d): sparse centered FD Hessian', dim));
