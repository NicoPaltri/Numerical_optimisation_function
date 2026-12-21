% TEST_FINDIFF_HESS  Problem 83: exact vs centered FD Hessian, n=2.
% Keep assignment_function1.m and findiff_Hess.m in the project root.
% Save this script in the tests/ subfolder.

clear; clc;

% Add project root to the path (same convention as test_findiff_grad.m)
scriptDir = fileparts(mfilename('fullpath'));
if exist(fullfile(scriptDir, 'assignment_function1.m'), 'file') == 2
    projectRoot = scriptDir;
else
    projectRoot = fileparts(scriptDir);
end
addpath(projectRoot);

% Problem 83 and parameters
n = 2;
[~, gradf, Hessf, x0] = assignment_function1(n);
x = x0;
hvalues = [1e-12, 1e-8, 1e-4];  % Assignment 1.1

H_exact = full(Hessf(x));
errors = zeros(size(hvalues));

fprintf('--- Problem 83: Finite Differences (Hessian from exact gradient) ---\n');
fprintf('n = %d, x = [%s]\n', n, num2str(x.', ' %.4f'));
fprintf('Exact Hessian:\n');
disp(H_exact);
fprintf('%12s %22s %20s\n', 'h', '||H_FD-H||_F', 'Relative error');
fprintf('%s\n', repmat('-', 1, 60));

% Compare approximate Hessians against the exact Hessian
for j = 1:numel(hvalues)
    h = hvalues(j);
    H_fd = findiff_Hess(gradf, x, h);

    errors(j) = norm(H_fd - H_exact, 'fro');
    relerr = errors(j) / max(1, norm(H_exact, 'fro'));

    fprintf('%12.1e %22.10e %20.10e\n', h, errors(j), relerr);
end

%% Inspect the best Hessian among the tested step sizes
[~, jbest] = min(errors);
hbest = hvalues(jbest);
H_best = findiff_Hess(gradf, x, hbest);

fprintf('\nBest among tested h values: %.1e\n', hbest);
fprintf('Centered FD Hessian at this step:\n');
disp(H_best);
fprintf('Symmetry error: %.3e\n', norm(H_best-H_best', 'fro'));

% Error plot
figure('Name', 'Problem 83 - FD Hessian error');
loglog(hvalues, errors, '-o', 'LineWidth', 1.5);
grid on;
xlabel('Finite-difference step h');
ylabel('||H_{FD}(x) - H_{exact}(x)||_F');
title('Problem 83 (n = 2): Hessian approximation from exact gradient');
