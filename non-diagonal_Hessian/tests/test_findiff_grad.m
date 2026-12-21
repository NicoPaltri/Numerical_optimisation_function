% TEST_FINDIFF_GRAD  Problem 83: compare exact and FD gradients (n=2).
% Keep assignment_function1.m and findiff_grad.m in the project root.
% Save this script in the tests/ subfolder.

clear; clc;

% Add the project root to the MATLAB path
scriptDir = fileparts(mfilename('fullpath'));
if exist(fullfile(scriptDir, 'assignment_function1.m'), 'file') == 2
    projectRoot = scriptDir;
else
    projectRoot = fileparts(scriptDir);
end
addpath(projectRoot);

% Problem 83 and parameters
n = 2;
[f, gradf, ~, x0] = assignment_function1(n);
x = x0;  % Use the suggested initial point. Change x if desired.
hvalues = [1e-12, 1e-8, 1e-4];  % Assignment 1.1

g_exact = gradf(x);
err_fw = zeros(size(hvalues));
err_c = zeros(size(hvalues));

fprintf('--- Problem 83: Finite Differences (gradient) ---\n');
fprintf('n = %d, x = [%s]\n', n, num2str(x.', ' %.4f'));
fprintf('Exact gradient = [%s]\n\n', num2str(g_exact.', ' %.12e'));
fprintf('%12s %18s %18s\n', 'h', '||g_fw-g||_2', '||g_c-g||_2');
fprintf('%s\n', repmat('-', 1, 52));

% Compare the two methods against the exact gradient
for j = 1:numel(hvalues)
    h = hvalues(j);
    g_fw = findiff_grad(f, x, h, 'fw');
    g_c = findiff_grad(f, x, h, 'c');

    err_fw(j) = norm(g_fw - g_exact);
    err_c(j) = norm(g_c - g_exact);

    fprintf('%12.1e %18.10e %18.10e\n', h, err_fw(j), err_c(j));
end

% Visualize the approximation error
figure('Name', 'Problem 83 - FD gradient error');
loglog(hvalues, err_fw, '-o', 'LineWidth', 1.5); hold on;
loglog(hvalues, err_c, '-s', 'LineWidth', 1.5);
grid on;
xlabel('Finite-difference step h');
ylabel('||g_{FD}(x) - grad f(x)||_2');
title('Problem 83 (n = 2): gradient approximation error');
legend('Forward FD', 'Centered FD', 'Location', 'best');
