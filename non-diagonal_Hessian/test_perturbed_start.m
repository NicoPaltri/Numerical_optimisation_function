clear; clc; close all;

% Assignment 1.1, item 5: random starting point, Problem 83.
% Start with n = 2; then repeat with n = 1000 and n = 100000.
n = 100000;
seed = 370609;  % Minimum Student ID in the team

% Same optimization parameters used for the suggested starting point.
kmax = 300;
tolgrad = 1e-10;
c1 = 1e-4;
rho = 0.5;
btmax = 30;
delta = 1e-10;
beta = 1e-10;

[f, gradf, Hessf, xbar] = assignment_function1(n);

% 1. Solve from the suggested starting point xbar.
tic;
[xhat, fhat, ghat, khat, xseq_ref, bt_ref, tau_ref] = ...
    modified_newton_bcktrck(xbar, f, gradf, Hessf, ...
    kmax, tolgrad, c1, rho, btmax, delta, beta);
time_ref = toc;

if ghat >= tolgrad
    error(['The reference run did not satisfy tolgrad. ', ...
           'Check the outcome before choosing xhat.']);
end

% 2. Generate xtilde according to Assignment 1.1, item 5:
%    xtilde ~ N(xbar, (norm(xbar - xhat)/3) * I_n).
% IMPORTANT: norm(xbar-xhat)/3 is the VARIANCE, not the std. dev.
variance = norm(xbar - xhat) / 3;
sigma = sqrt(variance);
rng(seed, 'twister');
xtilde = xbar + sigma * randn(n, 1);

% 3. Solve the same problem from xtilde with unchanged parameters.
tic;
[xrand, frand, grand, krand, xseq_rand, bt_rand, tau_rand] = ...
    modified_newton_bcktrck(xtilde, f, gradf, Hessf, ...
    kmax, tolgrad, c1, rho, btmax, delta, beta);
time_rand = toc;

% 4. Compare the results.
fprintf('\n--- Problem 83: random starting point (n = %d) ---\n', n);
fprintf('Seed: %d\n', seed);
fprintf('||xbar - xhat||: %.12e\n', norm(xbar - xhat));
fprintf('Perturbation variance: %.12e\n', variance);
fprintf('Perturbation std. dev.: %.12e\n', sigma);
fprintf('||xtilde - xbar||: %.12e\n', norm(xtilde - xbar));
fprintf('f(xbar): %.12e\n', f(xbar));
fprintf('f(xtilde): %.12e\n', f(xtilde));

fprintf('\n%-23s %15s %15s\n', 'Indicator', 'Suggested', 'Perturbed');
fprintf('%-23s %15d %15d\n', 'Iterations', khat, krand);
fprintf('%-23s %15.6e %15.6e\n', 'Final f', fhat, frand);
fprintf('%-23s %15.6e %15.6e\n', 'Final ||grad f||', ghat, grand);
fprintf('%-23s %15d %15d\n', 'Converged', ghat < tolgrad, grand < tolgrad);
fprintf('%-23s %15.6f %15.6f\n', 'Time (s)', time_ref, time_rand);
fprintf('%-23s %15d %15d\n', 'Total BT reductions', sum(bt_ref), sum(bt_rand));
fprintf('%-23s %15d %15d\n', 'Steps with tau > 0', nnz(tau_ref), nnz(tau_rand));

% 5. For n = 2, visualize both optimization paths.
if n == 2
    points = [xseq_ref, xseq_rand];
    lo = min(points(:)) - 0.5;
    hi = max(points(:)) + 0.5;
    v = linspace(lo, hi, 120);
    [X1, X2] = meshgrid(v, v);
    Z = zeros(size(X1));
    for i = 1:numel(X1)
        Z(i) = f([X1(i); X2(i)]);
    end

    figure;
    contour(X1, X2, Z, 30);
    hold on;
    plot(xseq_ref(1,:), xseq_ref(2,:), 'bo-', 'LineWidth', 1.4);
    plot(xseq_rand(1,:), xseq_rand(2,:), 'ro-', 'LineWidth', 1.4);
    plot(xbar(1), xbar(2), 'bs', 'MarkerFaceColor', 'b');
    plot(xtilde(1), xtilde(2), 'rs', 'MarkerFaceColor', 'r');
    xlabel('x_1'); ylabel('x_2');
    title('Modified Newton - suggested vs perturbed starting point');
    legend('Level curves', 'From xbar', 'From xtilde', ...
           'xbar', 'xtilde', 'Location', 'best');
    axis equal; grid on;
end
