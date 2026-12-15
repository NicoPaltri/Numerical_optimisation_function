clear; clc; close all;

% Problem dimension: start with 2, then 1000, then 100000.
n = 1000;

% Problem 83: exact objective, gradient, sparse Hessian, initial point.
[f, gradf, Hessf, x0] = assignment_function1(n);

% Newton + Armijo parameters.
kmax = 300;
tolgrad = 1e-10;
c1 = 1e-4;
rho = 0.5;
btmax = 30;

% Modified Newton parameters.
delta = 1e-10;
beta = 1e-10;

% Run Modified Newton with sparse Cholesky.
tic;
[xk, fk, gradfk_norm, k, xseq, btseq, tauseq] = ...
    modified_newton_bcktrck(x0, f, gradf, Hessf, ...
    kmax, tolgrad, c1, rho, btmax, delta, beta);
elapsed_time = toc;

% Compact results: never print full xk for large n.
fprintf('\n--- Modified Newton: Problem 83 ---\n');
fprintf('Dimension: %d\n', n);
fprintf('Iterations: %d / %d\n', k, kmax);
fprintf('Initial f(x): %.12e\n', f(x0));
fprintf('Final f(x): %.12e\n', fk);
fprintf('Gradient norm: %.12e\n', gradfk_norm);
fprintf('Execution time: %.6f seconds\n', elapsed_time);
fprintf('Converged: %d\n', gradfk_norm < tolgrad);
fprintf('Solution norm: %.12e\n', norm(xk));

if k > 0
    fprintf('Max Hessian correction: %.12e\n', max(tauseq));
    fprintf('Total backtracking reductions: %d\n', sum(btseq));
end

% Hessian diagnostics at the starting point.
H0 = Hessf(x0);
[B0, ~, tau0] = find_Bk(H0, delta, beta);
[~, cholFlag] = chol(B0 - delta*speye(n));

fprintf('\n--- Initial Hessian diagnostics ---\n');
fprintf('Sparse: %d\n', issparse(H0));
fprintf('Nonzero entries: %d\n', nnz(H0));
fprintf('Initial tau: %.12e\n', tau0);
fprintf('Cholesky flag (0 = success): %d\n', cholFlag);

% Gradient norm at every outer iteration
grad_history = zeros(1, size(xseq, 2));

for i = 1:size(xseq, 2)
    grad_history(i) = norm(gradf(xseq(:, i)));
end

figure;
semilogy(0:k, grad_history, 'o-', 'LineWidth', 1.5);
hold on;
yline(tolgrad, '--r', 'Tolerance');

xlabel('Outer iteration k');
ylabel('Gradient norm');
title('Modified Newton - Gradient Convergence');
grid on;

fprintf('Iterations with correction: %d / %d\n', ...
    nnz(tauseq), k);

if n == 2
    % Visualize the trajectory and level curves.
    x1 = linspace(-0.5, 1.5, 100);
    x2 = linspace(-0.5, 1.5, 100);
    [X1, X2] = meshgrid(x1, x2);
    Z = zeros(size(X1));
    for i = 1:numel(X1)
        Z(i) = f([X1(i); X2(i)]);
    end

    figure;
    contour(X1, X2, Z, 30);
    hold on;
    plot(xseq(1,:), xseq(2,:), 'ro-', 'LineWidth', 1.5);
    plot(x0(1), x0(2), 'bs', 'MarkerFaceColor', 'b');
    plot(xk(1), xk(2), 'gp', 'MarkerFaceColor', 'g');
    xlabel('x_1'); ylabel('x_2');
    title('Modified Newton - Problem 83');
    legend('Level curves', 'Iterations', 'Initial point', 'Final point');
    axis equal; grid on;

    disp('Final point:'); disp(xk);
    disp('Hessian corrections:'); disp(tauseq);
    disp('Eigenvalues of initial Bk:'); disp(eig(full(B0)));
end

% Check original Hessian positive definiteness
[~, flagPD] = chol(H0);
[~, flagMargin] = chol(H0 - delta*speye(n));

fprintf('\n--- Original Hessian diagnostics ---\n');
fprintf('Original Hessian is PD: %d\n', flagPD == 0);
fprintf('Original Hessian satisfies delta: %d\n', ...
    flagMargin == 0);
fprintf('Residual norm: %.12e\n', sqrt(2*fk));
fprintf('Iterations without correction: %d / %d\n', ...
    sum(tauseq == 0), k);

% Reference point: linear interpolation between boundaries
x_ref = (1:n)' / (n+1);

fprintf('\n--- Reference point comparison ---\n');
fprintf('f(x_ref): %.12e\n', f(x_ref));
fprintf('f(xk): %.12e\n', fk);
fprintf('||xk - x_ref||: %.12e\n', norm(xk - x_ref));
fprintf('Relative distance: %.12e\n', ...
    norm(xk - x_ref)/norm(x_ref));
fprintf('||gradf(x_ref)||: %.12e\n', norm(gradf(x_ref)));