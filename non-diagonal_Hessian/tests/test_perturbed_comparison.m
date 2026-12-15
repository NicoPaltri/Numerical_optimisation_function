clear; clc; close all;

% ASSIGNMENT 1.1 - Problem 83, point 5 (exact derivatives)
% Compare Modified Newton (MNM) and Truncated Newton + ichol (TNM)
% from the suggested starting point xbar and the SAME perturbed point xtilde.
%
% Put this script in tests/ and the .m algorithm files in the project root.
% The project root is also accepted as a location for this script.

% Paths
scriptDir = fileparts(mfilename('fullpath'));
if exist(fullfile(scriptDir, 'assignment_function1.m'), 'file') == 2
    projectRoot = scriptDir;
elseif exist(fullfile(fileparts(scriptDir), 'assignment_function1.m'), 'file') == 2
    projectRoot = fileparts(scriptDir);
else
    error(['Cannot locate assignment_function1.m. Place this script in ', ...
           'the project root or in its tests/ subfolder.']);
end
addpath(projectRoot);

% Experiments: change this vector to test one dimension at a time
nvalues = [2, 1000, 100000];
seed = 370609;
savePoints = true; % Save xtilde for subsequent finite-difference experiments.

% Same external parameters for both methods
kmax = 300;
tolgrad = 1e-10;
c1 = 1e-4;
rho = 0.5;
btmax = 30;

% Modified Newton parameters (already tested)
delta = 1e-10;
beta = 1e-10;

% Truncated Newton parameters (already tested)
fterms = @(k, g) min(0.5, sqrt(norm(g)));
precond = 'ichol';

for ind = 1:numel(nvalues)
    n = nvalues(ind);
    cgmaxit = min(n, 100);
    [f, gradf, Hessf, xbar] = assignment_function1(n);

    % 1) Both methods from the suggested initial point
    tic;
    [xM0, fM0, gM0, kM0, seqM0, btM0, tauM0] = ...
        modified_newton_bcktrck(xbar, f, gradf, Hessf, ...
        kmax, tolgrad, c1, rho, btmax, delta, beta);
    timeM0 = toc;

    tic;
    [xT0, fT0, gT0, kT0, seqT0, btT0, cgT0, flagT0, ...
     precT0, diagT0, nnzT0] = ...
        truncated_newton_bcktrck(xbar, f, gradf, Hessf, ...
        kmax, tolgrad, c1, rho, btmax, fterms, cgmaxit, precond);
    timeT0 = toc;

    % 2) Select xhat: successful exact-derivative result with lowest ||grad f||
    if isfinite(gM0) && gM0 < tolgrad && ...
            (~isfinite(gT0) || gT0 >= tolgrad || gM0 <= gT0)
        xhat = xM0;
        referenceMethod = 'Modified Newton';
    elseif isfinite(gT0) && gT0 < tolgrad
        xhat = xT0;
        referenceMethod = 'Truncated Newton + ichol';
    else
        % Assignment 1.1, point 5, fallback if neither method found a minimum.
        % A random UNIT vector is used only to construct xhat.
        rng(seed, 'twister');
        u = randn(n, 1);
        u = u / norm(u);
        xhat = xbar + u;
        referenceMethod = 'Fallback: xbar + random unit vector';
        warning('Neither method converged for n=%d: using assignment fallback.', n);
    end

    % 3) Generate ONE perturbed point for both methods
    % xtilde ~ N(xbar, (||xbar-xhat|| / 3)*I_n)
    % The scalar multiplying I_n is a VARIANCE, not a standard deviation.
    variance = norm(xbar - xhat) / 3;
    sigma = sqrt(variance);
    rng(seed, 'twister'); % Repeatable and independent of nvalues ordering.
    xtilde = xbar + sigma * randn(n, 1);

    if savePoints
        pointFile = fullfile(scriptDir, ...
            sprintf('problem83_perturbed_n%d.mat', n));
        save(pointFile, 'n', 'seed', 'xbar', 'xhat', 'xtilde', ...
             'variance', 'sigma', 'referenceMethod');
    end

    % 4) Both methods from the SAME perturbed starting point
    tic;
    [xMr, fMr, gMr, kMr, seqMr, btMr, tauMr] = ...
        modified_newton_bcktrck(xtilde, f, gradf, Hessf, ...
        kmax, tolgrad, c1, rho, btmax, delta, beta);
    timeMr = toc;

    tic;
    [xTr, fTr, gTr, kTr, seqTr, btTr, cgTr, flagTr, ...
     precTr, diagTr, nnzTr] = ...
        truncated_newton_bcktrck(xtilde, f, gradf, Hessf, ...
        kmax, tolgrad, c1, rho, btmax, fterms, cgmaxit, precond);
    timeTr = toc;

    % 5) Print comparison
    fprintf('\n==========================================================\n');
    fprintf('PROBLEM 83 - exact derivatives - n = %d\n', n);
    fprintf('==========================================================\n');
    fprintf('Seed: %d\n', seed);
    fprintf('Selected xhat: %s\n', referenceMethod);
    fprintf('||xbar - xhat||: %.12e\n', norm(xbar - xhat));
    fprintf('Perturbation variance: %.12e\n', variance);
    fprintf('Perturbation std. dev.: %.12e\n', sigma);
    fprintf('||xtilde - xbar||: %.12e\n', norm(xtilde - xbar));
    fprintf('f(xbar): %.12e\n', f(xbar));
    fprintf('f(xtilde): %.12e\n', f(xtilde));

    fprintf('\n%-12s %-11s %6s %5s %13s %13s %10s %7s\n', ...
        'Method', 'Start', 'iters', 'conv', 'final f', '||grad f||', 'time(s)', 'BT');
    fprintf('%s\n', repmat('-', 1, 86));
    printComparisonRow('MNM', 'suggested', kM0, gM0, fM0, timeM0, btM0, tolgrad);
    printComparisonRow('TNM+ichol', 'suggested', kT0, gT0, fT0, timeT0, btT0, tolgrad);
    printComparisonRow('MNM', 'perturbed', kMr, gMr, fMr, timeMr, btMr, tolgrad);
    printComparisonRow('TNM+ichol', 'perturbed', kTr, gTr, fTr, timeTr, btTr, tolgrad);

    fprintf('\nMNM correction steps (suggested / perturbed): %d / %d\n', ...
        nnz(tauM0), nnz(tauMr));
    fprintf('TNM total CG iterations (suggested / perturbed): %d / %d\n', ...
        sum(cgT0), sum(cgTr));
    fprintf('TNM forcing term successes (suggested / perturbed): %d / %d\n', ...
        sum(flagT0 == 0), sum(flagTr == 0));
    fprintf('TNM nonpositive curvature (suggested / perturbed): %d / %d\n', ...
        sum(flagT0 == 1), sum(flagTr == 1));
    fprintf('TNM CG max reached (suggested / perturbed): %d / %d\n', ...
        sum(flagT0 == 2), sum(flagTr == 2));
    fprintf('TNM ichol built (suggested / perturbed): %d/%d and %d/%d\n', ...
        sum(precT0), kT0, sum(precTr), kTr);
    fprintf('TNM ichol fallback (suggested / perturbed): %d / %d\n', ...
        sum(precT0 == 0), sum(precTr == 0));
    fprintf('Final distance between methods (perturbed): %.12e\n', ...
        norm(xMr - xTr));

    % 6) Four trajectories on the same top-view plot for n=2
    if n == 2
        allPoints = [seqM0, seqT0, seqMr, seqTr];
        x1 = linspace(min(allPoints(1,:))-0.4, ...
                      max(allPoints(1,:))+0.4, 140);
        x2 = linspace(min(allPoints(2,:))-0.4, ...
                      max(allPoints(2,:))+0.4, 140);
        [X1, X2] = meshgrid(x1, x2);
        Z = zeros(size(X1));
        for j = 1:numel(X1)
            Z(j) = f([X1(j); X2(j)]);
        end

        figure;
        contour(X1, X2, Z, 30);
        hold on;
        plot(seqM0(1,:), seqM0(2,:), 'b-o', 'LineWidth', 1.3);
        plot(seqT0(1,:), seqT0(2,:), 'g-s', 'LineWidth', 1.3);
        plot(seqMr(1,:), seqMr(2,:), 'r--o', 'LineWidth', 1.3);
        plot(seqTr(1,:), seqTr(2,:), 'm--s', 'LineWidth', 1.3);
        plot(xbar(1), xbar(2), 'kp', 'MarkerFaceColor', 'k');
        plot(xtilde(1), xtilde(2), 'kd', 'MarkerFaceColor', 'y');
        xlabel('x_1'); ylabel('x_2');
        title('Problem 83 - MNM vs TNM, original and perturbed starts');
        legend('Level curves', 'MNM - suggested', 'TNM - suggested', ...
               'MNM - perturbed', 'TNM - perturbed', ...
               'xbar', 'xtilde', 'Location', 'best');
        axis equal; grid on;
    end

    % Avoid retaining large iteration histories between dimensions.
    clear seqM0 seqT0 seqMr seqTr;
end

% Local helper (MATLAB R2016b or later supports local functions in scripts)
function printComparisonRow(method, startName, k, gnorm, fval, seconds, btseq, tolgrad)
    fprintf('%-12s %-11s %6d %5d %13.6e %13.6e %10.4f %7d\n', ...
        method, startName, k, isfinite(gnorm) && gnorm < tolgrad, ...
        fval, gnorm, seconds, sum(btseq));
end
