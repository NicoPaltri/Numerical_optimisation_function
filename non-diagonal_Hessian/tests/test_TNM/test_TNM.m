clear; clc; close all;

% Use this new test without changing your original baseline test.
project_root = fileparts(fileparts(mfilename('fullpath')));
addpath(project_root);

n = 100000;           % Start with 1000; then try 2 and 100000.
[f,gradf,Hessf,x0] = assignment_function1(n);

% Same outer parameters as the existing tests.
kmax = 300;
tolgrad = 1e-10;
c1 = 1e-4;
rho = 0.5;
btmax = 30;

% Same forcing terms and inner cap as the unpreconditioned baseline.
fterms = @(k,g) min(0.5,sqrt(norm(g)));
cgmaxit = min(n,100);

precond = 'ichol';  % Set 'none' to reproduce the unpreconditioned CG.

tic;
[xk, fk, gradfk_norm, k, xseq, btseq, cgiterseq, cgflagseq, ...
    precusedseq, diagcompseq, nnzLseq] = ...
    truncated_newton_bcktrck(x0,f,gradf,Hessf, ...
    kmax,tolgrad,c1,rho,btmax,fterms,cgmaxit,precond);
elapsed_time = toc;

fprintf('\n--- Truncated Newton (%s): Problem 83 ---\n',precond);
fprintf('Dimension: %d\n',n);
fprintf('Outer iterations: %d / %d\n',k,kmax);
fprintf('Initial f: %.12e\n',f(x0));
fprintf('Final f: %.12e\n',fk);
fprintf('Final gradient norm: %.12e\n',gradfk_norm);
fprintf('Converged: %d\n',gradfk_norm < tolgrad);
fprintf('Time (s): %.6f\n',elapsed_time);
fprintf('Residual norm: %.12e\n',sqrt(2*fk));
fprintf('Total backtracking reductions: %d\n',sum(btseq));
fprintf('Total CG iterations: %d\n',sum(cgiterseq));
fprintf('Forcing term reached: %d\n',sum(cgflagseq == 0));
fprintf('Nonpositive curvature: %d\n',sum(cgflagseq == 1));
fprintf('CG maximum reached: %d\n',sum(cgflagseq == 2));
fprintf('ichol built successfully: %d / %d outer steps\n', ...
    sum(precusedseq),k);
fprintf('Fallback without preconditioner: %d\n', ...
    sum(precusedseq == 0));
if any(precusedseq)
    fprintf('Max diagcomp used: %.3e\n', ...
        max(diagcompseq(precusedseq == 1)));
    fprintf('Nonzeros in first ichol factor: %d\n', ...
        nnzLseq(find(precusedseq,1)));
end

% Plot the decrease of the original gradient norm.
grad_history = zeros(1,size(xseq,2));
for j = 1:size(xseq,2)
    grad_history(j) = norm(gradf(xseq(:,j)));
end
figure;
semilogy(0:k,grad_history,'o-','LineWidth',1.2);
hold on;
yline(tolgrad,'--r','Tolerance');
xlabel('Outer iteration k');
ylabel('||grad f(x_k)||');
title(sprintf('Truncated Newton (%s), n=%d',precond,n));
grid on;


% Diagnostic: Incomplete vs Complete Cholesky

H0 = Hessf(x0);
H0 = (H0 + H0') / 2;

% Compensation used during the first outer iteration
alphaComp = diagcompseq(1);

opts = struct('type', 'ict', ...
    'droptol', 1e-2, ...
    'diagcomp', alphaComp);

% Incomplete Cholesky
Linc = ichol(H0, opts);

% Matrix including diagonal compensation
Hcomp = H0 + alphaComp * spdiags(diag(H0), 0, n, n);

% Complete Cholesky
Lfull = chol(Hcomp, 'lower');

% Compare sparsity and approximation accuracy
errInc = norm(Hcomp - Linc*Linc', 'fro') ...
    / norm(Hcomp, 'fro');

errFactor = norm(Linc - Lfull, 'fro') ...
    / norm(Lfull, 'fro');

fprintf('\n--- Incomplete vs Complete Cholesky ---\n');
fprintf('nnz(H0): %d\n', nnz(H0));
fprintf('nnz(Linc): %d\n', nnz(Linc));
fprintf('nnz(Lfull): %d\n', nnz(Lfull));
fprintf('Relative factorization error: %.12e\n', errInc);
fprintf('Relative difference between factors: %.12e\n', ...
    errFactor);
