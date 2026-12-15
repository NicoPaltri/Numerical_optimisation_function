
function [xk, fk, gradfk_norm, k, xseq, btseq, tauseq] = ...
    modified_newton_bcktrck(x0, f, gradf, Hessf, ...
    kmax, tolgrad, c1, rho, btmax, delta, beta)
% MODIFIED_NEWTON_BCKTRCK
% Adapted from the professor's Newton + Backtracking code.
%
% Main change:
%   Bk = Hessf(xk) + tauk*I, chosen with find_Bk.
%   Solve Bk*pk = -gradf(xk) using SPARSE Cholesky.
%   PCG is not used in this implementation.
%
% INPUTS: same as newton_bcktrck plus delta and beta.
% OUTPUTS: same as newton_bcktrck plus tauseq.

if nargin < 10 || isempty(delta)
    delta = 1e-6;
end
if nargin < 11 || isempty(beta)
    beta = 1e-2;
end

if ~(0 < c1 && c1 < 1 && 0 < rho && rho < 1)
    error('Require 0 < c1 < 1 and 0 < rho < 1.');
end

x0 = x0(:);
farmijo = @(fk, alpha, c1_gradfk_pk) ...
    fk + alpha*c1_gradfk_pk;

% Initialization
xseq = x0;
btseq = zeros(1, kmax);
tauseq = zeros(1, kmax);

xk = x0;
fk = f(xk);
gradfk = gradf(xk);
gradfk_norm = norm(gradfk);
k = 0;

while k < kmax && gradfk_norm >= tolgrad

    % Modified Newton: build a sufficiently positive definite Bk.
    Hk = Hessf(xk);
    [~, ~, tauk, R] = find_Bk(Hk, delta, beta);

    % R'*R = Bk, so R'*y = -gradfk and R*pk = y.
    % Sparse triangular solves; no explicit matrix inverse.
    pk = -(R \ (R' \ gradfk));

    % Verify the descent direction.
    if any(~isfinite(pk)) || gradfk' * pk >= 0
        warning('Not a descent direction at iteration %d.', k);
        break;
    end

    % Backtracking: Armijo condition (professor's structure).
    alpha = 1;
    bt = 0;
    c1_gradfk_pk = c1 * (gradfk' * pk);
    xnew = xk + alpha*pk;
    fnew = f(xnew);

    while bt < btmax && ...
            (~isfinite(fnew) || fnew > farmijo(fk, alpha, c1_gradfk_pk))
        alpha = rho * alpha;
        xnew = xk + alpha*pk;
        fnew = f(xnew);
        bt = bt + 1;
    end

    if ~isfinite(fnew) || fnew > farmijo(fk, alpha, c1_gradfk_pk)
        warning('Armijo not satisfied at iteration %d.', k);
        break;
    end

    % Update the outer iteration.
    xk = xnew;
    fk = fnew;
    gradfk = gradf(xk);
    gradfk_norm = norm(gradfk);
    k = k + 1;

    xseq(:, k+1) = xk;
    btseq(k) = bt;
    tauseq(k) = tauk;
end

btseq = btseq(1:k);
tauseq = tauseq(1:k);
end
