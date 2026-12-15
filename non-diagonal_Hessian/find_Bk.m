
function [Bk, Ek, tau, R] = find_Bk(Hk, delta, beta)
% FIND_BK  Modified Hessian for the Modified Newton method.
%
% Bk = Hk + Ek, where Ek = tau * I and tau >= 0.
% The Cholesky test on (Bk - delta*I) ensures that Bk is
% sufficiently positive definite (up to numerical roundoff).
%
% INPUTS
% Hk    : Hessian matrix, preferably sparse and symmetric
% delta : positive definiteness margin (e.g. 1e-6)
% beta  : minimum increase of tau after a failed test (e.g. 1e-6)
%
% OUTPUTS
% Bk    : modified Hessian
% Ek    : correction matrix
% tau   : scalar diagonal correction
% R     : upper Cholesky factor, R'*R = Bk

if nargin < 2 || isempty(delta)
    delta = 1e-6;
end
if nargin < 3 || isempty(beta)
    beta = 1e-2;  % Typical value suggested in the course notes
end
if ~isscalar(delta) || ~isfinite(delta) || delta <= 0
    error('delta must be positive and finite.');
end
if ~isscalar(beta) || ~isfinite(beta) || beta <= 0
    error('beta must be positive and finite.');
end

[n, m] = size(Hk);
if n ~= m
    error('Hk must be square.');
end
if any(~isfinite(nonzeros(Hk)))
    error('Hk contains NaN or Inf.');
end

% Keep symmetry and sparsity.
Hk = (Hk + Hk') / 2;
I = speye(n);

% Initial shift as in the course notes.
if all(diag(Hk) > 0)
    tau = 0;
else
    tau = beta - min(diag(Hk));
end

maxAttempts = 50;
for attempt = 1:maxAttempts
    Ek = tau * I;
    Bk = Hk + Ek;

    % More demanding than checking Bk alone is positive definite.
    [~, flag] = chol(Bk - delta * I);

    if flag == 0
        % Reuse this factor for solving Bk*pk = -gradf(xk).
        [R, flagB] = chol(Bk);
        if flagB == 0
            return;
        end
    end

    % Increase the correction if Cholesky failed.
    tau = max(2*tau, beta);
end

error('find_Bk: Cholesky failed after %d attempts.', maxAttempts);
end
