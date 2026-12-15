
function [xk, fk, gradfk_norm, k, xseq, btseq, cgiterseq, cgflagseq, ...
          precusedseq, diagcompseq, nnzLseq] = ...
    truncated_newton_bcktrck(x0, f, gradf, Hessf, ...
    kmax, tolgrad, c1, rho, btmax, fterms, cgmaxit, precond)
% TRUNCATED_NEWTON_BCKTRCK  Newton-CG with Armijo backtracking.
%
% Original behavior is unchanged if precond is omitted or 'none'.
% Use precond='ichol' to enable incomplete Cholesky preconditioning.
% Preserves the lecturer's nonpositive-curvature test on the ORIGINAL Hk.
%
% Reference: innewton_bcktrck.m (laboratory), Truncated Newton lecture p.16,
% Laboratory Notes, Section 3.2.2 (preconditioned CG).
%
% OUTPUTS: original eight outputs, followed by diagnostics:
% precusedseq : 1 if ichol succeeded, 0 if unpreconditioned
% diagcompseq : diagonal compensation selected by ichol (NaN if unused)
% nnzLseq     : nonzeros in incomplete Cholesky factor (0 if unused)

    if nargin < 10 || isempty(fterms)
        fterms = @(k,g) min(0.5,sqrt(norm(g)));
    end
    if nargin < 11 || isempty(cgmaxit)
        cgmaxit = min(numel(x0),1000);
    end
    if nargin < 12 || isempty(precond)
        precond = 'none';
    end
    if isstring(precond)
        precond = char(precond);
    end
    if ~ischar(precond) || ~any(strcmpi(precond,{'none','ichol'}))
        error('precond must be ''none'' or ''ichol''.');
    end
    useIchol = strcmpi(precond,'ichol');

    if ~isscalar(kmax) || ~isfinite(kmax) || kmax < 0 || kmax ~= floor(kmax)
        error('kmax must be a nonnegative integer.');
    end
    if ~isscalar(tolgrad) || ~isfinite(tolgrad) || tolgrad <= 0
        error('tolgrad must be a positive finite scalar.');
    end
    if ~(0 < c1 && c1 < 1 && 0 < rho && rho < 1)
        error('Require 0 < c1 < 1 and 0 < rho < 1.');
    end
    if ~isscalar(btmax) || ~isfinite(btmax) || btmax < 0 || btmax ~= floor(btmax)
        error('btmax must be a nonnegative integer.');
    end

    xk = x0(:);
    fk = f(xk);
    gradfk = gradf(xk);
    gradfk_norm = norm(gradfk);
    k = 0;

    xseq = xk;
    btseq = zeros(1,kmax);
    cgiterseq = zeros(1,kmax);
    cgflagseq = zeros(1,kmax);
    precusedseq = zeros(1,kmax);
    diagcompseq = NaN(1,kmax);
    nnzLseq = zeros(1,kmax);

    farmijo = @(fk, alpha, c1_gradfk_pk) ...
        fk + alpha*c1_gradfk_pk;

    while k < kmax && gradfk_norm >= tolgrad

        Hk = Hessf(xk);
        etak = fterms(k,gradfk);

        % By default, keep the same unpreconditioned Truncated CG.
        Msolve = @(r) r;
        precused = 0;
        chosenDiagComp = NaN;
        nNonzerosL = 0;

        if useIchol
            % OUR SAFEGUARD (not part of the lecturer's basic algorithm):
            % if ichol fails, retry with progressively more diagonal
            % compensation. This changes only the PRECONDITIONER, not Hk.

            diagcompCandidates = [0,1e-10,1e-8,1e-6,1e-4,1e-2];

            for j = 1:numel(diagcompCandidates)

                opts = struct('type','ict', 'droptol',1e-2, ...
                              'diagcomp',diagcompCandidates(j));

                try
                    L = ichol((Hk+Hk')/2, opts);

                    if any(~isfinite(nonzeros(L))) || ...
                            any(diag(L) <= 0)
                        error('ichol:BadFactor','Invalid ichol factor.');
                    end

                    Msolve = @(r) L' \ (L \ r);
                    precused = 1;
                    chosenDiagComp = diagcompCandidates(j);
                    nNonzerosL = nnz(L);
                    break;

                catch
                    % Try the next compensation; if none works,
                    % fall back to unpreconditioned CG and record it.
                end
            end
        end

        % Compute an approximate Newton direction using Truncated CG.
        [pk, cgiter, cgflag, relres] = ...
            truncated_cg(Hk,-gradfk,etak,cgmaxit,Msolve);

        % DIAGNOSTIC: stop if the inner CG reports a numerical breakdown.
        if cgflag == 3
            warning(['Inner CG breakdown at outer iteration %d: ' ...
                     'inner iter=%d, eta=%.8e, relres=%.8e.'], ...
                     k, cgiter, etak, relres);
            break;
        end

        % Check that the computed direction is a descent direction.
        if any(~isfinite(pk)) || gradfk'*pk >= 0
            warning('Not a descent direction at outer iteration %d.',k);
            break;
        end

        % Armijo backtracking.
        alpha = 1;
        bt = 0;
        c1_gradfk_pk = c1*(gradfk'*pk);

        xnew = xk + alpha*pk;
        fnew = f(xnew);

        while bt < btmax && ...
                (~isfinite(fnew) || fnew > farmijo(fk,alpha,c1_gradfk_pk))

            alpha = rho*alpha;
            xnew = xk + alpha*pk;
            fnew = f(xnew);
            bt = bt+1;
        end

        if ~isfinite(fnew) || fnew > farmijo(fk,alpha,c1_gradfk_pk)
            warning('Armijo not satisfied at outer iteration %d.',k);
            break;
        end

        % Update the outer iteration.
        xk = xnew;
        fk = fnew;
        gradfk = gradf(xk);
        gradfk_norm = norm(gradfk);
        k = k+1;

        % Store iteration history.
        xseq(:,k+1) = xk;
        btseq(k) = bt;
        cgiterseq(k) = cgiter;
        cgflagseq(k) = cgflag;
        precusedseq(k) = precused;
        diagcompseq(k) = chosenDiagComp;
        nnzLseq(k) = nNonzerosL;
    end

    % Trim history arrays to the completed number of iterations.
    btseq = btseq(1:k);
    cgiterseq = cgiterseq(1:k);
    cgflagseq = cgflagseq(1:k);
    precusedseq = precusedseq(1:k);
    diagcompseq = diagcompseq(1:k);
    nnzLseq = nnzLseq(1:k);
end
