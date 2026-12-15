function [z, iter, flag, relres] = truncated_cg(B, c, eta, cgmaxit, Msolve)
% TRUNCATED_CG  Truncated (Preconditioned) Conjugate Gradient.
%
% Approximately solves B*z = c, with B symmetric, possibly indefinite.
% The curvature test ALWAYS uses the original matrix B.
%
% INPUTS
% B       : symmetric n-by-n matrix (sparse is preferred)
% c       : right-hand side, n-by-1
% eta     : forcing term, 0 < eta < 1
% cgmaxit : maximum inner iterations
% Msolve  : OPTIONAL function handle y = M^(-1)*r, with M SPD
%           If omitted, use ordinary (unpreconditioned) CG.
%
% OUTPUTS
% z       : approximate solution / candidate outer descent direction
% iter    : number of completed CG iterations
% flag    : 0 = forcing term reached
%           1 = nonpositive curvature
%           2 = maximum inner iterations reached
%           3 = numerical breakdown
% relres  : true relative residual norm(B*z-c)/norm(c)
%
% Based on the Truncated Newton lecture algorithm (p. 16) and the
% Preconditioned CG algorithm (Laboratory Notes, Algorithm 3.5).

    if nargin < 5 || isempty(Msolve)
        Msolve = @(r) r;
    end

    c = c(:);
    n = numel(c);
    if ~isequal(size(B), [n,n])
        error('B must be n-by-n, with n = numel(c).');
    end
    if ~isscalar(eta) || ~isfinite(eta) || eta <= 0 || eta >= 1
        error('eta must be in (0,1).');
    end
    if ~isscalar(cgmaxit) || ~isfinite(cgmaxit) || ...
            cgmaxit < 1 || cgmaxit ~= floor(cgmaxit)
        error('cgmaxit must be a positive integer.');
    end

    z = zeros(n,1);
    r = c;                      % Residual c-B*z, with z(0)=0
    cnorm = norm(c);
    iter = 0;
    flag = 2;

    if cnorm == 0
        flag = 0;
        relres = 0;
        return;
    end

    y = Msolve(r);              % Preconditioned residual
    ry = r' * y;
    if numel(y) ~= n || any(~isfinite(y)) || ...
            ~isreal(ry) || ~isfinite(ry) || ry <= 0
        flag = 3;
        relres = 1;
        return;
    end
    d = y;

    for s = 0:(cgmaxit-1)
        Bd = B * d;
        dBd = d' * Bd;

        if any(~isfinite(Bd)) || ~isreal(dBd) || ~isfinite(dBd)
            flag = 3;
            break;
        end

        % Same nonpositive-curvature check as in Truncated Newton.
        if dBd <= 0
            flag = 1;
            if s == 0
                z = c;          % Steepest-descent fallback, as in the notes
            end
            break;
        end

        alpha = ry / dBd;
        if ~isfinite(alpha) || alpha <= 0
            flag = 3;
            break;
        end

        z = z + alpha*d;
        r = r - alpha*Bd;
        iter = s + 1;

        if any(~isfinite(z)) || any(~isfinite(r))
            flag = 3;
            break;
        end


        % Check the forcing term using the true residual.
        if norm(r) <= eta*cnorm

            rtrue = c - B*z;

            if norm(rtrue) <= eta*cnorm
                flag = 0;
                break;
            end

            % The recursive residual is inaccurate.
            % Restart CG from the current approximation z.
            r = rtrue;
            y = Msolve(r);
            ry = r' * y;

            if numel(y) ~= n || any(~isfinite(y)) || ...
                    ~isreal(ry) || ~isfinite(ry) || ry <= 0
                flag = 3;
                break;
            end

            d = y;
            continue;
        end

        

        ynew = Msolve(r);
        rynew = r' * ynew;
        if numel(ynew) ~= n || any(~isfinite(ynew)) || ...
                ~isreal(rynew) || ~isfinite(rynew) || rynew <= 0
            flag = 3;
            break;
        end

        betaCG = rynew / ry;
        d = ynew + betaCG*d;
        ry = rynew;
    end

    % Check true residual: recursive CG residuals may lose accuracy.
    if all(isfinite(z))
        relres = norm(B*z-c)/cnorm;
    else
        relres = Inf;
    end
    if flag == 0 && relres > eta
        warning(['CG residual mismatch: ' ...
            'recursive residual satisfied the forcing term, ' ...
            'but true relres = %.8e > eta = %.8e.'], ...
            relres, eta);
        flag = 3;
    end
end
