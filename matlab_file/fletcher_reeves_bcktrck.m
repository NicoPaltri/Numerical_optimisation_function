function result = fletcher_reeves_bcktrck(x0,f,gradf, ...
    kmax,tolgrad,c1,rho,btmax,saveTrajectory,fchange)
% Nonlinear Fletcher-Reeves with Armijo backtracking, starting at alpha=1.
% beta(k) is the proposed coefficient for accepted step k (zero initially).
% restart(k) marks a step using -g after an unusable conjugate direction.
arguments
    x0 (:,1) double {mustBeReal,mustBeNonempty}
    f (1,1) function_handle
    gradf (1,1) function_handle
    kmax (1,1) double {mustBeInteger,mustBeNonnegative,mustBeFinite}
    tolgrad (1,1) double {mustBePositive,mustBeFinite}
    c1 (1,1) double {mustBePositive,mustBeLessThan(c1,1)}
    rho (1,1) double {mustBePositive,mustBeLessThan(rho,1)}
    btmax (1,1) double {mustBeInteger,mustBeNonnegative,mustBeFinite}
    saveTrajectory (1,1) logical = false
    fchange = [] % Optional accurate evaluation of f(y)-f(x).
end

xk = x0;
fk = NaN;
gk = nan(size(xk));
if all(isfinite(xk))
    fk = f(xk);
    gk = gradf(xk);
    assert(isequal(size(gk),size(xk)),'gradf must return a column matching x0.');
end
gnorm = norm(gk);
k = 0;
values = zeros(kmax+1,1);
norms = zeros(kmax+1,1);
values(1) = fk;
norms(1) = gnorm;
steps = zeros(kmax,1);
alphas = zeros(kmax,1);
reductions = zeros(kmax,1);
betas = zeros(kmax,1);
restarts = false(kmax,1);
previousNorm = NaN;
pk = -gk;
trajectory = [];
if saveTrajectory
    trajectory = xk;
end

while true
    if ~isfinite(fk) || ~isfinite(gnorm)
        flag = -1; reason = "Nonfinite objective or gradient"; break
    elseif gnorm <= tolgrad
        flag = 1; reason = "Gradient tolerance satisfied"; break
    elseif k == kmax
        flag = 0; reason = "Maximum iterations reached"; break
    end

    beta = 0;
    restart = false;
    if k > 0
        % Ratio before squaring avoids squaring two tiny or huge norms.
        beta = (gnorm/previousNorm)^2;
        pk = -gk + beta*pk;
    end
    slope = gk' * pk;
    if k > 0 && (~isfinite(slope) || slope >= 0)
        pk = -gk;
        slope = gk' * pk;
        restart = true;
    end
    if ~isfinite(slope) || slope >= 0
        flag = -2; reason = "Invalid descent direction"; break
    end

    alpha = 1;
    accepted = false;
    for bt = 0:btmax
        xnew = xk + alpha*pk;
        if all(isfinite(xnew)) && any(xnew ~= xk)
            fnew = f(xnew);
            rhs = c1*alpha*slope;
            armijo = fnew <= fk + rhs;
            % Resolve comparisons close to rounding error in the total values.
            if ~isempty(fchange) && isfinite(fnew) && ...
                    abs(fnew-fk-rhs) <= 16*eps(max(abs([fk,fnew])))
                change = fchange(xk,xnew);
                armijo = isfinite(change) && change <= rhs;
            end
            if isfinite(fnew) && armijo
                accepted = true;
                break
            end
        end
        alpha = rho*alpha;
    end
    if ~accepted
        flag = -3; reason = "Armijo line search failed"; break
    end
    gnew = gradf(xnew);
    assert(isequal(size(gnew),size(xk)),'gradf must return a column matching x0.');
    newnorm = norm(gnew);
    if ~isfinite(newnorm)
        flag = -1; reason = "Nonfinite trial gradient"; break
    end

    k = k+1;
    steps(k) = norm(xnew-xk);
    alphas(k) = alpha;
    reductions(k) = bt;
    betas(k) = beta;
    restarts(k) = restart;
    previousNorm = gnorm;
    xk = xnew;
    fk = fnew;
    gk = gnew;
    gnorm = newnorm;
    values(k+1) = fk;
    norms(k+1) = gnorm;
    if saveTrajectory
        trajectory(:,k+1) = xk;
    end
end

history = struct('fval',values(1:k+1),'gradnorm',norms(1:k+1), ...
    'stepnorm',steps(1:k),'alpha',alphas(1:k),'bt',reductions(1:k), ...
    'beta',betas(1:k),'restart',restarts(1:k),'xseq',trajectory);
result = struct('x',xk,'fval',fk,'gradnorm',gnorm,'iterations',k, ...
    'maxIterations',kmax,'exitflag',flag,'terminationReason',reason, ...
    'history',history);
end
