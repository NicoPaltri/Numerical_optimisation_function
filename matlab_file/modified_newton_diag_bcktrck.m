function result = modified_newton_diag_bcktrck(x0,f,gradf,hessdiag, ...
    kmax,tolgrad,c1,rho,btmax,delta,saveTrajectory)
% Modified Newton with a uniform diagonal shift and Armijo backtracking.
% gradf and hessdiag return real column vectors with the same size as x0(:).
% Per-step histories describe accepted steps; state histories include x0.
arguments
    x0 (:,1) double {mustBeReal,mustBeNonempty}
    f (1,1) function_handle
    gradf (1,1) function_handle
    hessdiag (1,1) function_handle
    kmax (1,1) double {mustBeInteger,mustBeNonnegative,mustBeFinite}
    tolgrad (1,1) double {mustBePositive,mustBeFinite}
    c1 (1,1) double {mustBePositive,mustBeLessThan(c1,1)}
    rho (1,1) double {mustBePositive,mustBeLessThan(rho,1)}
    btmax (1,1) double {mustBeInteger,mustBeNonnegative,mustBeFinite}
    delta (1,1) double {mustBePositive,mustBeFinite} = 1e-6
    saveTrajectory (1,1) logical = false
end

xk = x0;
fk = NaN;
gk = nan(size(xk));
if all(isfinite(xk))
    fk = f(xk);
    gk = gradf(xk);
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
shifts = zeros(kmax,1);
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

    hk = hessdiag(xk);
    if ~isequal(size(hk),size(xk)) || any(~isfinite(hk))
        flag = -1; reason = "Invalid Hessian diagonal"; break
    end
    hmin = min(hk);
    tau = max(0,delta-hmin);
    bk = hk;
    if tau > 0
        % Algebraically hk + tau; preserve delta at the smallest entry.
        bk = (hk-hmin) + delta;
    end
    pk = -gk ./ bk;
    slope = gk' * pk;
    if ~isfinite(tau) || any(~isfinite(bk)) || ~isfinite(slope) || slope >= 0
        flag = -2; reason = "Invalid descent direction"; break
    end

    alpha = 1;
    accepted = false;
    for bt = 0:btmax
        xnew = xk + alpha*pk;
        if all(isfinite(xnew)) && any(xnew ~= xk)
            fnew = f(xnew);
            if isfinite(fnew) && fnew <= fk + c1*alpha*slope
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
    newnorm = norm(gnew);
    if ~isfinite(newnorm)
        flag = -1; reason = "Nonfinite trial gradient"; break
    end

    k = k+1;
    steps(k) = norm(xnew-xk);
    alphas(k) = alpha;
    reductions(k) = bt;
    shifts(k) = tau;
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
    'tau',shifts(1:k),'xseq',trajectory);
result = struct('x',xk,'fval',fk,'gradnorm',gnorm,'iterations',k, ...
    'maxIterations',kmax,'exitflag',flag,'terminationReason',reason, ...
    'history',history);
end
