function [gFD,diagA,diagB] = problem16_fd(n,hGrad,hHess,gradf,stable)
% Centered stencils for each scalar term. A differentiates the exact
% gradient, B uses only objective coefficients. Each output is a vector.
if nargin < 5, stable = true; end
allowed = [1e-12 1e-8 1e-4];
assert(ismember(hGrad,allowed) && ismember(hHess,allowed),'Unsupported FD step.');
[j,b] = problem16_coefficients(n);
if nargout>=2
    diagA = @(x) (gradf(x+hHess)-gradf(x-hHess))/(2*hHess);
end
if stable
    % Centered differences of sin/cos have a common first-difference
    % weight sin(h)/h and second-difference weight (2*sin(h/2)/h)^2.
    % Apply those stencil weights to the objective coefficients once.
    w1 = sin(hGrad)/hGrad;
    j1 = w1*j; b1 = w1*b;
    gFD = @(x) j1.*sin(x(:)) + b1.*cos(x(:));
    if nargout>=3
        w2 = (sin(hHess/2)/(hHess/2))^2;
        j2 = w2*j; b2 = w2*b;
        diagB = @(x) j2.*cos(x(:)) - b2.*sin(x(:));
    end
else
    phi = @(x) 2*j.*sin(x(:)/2).^2 + b.*sin(x(:));
    gFD = @(x) (phi(x+hGrad)-phi(x-hGrad))/(2*hGrad);
    if nargout>=3
        diagB = @(x) ((phi(x+hHess)-phi(x))+(phi(x-hHess)-phi(x)))/hHess^2;
    end
end
end
