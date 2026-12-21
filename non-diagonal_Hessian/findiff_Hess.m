function H = findiff_Hess(gradf, x, h)
% FINDIFF_HESS  Approximate the Hessian as the Jacobian of the gradient.
%
%   H = findiff_Hess(gradf, x, h)
%
% Inputs:
%   gradf : function handle, exact gradient R^n -> R^n
%   x     : point in R^n
%   h     : positive finite-difference step
%
% Output:
%   H     : n-by-n approximate Hessian (symmetric)
%
% Centered finite differences, applied to each column:
%   H(:,i) ~= (gradf(x + h*e_i) - gradf(x - h*e_i)) / (2*h)
%
% Reference: Della Santa, Laboratory Notes, Section 6.3 (eq. 41),
%            Exercise 6.4 (Hessian as the Jacobian of the gradient).
%
% NOTE: This is a DENSE, introductory implementation. For Problem 83 with
% n = 100000, a sparse implementation is required to avoid O(n^2) memory.

    if ~isa(gradf, 'function_handle')
        error('gradf must be a function handle.');
    end
    if ~isvector(x) || isempty(x) || ~isnumeric(x) || ~isreal(x) || any(~isfinite(x(:)))
        error('x must be a nonempty finite real vector.');
    end
    if ~isscalar(h) || ~isnumeric(h) || ~isreal(h) || ~isfinite(h) || h <= 0
        error('h must be a positive finite real scalar.');
    end

    x = x(:);
    n = numel(x);

    % A dense n-by-n Hessian would be too large for n = 100000.
    if n > 2000
        error(['This introductory implementation builds a dense Hessian. ' ...
               'Use a sparse finite-difference implementation for large n.']);
    end

    H = zeros(n, n);
    for i = 1:n
        xp = x;
        xm = x;
        xp(i) = xp(i) + h;
        xm(i) = xm(i) - h;

        gp = gradf(xp);
        gm = gradf(xm);
        if ~isnumeric(gp) || ~isnumeric(gm) || numel(gp) ~= n || numel(gm) ~= n ...
                || any(~isfinite(gp(:))) || any(~isfinite(gm(:)))
            error('gradf must return a finite vector with n components.');
        end

        H(:, i) = (gp(:) - gm(:)) / (2*h);
    end

    % For a C^2 objective, the true Hessian is symmetric.
    % Centered FD introduces small floating-point asymmetries.
    H = (H + H') / 2;
end
