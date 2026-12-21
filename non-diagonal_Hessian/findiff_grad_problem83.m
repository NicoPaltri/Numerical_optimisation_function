function g = findiff_grad_problem83(x, h)
% FINDIFF_GRAD_PROBLEM83  Centered finite-difference gradient for Problem 83.
%
%   g = findiff_grad_problem83(x,h)
%
% Uses centered differences of the scalar objective f(x)=1/2*sum_i r_i(x)^2.
% Since x(j) affects only r(j-1), r(j), and r(j+1), the common unaffected
% terms cancel. Only at most three residual components are evaluated per
% coordinate, so the cost is O(n), instead of O(n^2) for n calls to a full
% O(n) objective. No analytic gradient is used.
%
% Boundary convention: x(0)=0 and x(n+1)=1.

    if ~isvector(x) || isempty(x)
        error('x must be a nonempty vector.');
    end
    if ~isscalar(h) || ~isreal(h) || ~isfinite(h) || h <= 0
        error('h must be a positive, finite, real scalar.');
    end

    x = x(:);
    n = numel(x);
    g = zeros(n,1);

    % Residual rows changed when coordinate j is perturbed.
    for j = 1:n
        rows = max(1,j-1):min(n,j+1);

        r0 = residual_entries(x, rows, n, j, 0);
        rp = residual_entries(x, rows, n, j, h);
        rm = residual_entries(x, rows, n, j, -h);

        % Equivalent to (f(x+h*e_j)-f(x-h*e_j))/(2*h),
        % after cancelling unaffected residual terms. Factoring the
        % difference of squares avoids subtracting two nearly equal f's.
        deltaPlus  = sum((rp-r0).*(rp+r0));
        deltaMinus = sum((rm-r0).*(rm+r0));
        g(j) = (deltaPlus-deltaMinus)/(4*h);
    end
end

function r = residual_entries(x, rows, n, j, shift)
% Compute only the requested components of the Problem 83 residual.
    rows = rows(:); % Keep all residual-related vectors as columns.
    xrow = x(rows);
    xprev = zeros(size(rows));
    xnext = ones(size(rows));

    hasPrev = rows > 1;
    hasNext = rows < n;
    xprev(hasPrev) = x(rows(hasPrev)-1);
    xnext(hasNext) = x(rows(hasNext)+1);

    % Apply the perturbation only to local copies of affected entries.
    xrow(rows == j) = xrow(rows == j) + shift;
    xprev(rows + 1 == j) = xprev(rows + 1 == j) + shift;
    xnext(rows - 1 == j) = xnext(rows - 1 == j) + shift;

    r = 2*xrow + (xrow + sin(xrow))/(n+1)^2 - xprev - xnext;
end
