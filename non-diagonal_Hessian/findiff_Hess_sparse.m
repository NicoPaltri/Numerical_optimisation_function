function [H, nGradEval] = findiff_Hess_sparse(gradf, x, h, dim)
% FINDIFF_HESS_SPARSE  Centered finite differences of the EXACT gradient.
%
%   [H, nGradEval] = findiff_Hess_sparse(gradf, x, h, dim)
%
% Inputs:
%   gradf : handle to the exact gradient, gradf(x) in R^dim
%   x     : evaluation point (dim components)
%   h     : positive finite-difference step
%   dim   : problem dimension; optional (defaults to numel(x))
%
% Outputs:
%   H         : sparse, symmetric finite-difference Hessian
%   nGradEval : number of gradient evaluations (2*min(dim,5))
%
% IMPORTANT: This implementation assumes the known PENTADIAGONAL Hessian
% pattern of Problem 83: H(i,j) = 0 if abs(i-j) > 2.
% It must not be used unchanged for an objective with another sparsity
% pattern. No exact Hessian entries are used to compute H.
%
% We partition columns into five disjoint groups (indices 1:5:dim,
% 2:5:dim, ..., 5:5:dim). Within a group, two different columns never
% contribute to the same Hessian row because their distance is >= 5.
% A centered difference of the exact gradient with a *group perturbation*
% therefore recovers all nonzero entries of that group simultaneously.
%
% Ref.: Della Santa, Laboratory Notes, Sec. 6.3, eq. (41),
%       Sec. 6.4, Exercises 6.4 and 6.6.

    if ~isa(gradf, 'function_handle')
        error('gradf must be a function handle.');
    end
    if ~isnumeric(x) || ~isreal(x) || ~isvector(x) || ...
            isempty(x) || any(~isfinite(x(:)))
        error('x must be a nonempty finite real vector.');
    end
    x = x(:);

    if nargin < 4 || isempty(dim)
        dim = numel(x);
    end
    if ~isnumeric(dim) || ~isscalar(dim) || ~isfinite(dim) || ...
            dim < 1 || dim ~= floor(dim) || dim ~= numel(x)
        error('dim must be a positive integer equal to numel(x).');
    end
    if ~isnumeric(h) || ~isreal(h) || ~isscalar(h) || ...
            ~isfinite(h) || h <= 0
        error('h must be a positive finite real scalar.');
    end

    % At most 5*dim entries (the exact pentadiagonal pattern has 5*dim-6
    % entries when dim >= 2). Triplets avoid allocating a dense dim-by-dim
    % array, even for dim = 100000.
    I = zeros(5*dim, 1);
    J = zeros(5*dim, 1);
    V = zeros(5*dim, 1);
    pos = 0;
    nGradEval = 0;

    for group = 1:min(5, dim)
        cols = group:5:dim;

        % Perturb several independent columns at once.
        shift = zeros(dim, 1);
        shift(cols) = h;

        gp = gradf(x + shift);
        gm = gradf(x - shift);
        nGradEval = nGradEval + 2;

        if ~isnumeric(gp) || ~isnumeric(gm) || ...
                ~isreal(gp) || ~isreal(gm) || ...
                numel(gp) ~= dim || numel(gm) ~= dim || ...
                any(~isfinite(gp(:))) || any(~isfinite(gm(:)))
            error('gradf must return a finite real vector of dim elements.');
        end

        diffGrad = (gp(:) - gm(:)) / (2*h);

        % H(i,j) may be nonzero only when |i-j| <= 2.
        % Each row i receives at most one contribution from this group.
        for offset = -2:2
            rows = cols + offset;
            valid = (rows >= 1) & (rows <= dim);
            rows = rows(valid);
            theseCols = cols(valid);
            count = numel(rows);

            slot = (pos+1 : pos+count).';
            I(slot) = rows(:);
            J(slot) = theseCols(:);
            V(slot) = diffGrad(rows(:));
            pos = pos + count;
        end
    end

    H = sparse(I(1:pos), J(1:pos), V(1:pos), dim, dim);

    % The true Hessian is symmetric (f is C^2). This also removes the tiny
    % numerical asymmetry introduced by centered finite differences.
    H = (H + H') / 2;
end
