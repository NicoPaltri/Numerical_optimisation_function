function g = findiff_grad(f, x, h, type)
% FINDIFF_GRAD  Approximate the gradient using finite differences.
%
%   g = findiff_grad(f, x, h, type)
%
% Inputs:
%   f    : function handle, f: R^n -> R
%   x    : point in R^n
%   h    : positive finite-difference step
%   type : 'fw' (forward, default) or 'c' (centered)
%
% Output:
%   g    : n-by-1 column vector approximating grad f(x)
%
% Reference: Della Santa, Laboratory Notes, Section 6.1 (eqs. 36-37).

    if nargin < 4 || isempty(type)
        type = 'fw';
    end
    if ~isa(f, 'function_handle')
        error('f must be a function handle.');
    end
    if ~isvector(x) || isempty(x)
        error('x must be a nonempty vector.');
    end
    if ~isscalar(h) || ~isreal(h) || ~isfinite(h) || h <= 0
        error('h must be a positive, finite, real scalar.');
    end
    if isstring(type) && isscalar(type)
        type = char(type);
    end
    if ~ischar(type)
        error('type must be ''fw'' or ''c''.');
    end

    x = x(:);
    n = numel(x);
    g = zeros(n, 1);

    switch lower(type)
        case 'fw'  % Forward differences: (f(x+h*e_i)-f(x))/h
            fx = f(x); % Evaluate f(x) only once.
            for i = 1:n
                xp = x;
                xp(i) = xp(i) + h;
                g(i) = (f(xp) - fx) / h;
            end

        case 'c'   % Centered differences: (f(x+h*e_i)-f(x-h*e_i))/(2*h)
            for i = 1:n
                xp = x;
                xm = x;
                xp(i) = xp(i) + h;
                xm(i) = xm(i) - h;
                g(i) = (f(xp) - f(xm)) / (2*h);
            end

        otherwise
            error('Unknown type. Use ''fw'' or ''c''.');
    end
end
