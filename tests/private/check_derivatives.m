function errors = check_derivatives(value, x, g, H)
% Small test problems only. Differentiate the independent scalar objective.
% Complex steps give first derivatives without subtractive cancellation.
% Centered real differences of those derivatives check every Hessian column.
n = numel(x);
step = 1e-4;
gref = complex_gradient(value, x);
Href = zeros(n);
for j = 1:n
    dx = zeros(n,1);
    dx(j) = step;
    Href(:,j) = (complex_gradient(value,x+dx) ...
               - complex_gradient(value,x-dx))/(2*step);
end
errors = [norm(g-gref,inf), norm(H-Href,inf)];
assert(errors(1) < 1e-11 && errors(2) < 1e-7, ...
    'Derivative mismatch: gradient %.3g, Hessian %.3g.', errors);
end

function g = complex_gradient(value, x)
step = 1e-20;
g = zeros(size(x));
for j = 1:numel(x)
    z = x;
    z(j) = z(j) + 1i*step;
    g(j) = imag(value(z))/step;
end
end
