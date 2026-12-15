
function [f, gradf, Hessf, x0] = assignment_function1(n)

% Initial point
x0 = ones(n, 1);

% Function handles
f = @(x) problem83_value(x, n);
gradf = @(x) problem83_gradient(x, n);
Hessf = @(x) problem83_hessian(x, n);

end


function fx = problem83_value(x, n)

x = x(:);

% Residuals
r = problem83_residual(x, n);

% Objective function
fx = 0.5 * sum(r.^2);

end


function r = problem83_residual(x, n)

x = x(:);

% Boundary conditions: x0 = 0, x(n+1) = 1
x_prev = [0; x(1:end-1)];
x_next = [x(2:end); 1];

% Residuals
r = 2*x + (x + sin(x))/(n+1)^2 ...
    - x_prev - x_next;

end


function J = problem83_jacobian(x, n)

x = x(:);

% Jacobian of the residual vector
main_diag = 2 + (1 + cos(x))/(n+1)^2;
off_diag = -ones(n, 1);

% Sparse tridiagonal matrix
J = spdiags([off_diag, main_diag, off_diag], ...
    [-1, 0, 1], n, n);

end


function g = problem83_gradient(x, n)

x = x(:);

r = problem83_residual(x, n);
J = problem83_jacobian(x, n);

% Gradient of f = 1/2 * norm(r)^2
g = J' * r;

end


function H = problem83_hessian(x, n)

x = x(:);

r = problem83_residual(x, n);
J = problem83_jacobian(x, n);

% Exact Hessian
correction_diag = -sin(x) .* r / (n+1)^2;

H = J' * J + spdiags(correction_diag, 0, n, n);

end
