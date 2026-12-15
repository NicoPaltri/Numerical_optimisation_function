
clear; clc;

rng(370609);
n = 10;

[f, gradf, Hessf, ~] = assignment_function1(n);

x = randn(n,1);
d = randn(n,1);
d = d / norm(d);

h = 1e-5;

% Directional derivative approximation
df_fd = (f(x+h*d) - f(x-h*d)) / (2*h);
df_exact = gradf(x)' * d;

% Hessian-vector product approximation
Hd_fd = (gradf(x+h*d) - gradf(x-h*d)) / (2*h);
Hd_exact = Hessf(x) * d;

fprintf('Gradient error: %.12e\n', ...
    abs(df_fd - df_exact));

fprintf('Hessian-vector error: %.12e\n', ...
    norm(Hd_fd - Hd_exact));
