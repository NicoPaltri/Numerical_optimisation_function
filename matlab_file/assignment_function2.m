function [f, gradf, Hessf, x0, hessdiag, fchange] = assignment_function2(n)
% Tailored Problem 16 from Appendix A.2, with team parameter p = 3.
% Hessf returns a sparse matrix. The optional fifth output evaluates
% its diagonal directly for componentwise Newton steps. The sixth output
% evaluates f(y)-f(x) using trigonometric difference identities.
[j,b] = problem16_coefficients(n);
x0 = ones(n,1);
% 2*sin(t/2)^2 evaluates 1-cos(t) accurately near zero.
f = @(x) sum(2*j .* sin(x(:)/2).^2 + b .* sin(x(:)));
gradf = @(x) j .* sin(x(:)) + b .* cos(x(:));
hessdiag = @(x) j .* cos(x(:)) - b .* sin(x(:));
fchange = @(x,y) sum(2*sin((y(:)-x(:))/2) .* ...
    (j.*sin((y(:)+x(:))/2) + b.*cos((y(:)+x(:))/2)));
Hessf = @(x) spdiags(hessdiag(x), 0, n, n);
end
