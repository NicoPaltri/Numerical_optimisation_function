function [f, gradf, Hessf, x0, hessdiag] = assignment_function2(n)
% Tailored Problem 16 from Appendix A.2, with team parameter p = 3.
% Hessf returns a sparse matrix. The optional fifth output evaluates
% its diagonal directly for componentwise Newton steps.
validateattributes(n, {'double'}, {'scalar','integer','finite','>=',2});
p = 3;
j = (1:n)';
gamma = 1 + (0.5*p ./ (9 + j.^2)) .* (1 + 0.2*(-1).^(p+j));

% Collect the shifted sine terms. At the last index only i = n-1
% contributes, with a negative sign.
b = 2*gamma;
b(n) = -(n-1)*gamma(n);
x0 = ones(n,1);
% 2*sin(t/2)^2 evaluates 1-cos(t) accurately near zero.
f = @(x) sum(2*j .* sin(x(:)/2).^2 + b .* sin(x(:)));
gradf = @(x) j .* sin(x(:)) + b .* cos(x(:));
hessdiag = @(x) j .* cos(x(:)) - b .* sin(x(:));
Hessf = @(x) spdiags(hessdiag(x), 0, n, n);
end
