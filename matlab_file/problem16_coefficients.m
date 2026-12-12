function [j,b] = problem16_coefficients(n)
% Weights in the separable objective of Appendix A.2.
validateattributes(n, {'double'}, {'scalar','integer','finite','>=',2});
p = 3;
j = (1:n)';
gamma = 1 + (0.5*p ./ (9 + j.^2)) .* (1 + 0.2*(-1).^(p+j));

% Collect the shifted sine terms. At the last index only i = n-1
% contributes, with a negative sign.
b = 2*gamma;
b(n) = -(n-1)*gamma(n);
end
