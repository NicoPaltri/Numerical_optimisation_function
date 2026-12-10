function test_problem16()
% Verify the separable implementation against the shifted sum in A.2.
for n = [2 7]
    [f,g,H,x0,d] = assignment_function2(n);
    assert(isequal(x0,ones(n,1)));
    worst = [0 0];
    points = [zeros(n,1), x0, linspace(-0.9,1.3,n)', cos((1:n)')];
    for x = points
        assert(abs(f(x)-original_value(x)) < 1e-12);
        A = H(x);
        assert(issparse(A) && isdiag(A) && isequal(diag(A),d(x)));
        worst = max(worst,check_derivatives(@original_value,x,g(x),A));
    end
    % Extract sine amplitudes independently by probing one axis at a time.
    b = zeros(n,1);
    for j = 1:n
        x = zeros(n,1);
        x(j) = pi/2;
        b(j) = (original_value(x)-original_value(-x))/2;
    end
    if n == 2
        assert(norm(b-[2*1.18; -(1+1.2/13)],inf)<1e-12);
    end
    j = (1:n)';
    xmin = -atan2(b,j);
    fmin = sum(j-hypot(j,b));
    assert(abs(f(xmin)-fmin)<1e-12 && norm(g(xmin),inf)<1e-12);
    assert(all(d(xmin)>0));
    fprintf('P16 n=%d: max gradient/Hessian errors %.3g / %.3g\n',n,worst);
end
for n = [2 1000 100000]
    [f,g,H,x0] = assignment_function2(n);
    tic;
    fx = f(x0);
    gx = g(x0);
    A = H(x0);
    elapsed = toc;
    assert(isfinite(fx) && isequal(size(gx),[n 1]) && all(isfinite(gx)));
    assert(issparse(A) && isequal(size(A),[n n]) && isdiag(A));
    assert(nnz(A)==n && all(isfinite(nonzeros(A))));
    fprintf('P16 n=%d: f,g,H %.6f s, nnz(H)=%d\n',n,elapsed,nnz(A));
end
end

function fx = original_value(x)
% Literal evaluation of equations (1)-(2), with both endpoints padded.
n = numel(x);
p = 3;
z = [0; x; 0];
gamma = ones(n+2,1);
for i = 1:n
    gamma(i+1) = 1 + 0.5*p/(9+i^2)*(1+0.2*(-1)^(p+i));
end
fx = 0;
for i = 1:n
    fx = fx + i*(1-cos(z(i+1)) + gamma(i)*sin(z(i)) ...
                                  - gamma(i+2)*sin(z(i+2)));
end
end
