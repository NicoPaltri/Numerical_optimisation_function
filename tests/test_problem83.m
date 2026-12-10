function test_problem83()
% Run with tests and matlab_file on the MATLAB path.
for n = [2 7]
    [f,g,H,x0] = assignment_function1(n);
    assert(isequal(x0,ones(n,1)));
    points = [zeros(n,1), x0, linspace(-0.9,1.3,n)', cos((1:n)')];
    worst = [0 0];
    for x = points
        ref = @original_value;
        assert(abs(f(x)-ref(x)) < 1e-12);
        A = H(x);
        assert(issparse(A) && issymmetric(A));
        [row,col] = find(A);
        assert(all(abs(row-col)<=2));
        if n > 2
            assert(all(diag(A,2)==1));
        end
        worst = max(worst,check_derivatives(ref,x,g(x),A));
    end
    fprintf('P83 n=%d: max gradient/Hessian errors %.3g / %.3g\n',n,worst);
end
end

function fx = original_value(x)
n = numel(x);
if n == 2
    r1 = 2*x(1) + (x(1)+sin(x(1)))/9 - x(2);
    r2 = 2*x(2) + (x(2)+sin(x(2)))/9 - x(1) - 1;
    fx = (r1^2+r2^2)/2;
else
    % Centered second difference on a grid with fixed endpoints.
    r = -diff([0; x; 1],2) + (x+sin(x))/(n+1)^2;
    fx = sum(r.^2)/2;
end
end
