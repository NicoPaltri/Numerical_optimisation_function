function T = test_modified_newton_diag()
% Run from the project root with matlab_file and tests on the path.
check_solver();
fprintf('Diagonal Newton correctness and failure checks passed.\n');
rows = cell(0,12);
for n = [2 1000 100000]
    [f,g,~,x0,h] = assignment_function2(n);
    % Independent validation only: g(0) is the sine amplitude.
    j = (1:n)';
    b = g(zeros(n,1));
    xmin = -atan2(b,j);
    % Rationalized minimum avoids subtracting nearly equal terms.
    fmin = -sum(b.^2 ./ (j+hypot(j,b)));
    for delta = [1e-6 1]
        tic;
        r = modified_newton_diag_bcktrck(x0,f,g,h,300,1e-8,1e-4, ...
            0.5,30,delta,n==2);
        seconds = toc;
        gap = r.fval-fmin;
        angleError = norm(atan2(sin(r.x-xmin),cos(r.x-xmin)),inf);
        assert(r.exitflag==1 && r.gradnorm<=1e-8);
        assert(abs(gap)<=1e-12*max(1,abs(fmin)) && angleError<1e-8);
        assert(isempty(r.history.xseq)==(n~=2));
        if n==2
            check_history(r,f,g,h,delta);
            if delta==1
                plot_path(f,r.history.xseq,xmin);
            end
        end
        rows(end+1,:) = {n,delta,r.fval,fmin,gap,r.gradnorm, ...
            r.iterations,seconds,max(r.history.tau),angleError, ...
            r.exitflag,r.terminationReason};
    end
end
T = cell2table(rows,'VariableNames',{'n','delta','fval','fmin','gap', ...
    'gradnorm','iterations','seconds','maxShift','angleError','exitflag','reason'});
end

function check_solver()
f = @(x) (x(1)^2+4*x(2)^2)/2;
g = @(x) [x(1);4*x(2)];
h = @(x) [1;4];
run = @(x,k) modified_newton_diag_bcktrck(x,f,g,h,k,1e-10,1e-4,.5,2,1,true);
r = run([1;2],1);
assert(r.exitflag==1 && r.iterations==1 && r.history.tau==0);
check_history(r,f,g,h,1);
r = run([0;0],0);
assert(r.exitflag==1 && r.iterations==0);
r = run([1;2],0);
assert(r.exitflag==0 && r.iterations==0);

% The first curvature is negative at the origin; one shifted step suffices
% to test descent, Armijo and termination at the outer iteration limit.
f = @(x) x(1)^4/4-x(1)^2/2+x(1)+x(2)^2;
g = @(x) [x(1)^3-x(1)+1;2*x(2)];
h = @(x) [3*x(1)^2-1;2];
r = modified_newton_diag_bcktrck([0;0],f,g,h,1,1e-10,1e-4,.5,4,.5,true);
assert(r.exitflag==0 && r.history.tau==1.5);
check_history(r,f,g,h,.5);

% With c1=.75 the full Newton step fails and alpha=.5 passes at equality.
run = @(f,g,h,bt) modified_newton_diag_bcktrck(1,f,g,h,1,1e-10,.75,.5,bt);
f = @(x) x^2/2;
g = @(x) x;
h = @(x) 1;
r = run(f,g,h,1);
assert(r.iterations==1 && r.history.bt==1 && r.history.alpha==.5);
r = run(f,g,h,0);
assert(r.exitflag==-3 && r.x==1 && r.iterations==0);
r = run(@(x) Inf,g,h,1);
assert(r.exitflag==-1);
r = run(f,g,@(x) NaN,1);
assert(r.exitflag==-1);
r = run(f,@(x) realmax,h,1);
assert(r.exitflag==-2);
r = run(@(x) 1/x,g,h,0);
assert(r.exitflag==-3 && r.x==1);
r = run(f,@(x) 1/sqrt(2*x-1),h,1);
assert(r.exitflag==-1 && r.x==1 && r.iterations==0);
end

function check_history(r,f,g,h,delta)
s = r.history;
assert(size(s.xseq,2)==r.iterations+1);
for k = 1:r.iterations
    x = s.xseq(:,k);
    y = s.xseq(:,k+1);
    bk = h(x)+s.tau(k);
    assert(min(bk)>=delta-10*eps(max(abs(bk))));
    % Recover the direction from the observed step. Check its residual
    % with allowances for rounding in the shift and in y-x.
    p = (y-x)/s.alpha(k);
    residual = bk.*p+g(x);
    bound = 32*eps*((abs(h(x))+s.tau(k)).*abs(p) ...
        + abs(bk).*(abs(x)+abs(y))/s.alpha(k) + abs(g(x)));
    assert(all(abs(residual)<=bound));
    slope = g(x)'*p;
    assert(slope<0);
    assert(f(y)<=f(x)+1e-4*s.alpha(k)*slope);
    assert(s.fval(k+1)==f(y) && s.gradnorm(k+1)==norm(g(y)));
    assert(s.stepnorm(k)==norm(y-x) && s.alpha(k)==.5^s.bt(k));
end
end

function plot_path(f,path,xmin)
% Choose the analytical representative nearest to the computed endpoint.
xmin = xmin+2*pi*round((path(:,end)-xmin)/(2*pi));
limits = [min([path xmin],[],2)-.35, max([path xmin],[],2)+.35];
[X,Y] = meshgrid(linspace(limits(1,1),limits(1,2),120), ...
                 linspace(limits(2,1),limits(2,2),120));
Z = arrayfun(@(x,y) f([x;y]),X,Y);
fig = figure('Visible','off');
cleanup = onCleanup(@() close(fig));
contour(X,Y,Z,22,'HandleVisibility','off'); hold on
plot(path(1,:),path(2,:),'-o','DisplayName','Newton steps');
plot(path(1,1),path(2,1),'ks','DisplayName','Start');
plot(path(1,end),path(2,end),'ro','MarkerSize',12,'DisplayName','Final point');
plot(xmin(1),xmin(2),'k+','DisplayName','Analytical minimum');
axis equal; xlabel('x_1'); ylabel('x_2');
title('Problem 16: diagonal Modified Newton');
legend('Location','best');
out = fullfile(fileparts(fileparts(mfilename('fullpath'))),'results');
if ~isfolder(out)
    mkdir(out);
end
exportgraphics(fig,fullfile(out,'problem16_newton_diag.png'),'Resolution',160);
end
