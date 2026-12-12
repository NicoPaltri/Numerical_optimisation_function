function test_fletcher_reeves()
% Reconstruct the directions from the recurrence on a convex quadratic.
a = [1;3];
f = @(x) sum(a.*x.^2)/2;
g = @(x) a.*x;
rho = 0.3;
c1 = 1e-4;
r = fletcher_reeves_bcktrck([1;.01],f,g,20,1e-12,c1,rho,30,true);
s = r.history;
assert(r.exitflag==0 && r.iterations==20 && any(s.restart));
assert(size(s.xseq,2)==21 && numel(s.fval)==21);
for k = 1:r.iterations
    x = s.xseq(:,k);
    gx = g(x);
    beta = 0;
    restart = false;
    if k==1
        d = -gx;
    else
        beta = (gx'*gx)/(oldg'*oldg);
        d = -gx + beta*d;
        restart = gx'*d>=0;
        if restart
            d = -gx;
        end
    end
    assert(abs(s.beta(k)-beta)<1e-12*max(1,beta) && s.restart(k)==restart);
    y = s.xseq(:,k+1);
    assert(gx'*d<0 && norm(y-(x+s.alpha(k)*d))<1e-12);
    assert(f(y)<=f(x)+c1*s.alpha(k)*(gx'*d)+eps(f(x)));
    assert(abs(s.alpha(k)-rho^s.bt(k))<eps);
    assert(s.stepnorm(k)==norm(y-x) && s.gradnorm(k+1)==norm(g(y)));
    oldg = gx;
end

% Accept the last allowed reduction; check termination and rollback.
q = @(x) x^2/2;
dq = @(x) x;
run = @(x,f,g,k,c,bt) fletcher_reeves_bcktrck(x,f,g,k,1e-10,c,.5,bt);
r = run(1,q,dq,1,.75,1);
assert(r.exitflag==0 && r.history.bt==1 && isempty(r.history.xseq));
r = run(1,q,dq,1,.75,0);
assert(r.exitflag==-3 && r.x==1 && r.iterations==0);
r = run(0,q,dq,0,c1,0);
assert(r.exitflag==1 && isempty(r.history.beta));
r = run(1,q,dq,1,c1,0);
assert(r.exitflag==1 && r.gradnorm==0 && isequal(r.history.beta,0));
r = run(1,@(x) Inf,dq,5,c1,0);
assert(r.exitflag==-1);
r = run(1,q,@(x) NaN,5,c1,0);
assert(r.exitflag==-1);
r = run(1,q,@(x) realmax,5,c1,0);
assert(r.exitflag==-2);
r = run(1,@(x) 1/x,dq,5,c1,0);
assert(r.exitflag==-3 && r.x==1);
r = run(1,q,@(x) 1/x,5,c1,0);
assert(r.exitflag==-1 && r.x==1 && r.iterations==0);

% The rounded objective hides a failed full step. The difference oracle
% must reject it and accept the final permitted half step.
r = fletcher_reeves_bcktrck(1,@(x) 1e20+x^2/2,dq,1,1e-10,.75,.5,1, ...
    false,@(x,y) (y-x)*(y+x)/2);
assert(r.iterations==1 && r.history.bt==1 && r.x==.5);

% The optional objective difference must retain sign below the ulp of f.
[f,g,~,x0,~,df] = assignment_function2(2);
y = [-.4;2.2];
assert(abs(df(x0,y)-(f(y)-f(x0)))<1e-14);
assert(abs(df(x0,y)+df(y,x0))<1e-14);
[f1,g1,~,x1,~,df1] = assignment_function2(1000);
y1 = x1;
y1(1) = x1(1)-eps;
assert(f1(y1)==f1(x1) && df1(x1,y1)<0);
gx = g1(x1);
assert(abs(df1(x1,y1)-gx(1)*(y1(1)-x1(1)))<1e-28);
r = fletcher_reeves_bcktrck(x0,f,g,300,1e-8,c1,.5,30,true);
assert(r.exitflag==1 && r.gradnorm<=1e-8 && numel(r.x)==2);
fprintf('Passed FR recurrence, restart, Armijo, exits, history and Problem 16 checks.\n');
end
