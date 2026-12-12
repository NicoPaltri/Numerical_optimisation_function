function T = test_problem16_fd()
% Independent exact references; keep literal stencils for cancellation data.
rows = {};
for n = [2 7 1000 100000]
    [~,g,~,x0,d] = assignment_function2(n);
    for point = 1:3
        switch point
            case 1, x = x0;
            case 2, x = sin((1:n)');
            case 3, x = zeros(n,1);
        end
        for h = [1e-12 1e-8 1e-4]
            for stable = [false true]
                [gf,ha,hb] = problem16_fd(n,h,h,g,stable);
                handles = {gf,ha,hb};
                names = ["gradient","hessianA","hessianB"];
                for i = 1:3
                    if i==2 && stable, continue; end % identical stencil
                    if i==1, ref = g(x); else, ref = d(x); end
                    timer = tic; v = handles{i}(x); seconds = toc(timer);
                    assert(isequal(size(v),[n 1]) && all(isfinite(v)));
                    err = norm(v-ref,inf); rel = err/norm(ref,inf);
                    if stable || h==1e-4
                        assert(rel<2e-6,'Unexpected structured FD error.');
                    end
                    if stable && h~=1e-4
                        % In double both stencil weights are exactly one.
                        assert(isequal(v,ref));
                    elseif stable && h==1e-4
                        % Check the resolvable O(h^2) truncation, including its sign.
                        coeff = 1/6;
                        if i==3, coeff = 1/12; end
                        assert(norm(v-ref+coeff*h^2*ref,inf)<8*eps(norm(ref,inf)));
                    end
                    rows(end+1,:) = {n,point,h,names(i),stable,err,rel, ...
                        seconds,numel(v),nnz(v),i~=1};
                end
            end
        end
    end
end
% Check independence of steps and coordinates on a small mixed-sign point.
[~,g] = assignment_function2(7);
x = sin((1:7)');
[grad,ha,hb] = problem16_fd(7,1e-4,1e-8,g);
[gradRef,~,~] = problem16_fd(7,1e-4,1e-4,g);
[~,haRef,hbRef] = problem16_fd(7,1e-8,1e-8,g);
assert(isequal(grad(x),gradRef(x)) && isequal(ha(x),haRef(x)) ...
    && isequal(hb(x),hbRef(x)));
for fun = {grad,ha,hb}
    v = fun{1}(x);
    for j = 1:7
        y = x; y(j) = y(j)+0.1;
        changed = find(fun{1}(y)~=v);
        assert(isequal(changed,j));
    end
end
% Case B must also work if the exact gradient callback is unavailable.
unavailable = @(x) error('Unexpected exact-gradient evaluation');
[gf,~,hf] = problem16_fd(7,1e-4,1e-8,unavailable);
assert(isequal(gf(x),grad(x)) && isequal(hf(x),hb(x)));
T = cell2table(rows,'VariableNames',{'n','point','h','quantity','stable', ...
    'absErrorInf','relErrorInf','seconds','storedEntries','nonzeros','diagonal'});
out = fullfile(fileparts(fileparts(mfilename('fullpath'))),'results');
writetable(T,fullfile(out,'problem16_fd_validation.csv'));
assert(abs(experimental_order(.5.^(1:10),1)-1)<1e-12);
assert(abs(experimental_order(.8.^(2.^(0:6)),1)-2)<1e-12);
assert(isnan(experimental_order([1 .5 .25],1)));
assert(isnan(experimental_order([1 .5 .25 .125 0],1)));
assert(isnan(experimental_order([1 .7 .8 .6 .5],1)));
end
