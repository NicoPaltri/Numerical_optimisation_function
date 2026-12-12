function T = problem16_fletcher_reeves()
% Reproduce the exact-derivative trials, including unsuccessful settings.
% Run with matlab_file and experiments on the MATLAB path.
out = fullfile(fileparts(fileparts(mfilename('fullpath'))),'results');
if ~isfolder(out)
    mkdir(out);
end
rows = cell(0,16);
for n = [2 1000 100000]
    [f,g,~,x0,~,df] = assignment_function2(n);
    % Independent of the iteration: fmin is used only for validation.
    j = (1:n)';
    b = g(zeros(n,1));
    fmin = -sum(b.^2./(j+hypot(j,b)));
    settings = [300 .5 0];
    if n>2
        settings = [settings; 12000 .5 0; 12000 .2 0; 30000 .5 1];
    end
    for setting = settings'
        kmax = setting(1);
        rho = setting(2);
        change = [];
        mode = "direct";
        if setting(3)
            change = df;
            mode = "stable";
        end
        tic;
        r = fletcher_reeves_bcktrck(x0,f,g,kmax,1e-8,1e-4,rho,30,n==2,change);
        seconds = toc;
        rows(end+1,:) = {n,kmax,1e-8,1e-4,rho,30,mode,r.fval,fmin, ...
            r.fval-fmin,r.gradnorm,r.iterations,sum(r.history.restart), ...
            seconds,r.exitflag,r.terminationReason};
        if n==2
            plot_path(f,r.history.xseq,out);
        end
    end
end
T = cell2table(rows,'VariableNames',{'n','kmax','tolgrad','c1','rho','btmax', ...
    'armijo','fval','fmin','gap','gradnorm','iterations','restarts','seconds', ...
    'exitflag','reason'});
writetable(T,fullfile(out,'problem16_fletcher_reeves.csv'));
write_comparison(T,out);
end

function plot_path(f,path,out)
bounds = [min(path,[],2)-.3 max(path,[],2)+.3];
[X,Y] = meshgrid(linspace(bounds(1,1),bounds(1,2),120), ...
    linspace(bounds(2,1),bounds(2,2),120));
fig = figure('Visible','off');
cleanup = onCleanup(@() close(fig));
contour(X,Y,arrayfun(@(x,y) f([x;y]),X,Y),24,'HandleVisibility','off');
hold on
plot(path(1,:),path(2,:),'.-','DisplayName','Fletcher-Reeves');
plot(path(1,1),path(2,1),'ks','MarkerFaceColor','w','DisplayName','Start');
plot(path(1,end),path(2,end),'ro','DisplayName','Final point');
axis equal; xlabel('x_1'); ylabel('x_2');
title('Problem 16: exact gradient, n = 2'); legend('Location','best');
exportgraphics(fig,fullfile(out,'problem16_fletcher_reeves.png'),'Resolution',160);
end

function write_comparison(T,out)
N = readtable(fullfile(out,'problem16_newton_diag.csv'),'TextType','string');
N = N(N.delta==1,:);
rows = cell(0,10);
for i = 1:height(N)
    runs = T(T.n==N.n(i),:);
    % Use the first successful configuration, otherwise the smallest gradient.
    idx = find(runs.exitflag==1,1);
    if isempty(idx)
        [~,idx] = min(runs.gradnorm);
    end
    R = runs(idx,:);
    rows(end+1,:) = {"Modified Newton",N.n(i),N.gradnorm(i),N.iterations(i), ...
        300,N.reason(i),N.seconds(i),N.gap(i),N.exitflag(i),"delta=1"};
    rows(end+1,:) = {"Fletcher-Reeves",R.n,R.gradnorm,R.iterations, ...
        R.kmax,R.reason,R.seconds,R.gap,R.exitflag,R.armijo};
end
C = cell2table(rows,'VariableNames',{'method','n','gradnorm','iterations', ...
    'kmax','reason','seconds','gap','exitflag','configuration'});
writetable(C,fullfile(out,'problem16_exact_comparison.csv'));
end
