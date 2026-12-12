function problem16_fd_study()
% Point 1.1.4, suggested start. Each distinct completed run is checkpointed.
out = fullfile(fileparts(fileparts(mfilename('fullpath'))),'results');
cache = fullfile(out,'problem16_fd_checkpoints');
if ~isfolder(cache), mkdir(cache); end
steps = [1e-4 1e-8 1e-12]; % favor the largest permitted step when successful
attemptFile = fullfile(out,'problem16_fd_attempts.csv');
savedRows = 0;
if isfile(attemptFile)
    savedRows = height(readtable(attemptFile));
end
attempts = table();
configs = table();
for n = [2 1000 100000]
    [f,g,~,x0,d,change] = assignment_function2(n);
    for method = ["Modified Newton","Fletcher-Reeves"]
        newton = method=="Modified Newton";
        kmax = 300; tolgrad = 1e-8; c1 = 1e-4; rho = .5; btmax = 30;
        delta = NaN; armijo = "direct"; restart = "N/A";
        if newton
            delta = 1;
        else
            restart = "non-descent or nonfinite slope";
            if n>2, kmax = 30000; armijo = "stable"; end
        end
        config = table(method,n,kmax,tolgrad,c1,rho,btmax,delta,armijo,restart);
        config.alpha0 = 1;
        configs = [configs; config];
        % NaN denotes an unused FD step. E is the exact reference.
        settings = {"E",NaN,NaN};
        if newton
            for h = steps, settings(end+1,:) = {"A",NaN,h}; end
            for hg = steps
                for hh = steps, settings(end+1,:) = {"B",hg,hh}; end
            end
        else
            settings(end+1,:) = {"A",NaN,NaN};
            for hg = steps, settings(end+1,:) = {"B",hg,NaN}; end
        end
        for i = 1:size(settings,1)
            kind = settings{i,1}; hg = settings{i,2}; hh = settings{i,3};
            grad = g; diagonal = d;
            gradLabel = "exact"; hessLabel = "N/A";
            keyG = "exactG"; keyH = "unused";
            if newton, keyH = "exactH"; hessLabel = "exact"; end
            if kind=="B"
                if newton
                    [grad,~,diagonal] = problem16_fd(n,hg,hh,g);
                else
                    grad = problem16_fd(n,hg,hg,g);
                end
                gradLabel = "FD";
                if sin(hg)/hg ~= 1, keyG = "g"+string(hg); end
                if newton
                    hessLabel = "FD";
                    if (sin(hh/2)/(hh/2))^2 ~= 1, keyH = "b"+string(hh); end
                end
            elseif kind=="A" && newton
                [~,diagonal] = problem16_fd(n,steps(1),hh,g);
                hessLabel = "FD"; keyH = "a"+string(hh);
            end
            runID = replace(method," ","_")+"_"+n+"_"+keyG+"_"+keyH;
            file = fullfile(cache,runID+".mat");
            cached = false;
            if isfile(file)
                data = load(file,'stats','config');
                cached = isequaln(data.config,config);
                stats = data.stats;
            end
            if ~cached
                fprintf('Running %s (%s)\n',runID,kind);
                timer = tic;
                if newton
                    r = modified_newton_diag_bcktrck(x0,f,grad,diagonal, ...
                        kmax,tolgrad,c1,rho,btmax,delta,false);
                else
                    oracle = [];
                    if armijo=="stable", oracle = change; end
                    r = fletcher_reeves_bcktrck(x0,f,grad,kmax,tolgrad,c1,rho, ...
                        btmax,false,oracle);
                end
                seconds = toc(timer);
                [order,orderStatus] = experimental_order(r.history.stepnorm,norm(r.x,inf));
                if r.exitflag~=1, order = NaN; orderStatus = "solver did not converge"; end
                stats = table(r.gradnorm,norm(g(r.x)),r.iterations,r.exitflag, ...
                    r.terminationReason,order,orderStatus,seconds,r.fval, ...
                    'VariableNames',{'gradnorm','exactGradnorm','iterations','exitflag', ...
                    'result','order','orderStatus','seconds','fval'});
                history = r.history;
                tmp = fullfile(cache,'pending.mat');
                save(tmp,'stats','history','config','kind','hg','hh');
                movefile(tmp,file,'f');
            end
            reused = ~isempty(attempts) && any(attempts.runID==runID);
            row = [config table(kind,gradLabel,hg,hessLabel,hh,runID,reused) stats];
            row.gradScheme = gradLabel;
            row.hessScheme = hessLabel;
            if gradLabel=="FD", row.gradScheme = "centered objective, stable"; end
            if hessLabel=="FD"
                if kind=="A"
                    row.hessScheme = "centered exact gradient";
                else
                    row.hessScheme = "centered second objective, stable";
                end
            end
            attempts = [attempts; row];
            % On resume, retain the previous complete prefix on disk.
            if height(attempts)>=savedRows
                write_csv(attempts,attemptFile);
            end
        end
    end
end
write_csv(configs,fullfile(out,'problem16_table2.csv'));
core = {'method','n','gradnorm','iterations','kmax','result','order','seconds','orderStatus'};
write_csv(attempts(attempts.kind=="E",core),fullfile(out,'problem16_table1.csv'));
selected = [];
for n = [2 1000 100000]
    for kind = ["A","B"]
        for method = ["Modified Newton","Fletcher-Reeves"]
            idx = find(attempts.n==n & attempts.method==method & attempts.kind==kind);
            ok = idx(attempts.exitflag(idx)==1 & attempts.exactGradnorm(idx)<=attempts.tolgrad(idx));
            if isempty(ok)
                [~,best] = min(attempts.exactGradnorm(idx)); ok = idx(best);
            end
            selected(end+1) = ok(1);
        end
    end
end
fields = [core(1:2),{'kind','gradLabel','hg','hessLabel','hh'},core(3:end), ...
    {'exactGradnorm','exitflag','runID','reused'}];
write_csv(attempts(selected,fields),fullfile(out,'problem16_table3.csv'));
end

function write_csv(T,path)
tmp = [path '.tmp'];
writetable(T,tmp,'FileType','text','Delimiter',',');
movefile(tmp,path,'f');
end
