function problem16_topview(out)
% One figure, two starting points and three derivative configurations.
folder = fullfile(out,'problem16_random_checkpoints');
methods = ["Modified_Newton","Fletcher-Reeves"];
labels = ["Suggested start","Random start"];
titles = ["Exact derivatives","Exact gradient, FD Hessian","FD gradient, FD Hessian"];
runs = readtable(fullfile(out,'problem16_fd_attempts.csv'),'TextType','string');
cases = ["E","A","B"];
paths = cell(2,3,2);
for m = 1:2
    for c = 1:3
        idx = runs.n==2 & replace(runs.method," ","_")==methods(m) & runs.kind==cases(c);
        key = runs.runID(find(idx,1));
        s = load(fullfile(folder,"paths_"+key+".mat"));
        paths{1,c,m} = s.suggested;
        paths{2,c,m} = s.random;
    end
end
[j,b] = problem16_coefficients(2);
fig = figure('Visible','off','Color','white','Position',[60 60 1460 940]);
cleanup = onCleanup(@() close(fig));
tiles = tiledlayout(fig,2,3,'TileSpacing','compact','Padding','compact');
navy = [0.05 .25 .54]; red = [.81 .24 .08];
for row = 1:2
    points = [paths{row,:,:}];
    lo = min(points,[],2); hi = max(points,[],2);
    radius = .61*max(hi-lo); center = (hi+lo)/2;
    grid = linspace(-radius,radius,220);
    [X,Y] = meshgrid(center(1)+grid,center(2)+grid);
    Z = j(1)*(1-cos(X))+b(1)*sin(X)+j(2)*(1-cos(Y))+b(2)*sin(Y);
    for c = 1:3
        ax = nexttile(tiles);
        contour(ax,X,Y,Z,19,'LineColor',[.77 .81 .84],'LineWidth',.7);
        hold(ax,'on');
        N = paths{row,c,1}; F = paths{row,c,2};
        assert(isequal(N(:,1),F(:,1)));
        fr = plot(F(1,:),F(2,:),'.-','Color',red,'LineWidth',1.25,'MarkerSize',10);
        mn = plot(N(1,:),N(2,:),'-o','Color',navy,'MarkerSize',4,'LineWidth',1.7);
        start = plot(N(1,1),N(2,1),'ks','MarkerFaceColor','k','MarkerSize',7);
        lastN = plot(N(1,end),N(2,end),'o','Color',navy,'MarkerSize',12,'LineWidth',1.8);
        lastF = plot(F(1,end),F(2,end),'+','Color',red,'MarkerSize',9,'LineWidth',2);
        axis equal tight; box on
        set(ax,'FontSize',11,'TickDir','out','XColor',[.2 .24 .29],'YColor',[.2 .24 .29]);
        if row==1, title(titles(c),'FontSize',14); end
        if c==1, ylabel({char(labels(row)),'x_2'},'FontWeight','bold'); end
        if row==2, xlabel('x_1'); end
    end
end
leg = legend([mn fr start lastN lastF],{'Modified Newton','Fletcher-Reeves', ...
    'Starting point','Newton endpoint','FR endpoint'}, ...
    'Orientation','horizontal','Box','off','FontSize',12);
leg.Layout.Tile = 'south';
title(tiles,'Problem 16   |   Optimization paths in two dimensions','FontSize',17);
subtitle(tiles,'Fletcher-Reeves uses the gradient only. All active FD steps are 10^{-4}.','FontSize',12);
exportgraphics(fig,fullfile(out,'problem16_topview.png'),'Resolution',180);
end
