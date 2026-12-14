function plot_figures(folder)
% Report figures from the fusion outputs. Run after python -m perception.run and
% python -m perception.fusion.stress, with the repository root as the current folder:
%   addpath('perception/fusion'); plot_figures
% Writes PNG (200 dpi) and vector PDF files to data/processed/fusion/figures.
if nargin == 0
    folder = fullfile(fileparts(mfilename('fullpath')), '..','data','processed','fusion');
end
dest = fullfile(folder, 'figures');
if ~isfolder(dest), mkdir(dest); end
R = readtable(fullfile(folder,'fusion_report.csv'),'TextType','string');
T = readtable(fullfile(folder,'robustness.csv'),'TextType','string');
ids = cellstr(R.order_id); n = numel(ids);
A = [R.probability R.degree R.severity];
A(isnan(A)) = 0;
teal = [0.015 0.47 0.45]; ink = [0.08 0.20 0.28]; orange = [0.78 0.32 0.14];
blue = [0.24 0.45 0.69]; gold = [0.87 0.62 0.22];
f = canvas();
ax = axes(f,'Position',[.085 .16 .865 .67]);
bars = bar(ax,1:n,A,.86,'EdgeColor','none');
bars(1).FaceColor = blue; bars(2).FaceColor = [0.65 0.77 0.79]; bars(3).FaceColor = teal;
set(ax,'XTick',1:n,'XTickLabel',ids,'YTick',0:.2:1,'YGrid','on');
ylim(ax,[0 1.12]); xlim(ax,[.45 n+.55]); ylabel(ax,'归一化分数');
yline(ax,.7,'--','Color',orange,'LineWidth',1.3);
yline(ax,.4,'--','Color',[.55 .4 .1],'LineWidth',1.3);
text(ax,bars(3).XEndPoints, A(:,3)+.043,compose('%.2f',A(:,3)), ...
    'HorizontalAlignment','center','FontWeight','bold','Color',teal,'FontSize',10);
legend(ax,bars,{'异常概率 P','程度 D','严重度 P × D'},'Orientation','horizontal', ...
    'Box','off','Location','northoutside','FontSize',12);
heading(f,'01    工单严重度   /   异常概率与程度',ink);
foot(f,'虚拟设施的 10 条工单   ·   虚线标出严重度 0.40 和 0.70 的分级界线   ·   程度参考值未按实测损伤标定');
saveplot(f,dest,'01_severity');

f = canvas();
heading(f,'02    模态冲突   /   哪些异常会漏过复核？',ink);
keys = ["S100","S010","S001","S110","S101","S011","S111"];
labels = {'仅视觉','仅听觉','仅振动','视觉＋听觉','视觉＋振动','听觉＋振动','三源异常'};
[ok,idx] = ismember(keys,T.scenario); assert(all(ok));
g = T(idx,:);
ax = axes(f,'Position',[.155 .17 .75 .65]);
b = barh(ax,[g.tp g.fn-g.missed_without_review g.missed_without_review],.63,'stacked','EdgeColor','none');
b(1).FaceColor = teal; b(2).FaceColor = gold; b(3).FaceColor = orange;
set(ax,'YDir','reverse','YTick',1:7,'YTickLabel',labels,'XGrid','on');
xlim(ax,[0 1000]); xlabel(ax,'模拟案例数');
for i=1:7
    text(ax,1018,i,string(g.missed_without_review(i)),'Color',orange,'FontWeight','bold');
    if g.tp(i)>45
        text(ax,g.tp(i)/2,i,string(g.tp(i)),'HorizontalAlignment','center','Color','w','FontWeight','bold');
    end
end
legend(ax,b,{'已检出（含待复核）','漏检但进入复核','漏检且未复核（右侧数字）'},...
    'Box','off','Location','northoutside','Orientation','horizontal','FontSize',12);
foot(f,'每组有放回抽取 1,000 例   ·   任一来源异常记为阳性   ·   按异常概率 P ≥ 0.50 判为检出   ·   全正常组见结果表');
saveplot(f,dest,'02_conflict');

f = canvas();
heading(f,'03    数据缺失与干扰   /   检出和复核的变化',ink);
keys = ["keep_111","keep_011","keep_101","keep_110","visual","audio","vibration","joint"];
labels = {'三源完整','缺视觉','缺听觉','缺振动','图像模糊','音频加噪','振动缺半日','联合干扰'};
[ok,idx] = ismember(keys,T.scenario); assert(all(ok));
g = T(idx,:);
for k=1:2
    if k == 1
        x = g.recall*100; c = teal; limits = [95 100.6]; caption = '异常召回率（%）';
    else
        x = g.review_rate*100; c = blue; limits = [0 45]; caption = '人工复核率（%）';
    end
    ax = axes(f,'Position',[.14+(k-1)*.46 .16 .365 .655]);
    hold(ax,'on');
    for i=1:8
        plot(ax,[x(1) x(i)],[i i],'-','Color',[.73 .8 .82],'LineWidth',2.5);
        plot(ax,x(i),i,'o','MarkerSize',9,'MarkerFaceColor',c,'MarkerEdgeColor','none');
        text(ax,x(i)+diff(limits)*.03,i,sprintf('%.2f',x(i)),'Color',ink,'FontWeight','bold','FontSize',11,...
            'BackgroundColor','white','Margin',1);
    end
    xline(ax,x(1),'--','Color',c); xlim(ax,limits); ylim(ax,[.5 8.5]);
    set(ax,'YDir','reverse','YTick',1:8,'YTickLabel',labels,'XGrid','on');
    if k==2, set(ax,'YTickLabel',{}); end
    title(ax,caption,'Color',ink);
end
foot(f,'虚线为三源完整时的结果   ·   各条件复用同一批 4,000 个模拟组合，其中全正常与全异常各 2,000 例');
saveplot(f,dest,'03_robustness');
end

function f=canvas()
f = figure('Visible','off','Color','white','Units','pixels','Position',[60 60 1180 660]);
set(f,'DefaultAxesFontName','Microsoft YaHei','DefaultTextFontName','Microsoft YaHei',...
    'DefaultAxesFontSize',12,'DefaultAxesBox','off','DefaultAxesTickLength',[0 0], ...
    'DefaultAxesXColor',[.16 .28 .34],'DefaultAxesYColor',[.16 .28 .34]);
end
function heading(f,s,c)
annotation(f,'textbox',[.04 .88 .94 .105],'String',s,'FontName','Microsoft YaHei',...
    'FontWeight','bold','FontSize',19,'Color',c,'EdgeColor','none','VerticalAlignment','middle');
end
function foot(f,s)
annotation(f,'textbox',[.04 .005 .94 .075],'String',s,'FontName','Microsoft YaHei',...
    'FontSize',11,'Color',[.3 .4 .45],'EdgeColor','none','VerticalAlignment','middle');
end
function saveplot(f,dest,name)
exportgraphics(f,fullfile(dest,[name '.png']),'Resolution',200,'BackgroundColor','white');
exportgraphics(f,fullfile(dest,[name '.pdf']),'ContentType','vector','BackgroundColor','white');
close(f);
end
