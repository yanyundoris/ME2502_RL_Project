"""Recreate publication-style figures 2–6 from source_report.md.
All result data are parsed from the supplied report, with the narrative-only
confidence and initial-SFT values checked against exact source phrases.
No confidence intervals are plotted; the manuscript retains its original statistics.
"""
from pathlib import Path
import re, csv, json
from decimal import Decimal
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
P = ROOT/'figures'; P.mkdir(exist_ok=True)
source = (ROOT/'source_report.md').read_text(encoding='utf-8')
B='#0072B2'; O='#E69F00'; G='#7F7F7F'; T='#009E73'; V='#CC79A7'; K='#30363D'; L='#D9DEE3'; SOFT='#F4F6F8'
plt.rcParams.update({'font.family':'Arimo','font.size':8.5,'axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.65,'axes.labelsize':8.5,
 'axes.titlesize':9,'axes.titleweight':'bold','pdf.fonttype':42,'svg.fonttype':'none',
 'text.color':K,'axes.labelcolor':K,'xtick.color':K,'ytick.color':K,'axes.edgecolor':G,
 'xtick.labelsize':8,'ytick.labelsize':8.3,'xtick.major.size':3,'ytick.major.size':0,
 'legend.fontsize':8.2,'mathtext.fontset':'dejavusans','savefig.facecolor':'white'})

def read_table(header):
    lines=source.splitlines(); i=next(i for i,s in enumerate(lines) if s.startswith(header))
    out=[]
    for s in lines[i+2:]:
        if not s.startswith('|'): break
        out.append([c.strip().replace('**','') for c in s.strip().strip('|').split('|')])
    return out

def num(s): return Decimal(s.replace(',',''))
q1=read_table('| 模型 | Typed ECE');q2=read_table('| 领域 | 决策数');q3=read_table('| 测试集 | SFT（停止训练）')
assert len(q1)==5 and len(q2)==11 and len(q3)==4
assert [r[0] for r in q1]==['SFT 基线','历史 RL-v1（三轮）','RL2CE（五轮）','RLCD（五轮）','RL2Brier（五轮）']
assert [r[0] for r in q2[:9]]==['基础分类','代码相关性','对话','游戏','质量评判','专业任务','路由','安全','社会判断']
assert [r[0] for r in q3]==['Typed','jev-bench 三源等权','JevAlt','S1-Arena 九领域等权']
Q1=np.array([[float(num(x)) for x in r[1:]] for r in q1]); Q2=np.array([[float(num(x)) for x in r[2:]] for r in q2]); Q3=np.array([[float(num(x)) for x in r[1:]] for r in q3]); N=[int(num(r[1])) for r in q2[:9]]
assert sum(N)==6089
# Check narrative-only numbers and protocol constants; do not infer missing values.
for phrase in ['高 3.40 个百分点，RLCD 高 4.25 个百分点','分别高 2.57 和 3.45 个百分点','分别为 64.40% 和 64.77%','77.90% 和 76.70%','领域等权 Brier 为 **0.227742**','累计 60,000 次曝光和 940 次更新','720,000 次曝光和 11,250 次更新','360,000 次曝光和 5,625 次更新']:
    assert phrase in source, f'Missing source phrase: {phrase}'
conf=np.array([[3.40,4.25],[2.57,3.45],[64.40-77.90,64.77-76.70]])
initial=.227742

def save(fig,name):
    for ext in ['pdf','svg']:
        fig.savefig(P/f'{name}.{ext}',facecolor='white')
    fig.savefig(P/f'{name}.png',dpi=240,facecolor='white'); plt.close(fig)

def panel(ax,letter,title):
    ax.set_title(f'({letter})  {title}',loc='left',pad=13,fontsize=9,weight='bold')

def style(ax,zero=False):
    ax.set_axisbelow(True);ax.grid(axis='x',color=L,linewidth=.55)
    ax.tick_params(axis='y',pad=5);ax.tick_params(axis='x',pad=2)
    if zero: ax.axvline(0,c=G,lw=.8,zorder=1)

def legend(fig, items, y=.02, **kw):
    hs=[Line2D([0],[0],marker=m,markersize=5.2,linestyle='none',markerfacecolor=c,markeredgecolor=c,label=s) for s,c,m in items]
    fig.legend(handles=hs,loc='lower center',bbox_to_anchor=(.5,y),ncol=len(hs),frameon=False,handletextpad=.35,columnspacing=1.1,borderaxespad=0,**kw)

def signed(v, digits=2): return f'{v:+.{digits}f}'.replace('-', '−')

def delta(a, y, x, digits=2, *,label=True):
    col=O if x<0 else B
    a.hlines(y,0,x,color=col,lw=1.5,alpha=.75,zorder=2)
    a.scatter([x],[y],s=24,c=col,zorder=3,edgecolor='white',linewidth=.45)
    if label: a.annotate(signed(x,digits),(x,y),xytext=(4 if x>=0 else -4,0),textcoords='offset points',ha='left' if x>=0 else 'right',va='center',fontsize=8,color=K)

def sides(ax,left='RLCD lower',right='CE lower'):
    ax.text(.02,1.015,left,transform=ax.transAxes,ha='left',va='bottom',fontsize=8,color=O)
    ax.text(.98,1.015,right,transform=ax.transAxes,ha='right',va='bottom',fontsize=8,color=B)

# Fig 2. Protocol diagram: consistent rows, parent checkpoint, branches and budgets.
def node(ax,x,y,w,h,txt,col=G,fs=8.5,weight='normal',fc=None):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.006,rounding_size=.012',ec=col,fc=fc or mpl.colors.to_rgba(col,.065),lw=.9))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,weight=weight,linespacing=1.25)
def arr(ax,x1,y1,x2,y2,col=G):
    ax.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='-|>',color=col,lw=.8,mutation_scale=8,shrinkA=0,shrinkB=0))
def branch(ax,x1,y0,xsplit,x2,ys):
    ax.plot([x1,xsplit],[y0,y0],c=G,lw=.8); ax.plot([xsplit,xsplit],[min([y0]+ys),max([y0]+ys)],c=G,lw=.8)
    for yy in ys: arr(ax,xsplit,yy,x2,yy)
# A single comparison layout: identical columns expose the two questions,
# rather than presenting two seemingly independent training pipelines.
fig=plt.figure(figsize=(5.5,2.94)); a=fig.add_axes([.018,.025,.964,.95]);a.set(xlim=(0,396),ylim=(0,210));a.axis('off')
def card(x,y,w,h,label,col=G,fs=8.6,weight='normal',fill=.075,ls='-'):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=3',ec=col,fc=mpl.colors.to_rgba(col,fill),lw=.85,linestyle=ls))
    a.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=fs,weight=weight,linespacing=1.15)
def arrow(x1,y1,x2,y2,col=G):
    a.annotate('',(x2,y2),(x1,y1),arrowprops=dict(arrowstyle='-|>',color=col,lw=.8,mutation_scale=7,shrinkA=0,shrinkB=0))
# Common column headings. Stop is deliberately outside the matched training group.
a.text(50,202,'SFT parent',ha='center',va='center',fontsize=8.6,weight='bold')
a.text(141,202,'Retain',ha='center',va='center',fontsize=8.6,weight='bold',color=G)
a.text(237,202,'Matched continuation',ha='center',va='center',fontsize=8.6,weight='bold')
a.text(356,202,'Evaluation',ha='center',va='center',fontsize=8.6,weight='bold')
a.plot([172,302],[191,191],c=G,lw=.7);a.plot([119,163],[191,191],c=G,lw=.7)
# Both comparison families use exactly one common parent each; evaluation labels
# describe the research purpose, not separate training or a claimed result.
centers=[141,189,237,285]
for yy,title,parent,arms,ev in [(141,'(a) Initial SFT','Initial SFT\ncheckpoint',[('Stop',G),('CE',B),('RLCD',O),('Brier',T)],'Calibration\n& transfer'),(64,'(b) Higher-budget SFT','Best validation CE\nEpoch 3 of 6',[('Stop',G),('CE',B),('RLCD',O)],'Refinement\n& transfer')]:
    a.text(3,yy+34,title,ha='left',va='center',weight='bold',fontsize=9.2)
    card(3,yy-13,99,32,parent,G,8.5,'bold',.055)
    # Bus starts from the one selected parent, then forks to independent arms.
    bus=yy+23
    a.plot([102,109,109,centers[len(arms)-1]],[yy+3,yy+3,bus,bus],c=G,lw=.75)
    for cx,(lab,col) in zip(centers,arms):
        arrow(cx,bus,cx,yy+12,col)
        card(cx-20,yy-12,40,24,lab,col,8.5,'bold',.09)
    if len(arms)==3:
        a.text(centers[3],yy,'—',ha='center',va='center',fontsize=10,color='#B3B9BE')
    # The evaluation is shared by all retained/trained variants in the row.
    a.plot([121,305],[yy-19,yy-19],c='#B0B7BD',lw=.65)
    a.plot([121,121],[yy-19,yy-15],c='#B0B7BD',lw=.65)
    a.plot([305,305],[yy-19,yy-15],c='#B0B7BD',lw=.65)
    a.plot([305,311,311],[yy-19,yy-19,yy],c='#A1A9B1',lw=.65)
    arrow(311,yy,319,yy,G)
    card(319,yy-17,74,34,ev,G,8.5,'normal',.035)
a.plot([3,393],[110,110],c=L,lw=.6)
# Interpret the comparisons, instead of restating the exact budget twice.
a.plot([3,393],[27,27],c=L,lw=.6)
a.text(7,16,'Stop vs. continued',fontsize=8.5,weight='bold',va='center',color=K)
a.text(7,5,'Value of further training',fontsize=8.2,va='center',color=G)
a.text(209,16,'CE vs. RLCD',fontsize=8.5,weight='bold',va='center',color=K)
a.text(209,5,'Value of switching the recipe',fontsize=8.2,va='center',color=G)
save(fig,'figure2')

# Fig 3. Quantitative soft-reference gaps and source-wise qualitative comparison.
# Only the two source-level gaps explicitly reported as numerical values are plotted.
for phrase in ['CE 在 GoEmotions 上更接近软目标，RLCD 在 Civil Comments 和 Measuring Hate Speech 上更接近软目标',
               'CE 的优势来自 GoEmotions，RLCD 则在 Civil Comments 和 Measuring Hate Speech 上更好',
               '在这两个来源上，直接 CE 续训的预测置信度更接近软目标',
               'CE 续训在 Typed 和 JevAlt 上取得最低的 soft Brier',
               'Typed 与 JevAlt 上的预测整体略偏自信', 'jev-bench 的三个来源则整体呈现置信不足']:
    assert phrase in source, f'Missing source evidence: {phrase}'
source_names=['Typed','JevAlt','GoEmotions','Civil Comments','Measuring Hate Speech']
source_lower=['CE','CE','CE','RLCD','RLCD']
source_direction=['Overconfidence']*2+['Underconfidence']*3
fig=plt.figure(figsize=(5.5,3.80))
fig.text(.025,.975,'(a)  Overconfidence relative to soft targets',fontsize=9.3,weight='bold',va='top')
# Use the existing two numeric soft-reference pairs; the hard-reference analysis stays in the text.
a=fig.add_axes([.18,.672,.77,.228]);a.set_axisbelow(True)
for i,(ce,rl) in enumerate(conf[:2]):
    for v,yy,col in [(ce,i-.155,B),(rl,i+.155,O)]:
        a.barh(yy,v,height=.245,color=col,zorder=3)
        a.text(v+.09,yy,signed(v,2),ha='left',va='center',fontsize=8.8)
a.set_yticks(range(2),['Typed','JevAlt']);a.set_ylim(1.5,-.5);a.set_xlim(0,5.15);a.set_xticks(range(6));style(a,True)
a.set_xlabel('Mean confidence minus soft reference (pp)',labelpad=3)
from matplotlib.patches import Patch, Rectangle
fig.legend(handles=[Patch(facecolor=B,label='Continued CE'),Patch(facecolor=O,label='RLCD')],loc='upper right',bbox_to_anchor=(.975,.925),ncol=2,frameon=False,handlelength=1.15,handletextpad=.45,columnspacing=1.15,borderaxespad=0,fontsize=8.2)
# A directional matrix, not numerical bars for the three narrative-only sources.
fig.text(.025,.54,'(b)  Relative advantages across soft-label sources',fontsize=9.3,weight='bold',va='top')
m=fig.add_axes([.025,.065,.95,.415]);m.set(xlim=(0,1),ylim=(0,6));m.axis('off')
xs=[0,.245,.59,.805,1.0];yc=5.5
m.add_patch(Rectangle((0,5),1,1,facecolor='#E9EEF3',edgecolor='none'))
for x,label,ha in [(xs[0]+.018,'Overall tendency','left'),(xs[1]+.018,'Source','left'),((xs[2]+xs[3])/2,'Smaller absolute\nmean gap','center'),((xs[3]+1)/2,'Lower\nsoft Brier','center')]:
    m.text(x,yc,label,fontsize=8.25,weight='bold',ha=ha,va='center',linespacing=1.15)
for low,high,label in [(3,5,'Overconfidence'),(0,3,'Underconfidence')]:
    m.add_patch(Rectangle((0,low),xs[1]-.012,high-low,facecolor=SOFT,edgecolor='none'))
    m.text(.018,(low+high)/2,label,fontsize=8.5,weight='bold',va='center')
for i,(name,method) in enumerate(zip(source_names,source_lower)):
    y=4-i;col=B if method=='CE' else O
    m.text(xs[1]+.018,y+.5,name,fontsize=8.55,va='center')
    for left,right in [(xs[2],xs[3]),(xs[3],xs[4])]:
        m.add_patch(Rectangle((left+.01,y+.10),right-left-.02,.80,facecolor=mpl.colors.to_rgba(col,.115),edgecolor='none'))
        m.text((left+right)/2,y+.5,method,fontsize=8.8,color=B if method=='CE' else '#9E6B00',ha='center',va='center',weight='bold')
    if y not in (0,3):m.plot([xs[1],1],[y,y],c=L,lw=.45)
m.plot([0,1],[3,3],c='#A7AFB7',lw=.8);m.plot([0,1],[0,0],c='#A7AFB7',lw=.7)
fig.text(.5,.018,'Pairwise CE–RLCD comparison; colors denote the lower point estimate.',ha='center',fontsize=7.9,color=G)
save(fig,'figure3')

# Fig 4. Domain heterogeneity plus both aggregate views, and stopped SFT baseline.
fig=plt.figure(figsize=(5.5,4.85));a=fig.add_axes([.29,.465,.59,.435]);b=fig.add_axes([.23,.095,.33,.22]);c=fig.add_axes([.70,.095,.265,.22])
dom=['Basic classification','Code relevance','Dialogue','Games','Quality judgment','Professional tasks','Routing','Safety','Social judgment'];diff=(Q2[:9,1]-Q2[:9,0])*1000;order=np.argsort(diff);ys=np.arange(9)
panel(a,'a','Domain-level transfer on S1-Arena');
for i,j in enumerate(order): delta(a,i,diff[j])
a.set_yticks(ys,[dom[j] for j in order]);a.set_ylim(8.5,-.5);a.set_xlim(-17.5,28);a.set_xticks([-10,0,10,20]);style(a,True);a.set_xlabel(r'Soft Brier: RLCD $-$ CE ($\times10^{-3}$)');sides(a)
for i,j in enumerate(order):a.text(1.04,i,f'{N[j]:,}',transform=a.get_yaxis_transform(),ha='left',va='center',fontsize=8.2,color=G)
a.text(1.04,1.015,'n',transform=a.transAxes,ha='left',va='bottom',fontsize=8.2,weight='bold',color=G)
# Dot plot on absolute scale, avoids truncated bars while showing the small CE/RLCD gap.
panel(b,'b','Domain-balanced Brier');vals=[initial,*Q2[9]];labs=['Initial SFT','CE','RLCD','Direct Brier'];cols=[G,B,O,T];
for i,(v,col) in enumerate(zip(vals,cols)):
    b.scatter(v,i,s=27,c=col,zorder=3,edgecolor='white',linewidth=.4)
    b.annotate(f'{v:.4f}',(v,i),xytext=(4,0),textcoords='offset points',va='center',fontsize=8)
b.set_yticks(range(4),labs);b.set_ylim(3.5,-.5);b.set_xlim(.218,.283);b.set_xticks([.22,.24,.26,.28]);style(b);b.set_xlabel('Soft Brier (lower is better)',labelpad=2)
panel(c,'c','Aggregation effect');dd=(Q2[9:,1]-Q2[9:,0])*1000
for i,x in enumerate(dd):delta(c,i,x,3)
c.set_yticks([0,1],['Domain','Sample']);c.set_ylim(1.6,-.6);c.set_xlim(-.7,7.5);c.set_xticks([0,2,4,6]);style(c,True);c.set_xlabel(r'RLCD $-$ CE ($\times10^{-3}$)',labelpad=2)
save(fig,'figure4')

# Fig 5. Changes from stopped SFT; right-hand paired point comparison column.
fig=plt.figure(figsize=(5.5,2.55));a=fig.add_axes([.205,.22,.58,.62]);names=['Typed','jev-bench','JevAlt','S1-Arena'];d=(Q3[:,1:]-Q3[:,[0]])*1000;drc=(Q3[:,2]-Q3[:,1])*1000
panel(a,'a','Continuation relative to stopped SFT');
for i,(ce,rl) in enumerate(d):
    a.plot([ce,rl],[i-.18,i+.18],c=L,lw=1.2,zorder=1)
    for v,yy,col in [(ce,i-.18,B),(rl,i+.18,O)]:
        a.scatter(v,yy,s=29,c=col,zorder=3,edgecolor='white',linewidth=.4)
        a.annotate(signed(v),(v,yy),xytext=(4 if v>=0 else -4,0),textcoords='offset points',ha='left' if v>=0 else 'right',va='center',fontsize=8,color=K)
a.axhspan(2.5,3.5,color=SOFT,zorder=0);a.set_yticks(range(4),names);a.set_ylim(3.5,-.5);a.set_xlim(-27,56);a.set_xticks([-20,0,20,40]);style(a,True);a.set_xlabel(r'$\Delta$ soft Brier vs. stopped SFT ($\times10^{-3}$)')
a.text(.015,1.02,'Improvement',transform=a.transAxes,fontsize=8,color=G);a.text(.985,1.02,'Degradation',transform=a.transAxes,ha='right',fontsize=8,color=G)
b=fig.add_axes([.815,.22,.15,.62]);b.set(xlim=(0,1),ylim=(3.5,-.5));b.axis('off');b.axhspan(2.5,3.5,color=SOFT,zorder=0);b.text(.5,1.115,'(b)  RLCD − CE',transform=b.transAxes,ha='center',fontsize=8.8,weight='bold');b.text(.5,1.015,r'($\times10^{-3}$)',transform=b.transAxes,ha='center',fontsize=8,color=G)
for i,x in enumerate(drc):b.text(.5,i,signed(x,2),ha='center',va='center',fontsize=9,color=O if x<0 else B,weight='bold')
legend(fig,[('Stopped SFT (zero)',G,'|'),('Continued CE',B,'o'),('RLCD',O,'o')],y=.015)
save(fig,'figure5')

# Fig 6. Objective, stochastic gradient, and practical optimization are separate layers.
fig=plt.figure(figsize=(5.5,4.25));a=fig.add_axes([.035,.025,.93,.95]);a.set(xlim=(0,1),ylim=(0,1));a.axis('off')
# Layer 1: direct deterministic objectives, same reference.
a.text(0,.985,'(a)  Shared reference and deterministic objective',weight='bold',fontsize=10,va='top')
node(a,.29,.855,.42,.065,r'Reference distribution $q$',G,8.7,'bold')
for x,col in [(.235,B),(.765,O)]:
    a.plot([.5,.5,x],[.855,.83,.83],c=G,lw=.8);arr(a,x,.83,x,.804,col)
node(a,.01,.704,.45,.100,'Direct loss\n'+r'$L_{\mathrm{CE}}=-\sum_k q_k\log p_k$',B,8.7)
node(a,.54,.704,.45,.100,'Log-score reward\n'+r'$R_{\mathrm{CE}}=\sum_k q_k\log p_k$',O,8.7)
a.text(.5,.665,r'$R_{\mathrm{CE}}=-L_{\mathrm{CE}}$  (deterministic, untruncated)',fontsize=9,ha='center',va='center',weight='bold')
a.plot([0,1],[.628,.628],c=L,lw=.8)
# Layer 2: matched noisy objective, two alternative estimators.
a.text(0,.603,'(b)  Matched stochastic objective',weight='bold',fontsize=10,va='top')
node(a,.15,.477,.70,.082,r'$A=\mathrm{softmax}(z_\theta+\epsilon)$'+'    '+r'$J_\sigma=\mathbb{E}_\epsilon[R(A,q)]$',G,9)
for x,col in [(.235,B),(.765,O)]:
    a.plot([.5,.5,x],[.477,.457,.457],c=G,lw=.8);arr(a,x,.457,x,.435,col)
node(a,.01,.337,.45,.098,'Pathwise gradient\n'+r'$\mathbb{E}_\epsilon[\nabla_\theta R(A,q)]$',B,8.8,'normal')
node(a,.54,.337,.45,.098,'Score-function gradient\n'+r'$\mathbb{E}_A[R(A,q)\nabla_\theta\log\pi_\theta(A|x)]$',O,8.25,'normal')
a.text(.5,.299,'Same expected gradient under stated conditions',ha='center',va='center',fontsize=8.6,weight='bold')
a.plot([0,1],[.266,.266],c=L,lw=.8)
# Layer 3: factors from the actual recipe, not a causal ablation.
a.text(0,.244,'(c)  Practical differences in training recipes',weight='bold',fontsize=10,va='top')
for x,h,t in [(0.01,'Objective','Composite score\nLog-score clipping'),(.345,'Stochasticity','Logit noise\nSampled reports'),(.68,'Gradient estimation','Group baseline\nReward normalization')]:
    node(a,x,.075,.31,.11,'',G,8.5,fc='#F5F6F7')
    a.text(x+.155,.164,h,ha='center',va='center',fontsize=8.3,weight='bold');a.text(x+.155,.115,t,ha='center',va='center',fontsize=8.1,linespacing=1.15)
a.text(.5,.034,'Possible sources of different optimization trajectories',fontsize=8.4,ha='center',va='center',weight='bold')
a.text(.5,.006,'Components were not isolated experimentally.',fontsize=8,ha='center',va='center',color=G)
save(fig,'figure6')

# A plain, machine-readable provenance table containing exactly the source point estimates.
with (ROOT/'figure_data.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['question','source','metric','method','value','origin'])
    for r in q1:
        for metric,value in zip(['Typed ECE','Typed Brier','jev-bench ECE','jev-bench Brier','JevAlt Brier'],r[1:]):w.writerow(['Q1',metric.rsplit(' ',1)[0],metric.rsplit(' ',1)[-1],r[0],value,'report.md Table 1'])
    for r in q2:
        for method,value in zip(['CE','RLCD','Direct Brier'],r[2:]):w.writerow(['Q2',r[0],'soft Brier',method,value,'report.md Table 2'])
    w.writerow(['Q2','Domain-balanced mean','soft Brier','Initial SFT','0.227742','report.md Q2 narrative'])
    for r in q3:
        for method,value in zip(['Stopped SFT','Continued CE','RLCD'],r[1:]):w.writerow(['Q3',r[0],'soft Brier',method,value,'report.md Table 3'])
    for label,values in zip(['Typed soft','JevAlt soft','Typed hard'],conf):
        for method,val in zip(['CE','RLCD'],values):w.writerow(['Q1',label,'signed confidence gap (pp)',method,f'{val:.2f}','report.md Q1 narrative (hard gaps: confidence minus accuracy)'])
print('Parsed and plotted all 3 original tables; figures 2–6 generated without CI bars.')

with (ROOT/'q1_source_comparison.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['source','closer_mean_confidence','lower_soft_brier','origin','overall_soft_reference_tendency'])
    for name,method,direction in zip(source_names,source_lower,source_direction):w.writerow([name,method,method,'report.md Q1 narrative and Table 1; pairwise CE vs RLCD only',direction])
