"""Figure 1: motivational schematic, with independent labels and predictions.
The token tree and probability bars are conceptual (not experimental data).
System 2 uses a muted deep violet (#624875) instead of pink.
The blue SFT and amber RLCD method colors are unchanged."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
P=Path(__file__).parent/'figures'; P.mkdir(exist_ok=True)
B='#0072B2'; O='#E69F00'; G='#7F7F7F'; T='#009E73'; V='#624875'; K='#25313B'; L='#D9DEE3'
mpl.rcParams.update({'font.family':'Arimo','font.size':8.5,'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans','text.color':K})
fig=plt.figure(figsize=(5.5,3.50)); ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,550),ylim=(350,0));ax.axis('off')
def txt(x,y,t,fs=8.5,c=K,b=False,ha='center'):
    ax.text(x,y,t,fontsize=fs,ha=ha,va='center',color=c,fontweight='bold' if b else 'normal',linespacing=1.18)
def box(x,y,w,h,t,c=G,fs=8.5,b=False,alpha=.075,rad=4):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={rad}',ec=c,fc=mpl.colors.to_rgba(c,alpha),lw=.85))
    if t: txt(x+w/2,y+h/2,t,fs,c=K,b=b)
def line(x,y,xx,yy,c=G,arrow=True,ls='-',lw=.9):
    ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>' if arrow else '-',mutation_scale=7.5,lw=lw,color=c,linestyle=ls,shrinkA=0,shrinkB=0))
def poly(points,c=G,arrow=True,ls='-',lw=.9):
    for i in range(len(points)-1):line(*points[i],*points[i+1],c,arrow and i==len(points)-2,ls,lw)
def bars(x,y,heights,color):
    for i,h in enumerate(heights):ax.add_patch(Rectangle((x+i*17,y-h),12,h,fc=color,ec='none',alpha=.85))
    ax.plot([x-4,x+50],[y,y],color=G,lw=.7)
# Shared premise and research question (no architectural detail).
txt(13,15,'Common post-training recipe',8.2,G,True,'left')
box(198,4,124,22,'Pretrained LM',G,8.5,True);line(322,15,340,15);box(341,4,76,22,'SFT',B,9,True);line(417,15,435,15);box(436,4,76,22,'RL',O,9,True)
txt(275,43,'What does RL add beyond SFT?',11,K,True)
ax.plot([13,537],[58,58],c=L,lw=.9)
# left: contrasting learning conditions, explicit verifier feedback
ax.plot([221,221],[71,309],c=L,lw=.8)
txt(113,75,'(a) System 2 reasoning',10,V,True)
txt(113,92,'Outcome-supervised generation',8.3,G)
box(81,106,64,22,'Input',G,8.5,True)
line(113,128,113,140,V)
# Tree: one highlighted complete trajectory, alternatives ghosted.
for (x,y) in [(113,150),(64,182),(113,182),(162,182),(43,212),(85,212),(113,212),(151,212),(183,212)]:
    chosen=(x==113)
    ax.add_patch(FancyBboxPatch((x-9,y-8),18,16,boxstyle='round,pad=0,rounding_size=3',ec=V if chosen else '#B0A8BB',fc=mpl.colors.to_rgba(V,.22 if chosen else .055),lw=1 if chosen else .65))
for x in [64,113,162]:line(113,158,x,174,V if x==113 else '#B0A8BB',True,lw=.85)
for x0,x1 in [(64,43),(64,85),(113,113),(162,151),(162,183)]:line(x0,190,x1,204,V if x0==113 else '#B0A8BB',True,lw=.85)
txt(20,150,'Generated',8.1,G,False,'left');txt(20,163,'trajectory',8.1,G,False,'left')
line(113,220,113,236,V)
box(54,236,118,28,'Outcome verifier',G,8.7,True)
# Reward loop, not a label on the intermediate tokens.
poly([(172,250),(201,250),(201,150),(125,150)],O,True,'--',1.05)
txt(191,136,'Reward',8.3,O,True)
txt(113,280,'No step-level labels',9,V,True)
txt(113,296,'Exploration + credit assignment',8.1,K)
# right: fixed input and independent reference; split proper score into two routes
# two inputs sit at same visual level: q has no incoming arrow from model.
txt(385,75,'(b) Static System 1 decisions',10,B,True)
txt(385,92,'Single-step probability prediction',8.3,G)
box(242,106,121,22,'Input + candidates',G,8.5,True)
line(302.5,128,302.5,138,B)
box(246,138,113,22,'Decision model',B,8.5,True)
line(302.5,160,302.5,168,B)
bars(277,204,[21,17,6],B);txt(302,215,'Prediction $p$',8.5,B,True)
box(412,106,116,114,'',G,alpha=.035)
txt(470,119,'Training labels',8.5,G,True)
txt(470,138,'Reference $q$',9,K,True)
bars(445,192,[24,14,6],G)
txt(470,208,'Full supervision',8.3,G)
# q and p independently feed shared score
poly([(302,222),(302,231),(345,231),(345,241)],B)
poly([(470,220),(470,231),(427,231),(427,241)],G)
box(304,241,165,25,'Probability scoring rule',G,8.7,True)
poly([(386.5,266),(386.5,273),(303,273),(303,282)],B)
poly([(386.5,266),(386.5,273),(469,273),(469,282)],O)
box(242,282,122,28,'Loss  /  SFT',B,9,True)
box(408,282,122,28,'Reward  /  RLCD',O,9,True)
# Bottom conclusion spans both without implying common model or a universal outcome.
ax.plot([13,537],[321,321],c=L,lw=.9)
txt(275,335,'Same reference in System 1  ·  Alternative optimization routes',9.1,K,True)
for ext in ('pdf','svg','png'):fig.savefig(P/f'figure1.{ext}',dpi=300,facecolor='white')
plt.close(fig)
