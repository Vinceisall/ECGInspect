"""Generate the paper's figures from frozen validation tables, without ECG input."""
from pathlib import Path
import hashlib
import json
import os
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mpl'))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from matplotlib import font_manager

src=ROOT/'validation'/'first'
dst=ROOT/'docs'/'figures'
ink='#172f45'
teal='#007a72'
rust='#ad4d26'
gray='#536779'
def init():
    dst.mkdir(parents=True,exist_ok=True)
    for file,digest in json.loads((src/'receipt.json').read_text())['files'].items():
        if hashlib.sha256((src/file).read_bytes()).hexdigest()!=digest:
            raise ValueError('Result file changed: '+file)
    fonts={f.name for f in font_manager.fontManager.ttflist}
    cn=next((f for f in ['Microsoft YaHei','SimHei','Noto Sans CJK SC','PingFang SC','WenQuanYi Zen Hei'] if f in fonts),None)
    if not cn: raise RuntimeError('Install a CJK font, e.g. Noto Sans CJK SC')
    plt.rcParams.update({'font.family':cn,'axes.unicode_minus':False,'font.size':10,
        'axes.spines.right':False,'axes.spines.top':False,'axes.labelcolor':ink,
        'xtick.color':ink,'ytick.color':ink,'text.color':ink,'axes.edgecolor':gray})
def save(fig,name):
    fig.savefig(dst/(name+'.png'),dpi=300,bbox_inches="tight",pad_inches=.07,facecolor="white")
    plt.close(fig)
def system():
    fig,ax=plt.subplots(figsize=(7.8,2.48))
    ax.set(xlim=(0,10),ylim=(0,3))
    ax.axis('off')
    for y,labels,col,bg in [(2.32,['首导联信号','双检测器','特征与评分','调度与复核'],teal,'#edf8f5'),
        (.62,['专家心搏标注','事件配对','片段错误数','覆盖率评测'],rust,'#fdf4ed')]:
        for i,label in enumerate(labels):
            x=.08+2.58*i
            ax.add_patch(patches.FancyBboxPatch((x,y-.36),2.05,.72,boxstyle="round,pad=.035,rounding_size=.065",fc=bg,ec=col))
            ax.text(x+1.025,y,label,ha='center',va='center',color=ink,fontsize=11)
            if i<3:ax.annotate('',(x+2.55,y),(x+2.08,y),arrowprops=dict(arrowstyle='->',color=col,lw=1.4))
    for x,t,align in [(3.685,'主检测标记','left'),(8.845,'已选片段','right')]:
        ax.annotate('',(x,1.02),(x,1.93),arrowprops=dict(arrowstyle='->',color=gray,lw=1.2))
        ax.text(x+(.14 if align=='left' else -.14),1.47,t,ha=align,va='center',color=gray,fontsize=9)
    save(fig,'pipeline')
def budgets():
    m=pd.read_csv(src/'metrics.csv')
    fig,ax=plt.subplots(figsize=(7.4,3))
    ax.set(xticks=[5,10,20,30],xlim=(3,32),ylim=(0,105),xlabel='每条记录的复核比例（%）',ylabel='错误覆盖率（%）')
    ax.grid(axis='y',color='#dbe4e9',lw=.8)
    for key,name,c,mark in [('fusion','融合模型',teal,'o'),('ratio','分歧比例',rust,'s'),('random','随机期望',gray,'^')]:
        g=m[m.method==key]
        ax.plot(g.budget,100*g.coverage,marker=mark,color=c,label=name,lw=1.8,ls='--' if key=='random' else '-')
    ax.legend(frameon=False,ncol=3,loc='lower right',bbox_to_anchor=(1,.35))
    ax.axvline(10,color='#b7c6ce',ls=':',zorder=0)
    save(fig,'budget')
def case():
    w=pd.read_csv(src/'windows.csv').query('record==207')
    intervals=json.loads(pd.read_csv(src/'audit.csv').query('record==207').iloc[0].intervals)
    fig,ax=plt.subplots(figsize=(7.5,2.6))
    for a,b in intervals:
        ax.axvspan(a/21600,b/21600,color='#f7d3bf',alpha=.9)
    for key,y,c,mark in [('ratio',1,ink,'s'),('fusion',2,teal,'o')]:
        selected=w.nlargest(18,key)
        ax.scatter((selected.start_s+5)/60,[y]*18,color=c,marker=mark,s=22,zorder=3)
    v=w.fn+w.fp
    ax.bar((w.start_s+5)/60,v/max(v)*.76,width=.14,color=rust,bottom=-.35)
    ax.set(xlim=(0,30),xticks=range(0,31,5),ylim=(-.42,2.45),yticks=[0,1,2],
        yticklabels=['可计错误','分歧比例','融合模型'],xlabel='记录内时间（min）')
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.text(14.9,2.29,'浅色区域为不逐搏计分的区间',fontsize=9,color=rust,va='center',ha='center')
    save(fig,'case207')
def batches():
    b=pd.read_csv(src/'batch_rounds.csv').pivot(index='seed',columns=['method','policy'],values='covered')
    fig,axs=plt.subplots(2,1,figsize=(7.5,3.6),sharex=True,layout='constrained')
    for ax,v,label in [(axs[0],b['fusion','bounded']-b['fusion','fixed'],'保底减固定（融合模型）'),
                       (axs[1],b['fusion','bounded']-b['ratio','bounded'],'融合模型减分歧比例（保底分配）')]:
        ax.bar(np.arange(1,31),v,color=[teal if a>=0 else rust for a in v],width=.7)
        ax.axhline(0,color=gray,lw=.9)
        ax.set_ylabel('覆盖数差（次）')
        ax.set_title(label,loc='left',fontsize=10,color=ink)
    axs[1].set(xticks=[1,5,10,15,20,25,30],xlabel='分组序号（同一批受试者重复分组）')
    save(fig,'batches')
if __name__=='__main__':
    init()
    system()
    budgets()
    case()
    batches()
