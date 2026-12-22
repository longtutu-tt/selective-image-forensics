import sys,numpy as np,pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
s=Path(sys.argv[1]);o=s/'results'
font=next((x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC'] if any(f.name==x for f in fontManager.ttflist)),'sans-serif')
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':11,'text.color':'#182e39','axes.labelcolor':'#335365','xtick.color':'#446276','ytick.color':'#334f61'})
fig,(x,y)=plt.subplots(1,2,figsize=(14,6),gridspec_kw={'width_ratios':[1,1.12]})
fig.subplots_adjust(left=.073,bottom=.24,top=.74,right=.956,wspace=.42)
fig.text(.055,.897,'复核收益能否经受等误报检验？',fontsize=22,weight='bold')
fig.text(.055,.82,'第九轮    /    左图为 240 个同场景编辑对照    ·    右图为 400 个独立测试场景、三重建版本与四首轮等权',color='#527084')
navy='#225986';teal='#007c71';red='#b4502b';grey='#5b6683'
p=pd.read_csv(o/'sham.csv').query("method=='lower' and kernel=='bicubic'")
x.set_title('A   无编辑的缩放也会抬高低误差分数',loc='left',fontsize=13,pad=15)
x.axhline(50,color=grey,ls='--',lw=1)
for j,(md,name,col) in enumerate([('edit-origin','编辑图 > 原图',navy),('sham-origin','缩放图 > 原图',red),('edit-sham','编辑图 > 缩放图',teal)]):
    t=p[p.comp==md].set_index('view').loc[['native','recode','webp']]
    x.errorbar(np.arange(3)+(j-1)*.16,t.rate,yerr=[t.rate-t.lo,t.hi-t.rate],color=col,label=name,marker='o',ms=6,capsize=3,lw=1.8,ls='none')
x.set_xticks(range(3),['标准化输入','随机链 + JPEG75','缩放锐化 + WebP']);x.set_xlim(-.42,2.42);x.set_ylim(35,101)
x.set_yticks([40,50,60,70,80,90,100],[str(i)+'%' for i in [40,50,60,70,80,90,100]])
x.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,-.37),ncol=3,fontsize=9,handlelength=1.1,columnspacing=1.05)
y.set_title('B   再压组检出率相对首轮的变化',loc='left',fontsize=13,pad=15)
y.axvline(0,color=grey,ls='--',lw=1)
labs=['低误差','差分校正','固定搭档','分歧选配','近邻选配','Platt 融合']
methods=['lower','contrast','strong','switch','overlap','plattmix']
t=pd.read_csv(o/'intervals.csv').query("scope=='all' and view=='recode' and ref=='base' and metric=='pred_tpr'").set_index('method').loc[methods]
u=pd.read_csv(o/'common.csv').query("view=='recode' and ref=='base' and metric=='tpr'").set_index('method').loc[methods]
for j,(data,field,label,col) in enumerate([(t,'mean','独立真图定阈值',navy),(u,'delta','同队列、实际误报 5% *',teal)]):
    b=data[field]
    y.errorbar(b,np.arange(6)+(j-.5)*.32,xerr=[b-data.lo,data.hi-b],color=col,fmt='o',ms=5,capsize=3,lw=1.6,label=label)
y.set_yticks(range(6),labs);y.set_ylim(5.6,-.6);y.set_xlabel('检出率变化（百分点）')
y.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,-.37),ncol=2,fontsize=10)
for ax in (x,y):
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=7);ax.grid(axis='y',color='#e2e9ea',lw=.7);ax.set_axisbelow(True)
fig.text(.055,.035,'区间按场景配对自助法计算。  *  使用测试真图定阈值的后验诊断，仅用于分离排序与阈值效应。',fontsize=10,color='#527084')
fig.savefig(s/'chart.png',dpi=165,facecolor='white')
