from pathlib import Path
import sys,numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
s=Path(sys.argv[1]);o=s/'results';a=pd.read_csv(o/'intervals.csv')
font=next((x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC'] if any(f.name==x for f in fontManager.ttflist)),'sans-serif')
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':11,'text.color':'#142b3a','axes.labelcolor':'#233e50','xtick.color':'#486175','ytick.color':'#233e50'})
fig,(x,y)=plt.subplots(1,2,figsize=(13,5.8),gridspec_kw={'width_ratios':[1,1.22]})
fig.subplots_adjust(left=.072,bottom=.22,top=.75,right=.95,wspace=.54)
fig.text(.052,.90,'配对排序信号减弱，换搭档未超过固定搭档',fontsize=21,weight='bold')
fig.text(.053,.83,'第八轮    /    240 个匹配场景    ·    3 类重建等权    ·    4 台首轮等权    ·    误差线为场景配对 95% 区间',color='#527084')
navy='#225986';teal='#02796d';red='#b24c27';grey='#71798b'
p=a[(a.tag=='p')&(a.scope=='all')]
x.set_title('A    同一场景中重建图排在前面的比例',loc='left',fontsize=12,pad=14)
x.axhline(50,color=grey,ls='--',lw=1)
for j,(md,name,col) in enumerate([('lower','低误差',navy),('texture','纹理代理',teal),('left','扣除代理后',red)]):
    t=p[(p.stat=='pair_pct')&(p.method==md)].set_index('view').loc[['native','recode','webp']]
    x.errorbar(np.arange(3)+(j-1)*.12,t.value,yerr=[t.value-t.lo,t.hi-t.value],color=col,label=name,marker='o',ms=6,capsize=3,lw=1.6)
x.set_xticks(range(3),['标准化输入','随机链 + JPEG75','缩放锐化 + WebP']);x.set_xlim(-.42,2.42);x.set_ylim(33,92)
x.set_yticks([40,50,60,70,80,90],[str(i)+'%' for i in [40,50,60,70,80,90]])
x.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,-.32),ncol=3,fontsize=10,handlelength=1.2,columnspacing=1.2)
y.set_title('B    随机链 + JPEG75 下相对首轮的准确率变化',loc='left',fontsize=12,pad=14)
y.axvline(0,color=grey,ls='--',lw=1)
labs=['低误差重排','固定最强搭档','七轮动态','分歧选配','首轮校准 *','校准 + 固定搭档 *']
for i,md in enumerate(['lower','strong','dynamic','switch','platt','calstrong']):
    v=p[(p.stat=='accuracy_pp')&(p.view=='recode')&(p.method==md)&(p.ref=='base')].iloc[0]
    col=[red,teal,navy,navy,grey,grey][i]
    y.errorbar(v.value,i,xerr=[[v.value-v.lo],[v.hi-v.value]],color=col,fmt='o',ms=7,capsize=4,lw=2)
    y.text(v.hi+.13,i,f'{v.value:+.2f}',va='center',color=col,fontsize=10)
y.set_yticks(range(6),labs);y.set_ylim(5.5,-.5);y.set_xlim(-.7,5.5);y.set_xlabel('准确率变化（百分点）')
for ax in (x,y):
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=7);ax.grid(axis='y',color='#e3e9eb',lw=.75);ax.set_axisbelow(True)
fig.text(.56,.055,'* 补充对照使用 256 张带标签的校准图。真图误报同步上升。',fontsize=10,color='#527084')
fig.savefig(s/'chart.png',dpi=175,facecolor='white')
