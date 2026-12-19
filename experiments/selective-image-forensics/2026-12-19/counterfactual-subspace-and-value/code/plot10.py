from pathlib import Path
import sys,numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
s=Path(sys.argv[1]);o=s/'results'
font=next((x for x in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC'] if any(f.name==x for f in fontManager.ttflist)),'sans-serif')
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':11,'text.color':'#112c3d','axes.labelcolor':'#35566a','xtick.color':'#456077','ytick.color':'#314a5a'})
fig,(x,y)=plt.subplots(1,2,figsize=(14,6),gridspec_kw={'width_ratios':[1,1.06]})
fig.subplots_adjust(left=.11,bottom=.23,top=.72,right=.95,wspace=.46)
fig.text(.045,.89,'投影同时削弱两种变化，收益选图仍需独立验证',fontsize=21,weight='bold')
fig.text(.046,.80,'第十轮   /   290 个匹配场景    ·    随机传播后追加 JPEG75    ·    误差线表示按场景重抽的 95% 区间',color='#526d80')
navy='#225986';teal='#00796c';red='#bc5738';grey='#718599'
al=pd.read_csv(o/'alignment.csv').query("view=='recode'").set_index('source').loc[['processing','sdxl-vae','stable-diffusion-2-1','stable-diffusion-3.5-large']]
x.set_title('A   移除六个方向后保留的变化能量',loc='left',fontsize=13,pad=15)
for j,b in enumerate(al.itertuples()):
    x.barh(j,b.fraction,height=.48,color=teal if not j else navy)
    x.errorbar(b.fraction,j,xerr=[[b.fraction-b.lo],[b.hi-b.fraction]],color='#132a3a',fmt='none',capsize=4,lw=1.5)
    x.text(b.hi+.6,j,f'{b.fraction:.1f}%',va='center')
x.set_yticks(range(4),['真图再压','SDXL 重建','SD 2.1 重建','SD 3.5 重建']);x.set_ylim(3.55,-.55);x.set_xlim(0,35);x.set_xlabel('投影后能量 / 投影前能量（%）')
x.text(0,-.29,'重建差异按同一场景、同一处理下的真图与重建图计算。',transform=x.transAxes,color='#546a7f',fontsize=9.5)
y.set_title('B   固定 10% 预算后，多检出多少假图？',loc='left',fontsize=13,pad=15)
names=['remove6','random','near','score','value','unit']
t=pd.read_csv(o/'tie-corrected.csv').query("view=='recode' and ref=='base'").set_index('method').loc[names]
y.axvline(0,color=grey,ls='--',lw=1)
for j,b in enumerate(t.itertuples()):
    co=red if j==0 else teal if j>=4 else navy
    y.errorbar(b.delta,j,xerr=[[b.delta-b.lo],[b.hi-b.delta]],color=co,fmt='o',ms=7,capsize=4,lw=2)
    y.text(b.hi+.18,j,f'{b.delta:+.2f}',va='center',fontsize=10,color=co)
y.set_xlim(-2.3,6.8);y.set_ylim(5.65,-.65);y.set_xlabel('检出率相对首轮的变化（百分点）')
y.set_yticks(range(6),['A 投影后','随机选图','首分近阈值','仅首分学收益','局部收益选图','去除额外惩罚'])
y.text(0,-.29,'用测试标签对齐至期望误报率 5%，只作诊断。',transform=y.transAxes,color='#546a7f',fontsize=9.5)
for a in (x,y):
    a.spines[:].set_visible(False);a.tick_params(length=0,pad=7);a.set_axisbelow(True)
    a.grid(axis='x',color='#e0e6ea',lw=.7)
fig.savefig(s/'chart.png',dpi=170,facecolor='white')
