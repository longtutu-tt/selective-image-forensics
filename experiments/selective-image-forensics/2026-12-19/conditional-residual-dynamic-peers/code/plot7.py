from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import sys,pandas as pd
s=Path(sys.argv[1]);o=s/'results'
im=Image.new('RGB',(1680,1310),'#F4F5EF');d=ImageDraw.Draw(im)
navy='#102D42';muted='#425C69';blue='#3659AF';green='#017569';red='#AA4336';line='#DFE5E3'
def t(x,y,txt,size=26,c=navy,b=False,anchor='lm'):
    d.text((x,y),txt,font=ImageFont.truetype('msyhbd.ttc' if b else 'msyh.ttc',size),fill=c,anchor=anchor)
t(70,52,'选择性图像鉴伪    /    第七轮实验                                       2026.12.19',24,green,True)
t(67,125,'预测误差偏低的图，更容易是生成图吗？',48,navy,True)
t(70,198,'各组都经历了随机传播和追加 JPEG75。每对真假图片使用相同处理参数，四个首轮等权。',27,muted)
d.rounded_rectangle((46,250,1634,775),24,'white')
t(83,296,'A   同链真假对的排序与实际纠错',31,navy,True)
for x,txt in [(322,'低误差方向排对率'),(945,'双侧异常'),(1185,'低误差方向'),(1471,'仅纹理预测')]:
    t(x,366,txt,24,muted,False,'lm' if x==322 else 'mm')
primary=pd.read_csv(o/'intervals.csv');r=pd.read_csv(o/'repeat-rank.csv');u=pd.read_csv(o/'repeat-ci.csv');z=pd.read_csv(o/'texture.csv')
for i,(k,lab) in enumerate(zip('mno',['M    480 对','N     400 对','O     400 对'])):
    y=446+91*i;t(90,y,lab,26,navy,True)
    row=r[(r.tag==k)&(r.method=='lower')&(r.ref=='zero')].iloc[0]
    d.rounded_rectangle((325,y-17,725,y+17),8,'#E8EFED')
    d.rounded_rectangle((325,y-17,325+4*row.value,y+17),8,green)
    t(750,y,f'{row.value:.2f}%',24,green,True)
    for j,method in enumerate(['conditional','lower','explained_texture']):
        v=u[(u.tag==k)&(u.method==method)&(u.ref=='base')].value.iloc[0] if j<2 else z[(z.tag==k)&(z.method==method)].gain.iloc[0]
        t([945,1185,1471][j],y,f'{v:+.3f}' if v!=0 else '0.000',30,green if v>0 else red if v<0 else muted,True,'mm')
d.line((525,403,525,664),navy,2);t(525,684,'50%',20,muted,False,'mm')
t(90,731,'后三列为相对首轮的准确率增量（百分点）。双侧异常为主方案，低误差方向和仅纹理预测为补充分析。',23,muted)
d.rounded_rectangle((46,803,1634,1196),24,'white')
t(83,856,'B   逐图换搭档相对固定最强搭档的收益',31,navy,True)
t(1573,856,'准确率差与 95% 区间（百分点）',23,muted,False,'rm')
for j in [-.6,-.3,0,.3,.6]:
    x=775+640*j;d.line((x,919,x,1165),navy if j==0 else line,2)
    t(x,900,f'{j:+.1f}' if j else '0',20,muted,False,'mm')
for i,k in enumerate('mno'):
    y=964+81*i;t(94,y,['M    同库新图','N     外部 JPEG','O     WildFake'][i],25,navy,True)
    row=u[(u.tag==k)&(u.method=='dynamic')&(u.ref=='strong')].iloc[0]
    if k!='o':
        original=primary[(primary.tag==k)&(primary.method=='dynamic')&(primary.ref=='strong')&(primary.det=='all')&(primary.view=='recode')].iloc[0]
        row=row.copy();row.lo=original.lo;row.hi=original.hi
    x=775+640*row.value
    d.line((775+640*row.lo,y,775+640*row.hi,y),blue,5)
    d.ellipse((x-9,y-9,x+9,y+9),fill=blue)
    t(1575,y,f'{row.value:+.3f}   [{row.lo:+.3f}, {row.hi:+.3f}]',24,blue,True,'rm')
t(68,1250,'每组固定复核 10%。O 是看过 M、N 后另取的补充组。排序优势未稳定转化为纠错收益。',24,muted)
im.save(s/'chart.png')
im.thumbnail((900,780));im.save(s/'small.png')
