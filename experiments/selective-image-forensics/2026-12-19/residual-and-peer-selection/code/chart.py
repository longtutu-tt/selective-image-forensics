from pathlib import Path
import sys,pandas as pd
from PIL import Image,ImageDraw,ImageFont
s=Path(sys.argv[1]);o=s/'results'
im=Image.new('RGB',(1660,1250),'#F5F6F2');d=ImageDraw.Draw(im)
navy='#132E42';muted='#455D6B';blue='#335BC0';teal='#007268';red='#AC412F';line='#DDE4E5'
def t(x,y,text,size=26,c=navy,b=False,anchor='lm'):
    font=ImageFont.truetype('msyhbd.ttc' if b else 'msyh.ttc',size)
    d.text((x,y),text,font=font,fill=c,anchor=anchor)
t(68,53,'第六轮    /    选择性图像鉴伪                                    2026.12.19',24,teal,True)
t(66,125,'压缩后的纠错收益，来自哪一部分？',50,navy,True)
t(68,193,'三组均为传播后追加 JPEG75。四个首轮等权，复核最不确定的 10%。横线为固定路由下的 95% 区间。',26,muted)
d.rounded_rectangle((48,239,1612,742),24,'white')
t(82,286,'相对首轮的准确率变化',31,navy,True)
t(1554,286,'单位为百分点',23,muted,anchor='rm')
left=630;span=263
for v in [-.5,0,.5,1,1.5,2,2.5]:
    x=left+span*v;d.line((x,347,x,698),('#8E9FAA' if v==0 else line),width=3 if v==0 else 1)
    t(x,326,('0' if not v else f'{v:+.1f}'),20,muted,anchor='mm')
a=pd.read_csv(o/'intervals.csv');l=pd.read_csv(o/'l-ci.csv')
rows=[]
for tag,lab in [('j','J   ·   800 张'),('k','K  ·   400 张'),('l','L   ·   800 对')]:
    for m,title,c in [('main','原残差方案',teal),('chosen','冻结搭档',blue)]+([('mix','多方向残差',teal)] if tag=='l' else []):
        if tag=='l':
            v=l[(l.method==m)&(l.ref=='base')].iloc[0];p=v.value
        else:
            v=a[(a.tag==tag)&(a.det=='all')&(a.view=='recode')&(a.ref=='base')&(a.method==m)].iloc[0];p=v.gain
        rows.append((lab,title,c,p,v.lo,v.hi))
for j,(lab,title,c,p,u,v) in enumerate(rows):
    y=373+51*j
    if j in [0,2,4]:t(86,y,lab,25,navy,True)
    t(304,y,title,24,c,True)
    d.line((left+u*span,y,left+v*span,y),c,5)
    x=p*span+left;d.ellipse((x-9,y-9,x+9,y+9),fill=c)
    t(1556,y,f'{p:+.3f}' if abs(p)>1e-5 else '0.000',26,c,True,anchor='rm')
for x in [48,837]:d.rounded_rectangle((x,770,x+775,1155),24,'white')
t(84,819,'换掉生成器，排序优势消失',30,navy,True)
t(877,819,'选搭档有用，规则的增量待证实',30,navy,True)
t(84,871,'L 同链配对，统一用旧真图估计校正项',22,muted)
t(877,871,'L 的准确率增量（百分点）',22,muted)
for i,(label,num,c) in enumerate([('已见来源',67.625,teal),('留出该来源',48.375,red)]):
    y=937+i*75;t(86,y,label,25,navy)
    d.rounded_rectangle((268,y-13,268+num*5,y+13),5,c)
    t(779,y,f'{num:.2f}%',26,c,True,anchor='rm')
d.line((518,902,518,1051),navy,2)
t(518,1076,'50%',21,muted,anchor='mm')
for i,(label,num,c) in enumerate([('旧固定搭档',1.359,muted),('按校准准确率',1.703,blue),('按净纠错选配',1.703,blue)]):
    y=931+i*60;t(877,y,label,23)
    d.rounded_rectangle((1086,y-11,1086+num*181,y+11),4,c)
    t(1565,y,f'+{num:.3f}',25,c,True,anchor='rm')
t(85,1122,'逐类重拟合。仅匹配传播参数，未匹配语义。',21,muted)
t(876,1122,'后两条规则选出了完全相同的四组搭档。',21,muted)
t(66,1204,'J、K 是同库新图，L 为看过 J 后增加的同库探索实验。多方向模型使用 J 的 800 张标签。',23,muted)
im.save(s/'overview.png')
