from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import pandas as pd,sys
s=Path(sys.argv[1]);r=s/'results'
a=pd.read_csv(r/'second-ci.csv')
a=a[(a.group=='G')&(a.view=='processed')&(a.method=='inverse')&(a.ref=='base')].set_index('det')
p=pd.read_csv(r/'lattice.csv');p=p[p.tag=='reserve'].groupby('view').mean(numeric_only=True)
im=Image.new('RGB',(1740,1180),'#f3f5f7');d=ImageDraw.Draw(im)
ink='#132f43';muted='#4d6375';teal='#027267';red='#b53a29';light='#d4dfe6'
def tx(x,y,t,n=27,c=ink,b=False,anchor='la'):
    font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',n)
    d.text((x,y),t,fill=c,font=font,anchor=anchor)
def panel(x,y,w,h):
    d.rounded_rectangle((x,y,x+w,y+h),radius=22,fill='white')
tx(66,44,'恢复了放大前的像素，鉴伪准确率会提高吗？',52,ink,True)
tx(70,129,'G 组 400 张图   /   同一随机传播链分别以双三次和双线性放大收尾   /   每个鉴伪器只复核最不确定的 10%',26,muted)
panel(60,212,630,694);panel(712,212,967,694)
tx(92,248,'01   复原质量',35,ink,True);tx(92,309,'像素均方误差越低越好',25,muted)
for j,(view,n) in enumerate([('unknown','双三次'),('linear','双线性')]):
    y=383+j*239;u=p.loc[view]
    tx(92,y,n,29,ink,True);tx(645,y,f'边长命中 {u.exact*100:.2f}%',25,teal,True,'ra')
    for k,(method,v) in enumerate([('常规缩小',u.mse_lanczos),('盲逆投影',u.mse_inv)]):
        h=y+67+62*k
        tx(92,h,method,24,muted);d.rounded_rectangle((224,h+4,224+310*v/6,h+29),radius=4,fill=teal if k else '#8da6b9')
        tx(645,h,f'{v:.3f}',26,ink,True,'ra')
tx(92,841,'常规缩小对照已知目标边长。',23,muted)
tx(748,248,'02   用复原图重新鉴伪',35,ink,True)
tx(748,309,'相对首轮准确率变化（百分点）及 95% 配对区间',25,muted)
def x(v):return 999+67*(v+6)
for v in [-6,-4,-2,0,2]:
    xx=x(v);d.line((xx,392,xx,789),fill=ink if v==0 else light,width=2)
    tx(xx,814,str(v),22,muted,False,'ma')
for j,(det,name) in enumerate([('drct','DRCT'),('bfree','B-Free'),('dda','DDA'),('resnetnd','ResNet50NoDown'),('all','四模型平均')]):
    z=a.loc[det];y=429+80*j
    if j==4:d.line((748,y-40,1640,y-40),fill=light,width=2)
    tx(748,y,name,24,ink,j==4,'lm')
    c=teal if z.delta>0 else red if z.delta<0 else muted
    d.line((x(z.low),y,x(z.high),y),fill=c,width=5)
    for v in [z.low,z.high]:d.line((x(v),y-9,x(v),y+9),fill=c,width=4)
    d.ellipse((x(z.delta)-10,y-10,x(z.delta)+10,y+10),fill=c)
    tx(1639,y,f'{z.delta:+.3f}' if j<4 else f'{z.delta:+.2f}',26,c,True,'rm')
d.rounded_rectangle((60,931,1679,1118),radius=21,fill=ink)
tx(96,960,'即使边长估计完全正确，复核也可能把原判改错。',34,'white',True)
tx(96,1028,'320 次复核中有 301 次边长估计正确。其中纠正 41 次，改坏 60 次，净损失 19 次。',27,'#d7e6ef')
tx(65,1139,'复原参照为最后一次放大前的已压缩图。按原图分层配对抽样 3,000 次，固定原始路由。',21,muted)
im.save(s/'comparison.png')
im.resize((870,590)).save(s/'thumbnail.png')
