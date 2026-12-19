from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import pandas as pd,sys
r=Path(sys.argv[1]);a=pd.read_csv(r/'results/summary.csv').query("det=='all' and view=='all'").set_index(['group','method'])
im=Image.new('RGB',(1660,1070),'#f5f7f7');d=ImageDraw.Draw(im)
ink='#142f44';green='#00786d';red='#b93e23';blue='#335d99';muted='#587082'
def write(x,y,v,size=28,c=ink,b=False,anchor='lm'):
    font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',size)
    d.text((x,y),v,font=font,fill=c,anchor=anchor)
write(63,74,'二次复核的收益从哪里来？',51,ink,True)
write(66,150,'H 组 480 张新图  ·  4 个冻结鉴伪器  ·  3 种处理  ·  相对首轮准确率变化，单位为百分点',27,muted)
d.rounded_rectangle((50,210,1610,664),20,fill='white')
write(86,262,'同一批最不确定的 10% 图像，固定融合公式',32,ink,True)
write(1560,262,'横线为 95% 配对区间',23,muted,False,'rm')
def xx(x):return 823+278*x
for x in [-1,0,1,2]:
    d.line((xx(x),331,xx(x),575),fill=ink if x==0 else '#d8e1e5',width=2)
    write(xx(x),606,str(x),23,muted,False,'mm')
for i,(m,name) in enumerate([('peer10','另一个冻结鉴伪器'),('flip_matched','原鉴伪器看水平翻转图'),('inverse_matched','原鉴伪器看逆投影图')]):
    y=369+87*i;u=a.loc['H',m];c=green if u.delta>0 else red
    write(86,y,name,28,ink,True)
    d.line((xx(u.lo),y,xx(u.hi),y),fill=c,width=5)
    for q in [u.lo,u.hi]:d.line((xx(q),y-11,xx(q),y+11),fill=c,width=3)
    d.ellipse((xx(u.delta)-11,y-11,xx(u.delta)+11,y+11),fill=c)
    write(1540,y,f'{u.delta:+.2f}',32,c,True,'rm')
d.rounded_rectangle((50,689,1610,992),20,fill=ink)
write(88,740,'同一个复核器，平均调用率均为 36.34%',31,'white',True)
for x,m,name in [(94,'random','随机选图'),(603,'single','按首轮不确定性选图'),(1103,'shuffled','选困难图后打乱复核分数')]:
    u=a.loc['H',m];write(x,822,name,26,'#d8e7ef');write(x,907,f'{u.delta:+.2f}',56,'#a5ead8' if u.delta>0 else '#ffb195',True)
write(58,1031,'上下两组调用预算不同。随机和打乱使用精确期望。重复处理同一原图时，按原图共同重采样。',22,muted)
im.save(r/'compare.png');im.resize((830,535)).save(r/'preview.png')
