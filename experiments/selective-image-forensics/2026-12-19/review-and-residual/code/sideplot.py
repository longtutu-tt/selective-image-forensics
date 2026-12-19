from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import pandas as pd,sys
s=Path(sys.argv[1]);r=s/'results'
cs=pd.read_csv(r/'side-summary.csv').query("tag=='i' and view=='recode' and method=='aligned'").set_index('det')
x=pd.read_csv(r/'side-stability.csv').query("tag=='i' and view=='recode'").set_index('method')
m=pd.read_csv(r/'side-shuffle.csv').query("tag=='i' and det=='all' and view=='recode' and method=='aligned'").iloc[0]
im=Image.new('RGB',(1700,1110),'#f4f5f3');dr=ImageDraw.Draw(im)
ink='#162f45';mid='#566f81';pos='#087766';neg='#b34b2a';line='#cfdbe1'
def tx(x,y,text,n=28,c=ink,b=False,anchor='lm'):
    f=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',n)
    dr.text((x,y),text,fill=c,font=f,anchor=anchor)
tx(58,72,'残差对齐让旁路更稳定，但逐图纠错仍缺证据',50,ink,True)
tx(62,147,'I 组 320 张新图  /  同一随机传播链再加 JPEG 75  /  每个首轮只复核 10%  /  无额外神经网络调用',26,mid)
for rect in [(48,208,704,772),(726,208,1652,772)]:dr.rounded_rectangle(rect,22,fill='white')
tx(81,261,'残差分支自身的判断变化率',32,ink,True)
tx(81,320,'追加压缩前后，同图分数跨过零点的比例',24,mid)
for j,(k,label) in enumerate([('res','不对齐'),('aligned','同图对齐')]):
    y=389+j*129;v=x.loc[k].paired_change
    tx(83,y,label,27,ink);tx(660,y,f'{v:.2f}%',30,ink,True,'rm')
    dr.rounded_rectangle((86,y+34,86+v*10,y+70),7,fill=pos if j else '#8da6b9')
tx(83,658,'变化率降低 11.56 个百分点',31,pos,True)
tx(83,714,'95% 配对区间为 7.81 至 15.63 个百分点',23,mid)
tx(760,262,'接入原鉴伪器后的准确率变化',31,ink,True)
tx(760,319,'单位为百分点，横线表示 95% 配对区间',24,mid)
def xx(q):return 1163+73*q
for n in [-2,0,2,4]:
    dr.line((xx(n),368,xx(n),674),fill=ink if n==0 else line,width=2)
    tx(xx(n),716,str(n),23,mid,False,'mm')
for j,(k,label) in enumerate([('drct','DRCT'),('bfree','B-Free'),('resnetnd','ResNet-ND'),('dda','DDA'),('all','四模型均值')]):
    v=cs.loc[k];y=399+61*j
    tx(762,y,label,25,ink,j==4)
    c=pos if v.gain>0 else neg if v.gain<0 else mid
    dr.line((xx(v.lo),y,xx(v.hi),y),fill=c,width=5)
    for l in [v.lo,v.hi]:dr.line((xx(l),y-9,xx(l),y+9),width=3,fill=c)
    dr.ellipse((xx(v.gain)-10,y-10,xx(v.gain)+10,y+10),fill=c)
    tx(1619,y,f'{v.gain:+.2f}',26,c,True,'rm')
dr.rounded_rectangle((48,797,1652,1032),22,fill=ink)
tx(85,846,'保持同一组候选和门控，只改变残差分数与图片的对应关系',30,'white',True)
for j,(label,num) in enumerate([('正确配对',m.observed),('随机打乱的期望',m.shuffled),('二者差值',m.paired_minus_shuffled)]):
    tx(87+j*535,917,label,24,'#cddfea');tx(87+j*535,980,f'{num:+.3f} 个百分点',35,'#bbefdc',True)
tx(58,1071,'匹配与打乱之差的 95% 区间为 −0.398 至 +0.320 个百分点。四模型共享同一批原图，按原图联合抽样。',22,mid)
im.save(s/'residual.png');im.resize((850,555)).save(s/'residual-small.png')
