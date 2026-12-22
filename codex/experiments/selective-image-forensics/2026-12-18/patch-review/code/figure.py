"""Rebuild the paired-effects plot. Provide a locally installed CJK font file."""
import csv,sys
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
def plot(inp,fontfile,output):
    results={}
    for stem in ['intervals','secondary_intervals','vector_intervals']:
        with (inp/(stem+'.csv')).open(encoding='utf8') as f:
            for r in csv.DictReader(f):
                results[(r['detector'],r['metric'],r['method'])]=tuple(float(r[k]) for k in ['value','lo','hi'])
    W,H=1720,940
    im=Image.new('RGB',(W,H),'#ffffff');d=ImageDraw.Draw(im)
    dark='#142d39';gray='#455f6e';cols=['#126c8d','#bb5225']
    def label(x,y,t,size=26,color=dark,anchor='lm'):
        d.text((x,y),t,font=ImageFont.truetype(str(fontfile),size),fill=color,anchor=anchor)
    label(64,68,'局部复核比对照少错了多少张？',46)
    label(65,132,'2,998 张主测试图  /  正值表示少错，负值表示多错  /  线段为配对重采样 95% 区间',27,gray)
    def row(y,title,metric,method,span):
        x0=843
        scale=305/span
        label(66,y,title,28)
        d.line((x0-305,y,x0+305,y),fill='#e4eaed',width=2)
        d.line((x0,y-40,x0,y+40),fill='#728894',width=2)
        for i,k in enumerate(['bfree','drct']):
            v,a,b=results[(k,metric,method)]
            cy=y+(-12 if i==0 else 12)
            d.line((x0+scale*a,cy,x0+scale*b,cy),fill=cols[i],width=5)
            x=x0+scale*v
            d.ellipse((x-8,cy-8,x+8,cy+8),fill=cols[i])
            def f(n):return ('+' if n>0 else '')+str(round(n))
            label(1300+i*248,y,f'{f(v)}  [{f(a)}, {f(b)}]',24,cols[i],'mm')
    def bar(y,title,span):
        d.rectangle((56,y-28,1664,y+28),fill='#f0f4f6')
        label(68,y,title,25)
        for k,x in [(-span,538),(0,843),(span,1148)]:label(x,y,str(k) if k<=0 else '+'+str(k),22,gray,'mm')
        for i,n in enumerate(['B-Free','DRCT']):label(1300+i*248,y,n,25,cols[i],'mm')
    bar(210,'主实验与原构想的补充检验',50)
    row(298,'重建融合  对  仅重校准','net_vs_recal','plus_patch',50)
    row(392,'遮挡不确定块  对  随机遮挡','net','weak_uncertain_trust-vs-random_trust',50)
    bar(483,'探索性对照 · 保留 11 个特征',250)
    row(572,'定向取 16 块  对  原鉴伪器','net','raw11_16-vs-base',250)
    row(666,'定向取 16 块  对  随机取 16 块','net','raw11_16-vs-raw11_random',250)
    row(760,'原始统计  对  重建残差（同 16 块）','net','raw11_16-vs-recon11_16',250)
    label(64,852,'上下两组横轴刻度不同。每行只比较该行标出的两种方法。区间固定本次拟合，未校正多重比较。',25,gray)
    label(64,898,'单次拟合种子 20261218。探索性方案在看过主结果后追加，仍需新数据验证。',25,gray)
    im.save(output)
if __name__=='__main__':plot(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
