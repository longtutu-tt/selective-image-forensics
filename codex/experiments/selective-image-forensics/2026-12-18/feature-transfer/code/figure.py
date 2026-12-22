from pathlib import Path
import csv,sys
from PIL import Image,ImageDraw,ImageFont
def main(root):
    def read(k):
        with (root/'results'/k).open(encoding='utf8') as f:return list(csv.DictReader(f))
    im=Image.new('RGB',(1680,1090),'#f6f6f2')
    d=ImageDraw.Draw(im)
    ink='#122c40';muted='#445d70';teal='#006f63';orange='#b44729'
    def txt(x,y,s,n,col=ink,b=False,anchor='lm'):
        face='msyhbd.ttc' if b else 'msyh.ttc'
        font=ImageFont.truetype('C:/Windows/Fonts/'+face,n)
        d.text((x,y),str(s),font=font,fill=col,anchor=anchor)
    txt(65,58,'图像鉴伪    /    选择性复核                                    2026.12.18',22,teal,True)
    txt(62,129,'同样的局部证据，换一种改判规则会怎样？',48,ink,True)
    txt(65,196,'每格为相对首轮减少的错误张数。正数表示少错，负数表示多错。每个数据集单独计算，不能跨行相加。',25,muted)
    for x,w,title in [(65,359,'评测来源'),(440,160,'首轮模型'),(623,470,'单图阈值复核'),(1110,505,'整批保留原判假数')]:
        d.rounded_rectangle((x,250,x+w,304),radius=6,fill=ink)
        txt(x+w//2,276,title,24,'white',True,'mm')
    for x,s in [(700,'少误报'),(853,'少漏检'),(1010,'净纠正'),(1190,'少误报'),(1355,'少漏检'),(1527,'净纠正')]:txt(x,339,s,22,muted,False,'mm')
    for i,(t,name,desc) in enumerate([('wild','WildFake','6,230 张 · 探索'),('hold','CF 追加组','1,669 张 · 探索'),('holdjpg','追加组重编码','相同 1,669 张 · JPEG 92'),('seal','CF 全 JPEG 组','1,134 张 · 规则锁定后验证')]):
        tab=read(t+'-swap-metrics.csv')
        y=364+i*139
        d.rounded_rectangle((65,y,1615,y+128),radius=8,fill='white')
        txt(86,y+42,name,27,ink,True);txt(86,y+88,desc,20,muted)
        for j,det in enumerate(['bfree','drct']):
            a={r['method']:r for r in tab if r['detector']==det};row=y+34+60*j
            txt(517,row,['B-Free','DRCT'][j],23,ink,True,'mm')
            for key,xs in [('plain',[700,853,1010]),('swap',[1190,1355,1527])]:
                vals=[int(a['base'][k])-int(a[key][k]) for k in ['fp','fn']]+[int(a[key]['net'])]
                for u,(xx,v) in enumerate(zip(xs,vals)):
                    col=orange if v<0 else teal if v>0 else muted
                    if u==2:d.rounded_rectangle((xx-64,row-25,xx+64,row+25),radius=5,fill='#e6f3ef' if v>=0 else '#f6e9e0')
                    txt(xx,row,('%+d'%v) if v else '0',26,col,u==2,'mm')
        for x in [431,610,1100]:d.line((x,y+12,x,y+116),fill='#d6e0df',width=2)
    txt(66,960,'固定判假数量约束两类错误同向、等量变化，方向仍可能是变差。结果也受同批图片构成影响。',25,ink,True)
    txt(66,1019,'CF 为 Community Forensics 非官方分片。全 JPEG 组为 LAION 与 Firefly Image 2 / 3，和追加组同库、不同图。',22,muted)
    im.save(root/'comparison.png')
if __name__=='__main__':main(Path(sys.argv[1]))
