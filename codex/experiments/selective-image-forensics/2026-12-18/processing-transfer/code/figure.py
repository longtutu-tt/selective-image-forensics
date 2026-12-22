from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import csv,sys
def render(s):
    def rows(key):
        with (s/'results'/key).open(encoding='utf8') as f:return list(csv.DictReader(f))
    ops=['native','jpeg95','jpeg75','jpeg50','webp75','resize','crop','blur','sharpen','chain']
    names=['原输入','JPEG 95','JPEG 75','JPEG 50','WebP 75','缩放','裁剪','模糊','锐化','连续处理']
    dets=['bfree','drct','dda','resnetnd']
    labels=['B-Free','DRCT','DDA','ResNet-ND']
    data={(r['det'],r['view'],r['method']):r for r in rows('overview.csv') if r['group']=='external'}
    im=Image.new('RGB',(1872,1350),'#f5f6f3')
    draw=ImageDraw.Draw(im)
    ink='#122c3b';mute='#415866';teal='#086853';rust='#96411d'
    fonts={}
    def txt(x,y,t,size,col=ink,b=False,an='lm'):
        if (b,size) not in fonts:fonts[b,size]=ImageFont.truetype('C:/Windows/Fonts/'+('msyhbd.ttc' if b else 'msyh.ttc'),size)
        draw.text((x,y),t,font=fonts[b,size],fill=col,anchor=an)
    def cell(x,y,val):
        a=min(abs(val)/3.5,1)
        mid=(185,227,214) if val>0 else (248,202,177)
        bg=tuple(round(255*(1-a)+a*v) for v in mid)
        draw.rounded_rectangle((x-85,y-30,x+85,y+30),radius=5,fill=bg)
        txt(x,y,(f'{val:+.2f}' if abs(val)>.005 else '0.00'),27,teal if val>.005 else rust if val<-.005 else mute,True,'mm')
    txt(64,52,'图像鉴伪     /     跨处理与跨模型实验        ·        2026.12.18',23,teal,True)
    txt(62,128,'同一批图片经不同处理后，复核能补回多少错误？',50,ink,True)
    txt(64,199,'相对首轮的平衡准确率变化，单位为百分点。每格对三组新数据等权平均，绿色表示改善，橙色表示退化。',25,mute)
    for x,method,head,sub in [(330,'real','真图统计复核','候审 30%，保留原判假总数'),(1120,'single','选择性双模型复核','首分在 0.1 到 0.9 之间时再调用一个模型')]:
        draw.rounded_rectangle((x-90,252,x+641,356),radius=9,fill=ink)
        txt(x+275,284,head,30,'white',True,'mm')
        txt(x+275,329,sub,21,'#d8e6ed',False,'mm')
        for i,lab in enumerate(labels):txt(x+185*i,395,lab,24,ink,True,'mm')
        for j,op in enumerate(ops+['all']):
            yy=464+j*67+(20 if j==10 else 0)
            for i,d in enumerate(dets):cell(x+185*i,yy,float(data[d,op,method]['gain_pp']))
    txt(64,394,'处理条件',24,mute,True)
    for j,lab in enumerate(names+['十项均值']):txt(64,464+j*67+(20 if j==10 else 0),lab,24,ink,j==10)
    draw.line((64,1107,1780,1107),fill='#95a6ab',width=2)
    txt(64,1236,'三组共 1,350 张新图，每张有 10 个视图。DDA 与 B-Free 互为复核器，DRCT 和 ResNet50NoDown 由 DDA 复核。',23,ink,True)
    txt(64,1295,'每格均值可能掩盖单个来源的退化。历史 JPEG 组和新增 600 张随机传播图单列于报告，未计入此图。',23,mute)
    im.save(s/'comparison.png')
if __name__=='__main__':render(Path(sys.argv[1]))
