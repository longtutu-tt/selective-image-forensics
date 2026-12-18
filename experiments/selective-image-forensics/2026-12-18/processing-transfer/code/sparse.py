"""Selective review of exactly 16 blocks. Input is the original AI score and its 512x512 RGB crop."""
import numpy as np
from PIL import Image
import json,sys
from pathlib import Path

def locate(rgb,p):
    t=np.frombuffer(rgb,np.uint8).reshape(8,64,8,64,3).transpose(0,2,1,3,4).reshape(64,64,64,3)
    c=t.transpose(3,0,1,2).astype('f',order='C')
    y=c[0]*.299+c[1]*.587+c[2]*.114
    x=np.abs(y[:,:,1:]-y[:,:,:-1])
    v=np.abs(y[:,1:]-y[:,:-1])
    g=(x.mean((1,2))+v.mean((1,2)))*.5
    a=np.stack([np.log(g+.05),np.log(y.std((1,2))+.05)],1)
    a=np.clip((a-np.array(p['loc'][:2],'f'))/np.array(p['scale'][:2],'f'),-8,8)
    b=np.pad(a.reshape(8,8,2),((1,1),(1,1),(0,0)),constant_values=np.nan)
    ctx=np.stack([b[i:i+8,j:j+8] for i in range(3) for j in range(3) if (i,j)!=(1,1)])
    med=np.nanmedian(ctx,axis=0).reshape(64,2)
    ids=np.argsort(-abs(a-med).sum(1),kind='stable')[:16]
    return ids,c[:,ids],y[ids],x[ids],v[ids],g[ids]

def vector(rgb,p):
    ids,c,y,x,v,g=locate(rgb,p)
    def avg(q):return q.mean((1,2))
    def rms(a):return np.sqrt(avg(a*a)+1.e-5)
    def hp(a):return a[:,1:-1,1:-1]-(a[:,1:-1,:-2]+a[:,1:-1,2:]+a[:,:-2,1:-1]+a[:,2:,1:-1])*.25
    def corr(a,b):return avg(a*b)/(rms(a)*rms(b)+.01)
    def log(a):return np.log(a+.05)
    f=hp(y);u=hp(c[0]-c[1]);w=hp(c[2]-c[1])
    five=[log(.5*(rms(u)+rms(w))),corr(f[:,:,1:],f[:,:,:-1]),corr(f[:,1:],f[:,:-1]),
          corr(f[:,1:,1:],f[:,:-1,:-1]),corr(u,w)]
    if p['mode']=='five':
        vals=five
        cols=[3,4,5,6,11]
    else:
        def grid(q):
            return log(.5*(avg(x[:,:,q-1::q])+avg(v[:,q-1::q])))-log(g)
        lh=log(rms(f))
        vals=[lh,*five[:4],lh-log(avg(abs(f))),log(avg(x))-log(avg(v)),grid(8),grid(2),five[4],lh-log(g)]
        cols=list(range(2,13))
    z=np.stack(vals,1)
    a=np.clip((z-np.array(p['loc'],'f')[cols])/np.array(p['scale'],'f')[cols],-8,8)
    return ids,np.median(a,axis=0)

def params(det,mode='full'):
    if det not in ['bfree','drct'] or mode not in ['full','five']:raise ValueError((det,mode))
    path=Path(__file__).with_name('sparse.json')
    return json.loads(path.read_text(encoding='utf8'))[det][mode]

def review(p,score,rgb=None):
    if not 0<=score<=1:raise ValueError('The score must be the probability of the AI class.')
    base=int(score>=.5)
    out=dict(base=base,reviewed=False,decision=base)
    if abs(score-.5)>p['margin']:return out
    if rgb is None:raise ValueError('Need RGB bytes of a 512x512 center crop for review.')
    ids,v=vector(rgb,p)
    s=np.clip(float(score),1.e-6,1-1.e-6)
    value=float(np.r_[np.log(s/(1-s)),v]@p['w']+p['b'])
    q=float(1/(1+np.exp(-np.clip(value,-80,80))))
    out.update(reviewed=True,decision=int(q>=p['threshold']),tile_indices=ids.tolist(),
               head_score=q,threshold=p['threshold'])
    return out

def review_file(det,score,path,mode='full'):
    p=params(det,mode)
    if abs(score-.5)>p['margin']:return review(p,score)
    with Image.open(path) as im:
        if min(im.size)<512:raise ValueError('Short side below 512. No implicit resize.')
        x=(im.width-512)//2;y=(im.height-512)//2
        rgb=im.convert('RGB').crop((x,y,x+512,y+512)).tobytes()
    return review(p,score,rgb)

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('det',choices=['bfree','drct'])
    a.add_argument('score',type=float)
    a.add_argument('path')
    a.add_argument('--mode',choices=['five','full'],default='full')
    args=a.parse_args()
    print(json.dumps(review_file(args.det,args.score,args.path,args.mode),indent=2))
