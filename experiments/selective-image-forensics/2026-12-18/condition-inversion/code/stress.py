from views import *
from lattice import estimate
def job(task):
    s,i,truth,n=task
    with (s/'reserve-views.rgb').open('rb') as f:f.seek((i+n)*STEP);raw=f.read(STEP)
    im=Image.frombytes('RGB',(512,512),raw)
    out=[]
    for t in ['jpeg95','jpeg75','webp75','shift1','crop_center']:
        if t=='shift1':b=np.roll(np.asarray(im),1,axis=(0,1)).tobytes()
        elif t=='crop_center':b=im.crop((8,8,504,504)).resize((512,512),Image.Resampling.BICUBIC).tobytes()
        else:b=process(raw,t)
        side,k,e=estimate(b)
        out.append(dict(id=truth['id'],test=t,actual=int(truth['side']),est=side,k=k,e=e,hit=int(side==int(truth['side'])),reject=int(side==512)))
    return out
if __name__=='__main__':
    s=Path(sys.argv[1]);r=read(s/'results/reserve-chain.csv')
    with ProcessPoolExecutor(3) as pool:
        result=sum(pool.map(job,[(s,i,x,len(r)) for i,x in enumerate(r)],chunksize=6),[])
    dump(s/'results/stress.csv',result)
    import pandas as pd
    print(pd.DataFrame(result).groupby('test')[['hit','reject']].mean())
