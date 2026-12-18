from views import *
from period import phase
def job(task):
    path,i,truth=task
    with path.open('rb') as f:f.seek(i*STEP);raw=f.read(STEP)
    out=[]
    for t in ['native','jpeg95','jpeg75','webp75']:
        b=process(raw,t)
        side,q=phase(b)
        out.append(dict(id=truth['id'],test=t,actual=int(truth['side']),est=side,confidence=q,hit=int(side==int(truth['side']))))
    return out
if __name__=='__main__':
    s=Path(sys.argv[1]);r=read(s/'results/reserve-chain.csv')
    with ProcessPoolExecutor(4) as pool:
        result=sum(pool.map(job,[(s/'reserve-views.rgb',i+len(r),x) for i,x in enumerate(r)],chunksize=4),[])
    dump(s/'results/period.csv',result)
    import pandas as pd
    print(pd.DataFrame(result).groupby('test')[['hit','confidence']].mean())
