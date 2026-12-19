from mixture import *
from light import review
import time
def small(s,runtime=False):
    o=s/'results';a=s/'bank'
    p=fit_mix(a)[0]['raw_mix'];assert (p['weight'][39:]==0).all()
    q={k:v[:39] if k in ('center','scale','weight') else v for k,v in p.items()}
    np.savez_compressed(o/'raw39.npz',**q)
    if not runtime:return
    cs=pd.read_csv(o/'l-cases.csv.gz');b=np.memmap(s/'l-views.rgb',dtype='u1',mode='r').reshape(-1,512*512*3)
    detail=[]
    for d in D:
        t=cs[cs.det==d];p=t.p.to_numpy();st=time.perf_counter()
        out,ix,aux=review(b,p,'fixed',o/'raw39.npz')
        ms=(time.perf_counter()-st)*1000
        assert np.array_equal(out,t.raw_mix)
        detail.append(dict(det=d,ms=ms,n=len(out),count=len(ix)))
    pd.DataFrame(detail).to_csv(o/'runtime39.csv',index=False)
    print('raw39 ms per input',sum(t['ms'] for t in detail)/len(cs))
if __name__=='__main__':small(Path(sys.argv[1]),'rgb' in sys.argv)
