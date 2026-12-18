from views import *
from novel import novel
from lattice import *
def worker(task):
    s,t,j,n=task
    with (s/(t+'-views.rgb')).open('rb') as f:
        f.seek(j*STEP);raw=f.read(STEP)
        views=['native','unknown','linear'] if t=='reserve' else ['native','unknown']
        rr=[];pre=novel(raw,True)
        for i,v in enumerate(views):
            f.seek((i*n+j)*STEP);buf=f.read(STEP)
            if not i:
                # F/G native was created from an exact 256 source. Recover source from the pool export separately.
                truth=None;expected=256
            else:
                truth=np.asarray(pre);expected=pre.width
                assert buf==pre.resize((512,512),Image.Resampling.BILINEAR if v=='linear' else Image.Resampling.BICUBIC).tobytes()
            st=time.perf_counter();z,k,e=estimate(buf);t1=time.perf_counter()
            out=project(buf,z,k);t2=time.perf_counter()
            a=dict(tag=t,view=v,id=sha(raw),side=expected,est=z,exact=int(z==expected),kernel=k,fit=e,
                kernel_hit=int(k==('linear' if v=='linear' else 'cubic')),mae=abs(expected-z),est_ms=(t1-st)*1000,proj_ms=(t2-t1)*1000)
            if truth is not None:
                def mse(x):return np.mean((np.asarray(x).astype(float)-truth)**2)
                base=Image.frombytes('RGB',(512,512),buf)
                lin=base.resize(pre.size,Image.Resampling.LANCZOS)
                exact=Image.fromarray(out).resize(pre.size,Image.Resampling.LANCZOS)
                oracle=project(buf,expected,'linear' if v=='linear' else 'cubic')
                a.update(mse_lanczos=mse(lin),mse_inv=mse(exact),mse_oracle=mse(oracle),mae_inv=np.abs(np.array(exact).astype(float)-truth).mean())
            rr.append(a)
    return rr
if __name__=='__main__':
    s=Path(sys.argv[1]);allrows=[]
    with ProcessPoolExecutor(4) as ex:
        for t in ['ext','reserve']:
            n=len(read(s/(t+'.csv')))
            for rows in ex.map(worker,[(s,t,j,n) for j in range(n)],chunksize=5):allrows+=rows
            print('ok',t,flush=True)
    import pandas as pd
    a=pd.DataFrame(allrows);a.to_csv(s/'results/lattice.csv',index=False)
    print(a.groupby(['tag','view'])[['exact','mae','kernel_hit','mse_lanczos','mse_inv','mse_oracle','mae_inv']].mean().to_string())
