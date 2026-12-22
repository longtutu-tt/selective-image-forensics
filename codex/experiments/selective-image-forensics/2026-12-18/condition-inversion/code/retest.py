from views import *
from micro import logit
from lattice import estimate,project,pad
DE=['drct','bfree','resnetnd','dda']
def one(task):
    path,idx,h=task
    with path.open('rb') as f:
        f.seek(idx*STEP);buf=f.read(STEP)
    assert sha(buf)==h
    st=time.perf_counter();s,k,e=estimate(buf);t1=time.perf_counter()
    im=pad(project(buf,s,k));t2=time.perf_counter()
    flip=np.frombuffer(buf,'u1').reshape(512,512,3)[:,::-1].tobytes()
    return flip,im,s,k,e,1000*(t1-st),1000*(t2-t1)
def retest(s,d):
    tag='audit-'+d
    tasks=[];meta=[];hashes=[]
    for t in ['fresh','bench','small','known','stream','ext','reserve']:
        root=s if t in ['ext','reserve'] else s.parent/'phase3'
        rows=read(root/(t+'.csv'));hs=read(root/(t+'-hashes.csv'));n=len(rows)
        orig=read(root/f'{t}-{d}.csv')
        ops=list(hs[0])[1:];assert len(orig)==len(ops)*n
        for k,view in enumerate(ops):
            p=np.array([float(r['p']) for r in orig[k*n:(k+1)*n]])
            ids=np.argsort(abs(logit(p)),kind='stable')[:n//10]
            for i in ids:
                r=rows[i];assert orig[k*n+i]['id']==r['id'] and orig[k*n+i]['view']==view
                tasks.append((root/(t+'-views.rgb'),i+k*n,hs[i][view]))
                meta.append(dict(tag=t,view=view,d=d,origid=r['id'],y=r['y'],p=p[i],n=n))
    with (s/(tag+'-views.rgb')).open('wb') as f,ProcessPoolExecutor(5) as ex:
        for j,(a,b,side,k,e,ms1,ms2) in enumerate(ex.map(one,tasks,chunksize=5)):
            f.seek(j*STEP);f.write(a);f.seek((j+len(meta))*STEP);f.write(b)
            key=sha((meta[j]['view']+meta[j]['origid']).encode())
            hashes.append(dict(id=key,flip=sha(a),inverse=sha(b)))
            meta[j].update(id=key,side=side,kernel=k,fit=e,estimate_ms=ms1,project_ms=ms2)
    dump(s/f'results/{tag}.csv',meta);dump(s/(tag+'-hashes.csv'),hashes)
    print('ok',tag,len(hashes),flush=True)
if __name__=='__main__':
    s=Path(sys.argv[1])
    for d in DE:
        while not (s/f'reserve-{d}.csv').exists() or len(read(s/f'reserve-{d}.csv'))!=1200:time.sleep(2)
        retest(s,d)
