from compare7 import *
import condition,time
def verify(s,rgb=False):
    o=s/'results';a=s/'bank'
    t=pd.read_csv(o/'cases.csv.gz');m=pd.read_csv(o/'metrics.csv');gt=pd.read_csv(o/'gains.csv.gz')
    real=pd.read_csv(o/'real-only.csv')
    sets=[set(load0(s,k)[0].id) for k in 'hijkmn']
    assert sum(map(len,sets))==len(set.union(*sets))
    assert len(real)==1000 and set(real.id)==set.union(*[set(q.id[q.y==0]) for q in (load0(s,k)[0] for k in 'hijk')])
    logs=[];count=0;routecheck=0
    for k in 'mn':
        lab,x,P=load(s,k);n=len(lab)
        if rgb:buffers=np.memmap(s/f'{k}-views.rgb',dtype='u1',mode='r').reshape(3,n,512*512*3)
        for j,v in enumerate(V):
            for h,d in enumerate(D):
                z=t[(t.tag==k)&(t.view==v)&(t.det==d)];p=P[:,j,h];b=p>=.5;y=lab.y.to_numpy()
                assert np.array_equal(z.id,lab.id) and np.allclose(z.p,p)
                assert np.array_equal(z.base,b)
                ii=shortlist(p);assert np.array_equal(np.flatnonzero(z.selected),np.sort(ii))
                for r0 in m[(m.tag==k)&(m.view==v)&(m.det==d)].itertuples():
                    val=z[r0.method].to_numpy();delta=abs(val-y);prev=(b!=y)
                    errors=np.array([delta[y==0].sum(),delta[y==1].sum(),(1-delta[prev]).sum(),delta[~prev].sum(),100*(1-delta.mean()),100*(prev.mean()-delta.mean())])
                    assert np.allclose(errors,[r0.fp,r0.fn,r0.fix,r0.harm,r0.acc,r0.gain])
                    count+=1
                gg=gt[(gt.tag==k)&(gt.view==v)&(gt.det==d)]
                assert np.array_equal(z.id.iloc[ii],gg.id)
                q=np.array([P[ia,j,D.index(name)] for ia,name in zip(ii,gg.chosen,strict=True)])
                assert np.array_equal(z.dynamic.iloc[ii],logit(p[ii])+.5*logit(q).clip(-6,6)>=0)
                assert np.all(gg.chosen!=d)
                routecheck+=len(q)
                if not rgb:continue
                for method,mod in [('conditional','fixed'),('single','single')]:
                    start=time.perf_counter();out,ids,u=condition.review(buffers[j],p,mod,o/'conditional.npz')
                    elapsed=(time.perf_counter()-start)*1000
                    assert np.array_equal(z[method],out)
                    logs.append(dict(tag=k,view=v,det=d,method=method,n=n,calls=len(ids),ms=elapsed))
                for method,file in [('dynamic','route'),('positive','route'),('mixed','mixed')]:
                    asked=[]
                    def lookup(peer,ix):
                        assert peer!=d
                        asked.extend(ix)
                        return P[ix,j,D.index(peer)]
                    start=time.perf_counter()
                    out,ids,choice,gain=route.review(buffers[j],p,d,lookup,o/(file+'.npz'),method=='positive')
                    elapsed=(time.perf_counter()-start)*1000
                    assert np.array_equal(z[method],out)
                    assert len(asked)==len(set(asked))<=len(ii) and set(asked)<=set(ii)
                    if method=='dynamic':
                        assert np.array_equal(gg.chosen,choice) and np.allclose(gg.utility,gain)
                    logs.append(dict(tag=k,view=v,det=d,method=method,n=n,calls=len(asked),ms=elapsed))
        print('verified',k,count,routecheck,flush=True)
    if rgb:write(logs,o,'runtime')
    print('outcomes',len(t),'stats',count,'decisions',routecheck,flush=True)
if __name__=='__main__':verify(Path(sys.argv[1]),'rgb' in sys.argv)
