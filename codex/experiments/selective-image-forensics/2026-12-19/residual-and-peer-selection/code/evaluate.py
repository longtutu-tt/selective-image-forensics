from fit import *
from peer import shortlist, fuse as combine
from sidecar import infer_side,fuse as old_fuse
from scipy.stats import rankdata
V=['native','unknown','recode']
def auc(y,z):
    y=np.array(y,bool);n=y.sum()
    return 100*(rankdata(z)[y].sum()-n*(n+1)/2)/n/(len(y)-n) if 0<n<len(y) else np.nan
def data(a,k):
    lab=pd.read_csv(a/f'{k}.csv');x=np.load(a/f'{k}.npy');n=len(x)
    assert np.array_equal(lab.id,pd.read_csv(a/f'{k}-chain.csv').id)
    a0=[]
    for d in D:
        q=pd.read_csv(a/f'{k}-{d}.csv')
        assert np.array_equal(q.id,np.tile(lab.id,3)) and np.array_equal(q.view,np.repeat(V,n))
        a0.append(q.p.to_numpy().reshape(3,n).T)
    return lab,x,np.stack(a0,axis=-1)
def accuracy(y,q):return np.where(y,q,1.-q)
def stats(y,b,q):
    orig=b==y;acc=accuracy(y,q)
    fp=q[y==0].sum();fn=(1.-q[y==1]).sum()
    return dict(n=len(y),base=100*orig.mean(),acc=100*acc.mean(),gain=100*(acc-orig).mean(),
        fix=acc[~orig].sum(),harm=(1.-acc[orig]).sum(),fp=fp,fn=fn,
        fpr=100*fp/(y==0).sum(),fnr=100*fn/y.sum(),nfake=q.sum())
def evaluate(s):
    a=s/'bank';o=s/'results';pars,maps=fit(s);old=dict(np.load(a/'fifth.npz'));constant=np.load(a/'constant.npy')
    scores=[];cases=[];metrics=[];diagnostics=[];detail=[];groups=[];perms=[]
    pivot={'drct':'dda','bfree':'dda','resnetnd':'dda','dda':'bfree'}
    for k in 'jk':
        lab,x,P=data(a,k);n=len(lab);y=lab.y.to_numpy()
        z={key:score(x,t) if key!='real' else distance(x,t) for key,t in pars.items()}
        z['fifth']=infer_side(x[:,:,39:129],old)
        # Generate a common random priority per image across detectors/views in each repeat.
        rng=np.random.default_rng(6006+ord(k));pri=rng.random((2000,n))
        for j,v in enumerate(V):
            scores.append(pd.DataFrame(dict(tag=k,view=v,id=lab.id,y=y,**{key:t[:,j] for key,t in z.items()})))
            for name,t in z.items():
                zj=t[:,j];ref=t[:,max(0,j-1)]
                diagnostics.append(dict(tag=k,view=v,method=name,auc=auc(y,zj),
                    flip=100*((zj>=0)!=(ref>=0)).mean(),mae=np.mean(abs(zj-ref)),sd=zj.std()))
                for src in lab.src[y==1].unique():
                    u=(lab.src==src).to_numpy()|(y==0)
                    detail.append(dict(tag=k,view=v,src=src,method=name,n_fake=y[u].sum(),auc=auc(y[u],zj[u])))
            for h,d in enumerate(D):
                p=P[:,j,h];b=p>=.5;l=logit(p)
                ii=shortlist(p);ii=ii[p[ii].argsort(kind='stable')]
                mask=np.zeros(n,bool);mask[ii]=True
                preds={'base':b}
                def rev(m,u):
                    q=b.copy();q[ii]=u;preds[m]=q
                for key,t in z.items():
                    rev(key,rerank(p[ii],t[ii,j]))
                rev('free',l[ii]+.5*np.tanh(z['main'][ii,j])>=0)
                ss=abs(l)<=.5
                preds['single']=np.where(ss,l+.5*np.tanh(z['main'][:,j])>=0,b)
                rev('v5',old_fuse(p[ii],z['fifth'][ii,j],old['gates'][h])>=0)
                rev('bias',old_fuse(p[ii],np.zeros(len(ii)),constant[h])>=0)
                # Candidate strata never use labels or generator names.
                blocks=ii.reshape(-1,10)
                pairs=(y[blocks][:,:,None]==1)&(y[blocks][:,None,:]==0)
                def concordance(values):
                    r=values[blocks];gap=r[:,:,None]-r[:,None,:]
                    return ((gap>0)+.5*(gap==0))[pairs].sum()
                groups.append(dict(tag=k,view=v,det=d,npairs=pairs.sum(),first=concordance(p),
                    **{key:concordance(t[:,j]) for key,t in z.items()}))
                idx=np.take_along_axis(blocks[None,:,:],pri[:,blocks].argsort(axis=2),axis=2).reshape(len(pri),-1)
                mix=l[ii]+.5*np.tanh(z['main'][idx,j]);count=b[ii].sum()
                rr=(-mix).argsort(axis=1,kind='stable').argsort(axis=1)<count
                q=b.astype(float);q[ii]=rr.mean(0);preds['shuffled']=q
                gain=100*((rr==y[ii]).astype(float)-(b[ii]==y[ii])).sum(1)/n
                perms.append(pd.DataFrame(dict(tag=k,view=v,det=d,repeat=np.arange(len(gain)),gain=gain)))
                for j2,peer in enumerate(D):
                    if h!=j2:rev('with_'+peer,combine(p[ii],P[ii,j,j2]))
                    else:preds['with_'+peer]=b.copy()
                others=[t for t in D if t!=d]
                peers=np.stack([preds['with_'+t] for t in others])
                for method,partner in [('chosen',maps[256][d]),('fixed',pivot[d]),('strong',maps['strong'][d])]:
                    preds[method]=preds['with_'+partner]
                preds['random']=peers.mean(0)
                preds['hindsight']=peers[np.argmax((peers==y).sum(1))]
                preds['oracle']=np.where((peers==y).any(0),y,b)
                for m,q in preds.items():
                    if m in ['main','phase','multi','plain','raw','real','d_phase','d_multi','no_align','all','fifth','shuffled']:
                        assert np.isclose(q.sum(),b.sum())
                    if m!='single':assert np.array_equal(q[~mask],b[~mask])
                    metrics.append(dict(tag=k,view=v,det=d,method=m,n_review=(ss.sum() if m=='single' else 0 if m=='base' else len(ii)),**stats(y,b,q)))
                cases.append(pd.DataFrame(dict(tag=k,view=v,det=d,id=lab.id,src=lab.src,y=y,p=p,selected=mask.astype(int),
                    single_selected=ss.astype(int),**{m:q.astype(float) for m,q in preds.items()})))
    for name,frames in [('cases',cases),('scores',scores),('permutations',perms)]:
        pd.concat(frames).to_csv(o/(name+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    for name,rows in [('metrics',metrics),('pairs',groups),('by_generator',detail),('diagnostics',diagnostics)]:
        pd.DataFrame(rows).to_csv(o/(name+'.csv'),index=False)
if __name__=='__main__':evaluate(Path(sys.argv[1]))
