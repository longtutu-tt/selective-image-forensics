from extract import *
from collections import defaultdict
SEED=20261218
SOURCES=['imagenet_adm','socialrf','whichface','synthbuster']
MODES=['equal','distance','stable']
def group(r):
    if r['dataset']=='imagenet_adm':
        x=int(r['name'].split('[')[-1][:-1])
        return 'block%02d'%(x//(50 if r['y']=='0' else 2500))
    if r['dataset']=='synthbuster':return Path(r['name']).stem
    return r['id']
def metadata(rows):
    n=len(rows)
    G=np.array([r['dataset'] for r in rows]);Y=np.array([int(r['y']) for r in rows])
    A=np.array([r['cohort']=='A' for r in rows]);R=np.zeros(n,bool)
    blocks=np.array([group(r) for r in rows])
    for g in SOURCES:
        for y in (0,1):
            mask=(G==g)&(Y==y)&A
            if g=='synthbuster' and y==1:
                # Bind all generator variants to their corresponding real scene when present.
                real=(G==g)&A&(Y==0)
                seen=set(blocks[real])
                taken=set(blocks[real&R])
                available=sorted(set(blocks[mask])-seen,key=lambda x:sha(f'{SEED}-{g}-{y}-{x}'.encode()))
                from collections import Counter
                size=Counter(blocks[mask])
                remaining=250-sum(size[k] for k in taken)
                choices={0:()}
                for k in available:
                    for j,ks in list(choices.items()):
                        if j+size[k]<=remaining:choices.setdefault(j+size[k],ks+(k,))
                    if remaining in choices:break
                taken.update(choices[remaining])
                R[mask]=np.isin(blocks[mask],list(taken))
                assert R[mask].sum()==250
                continue
            groups=sorted(set(blocks[mask]),key=lambda x:sha(f'{SEED}-{g}-{y}-{x}'.encode()))
            R[mask]=np.isin(blocks[mask],groups[:len(groups)//2])
    assert not set(blocks[(G=='synthbuster')&R])&set(blocks[(G=='synthbuster')&A&~R])
    return G,Y,A,R,blocks
def medscale(x):
    a=np.median(x,axis=0)
    return a,np.maximum(1.4826*np.median(np.abs(x-a),axis=0),1.e-3)

xy=np.indices((8,8)).reshape(2,64).T
dist=((xy[:,None]-xy[None,:])**2).sum(-1)
nb=np.argsort(np.where(dist>0,dist,100),axis=1)[:,:8]
ds=np.take_along_axis(dist,nb,axis=1)
near=(ds<=2).astype('f')
dist_w=near*np.exp(-.5*ds).astype('f')
def context(z):
    # z[...,0:2] is for choosing locations. Predict the remaining 11 channels.
    ctx=z[:,nb,:]
    g=ctx[...,0]
    med=np.nanmedian(np.where(near>0,g,np.nan),axis=-1)
    area=np.nanmedian(np.where(near>0,ctx[...,1],np.nan),axis=-1)
    mismatch=np.abs(z[:,:,0]-med)+np.abs(z[:,:,1]-area)
    stable=1/(1+np.abs(g-med[:,:,None]))
    W=[near[None],dist_w[None],dist_w[None]*stable]
    out=[]
    for w in W:
        p=np.einsum('bijk,bij->bik',ctx[:,:,:,2:],w/w.sum(2,keepdims=True))
        out.append(p)
    return med,mismatch,out

def fit(z):
    loc,scale=medscale(z.reshape(-1,z.shape[-1]))
    a=np.clip((z-loc)/scale,-8,8)
    target=a[:,:,2:]
    med,diff,ps=context(a)
    edges=np.quantile(med,[.2,.4,.6,.8])
    self_edges=np.quantile(a[:,:,0],[.2,.4,.6,.8])
    bins=np.searchsorted(edges,med);own=np.searchsorted(self_edges,a[:,:,0])
    direct=np.array([medscale(target[own==q]) for q in range(5)])
    info={}
    for name,p in zip(MODES,ps):
        err=np.abs(target-p).mean(-1)
        info[name]=np.array([medscale(err[bins==q]) for q in range(5)])
    return loc,scale,edges,self_edges,direct,info

def transform(z,model,random_idx):
    loc,scale,edges,self_edges,direct,info=model
    a=np.clip((z-loc)/scale,-8,8)
    target=a[:,:,2:]
    med,diff,ps=context(a)
    bins=np.searchsorted(edges,med);own=np.searchsorted(self_edges,a[:,:,0])
    ref=direct[own]
    direct_dist=np.abs((target-ref[:,:,0])/ref[:,:,1]).mean(-1)
    ids=np.argsort(-diff,axis=1,kind='stable')[:,:16]
    picks={'target':ids,'random':random_idx,'all':None}
    out={}
    def agg(key,x):
        for mode,index in picks.items():
            xx=x if index is None else np.take_along_axis(x,index,axis=1)
            out[key+'_'+mode]=np.median(xx,axis=1)
    agg('direct',direct_dist)
    for name,p in zip(MODES,ps):
        err=np.abs(target-p).mean(-1)
        cal=info[name][bins]
        signed=(err-cal[:,:,0])/cal[:,:,1]
        agg(name,np.abs(signed))
        if name=='stable':
            agg('error',err)
            agg('signed',signed)
            out['stable_q75']=np.quantile(np.abs(signed),.75,axis=1)
            out['mix']=.5*(out['direct_target']+out['stable_target'])
    return out

def selected(z,model):
    loc,scale=model[:2]
    return np.argsort(-context(np.clip((z-loc)/scale,-8,8))[1],axis=1,kind='stable')[:,:16]

def score(z,idx,ref,query):
    model=fit(z[ref])
    n=len(z)
    res={}
    pos=np.flatnonzero(query)
    for step in range(0,len(pos),128):
        sel=pos[step:step+128]
        for k,v in transform(z[sel],model,idx[sel]).items():
            if k not in res:res[k]=np.full(n,np.nan)
            res[k][sel]=v
    return res

def random_indices(rows):
    return np.array([np.random.default_rng(SEED+int(r['id'][:12],16)).permutation(64)[:16] for r in rows])

def run(root):
    rows=read(root/'manifest.csv')
    z=np.load(root/'tiles.npz')['z']
    G,Y,A,R,blocks=metadata(rows)
    assert not ((~A)&R).any()
    ref=R&(Y==0)
    idx=random_indices(rows)
    assert ref.sum()==1000
    probe=z[:2].copy()
    pred=context(probe)[2]
    probe[:,17,:]+=100
    assert all(np.array_equal(x[:,17],y[:,17]) for x,y in zip(context(probe)[2],pred))
    for source in ['pooled']+SOURCES:
        t=time.perf_counter()
        include=G!=source
        features_out=score(z,idx,ref&include,~R)
        assert all(np.isfinite(x[~R]).all() for x in features_out.values())
        np.savez_compressed(root/f'{source}.npz',**features_out)
        print(source,int((ref&include).sum()),len(features_out),round(time.perf_counter()-t,2),flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
