"""Exploratory joint 16-hole masking with weak labels from 64 images, 64 more for fusion."""
from diagnostics import *
def masks(z,probs,rng_idx,kind):
    if kind=='random':return rng_idx
    if kind=='uncertain':return np.argsort(abs(probs-.5),axis=1,kind='stable')[:,:16]
    if kind=='suspect':return np.argsort(-probs,axis=1,kind='stable')[:,:16]
    raise ValueError(kind)
def joint(a,q,ids,mode):
    # 16 targets removed at once, closest 8 visible positions used per target.
    dt=dist[ids].copy()
    visible=np.ones(a.shape[:2],bool)
    np.put_along_axis(visible,ids,False,axis=1)
    dt=np.where(visible[:,None,:],dt,1000)
    j=np.argsort(dt,axis=2,kind='stable')[:,:,:8]
    ii=np.arange(len(a))[:,None,None]
    assert visible[ii,j].all()
    d=np.take_along_axis(dt,j,axis=2)
    w=np.exp(-.5*(d-d.min(-1,keepdims=True)))
    if mode=='trust':w*=np.where(q[ii,j]<.5,1.,.25)
    if mode=='soft':w*=np.maximum(.1,1-q[ii,j])
    est=np.einsum('bijk,bij->bik',a[ii,j,2:],w/w.sum(-1,keepdims=True))
    err=np.abs(a[ii[:,:,0],ids,2:]-est).mean(-1)
    texture=np.median(a[ii,j,0],axis=2)
    return err,texture
def run(root,out):
    rows=read(root/'manifest.csv')
    g,y,a,r,blocks=metadata(rows)
    b=(~a)&(g!='synthbuster')
    bank=r&(y==0)
    for row,d in zip(rows[a.sum():],read(root/'drct-b.csv')):
        assert row['id']==d['id'];row['drct']=d['center']
    z=np.load(root/'tiles.npz')['z']
    loc,scale=medscale(z[bank].reshape(-1,z.shape[-1]))
    zz=np.clip((z-loc)/scale,-8,8)
    rng_idx=random_indices(rows)
    table=[];per=[]
    for det in ['bfree','drct']:
        p=np.array([float(t[det]) for t in rows]);base=(p>=.5).astype(int)
        h=abs(p-.5)<=cut(p,a)
        train=np.random.default_rng(SEED).choice(np.flatnonzero(a&~r&h),128,replace=False)
        patch,ft=train[:64],train[64:]
        clf=LogisticRegression(class_weight='balanced',C=.05,max_iter=500,tol=1.e-7)
        clf.fit(zz[patch].reshape(-1,z.shape[-1]),np.repeat(y[patch],64))
        q=clf.predict_proba(zz.reshape(-1,z.shape[-1]))[:,1].reshape(z.shape[:2])
        common=np.unique(np.r_[np.flatnonzero(bank|(b&h)),ft])
        idx=np.flatnonzero(b&h)
        mask_real=bank[common]
        lp=logit(p)
        def evaluate(mode,weight,score):
            value=lp[:,None] if mode=='recal' else np.stack([lp,score],axis=1)
            pred=base.copy()
            prob=train_lr(value,y,ft,idx)
            pred[idx]=prob>=.5
            for i,u in enumerate(idx):
                per.append(dict(detector=det,id=rows[u]['id'],policy=mode,weight=weight,score=score[u],prob=prob[i]))
            av=np.mean([auc(y[idx][g[idx]==s],score[idx][g[idx]==s]) for s in PRIMARY])
            final=np.mean([auc(y[idx][g[idx]==s],prob[g[idx]==s]) for s in PRIMARY])
            table.append(dict(detector=det,selection=mode,weight=weight,patch_train_real=sum(y[patch]==0),
                    fusion_train_real=sum(y[ft]==0),macro_hard_auc=av,macro_fused_auc=final,
                    **aggregate(pred,b,y,base,h)))
        evaluate('recal','none',p)
        for name in ['random','uncertain','suspect']:
            ids=masks(zz[common],q[common],rng_idx[common],name)
            for mode in ['distance','trust','soft']:
                err,texture=joint(zz[common],q[common],ids,mode)
                edges=np.quantile(texture[mask_real],[.2,.4,.6,.8])
                bins=np.searchsorted(edges,texture)
                stats=np.array([medscale(err[(bins==k)&mask_real[:,None]]) for k in range(5)])
                loc_i,scale_i=stats[bins].transpose(2,0,1)
                score=np.zeros(len(p))
                score[common]=np.median(abs(err-loc_i)/scale_i,axis=1)
                evaluate(name,mode,score)
    save(out/'weak_patch.csv',table);save(out/'weak_per_image.csv',per)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
