from module10 import *
from train7 import load
import json,sys,shutil,pandas as pd
def train_space(X,c):
    # Whiten by the native real covariance. No test images used.
    e=[errors(X[:300,j],c) for j in range(3)]
    g=e[0].reshape(-1,12)
    lam,U=np.linalg.eigh(np.cov(g.T))
    W=(U*(lam+.05*lam.mean())**-.5)@U.T
    diff=np.concatenate([((a-e[0])@W).reshape(-1,12) for a in e[1:]])
    val,vec=np.linalg.eigh(diff.T@diff/len(diff));idx=np.argsort(-val)
    eig=vec[:,idx]
    # Stable eigenvector convention for reproducibility.
    eig*=np.sign(eig[np.argmax(abs(eig),axis=0),np.arange(12)])
    rnd=np.linalg.qr(np.random.default_rng(10171).normal(size=(12,6)))[0]
    return dict(center=g.mean(0),white=W,eig=eig,lam=val[idx],random=rnd)
def fithead(u,x,cf,rich,target,w):
    h=basis(u,x,cf,rich)
    a=w@h;y=w@target;h=h-a
    b=np.linalg.solve(h.T@(w[:,None]*h)+.03*np.eye(h.shape[1]),h.T@(w*target))
    return b,y-a@b
def fused(P,h,cfg):
    return combined(P[:,h],P[:,int(cfg['peer'][h])],h,cfg)
def fitview(T,X,P,v,cfg0,az):
    m=cfg0['prior'];pilot=slice(0,300);cal=slice(300,800);dev=slice(800,None)
    y=T.y.to_numpy()[dev]
    assert len(y)==1600 and sum(y)==1200 and not T.y.iloc[:800].any()
    assert np.array_equal(T.role,np.repeat(['pilot','cal','test'],[300,500,1600]))
    cfg=dict(peer=np.array([D.index(m['strong'][d]) for d in D]),platt=np.array([m['platt'][d] for d in D]))
    ll=logit(P)*cfg['platt'][:,0]+cfg['platt'][:,1]
    cfg['base']=scale(ll[pilot])
    cfg['fuse']=scale((ll+.5*ll[:,cfg['peer']].clip(-6,6))[pilot])
    xx=raw39(X)
    cfg['stats']=np.stack([xx[dev].mean(0),xx[dev].std(0).clip(1e-6)])
    for k,z in az.items():
        mid=np.median(z[pilot]);cfg['loc_'+k]=np.array([mid,max(1.4826*np.median(abs(z[pilot]-mid)),1e-6)])
    w=np.where(y==0,3.,1.);w/=w.sum()
    fitrows=[]
    for md in ('value','unit','score'):
        coef=[];bias=[]
        for h,d in enumerate(D):
            u=uscore(P[dev,h],h,cfg)
            r=fused(P[dev],h,cfg)
            gain=((r>0)==y).astype(float)-((u>0)==y)
            target=gain*np.where(y==0,1. if md=='unit' else 3.,1.)
            co,b=fithead(u,xx[dev],cfg,md!='score',target,w)
            coef.append(co);bias.append(b)
            fitrows.append(dict(view=V[v],det=d,policy=md,n=len(y),fix=sum(gain>0),harm=sum(gain<0),
                               mean=w@target,ridge=.03))
        cfg['coef_'+md]=np.stack(coef);cfg['bias_'+md]=np.array(bias)
    thresholds=[]
    for md in ['base']+A+B:
        for pct in ([100] if md=='full' else [5,10,20]):
            cuts=[];safe=[]
            for h,d in enumerate(D):
                p=P[cal,h];u=uscore(p,h,cfg)
                z=u.copy() if md=='base' else u+adjust(az[md][cal],cfg['loc_'+md]) if md in A else fused(P[cal],h,cfg)
                if md!='base':
                    pri=priority(md,p,xx[cal],h,cfg)
                    ask=pick(pri,pct)
                else:ask=[]
                q=u.copy();q[ask]=z[ask]
                a=threshold(q);b=threshold(np.maximum(u,z))
                cuts.append(a);safe.append(b)
                thresholds.append(dict(view=V[v],det=d,method=md,pct=pct,n=len(q),n_query=len(ask),cut=a,safe=b,fp=sum(q>a),safe_fp=sum(q>b)))
            cfg[f'cut_{md}_{pct}']=np.array(cuts);cfg[f'safe_{md}_{pct}']=np.array(safe)
    return cfg,fitrows,thresholds
def train(s,o):
    o.mkdir(exist_ok=True,parents=True)
    T,X,P=load(s,'r');f=s/'frozen'
    cfg0=json.loads((f/'map.json').read_text())
    old=loadfile(f/'a-models.npz');r={k[5:]:a for k,a in old.items() if k.startswith('r39__')}
    c=loadfile(f/'conditional.npz')
    par=train_space(X,c);np.savez_compressed(o/'subspace.npz',**par)
    np.savez_compressed(o/'r39.npz',**r)
    fits=[];ts=[]
    for j,v in enumerate(V):
        # Only pilot and calibration genuine images contribute to A.
        az=axis_scores(X[:800,j],par,c,r)
        cfg,rows,th=fitview(T,X[:,j],P[:,j],j,cfg0,az)
        fits.extend(rows);ts.extend(th);np.savez_compressed(o/f'{v}.npz',**cfg)
    pd.DataFrame(fits).to_csv(o/'training.csv',index=False)
    pd.DataFrame(ts).to_csv(o/'thresholds.csv',index=False)
if __name__=='__main__':
    s=Path(sys.argv[1]);train(s,s/'results')
