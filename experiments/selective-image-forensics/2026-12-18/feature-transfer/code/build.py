"""Freeze the development-only classifiers. External labels and predictions are never read here."""
from patchscore import *
from acquire import dump
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from scipy.optimize import minimize
import json
DETS=['bfree','drct']
GROUPS={'residual':[0,5,10],'color':[1,9],'spatial':[2,3,4],'axis':[6],'grid':[7,8]}
OLD={d:json.loads(Path(__file__).with_name(d+'.json').read_text()) for d in DETS}
def lp(x):
    a=np.clip(x,1.e-6,1-1.e-6)
    return np.log(a/(1-a))
def cutoff(prob,budget):
    t=np.sort(prob)[::-1]
    if budget==0:return np.nextafter(t[0],np.inf)
    if budget==len(t):return t[-1]
    if t[budget-1]==t[budget]:return np.nextafter(t[budget],np.inf)
    return (t[budget]+t[budget-1])/2
def raw_vector(z,mode='target',idx=None):
    p=OLD['bfree']
    a=np.clip((z-np.asarray(p['loc'],dtype='f'))/np.asarray(p['scale'],dtype='f'),-8,8)
    if mode=='target':
        ctx=a[:,nb,:2]
        med=np.nanmedian(np.where(near[None,:,:,None]>0,ctx,np.nan),axis=2)
        idx=np.argsort(-abs(a[:,:,:2]-med).sum(2),axis=1,kind='stable')[:,:16]
    x=a[:,:,2:] if mode=='all' else np.take_along_axis(a[:,:,2:],idx[:,:,None],axis=1)
    return np.median(x,axis=1)
def vectors(z,rows):
    ix=random_indices(rows)
    return {mode:np.concatenate([raw_vector(z[i:i+128],mode,ix[i:i+128]) for i in range(0,len(rows),128)])
            for mode in ['target','all','random']}
def training_data(s):
    rows=read(s.parent/'manifest.csv')
    for row,d in zip(rows[4000:],read(s.parent/'drct-b.csv')):
        assert row['id']==d['id']
        row['drct']=d['center']
    return rows
def old_score(v,p,det):
    h=OLD[det]
    x=np.column_stack([lp(p),v])
    return expit(((x-h['mean'])/h['std'])@h['coef']+h['bias'])
def trainone(x,y,dev,use,eligible,cols,delta=None):
    xx=x[:,cols]
    scale=StandardScaler().fit(xx[use])
    u=scale.transform(xx)
    model=LogisticRegression(C=1.,max_iter=500,tol=1.e-7).fit(u[use],y[use])
    beta=np.r_[model.coef_[0],model.intercept_[0]]
    if delta is not None:
        shift=delta[:,cols]/scale.scale_
        gram=shift.T@shift/len(shift)
        xv=np.column_stack([u[use],np.ones(len(use))])
        t=y[use]
        def obj(b):
            s=xv@b
            w=b[:-1]
            cost=np.logaddexp(0.,s).mean()-np.mean(s*t)+.5*w@w/len(t)+.5*w@gram@w
            gr=xv.T@(expit(s)-t)/len(t)
            gr[:-1]+=w/len(t)+gram@w
            return cost,gr
        res=minimize(obj,beta,jac=True,method='L-BFGS-B',options={'gtol':1.e-8,'ftol':1.e-13,'maxiter':600})
        assert res.success,res.message
        beta=res.x
    c=beta[:-1]/scale.scale_
    b=beta[-1]-c@scale.mean_
    score=expit(xx@c+b)
    target=int(np.sum(dev[eligible]>=.5))
    th=cutoff(score[eligible],target)
    coef=np.zeros(x.shape[1]);coef[cols]=c
    return dict(w=coef.tolist(),b=b,threshold=float(th),n_fit=len(use),n_real=int(eligible.sum()),fp_target=target)
def pred(h,x):return expit(x@h['w']+h['b'])
def plans(s):
    rows=training_data(s)
    g,y,a,r,bl=metadata(rows)
    z=np.load(s.parent/'tiles.npz')['z']
    v=vectors(z,rows)
    dz=np.load(s/'cal-z.npy')
    rg=np.array([t['dataset'] for t in read(s/'cal-rows.csv')])
    assert len(rg)==1000
    paired=np.stack([np.concatenate([raw_vector(dz[i:i+100,j]) for i in range(0,len(dz),100)]) for j in range(4)],axis=1)
    delta=paired[:,1:,:]-paired[:,:1,:]
    pdir=s/'results';pdir.mkdir(exist_ok=True)
    np.savez_compressed(s/'old-vectors.npz',**v)
    plan={};drift=[];select=[]
    for det in DETS:
        p=np.array([float(q[det]) for q in rows])
        x=np.column_stack([lp(p),v['target']])
        hard=abs(p-.5)<=OLD[det]['margin']
        use=np.random.default_rng(SEED).choice(np.flatnonzero(a&~r&hard),128,replace=False)
        rest=a&~r&hard&(y==0);rest[use]=False
        rest&=~((g=='synthbuster')&np.isin(bl,bl[use][g[use]=='synthbuster']))
        disc=plan[det]={}
        for i in np.r_[use,np.flatnonzero(rest)]:
            select.append(dict(det=det,id=rows[i]['id'],kind='fit' if i in use else 'cal',source=g[i],label=y[i]))
        for subset in ['pooled']+SOURCES:
            idx=use[g[use]!=subset];el=rest&(g!=subset)
            dx=delta[rg!=subset].reshape(-1,11)
            dx=np.column_stack([np.zeros(len(dx)),dx])
            for m,zeta in [('plain',None),('stable',dx)]:
                key=m+'_'+subset
                h=disc[key]=trainone(x,y,p,idx,el,list(range(12)),zeta)
                if subset=='pooled':
                    if m=='plain':
                        assert abs(h['threshold']-OLD[det]['threshold'])<1.e-6
                        assert np.max(abs(old_score(v['target'],p,det)-pred(h,x)))<1.e-6
                    for j,op in enumerate(['jpeg95','jpeg75','resize384']):
                        q=delta[:,j]@np.array(h['w'])[1:]
                        drift.append(dict(det=det,head=m,view=op,rms=np.sqrt(np.mean(q*q)),mae=np.mean(abs(q))))
        for key,remove in {**GROUPS,**{k:[i] for i,k in enumerate(NAMES[2:])}}.items():
            disc['drop_'+key]=trainone(x,y,p,use,rest,[0]+[i+1 for i in range(11) if i not in remove])
        disc['first']=trainone(x,y,p,use,rest,[0])
        for name in ['all','random']:
            xx=np.column_stack([lp(p),v[name]])
            disc[name]=trainone(xx,y,p,use,rest,list(range(12)))
        print(det,len(use),sum(rest),disc['plain_pooled']['threshold'],disc['stable_pooled']['threshold'],flush=True)
    (pdir/'frozen.json').write_text(json.dumps(plan,sort_keys=True,indent=2),encoding='utf8',newline='\n')
    dump(pdir/'development.csv',select);dump(pdir/'train_drift.csv',drift)
    print('frozen',sha((pdir/'frozen.json').read_bytes()))
if __name__=='__main__':plans(Path(sys.argv[1]))
