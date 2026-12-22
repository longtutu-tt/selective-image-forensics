"""Supplementary test: permute only the local contribution within nearby first scores."""
from run10 import *
def shuffle(s,o):
    t,x,p=load(s,'t');j=1;cfg=loadfile(o/'recode.npz');rng=np.random.default_rng(100943)
    out=[];draws=[];unitstats=[];q=pd.read_csv(o/'cases.csv.gz')
    for family,ix in group(t,'t'):
        y=t.y.to_numpy()[ix];X=raw39(x[ix,j]);P=p[ix,j]
        for h,d in enumerate(D):
            f=P[:,h];u=uscore(f,h,cfg);z=fused(P,h,cfg)
            bins=np.argsort(u,kind='stable').reshape(-1,10)
            for md in ['value','unit']:
                pr=priority(md,f,X,h,cfg);coef=cfg['coef_'+md][h]
                xx=norm(X,cfg['stats']).clip(-3,3)
                a=xx@coef[-78:-39];b=xx@coef[-39:]
                intercept=pr-a-b*np.sign(u)
                reps=500
                order=rng.random((reps,len(bins),10)).argsort(2)
                ids=bins.ravel()
                perm=bins[np.arange(len(bins))[None,:,None],order].reshape(reps,-1)
                alt=np.empty((reps+1,len(y)));alt[0]=pr
                alt[1:,ids]=intercept[ids]+a[perm]+b[perm]*np.sign(u[ids])
                top=np.argsort(-alt,axis=1,kind='stable')[:,:len(y)//10]
                mask=np.zeros_like(alt,bool);mask[np.arange(reps+1)[:,None],top]=True
                score=np.where(mask,z,u)
                pred=score>cfg[f'cut_{md}_10'][h]
                old=q[(q.view=='recode')&(q.family==family)&(q.det==d)&(q.method==md)]
                assert np.array_equal(pred[0],old.actual) and np.array_equal(mask[0],old.ask)
                tp=100*pred[:,y==1].mean(1);fp=100*pred[:,y==0].mean(1)
                w=3 if md=='value' else 1
                draws.append(pd.DataFrame(dict(method=md,family=family,det=d,rep=np.arange(reps+1),tpr=tp,fpr=fp,objective=tp-w*fp)))
    z=pd.concat(draws,ignore_index=True)
    z.to_csv(o/'perms.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    for md,group0 in z.groupby('method'):
        v=group0.groupby('rep')[['tpr','fpr','objective']].mean()
        for col in v:
            actual=v[col].iloc[0];rest=v[col].iloc[1:]
            out.append(dict(method=md,metric=col,observed=actual,mean=rest.mean(),delta=actual-rest.mean(),lo=rest.quantile(.025),hi=rest.quantile(.975),
                            p_one=(1+sum(rest>=actual-1.e-8))/501 if col=='objective' else np.nan))
    pd.DataFrame(out).to_csv(o/'shuffle.csv',index=False)
if __name__=='__main__':
    s=Path(sys.argv[1]);shuffle(s,s/'results')
