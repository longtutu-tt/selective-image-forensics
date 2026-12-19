"""Robustness to reassigning the 900 real calibration/test images.
Pilot and frozen models are held fixed. No training or test-based selection."""
from evaluate9 import *
def resplit(s,o):
    t,x,p=load(s,'r');v=1;X=x[:,v];P=p[:,v];f=s/'frozen'
    cfg=params(o,'recode')
    tab=scores(cfg,X,P,f,raw(X,par(f),cfg['beta']),v,'r',0)
    # Split the available complete matched scenes. Only fakes corresponding
    # to held-out real scenes enter a given batch, preserving paired content.
    real=np.flatnonzero((t.y==0)&(t.role!='pilot'))
    assert len(real)==900
    # Subsample 200 of the 400 matched scenes as test. The other 200 reals can
    # be included in calibration alongside some of the 500 original calibration reals.
    # Randomize the mixture by sampling 500 of the remaining 700.
    rng=np.random.default_rng(96634);rr=[]
    for rep in range(200):
        keep=np.sort(rng.choice(np.arange(800,1200),200,replace=False))
        cal=rng.choice(real[~np.isin(t.pair.to_numpy()[real],keep)],500,replace=False)
        itest=np.flatnonzero(np.isin(t.pair.to_numpy(),keep))
        assert not set(t.pair.iloc[cal])&set(keep)
        for family in sorted(set(t.src)-{'real'}):
            ix=itest[t.src.iloc[itest].isin(['real',family]).to_numpy()]
            y=t.y.to_numpy()[ix]
            for h,d in enumerate(D):
                for md in ['base','lower','contrast','strong','switch','plattmix','overlap']:
                    u,z,w,_=tab[d][md];thr=cut(z[cal],.05)
                    q,ask,_=apply(u[ix],z[ix],w,thr)
                    fp,tp,cost=index(y,q,ask)
                    rr.append((rep,family,d,md,fp,tp,cost))
    df=pd.DataFrame(rr,columns=['rep','family','det','method','fpr','tpr','calls'])
    agg=df.groupby(['rep','method'])[['fpr','tpr','calls']].mean().reset_index()
    agg.to_csv(o/'resplits.csv',index=False)
    out=[]
    for name,ref in [('base','zero'),('contrast','base'),('strong','base'),('switch','strong'),('overlap','strong'),('plattmix','base')]:
        for col in ['tpr','fpr']:
            tab1=agg.pivot(index='rep',columns='method',values=col)
            dif=tab1[name]-(0 if ref=='zero' else tab1[ref])
            out.append(dict(metric=col,method=name,ref=ref,median=dif.median(),p05=dif.quantile(.05),p95=dif.quantile(.95),positive=sum(dif>1.e-8),negative=sum(dif< -1.e-8)))
    pd.DataFrame(out).to_csv(o/'resplit-check.csv',index=False)
if __name__=='__main__':
    s=Path(sys.argv[1]);resplit(s,s/'results')
