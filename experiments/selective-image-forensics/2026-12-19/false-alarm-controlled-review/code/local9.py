"""Exploratory two-fold target-domain recalibration. Fixed pilot, fixed weights."""
from evaluate9 import *
def local(s,o):
    rows=[];f=s/'frozen';v=1;cfg=params(o,'recode')
    for k in ['n','q']:
        t,x,p=load(s,k);X=x[:,v];P=p[:,v]
        ids=t.pair.to_numpy();lab=t.y.to_numpy()
        splits=np.array_split(np.random.default_rng(91877).permutation(np.unique(ids)),2)
        pack=scores(cfg,X,P,f,raw(X,par(f),cfg['beta']),v,k,'rnq'.index(k))
        for fold,split in enumerate(splits):
            cal=np.flatnonzero(np.isin(ids,split)&(lab==0))
            ix=np.flatnonzero(~np.isin(ids,split))
            assert len(ix)==2*len(cal)
            for h,d in enumerate(D):
                for md in ['base','strong','switch','contrast','plattmix']:
                    u,z,w,_=pack[d][md]
                    for tag,thr in [('frozen',cfg['cut_5_'+md][h]),('local',cut(z[cal],.05))]:
                        pred,mask,_=apply(u[ix],z[ix],w,thr)
                        fp,tp,cost=index(lab[ix],pred,mask)
                        rows.append(dict(tag=k,fold=fold,cal_n=len(cal),test_n=len(ix),det=d,method=md,policy=tag,threshold=thr,fpr=fp,tpr=tp,calls=cost))
    pd.DataFrame(rows).to_csv(o/'target-calibration.csv',index=False)
if __name__=='__main__':
    s=Path(sys.argv[1]);local(s,s/'results')
