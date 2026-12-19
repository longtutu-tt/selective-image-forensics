from pathlib import Path
import pandas as pd,numpy as np,sys
from scipy.stats import rankdata
def auc(y,v):
    n=y.sum();return (rankdata(v)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n)) if 0<n<len(y) else np.nan
def summarize(o):
    rng=np.random.default_rng(80519)
    store=[];windows=[];valid=[]
    def estimate(info,z,scale=100,w=None):
        if w is None:w=W
        z=np.asarray(z)*scale;lo,hi=np.quantile(w@z,[.025,.975])
        store.append(dict(**info,n=len(z),value=z.mean(),lo=lo,hi=hi))
    def weights(n):return rng.multinomial(n,np.ones(n)/n,5000)/n
    cases=pd.read_csv(o/'cases.csv.gz');ranks=pd.read_csv(o/'ranks.csv.gz')
    null=pd.read_csv(o/'permutations.csv.gz');masks=pd.read_csv(o/'mask.csv');cand=pd.read_csv(o/'candidates.csv.gz')
    metrics=pd.read_csv(o/'metrics.csv')
    methods=list(metrics.method.unique())
    for k in 'pq':
        W=weights(240)
        for v in ['native','recode','webp']:
            info=dict(tag=k,view=v)
            c=cases[(cases.tag==k)&(cases.view==v)]
            r=ranks[(ranks.tag==k)&(ranks.view==v)]
            if k=='q':
                m=masks[masks.view==v]
                for md in ['inside','outside','diff']:estimate(dict(**info,scope='all',stat='mask',method=md,ref='zero'),m[md],1,weights(len(m)))
            for scope in ['all','no_dda_first']+sorted(set(c.family)):
                q=c if scope=='all' else c[c.det!='dda'] if scope=='no_dda_first' else c[c.family==scope]
                rr=r if scope=='all' else r[r.family==scope]
                base=dict(**info,scope=scope)
                data=q[methods].eq(q.y,axis=0).astype(float).groupby(q.pair).mean()
                assert len(data)==240
                for m,ref in [(m,'base') for m in methods]+[('lower',m) for m in ('texture','r39','r39_low','prior39','left')]+[('switch',m) for m in ('strong','dynamic','mixed','random')]+[('dynamic','strong'),('oracle','strong'),('left','texture'),('calstrong','platt'),('switch','oldfixed')]:
                    estimate(dict(**base,stat='accuracy_pp',method=m,ref=ref),data[m]-data[ref])
                if scope!='no_dda_first':
                    win=rr.pivot_table(index='pair',columns='method',values='win')
                    for m in win:estimate(dict(**base,stat='pair_pct',method=m,ref='zero'),win[m])
                    for m in ['texture','r39_low','left']:estimate(dict(**base,stat='pair_delta_pp',method='lower',ref=m),win.lower-win[m])
            t=null[(null.tag==k)&(null.view==v)].groupby('rep').net.mean()*100/480
            observed=100*((c.lower==c.y).mean()-(c.base==c.y).mean())
            windows.append(dict(**info,observed=observed,null_mean=t.mean(),p025=t.quantile(.025),p975=t.quantile(.975),reps=len(t),
                                p_one=(1+(t>=observed-1.e-9).sum())/(len(t)+1)))
            u=cand[(cand.tag==k)&(cand.view==v)]
            for model,g in [('D',u),('V',u[u.disagree==1])]:
                y=g.disagree if model=='D' else g.good;val=g[model]
                valid.append(dict(**info,model=model,n=len(y),observed=y.mean(),prediction=val.mean(),brier=((val-y)**2).mean(),auc=auc(y,val)))
    pd.DataFrame(store).to_csv(o/'intervals.csv',index=False)
    pd.DataFrame(windows).to_csv(o/'null.csv',index=False)
    pd.DataFrame(valid).to_csv(o/'calibration.csv',index=False)
    metrics.groupby(['tag','view','method']).agg(base=('base','mean'),acc=('acc','mean'),gain=('gain','mean'),fix=('fix','sum'),harm=('harm','sum'),fp=('fp','sum'),fn=('fn','sum'),reviews=('n_review','sum'),total=('n','sum')).reset_index().to_csv(o/'summary.csv',index=False)
if __name__=='__main__':summarize(Path(sys.argv[1])/'results')
