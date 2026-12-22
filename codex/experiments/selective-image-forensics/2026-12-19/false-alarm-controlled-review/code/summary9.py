from pathlib import Path
import pandas as pd,sys,numpy as np
def summary(o):
    c=pd.read_csv(o/'cases.csv.gz');r=pd.read_csv(o/'ranks.csv.gz')
    m=pd.read_csv(o/'metrics.csv');out=[]
    rng=np.random.default_rng(910773)
    W=rng.multinomial(400,np.ones(400)/400,5000)/400
    def ci(keys,x):
        z=np.stack(list(x.values()),1)*100;lo,hi=np.quantile(W@z,[.025,.975],axis=0)
        for key,mu,a,b in zip(x,z.mean(0),lo,hi):
            stat,method,ref=key
            out.append(dict(**keys,metric=stat,method=method,ref=ref,mean=mu,lo=a,hi=b))
    for v,g in c.groupby('view'):
        df={}
        # All detectors share real images and all three reconstructions share a scene.
        for y,tag in [(0,'fpr'),(1,'tpr')]:
            t=g[g.y==y]
            assert t.pair.nunique()==400
            for col in ['pred','full','eq','eqcap','near']:
                q=t.pivot_table(index='pair',columns='method',values=col,aggfunc='mean')
                for name in q:
                    df[(col+'_'+tag,name,'zero')]=q[name].to_numpy()
                    if name!='base':df[(col+'_'+tag,name,'base')]=(q[name]-q.base).to_numpy()
                for name,ref in [('contrast','lower'),('contrast','texture'),('contrast','r39'),('switch','strong'),('switch','dynamic'),('overlap','strong'),('dynamic','strong'),('strong','random'),('strong','plattmix')]:
                    df[(col+'_'+tag,name,ref)]=(q[name]-q[ref]).to_numpy()
        a=r[r.view==v].pivot_table(index='pair',columns='method',values='win')
        for name in a:df[('pair',name,'zero')]=a[name].to_numpy()
        ci(dict(view=v,scope='all'),df)
        for k,p in g.groupby('det'):
            df={}
            for y,tag in [(0,'fpr'),(1,'tpr')]:
                q=p[p.y==y].pivot_table(index='pair',columns='method',values='pred')
                for name,ref in [('contrast','base'),('strong','base'),('switch','strong'),('overlap','strong')]:
                    df[('pred_'+tag,name,ref)]=(q[name]-q[ref]).to_numpy()
            ci(dict(view=v,scope=k),df)
    pd.DataFrame(out).to_csv(o/'intervals.csv',index=False)
    names=['fpr','tpr','calls','band','full_fpr','full_tpr','near_fpr','near_tpr','eq_fpr','eq_tpr','eqcap_fpr','eqcap_tpr']
    m.groupby(['tag','view','mode','alpha','method'])[names].mean().reset_index().to_csv(o/'summary.csv',index=False)
    key=['view','family','det','pair','y']
    q=c.pivot(index=key,columns='method',values='pred').reset_index()
    switch=[]
    for (view,family,d),x in q.groupby(['view','family','det']):
        for cand,ref in [('strong','base'),('contrast','base'),('switch','strong'),('overlap','strong'),('dynamic','strong'),('plattmix','base')]:
            win=(x[cand]!=x[ref])&(x[cand]==x.y)
            loss=(x[cand]!=x[ref])&(x[ref]==x.y)
            switch.append(dict(view=view,det=d,family=family,method=cand,ref=ref,fix_real=sum(win&(x.y==0)),fix_fake=sum(win&(x.y==1)),
                               harm_real=sum(loss&(x.y==0)),harm_fake=sum(loss&(x.y==1))))
    pd.DataFrame(switch).to_csv(o/'changes.csv',index=False)
    old=pd.read_csv(o/'legacy.csv')
    old.groupby(['tag','view','method'])[['fpr','tpr','acc']].mean().reset_index().to_csv(o/'past.csv',index=False)
    sub=pd.read_csv(o/'prevalence.csv')
    sub.groupby(['view','prevalence','method'])[['fpr','tpr','calls','overflow']].mean().reset_index().to_csv(o/'mixture.csv',index=False)
if __name__=='__main__':summary(Path(sys.argv[1])/'results')
