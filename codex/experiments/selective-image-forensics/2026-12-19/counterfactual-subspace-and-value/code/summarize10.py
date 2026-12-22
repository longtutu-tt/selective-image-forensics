from run10 import *
def main(o):
    df=pd.read_csv(o/'metrics.csv');c=pd.read_csv(o/'cases.csv.gz');rank=pd.read_csv(o/'ranks.csv.gz')
    g=['tag','view','method','budget']
    m=df.groupby(g)[['n','n_ask','actual_tpr','actual_fpr','eq_tpr','eq_fpr','safe_tpr','safe_fpr']].mean().reset_index()
    for (_,v),ix in m.groupby(['tag','view']).groups.items():
        a=m.loc[ix].set_index('method')
        t0=a[a.index=='base'].eq_tpr.iloc[0];hi=a[a.index=='full'].eq_tpr.iloc[0]
        m.loc[ix,'delta_eq']=m.loc[ix,'eq_tpr']-t0
        if hi-t0>1:
            sel=m.loc[ix].index[m.loc[ix].method.isin(B)]
            m.loc[sel,'recovery']=100*m.loc[sel,'delta_eq']/(hi-t0)
    m.to_csv(o/'summary.csv',index=False)
    u=pd.read_csv(o/'utility.csv')
    u.groupby(g)[['num','fix','harm','value','fake_asked','real_asked']].sum().reset_index().to_csv(o/'benefit.csv',index=False)
    rows=[];rr=[];stat=[]
    rng=np.random.default_rng(100519)
    W=rng.multinomial(290,np.ones(290)/290,5000)/290
    targets=[(md,'base') for md in A+B]+[('remove6',v) for v in ['remove0','random6','keep6','lower','r39']]+[('value',v) for v in ['near','score','unit','zero','random','full']]+[('score','near')]
    def save(v,metric,p,comparisons):
        c0=list(p.columns)
        x=p.to_numpy()*100
        sims=W@x
        for md,ref in [(j,'zero_ref') for j in c0]+comparisons:
            ix=c0.index(md)
            ci=sims[:,ix];pt=x[:,ix].mean()
            if ref!='zero_ref':
                ci=ci-sims[:,c0.index(ref)];pt-=x[:,c0.index(ref)].mean()
            lo,hi=np.quantile(ci,[.025,.975])
            rows.append(dict(view=v,stat=metric,method=md,ref=ref,value=pt,lo=lo,hi=hi))
    for v,g0 in c.groupby('view'):
        for label,nm in [(0,'fpr'),(1,'tpr')]:
            a=g0[g0.y==label]
            for col in ['actual','safe','eq']:
                p=a.pivot_table(index='pair',columns='method',values=col)
                assert len(p)==290
                save(v,col+'_'+nm,p,targets)
        g1=rank[rank.view==v].pivot_table(index='pair',columns='method',values='win')
        save(v,'pair',g1,[('remove6','remove0'),('remove6','random6')])
        z=g0.pivot(index=['family','det','pair','y'],columns='method',values='actual').reset_index()
        for md,ref in targets:
            y=z.y.to_numpy();a=z[md].to_numpy();b=z[ref].to_numpy()
            stat.append(dict(view=v,method=md,ref=ref,fix_real=sum((y==0)&(b==1)&(a==0)),harm_real=sum((y==0)&(b==0)&(a==1)),
                             fix_fake=sum((y==1)&(b==0)&(a==1)),harm_fake=sum((y==1)&(b==1)&(a==0))))
    pd.DataFrame(rows).to_csv(o/'intervals.csv',index=False)
    pd.DataFrame(stat).to_csv(o/'changes.csv',index=False)
    # Refit equal-FPR diagnostic cut within each resampled scene set.
    a=c[c.view=='recode']
    keys=['base','remove0','remove6','near','value','score','full']
    weights=np.rint(W*290).astype(np.int16)
    sims={k:np.zeros(len(weights)) for k in keys}
    for (md,det,fam),g0 in a[a.method.isin(keys)].groupby(['method','det','family']):
        z=g0.pivot(index='pair',columns='y',values='score').sort_index()
        truth=z[0].to_numpy();fake=z[1].to_numpy()
        j=np.argsort(truth)
        for i in range(0,len(weights),250):
            w=weights[i:i+250];cumul=np.cumsum(w[:,j],axis=1)
            q=truth[j[(cumul>=276).argmax(1)]]
            sims[md][i:i+len(w)]+=np.sum((fake[None,:]>q[:,None])*w,axis=1)*(100/290/12)
    for md,ref in [('value','base'),('value','near'),('value','score'),('remove6','base'),('remove6','remove0'),('full','base'),('near','base')]:
        temp=sims[md]-sims[ref];lo,hi=np.quantile(temp,[.025,.975])
        rr.append(dict(method=md,ref=ref,mean=temp.mean(),lo=lo,hi=hi))
    pd.DataFrame(rr).to_csv(o/'refit-equal.csv',index=False)
if __name__=='__main__':main(Path(sys.argv[1])/'results')
