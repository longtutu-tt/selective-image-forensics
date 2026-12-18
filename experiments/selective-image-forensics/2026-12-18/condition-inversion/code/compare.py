from eval4 import *
def reserve(s):
    rows=read(s/'reserve.csv');n=len(rows)
    xs=[]
    for d in MODELS:
        inp=read(s/f'reserve-{d}.csv');assert len(inp)==3*n
        for i,a in enumerate(inp):
            b=rows[i%n];assert b['id']==a['id'] and a['view']==['native','unknown','linear'][i//n]
            xs.append(dict(tag='reserve',view=a['view'],det=d,id=a['id'],y=int(b['y']),first=float(a['p']),base=int(float(a['p'])>=.5)))
    return pd.DataFrame(xs)
def rescored(s):
    r=s/'results'
    keys=['tag','view','det','id','y','first','base']
    x=pd.concat([pd.read_csv(r/'cases.csv.gz')[keys],reserve(s)],ignore_index=True)
    selected=[]
    for d in MODELS:
        a=pd.read_csv(r/f'audit-{d}.csv')
        z=pd.read_csv(s/f'audit-{d}-{d}.csv')
        assert len(z)==2*len(a)
        for j,t in enumerate(['flip','inverse']):
            sub=z.iloc[j*len(a):(j+1)*len(a)]
            assert (sub.view==t).all() and np.array_equal(sub.id,a.id)
            a['score_'+t]=sub.p.to_numpy()
        selected.append(a.drop(columns='id').rename(columns={'origid':'id','d':'det'}))
    x=x.merge(pd.concat(selected),on=keys[:5],validate='1:1',how='left')
    ii=x.p.notna()
    assert ii.sum()==len(x)//10 and (abs(x.loc[ii,'first']-x.loc[ii,'p'])<1e-10).all()
    for t in ['flip','inverse']:
        score=x['score_'+t]
        p=np.where(ii,score,x['first'])
        x[t]=(logit(x['first'].to_numpy())+logit(p)>=0).astype(int)
        x[t+'_alone']=(p>=.5).astype(int)
    # identical inputs use original score to avoid tiny precision-induced changes
    x['fallback']=np.where(x.side==512,x.flip,x.inverse)
    x['effective']=np.where(x.side==512,x.base,x.inverse)
    x.to_csv(r/'second-pass.csv.gz',index=False,float_format='%.14g')
    out=[]
    for (t,v,d),a in x.groupby(['tag','view','det']):
        assert a.p.notna().sum()==len(a)//10
        for method in ['base','inverse','flip','inverse_alone','flip_alone','fallback','effective']:
            out.append(dict(tag=t,view=v,det=d,method=method,inverted=(a.side<512).sum(),**stats(a.y.to_numpy(),a[method].to_numpy(),a.base.to_numpy())))
    pd.DataFrame(out).to_csv(r/'second-metrics.csv',index=False)
    return x
def summarize(s,x,cols,ref,name):
    outs=[];rng=np.random.default_rng(414);B=3000
    orig={t:pd.read_csv(loc(s,t)/(t+'.csv')).set_index('id') if t!='reserve' else pd.read_csv(s/'reserve.csv').set_index('id') for t in x.tag.unique()}
    groups={'ABC':TAGS[:3],'D':['known'],'E':['stream'],'F':['ext'],'G':['reserve']}
    for label,tags in groups.items():
        if tags[0] not in orig:continue
        part=x[x.tag.isin(tags)]
        metrics=['all']+list(part.view.unique())+(['processed'] if label=='G' else [])
        for v in metrics:
            a=part if v=='all' else part[part.view!='native'] if v=='processed' else part[part.view==v]
            if not len(a):continue
            for d in ['all']+list(a.det.unique()):
                if d!='all' and v!='all' and label in ['ABC','D']:continue
                b=a if d=='all' else a[a.det==d]
                fields=cols
                perf=b[fields].eq(b.y,axis=0).astype(float)
                avg=[];draw=[];n=0
                for t in tags:
                    val=perf[b.tag==t].groupby(b.loc[b.tag==t,'id']).mean()
                    md=orig[t].loc[val.index];h=md.src.astype(str)+'_'+md.y.astype(str)
                    if 'group' in md:h=h+'_'+md['group'].astype(str)
                    z=val.to_numpy()*100;avg.append(z.mean(0));n+=len(z)
                    draws=np.zeros((B,len(fields)))
                    for k in h.unique():
                        sub=z[h.to_numpy()==k]
                        count=rng.multinomial(len(sub),np.full(len(sub),1/len(sub)),size=B)
                        draws+=count@sub
                    draw.append(draws/len(z))
                mean=np.mean(avg,0);reps=np.mean(draw,0)
                for r0 in ref:
                    j=fields.index(r0);diff=reps-reps[:,j:j+1]
                    lo,hi=np.percentile(diff,[2.5,97.5],axis=0)
                    for k,f in enumerate(fields):
                        outs.append(dict(group=label,view=v,det=d,ref=r0,method=f,n=n,base=mean[j],acc=mean[k],delta=mean[k]-mean[j],low=lo[k],high=hi[k]))
    pd.DataFrame(outs).to_csv(s/f'results/{name}.csv',index=False,float_format='%.9g')
if __name__=='__main__':
    s=Path(sys.argv[1])
    if 'audit' in sys.argv:
        x=rescored(s)
        summarize(s,x,['base','flip','inverse','flip_alone','inverse_alone','fallback','effective'],['base','flip'],'second-ci')
    else:
        x=pd.read_csv(s/'results/cases.csv.gz')
        summarize(s,x,['base','see','hard','bounded','scalar','plain','joint','postonly','invonly','joint_10','scout','k','all','g30'],['base','joint_10','plain'],'ci')
