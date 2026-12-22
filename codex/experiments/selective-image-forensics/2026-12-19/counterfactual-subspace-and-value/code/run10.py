from fit10 import *
def group(t,k):
    if k=='t':
        for family in sorted(set(t.src)-{'real'}):
            ix=np.flatnonzero(t.src.isin(['real',family]))
            # Break ties independently of labels and family position.
            order=np.argsort(t.id.to_numpy()[ix],kind='stable')
            yield family,ix[order]
    else:yield 'all',np.arange(len(t))
def dup(t):
    a,b=[t[t.y==j].sort_values('pair').index.to_numpy() for j in [0,1]]
    assert np.array_equal(t.pair.iloc[a],t.pair.iloc[b])
    return a,b
def audit(s):
    a=s/'bank';t=pd.read_csv(a/'t.csv')
    assert t.id.is_unique and t.scene.nunique()==290 and len(t)==1160
    for k in ['r','q','n']:
        o=pd.read_csv(a/f'{k}.csv')
        assert not set(t.id)&set(o.id)
        if k!='n':assert not set(t.scene)&set(o.scene)
    assert not set(t.id)&set(pd.read_csv(s/'frozen/public256.csv').id)
    chain=pd.read_csv(a/'t-chain.csv')
    assert np.array_equal(chain.id,t.id)
    assert chain.drop(columns='id').groupby(t.pair).nunique().to_numpy().max()==1
    for k in ['r','t','n','q']:
        t=pd.read_csv(a/f'{k}.csv');z=pd.read_csv(a/f'{k}-hashes.csv')
        assert np.array_equal(t.id,z.id) and np.array_equal(t.id,z.native)
def changes(s,o,par,c,r):
    rows=[];scores=[]
    def diff(origin,alt,view,k):
        delta=white(alt,par,c)-white(origin,par,c)
        raw=np.sum(delta**2,(1,2))
        for md in ['remove0','remove3','remove6','remove9','keep6','random6']:
            post=np.sum((delta@projection(md,par))**2,(1,2))
            rows.append(pd.DataFrame(dict(source=k,view=view,method=md,pair=np.arange(len(post)),before=raw,after=post)))
        a=axis_scores(origin,par,c,r);b=axis_scores(alt,par,c,r)
        for name in a:
            z=b[name]-a[name]
            scores.append(pd.DataFrame(dict(source=k,view=view,method=name,pair=np.arange(len(z)),shift=z,win=(z>0)+.5*(z==0))))
    t=pd.read_csv(s/'bank/t.csv');x=np.load(s/'bank/t.npy')
    X=x[t[t.y==0].sort_values('pair').index]
    for j in [1,2]:diff(X[:,0],X[:,j],V[j],'test')
    q,x,_=load(s,'q');i,k=dup(q);sham=np.load(s/'bank/sham.npy')
    assert np.array_equal(q.id.iloc[i],pd.read_csv(s/'bank/sham.csv').id)
    for j,v in enumerate(V):
        for h,ker in enumerate(['bicubic','bilinear','lanczos']):diff(x[i,j],sham[:,h,j],v,ker)
        diff(x[i,j],x[k,j],v,'edit')
    a=pd.concat(rows,ignore_index=True)
    b=pd.concat(scores,ignore_index=True)
    a.to_csv(o/'response.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    b.to_csv(o/'control.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    keys=['source','view','method']
    sums=a.groupby(keys)[['before','after']].sum()
    sums['retained_pct']=100*sums.after/sums.before
    res=b.groupby(keys)[['shift','win']].mean()
    res.join(sums[['retained_pct']]).reset_index().to_csv(o/'control.csv',index=False)
def measure(s,o):
    audit(s);f=s/'frozen';c=loadfile(f/'conditional.npz');par=loadfile(o/'subspace.npz');r=loadfile(o/'r39.npz')
    changes(s,o,par,c,r)
    metrics=[];cases=[];hits=[];info=[];blocks=[];masks=[]
    for k in 'tnq':
        tt,xxx,pp=load(s,k)
        for j,v in enumerate(V):
            cf=loadfile(o/f'{v}.npz');x=xxx[:,j]
            ax=axis_scores(x,par,c,r);xx=raw39(x)
            for family,ix in group(tt,k):
                t=tt.iloc[ix].reset_index(drop=True);y=t.y.to_numpy();i,b=dup(t)
                m=len(y);P=pp[ix,j];pair=t.pair.to_numpy()
                if k=='t':
                    for md,w in ax.items():
                        z=w[ix[b]]-w[ix[i]]
                        hits.append(pd.DataFrame(dict(view=v,family=family,method=md,pair=np.arange(len(z)),diff=z,win=(z>0)+.5*(z==0))))
                for h,d in enumerate(D):
                    keys=dict(tag=k,view=v,family=family,det=d)
                    p=P[:,h];u=uscore(p,h,cf);full=fused(P,h,cf)
                    val=((full>0)==y).astype(float)-((u>0)==y)
                    gain=val*np.where(y==0,3.,1.)
                    for md in ['base']+A+B:
                        z=u if md=='base' else u+adjust(ax[md][ix],cf['loc_'+md]) if md in A else full
                        pr=priority(md,p,xx[ix],h,cf) if md!='base' else np.zeros(m)
                        for pct in ([100] if md=='full' else [5,10,20] if k=='t' and md in B else [10]):
                            key=md+'_'+str(pct)
                            ask=pick(pr,pct) if md!='base' else np.empty(0,int)
                            mask=np.zeros(m,bool);mask[ask]=True
                            score=np.where(mask,z,u)
                            cut=cf['cut_'+key][h];safe=cf['safe_'+key][h]
                            pred=score>cut;cons=score>safe
                            matched=np.sort(score[i])[len(i)-1-int(np.floor(.05*len(i)))]
                            equal=score>matched
                            assert not (cons&~pred).any()
                            row=dict(**keys,method=md,budget=pct,n=m,n_ask=len(ask),threshold=cut,safe_cut=safe,eq_cut=matched)
                            for name,a in [('actual',pred),('safe',cons),('eq',equal)]:
                                row.update({name+'_fpr':100*a[i].mean(),name+'_tpr':100*a[b].mean()})
                            metrics.append(row)
                            if md in B:
                                info.append(dict(**keys,method=md,budget=pct,num=len(ask),fix=sum(val[ask]>0),harm=sum(val[ask]<0),
                                    value=gain[ask].sum(),utility_per_call=gain[ask].mean(),real_asked=sum(y[ask]==0),fake_asked=sum(y[ask]==1)))
                            if k=='t' and pct in [10,100]:
                                cases.append(pd.DataFrame(dict(**keys,method=md,pair=pair,y=y,id=t.id,ask=mask.astype('i1'),score=score,
                                    actual=pred.astype('i1'),safe=cons.astype('i1'),eq=equal.astype('i1'))))
                                if md in B and md!='full':
                                    masks.append(pd.DataFrame(dict(view=v,family=family,det=d,method=md,pair=pair,y=y,priority=pr,
                                          ask=mask.astype('i1'),potential=gain,fix=(val>0).astype('i1'),harm=(val<0).astype('i1'))))
    pd.DataFrame(metrics).to_csv(o/'metrics.csv',index=False)
    pd.DataFrame(info).to_csv(o/'utility.csv',index=False)
    for name,rows in [('cases',cases),('ranks',hits),('selection',masks)]:
        pd.concat(rows,ignore_index=True).to_csv(o/(name+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':
    s=Path(sys.argv[1]);measure(s,s/'results')
