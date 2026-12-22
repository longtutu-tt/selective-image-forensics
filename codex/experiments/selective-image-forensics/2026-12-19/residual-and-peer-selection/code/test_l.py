from evaluate import *
from mixture import fit_mix,merge
from peer import choose
def extra(s):
    a=s/'bank';o=s/'results';pars=train(a);models,gens=fit_mix(a)
    np.savez_compressed(o/'mixture.npz',**models['mix'])
    lab=pd.read_csv(a/'l.csv');n=len(lab);X=np.load(a/'l.npy');y=lab.y.to_numpy()
    r,f=[lab[lab.y==i].sort_values('pair').index.to_numpy() for i in (0,1)]
    chain=pd.read_csv(a/'l-chain.csv')
    assert np.array_equal(chain.id,lab.id) and np.array_equal(chain.iloc[r,1:],chain.iloc[f,1:])
    assert np.array_equal(lab.pair.iloc[r],np.arange(n//2)) and np.array_equal(lab.pair.iloc[f],np.arange(n//2))
    assert set(lab.id).isdisjoint(set().union(*(set(pd.read_csv(a/f'{k}.csv').id) for k in dev+list('jk'))))
    tt={key:score(X,t) for key,t in models.items()}
    z={key:merge(t) for key,t in tt.items()}
    z.update({key:score(X,t) if key!='real' else distance(X,t) for key,t in pars.items()})
    P={}
    for d in D:
        t=pd.read_csv(a/f'l-{d}.csv')
        assert np.array_equal(t.id,lab.id) and t.view.eq('recode').all()
        P[d]=t.p.to_numpy()
    pd.DataFrame(dict(id=lab.id,**z,**{'direction_'+g:tt['mix'][:,i] for i,g in enumerate(gens)})).to_csv(o/'l-scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    rng=np.random.default_rng(61980);w=rng.multinomial(len(r),np.ones(len(r))/len(r),5000)/len(r)
    def ci(x):
        u=w@x;return dict(value=100*x.mean(),lo=100*np.quantile(u,.025),hi=100*np.quantile(u,.975))
    tests=[];gen=[]
    def hit(x):return (x[f]>x[r])+.5*(x[f]==x[r])
    for key,xx in {**z,**P}.items():
        h=hit(xx)
        tests.append(dict(method=key,ref='chance',auc=auc(y,xx),wins=h.sum(),**ci(h)))
        for i,g in enumerate(gens):
            m=lab.src.to_numpy()[f]==g
            gen.append(dict(method=key,src=g,n=m.sum(),wins=h[m].sum(),rate=100*h[m].mean()))
    omitted=np.zeros(len(r))
    for i,g in enumerate(gens):
        m=lab.src.to_numpy()[f]==g
        u=merge(np.delete(tt['mix'],i,axis=1))
        omitted[m]=hit(u)[m]
        gen.append(dict(method='omit_direction',src=g,n=m.sum(),wins=omitted[m].sum(),rate=100*omitted[m].mean()))
    tests.append(dict(method='omit_direction',ref='chance',auc=np.nan,wins=omitted.sum(),**ci(omitted)))
    for ref in ['main','raw_mix','pooled','unadjusted','phase_mix','multi_mix']:
        tests.append(dict(method='mix',ref=ref,auc=np.nan,wins=np.nan,**ci(hit(z['mix'])-hit(z[ref]))))
    pd.DataFrame(tests).to_csv(o/'l-ranking.csv',index=False);pd.DataFrame(gen).to_csv(o/'l-sources.csv',index=False)
    maps=json.loads((o/'pairs.json').read_text())
    pri=rng.random((2000,n));cases=[];metrics=[];perms=[]
    mate=np.empty(n,int);mate[r]=f;mate[f]=r
    for d,p in P.items():
        b=p>=.5;l=logit(p);ii=shortlist(p);ii=ii[p[ii].argsort(kind='stable')];sel=np.zeros(n,bool);sel[ii]=True
        pred={'base':b}
        def rev(m,c):
            q=b.copy();q[ii]=c;pred[m]=q
        blocks=ii.reshape(-1,10)
        idx=np.take_along_axis(blocks[None,:,:],pri[:,blocks].argsort(axis=2),axis=2).reshape(len(pri),-1)
        for key,xx in z.items():
            rev(key,rerank(p[ii],xx[ii]))
            if key in ('mix','main'):
                rev(key+'_swap',rerank(p[ii],xx[mate[ii]]))
                rev(key+'_free',l[ii]+.5*np.tanh(xx[ii])>=0)
                pred[key+'_single']=np.where(abs(l)<=.5,l+.5*np.tanh(xx)>=0,b)
                mix=l[ii]+.5*np.tanh(xx[idx])
                rr=(-mix).argsort(axis=1,kind='stable').argsort(axis=1)<b[ii].sum()
                q=b.astype(float);q[ii]=rr.mean(0);pred[key+'_shuffle']=q
                gain=100*((rr==y[ii]).astype(float)-(b[ii]==y[ii])).sum(1)/n
                perms.append(pd.DataFrame(dict(det=d,method=key,repeat=np.arange(len(gain)),gain=gain)))
        others=[q for q in D if q!=d]
        for q in D:
            if q!=d:rev('with_'+q,combine(p[ii],P[q][ii]))
            else:pred['with_'+q]=b.copy()
        peers=np.stack([pred['with_'+q] for q in others])
        for m,t in [('chosen',maps['256'][d]),('fixed','bfree' if d=='dda' else 'dda'),('strong',maps['strong'][d])]:pred[m]=pred['with_'+t]
        pred['random']=peers.mean(0);pred['hindsight']=peers[(peers==y).sum(1).argmax()]
        pred['oracle']=np.where((peers==y).any(0),y,b)
        for m,q in pred.items():
            if m in [*z,'mix_shuffle','main_shuffle']:assert np.isclose(q.sum(),b.sum())
            if not m.endswith('_single'):assert np.array_equal(q[~sel],b[~sel])
            metrics.append(dict(det=d,method=m,n_review=(sum(abs(l)<=.5) if m.endswith('_single') else 0 if m=='base' else len(ii)),**stats(y,b,q)))
        cases.append(pd.DataFrame(dict(id=lab.id,det=d,pair=lab.pair,src=lab.src,y=y,p=p,selected=sel.astype(int),**{k:t.astype(float) for k,t in pred.items()})))
    t=pd.concat(cases);pm=pd.concat(perms)
    t.to_csv(o/'l-cases.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pm.to_csv(o/'l-permutations.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(metrics).to_csv(o/'l-metrics.csv',index=False)
    def acc(m):
        return accuracy(t.y.to_numpy(),t[m].to_numpy()).reshape(4,-1).mean(0)
    rows=[]
    for key,ref in [(m,'base') for m in pred]+[('mix','main'),('mix','mix_shuffle'),('main','main_shuffle'),('chosen','fixed'),('chosen','strong'),('chosen','random')]:
        a0=acc(key);dif=a0-acc(ref);h=(dif[r]+dif[f])/2
        entry=dict(method=key,ref=ref,acc=100*a0.mean(),**ci(h))
        if key in ['main','mix'] and ref=='base':
            null=pm[pm.method==key].groupby('repeat').gain.mean()
            entry.update(null=null.mean(),p1=(1+(null>=entry['value']-1.e-9).sum())/(1+len(null)))
        rows.append(entry)
    pd.DataFrame(rows).to_csv(o/'l-ci.csv',index=False)
    # Transparent choice with one candidate removed (both rules use exactly the same pool).
    cal=pd.read_csv(a/'calibration.csv').iloc[:256];sens=[]
    for omitted in D:
        pool=[u for u in D if u!=omitted]
        pair,strong,_=choose(cal[pool],cal.y,pool)
        for d in pool:
            q=t[t.det==d];a1=q['with_'+pair[d]];a2=q['with_'+strong[d]]
            sens.append(dict(omitted=omitted,det=d,peer=pair[d],strong=strong[d],difference=100*((a1==q.y).mean()-(a2==q.y).mean())))
    pd.DataFrame(sens).to_csv(o/'l-subsets.csv',index=False)
if __name__=='__main__':extra(Path(sys.argv[1]))
