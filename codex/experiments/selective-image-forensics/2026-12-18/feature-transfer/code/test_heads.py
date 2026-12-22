"""Inference and independent comparisons, with the frozen parameters in results/frozen.json."""
from build import *
import gzip
def scores(plan,p,vec,d):
    margin=OLD[d]['margin']
    hard=abs(p-.5)<=margin
    first=(p>=.5).astype('i')
    out={'base':first};post={}
    for k,h in plan[d].items():
        x=np.column_stack([lp(p),vec[k if k in ('random','all') else 'target']])
        score=pred(h,x)
        post[k]=score-h['threshold']
        out[k]=np.where(hard,score>=h['threshold'],first)
    old=old_score(vec['target'],p,d)
    assert np.array_equal(out['plain_pooled'],np.where(hard,old>=OLD[d]['threshold'],first))
    for head in ['plain','stable']:
        k=head+'_pooled'
        agree=np.stack([out[k]==out[head+'_'+g] for g in SOURCES]).all(0)
        out[head+'_agree']=np.where(agree,out[k],first)
    return out,post,hard
KEYS=['base','first','plain_pooled','stable_pooled','plain_agree','stable_agree','all','random']
def stats(t,old,q,hard):
    fix=(old!=t)&(q==t);broken=(old==t)&(q!=t)
    n0=sum(t==0);n1=sum(t==1);fp=sum((t==0)&(q==1));fn=sum((t==1)&(q==0))
    return dict(real=n0,fake=n1,sent=hard.sum(),sent_mistakes=sum(hard&(old!=t)),
                changes=sum(fix|broken),fixed=sum(fix),broken=sum(broken),net=sum(fix)-sum(broken),
                fp=fp,fn=fn,err=fp+fn,acc=1-(fp+fn)/len(t),
                ba=1-0.5*(fp/n0+fn/n1) if min(n0,n1)>0 else '')
def matched(q,base,post,mask,k):
    pick=np.flatnonzero((q!=base)&mask)
    perm=pick[np.argsort(-np.abs(post[pick]),kind='stable')]
    v=base.copy()
    v[perm[:k]]=q[perm[:k]]
    return v
def compare(t,u,v,seed=SEED):
    rng=np.random.default_rng(seed);n=5000
    dif=(u!=t).astype('i')-(v!=t).astype('i')
    d=np.zeros(n); b=np.zeros(n);obs=0.
    for a in (0,1):
        vals=dif[t==a]
        sizes=np.bincount(vals+1,minlength=3)
        x=rng.multinomial(len(vals),sizes/len(vals),n)
        d+=x[:,2]-x[:,0];b+=.5*(x[:,2]-x[:,0])/len(vals)
        obs+=.5*vals.mean()
    return dict(delta=dif.sum(),lo=np.quantile(d,.025),hi=np.quantile(d,.975),ba_diff=obs,
              ba_lo=np.quantile(b,.025),ba_hi=np.quantile(b,.975))
def dataset(s,tag):
    if tag=='oldB':
        rows=training_data(s)
        use=np.array([(r['cohort']=='B' and r['dataset']!='synthbuster') for r in rows])
        v={k:x[use] for k,x in dict(np.load(s/'old-vectors.npz')).items()}
        selected=[r for r,k in zip(rows,use) if k]
        return v,[dict(id=r['id'],source=r['dataset'],label=r['y'],bfree=r['bfree'],drct=r['drct']) for r in selected]
    rows=read(s/(tag+'-rows.csv'))
    for r,t in zip(rows,read(s/(tag+'-scores.csv')),strict=True):
        assert r['id']==t['id']; r.update(t)
    z=np.load(s/(tag+'-z.npy'))[:,0]
    return vectors(z,rows),rows
def run(s,tag):
    plan=json.loads((s/'results/frozen.json').read_text())
    v,rows=dataset(s,tag)
    y=np.array([int(t['label']) for t in rows])
    g=np.array([r['source'] for r in rows])
    assert len(set(t['id'] for t in rows))==len(rows)
    records=[];summary=[];comparisons=[];per_src=[]
    for d in DETS:
        p=np.array([float(r[d]) for r in rows])
        pr,post,hard=scores(plan,p,v,d)
        base=pr['base']
        if tag=='oldB':
            check={t['id']:int(t['decision']) for t in read(s.parent/'final/plugin_cases.csv') if t['detector']==d}
            assert np.array_equal([check[r['id']] for r in rows],pr['plain_pooled'])
        mask=np.ones(len(p),bool)
        for head in ['plain','stable']:
            k=head+'_pooled'
            count=sum(pr[head+'_agree']!=base)
            pr[head+'_matched']=matched(pr[k],base,post[k],mask,count)
        for method,q in pr.items():
            if method not in KEYS and 'matched' not in method and not method.startswith('drop_'):continue
            assert sum((q!=base)&~hard)==0
            b=stats(y,base,q,hard)
            summary.append(dict(dataset=tag,detector=d,method=method,**b))
            if method in KEYS:
                print(tag,d,method,int(b['sent']),int(b['changes']),int(b['net']),int(b['fp']),int(b['fn']),round(b['ba'],4),flush=True)
            for src in sorted(set(g)):
                m=g==src
                per_src.append(dict(dataset=tag,source=src,detector=d,method=method,**stats(y[m],base[m],q[m],hard[m])))
        pairs=[('base',k) for k in KEYS[1:]]+[('plain_pooled',k) for k in ['stable_pooled','plain_agree','stable_agree','all','random']]+[('stable_pooled','stable_agree'),('plain_agree','stable_agree'),('plain_matched','plain_agree'),('stable_matched','stable_agree')]
        pairs.extend([(k,'plain_pooled') for k in pr if k.startswith('drop_')])
        for k,q in pairs:comparisons.append(dict(dataset=tag,detector=d,baseline=k,method=q,**compare(y,pr[k],pr[q])))
        for i,r in enumerate(rows):
            records.append(dict(detector=d,id=r['id'],source=g[i],y=y[i],score=p[i],hard=int(hard[i]),
                     **{k:q[i] for k,q in pr.items()},decision_margin=post['plain_pooled'][i],
                     stable_margin=post['stable_pooled'][i]))
    for f,dat in [('metrics',summary),('pairs',comparisons),('by_source',per_src),('cases',records)]:
        dump(s/'results'/(tag+'-'+f+'.csv'),dat)
    print('done',tag)
if __name__=='__main__':
    for t in sys.argv[2:]:run(Path(sys.argv[1]),t)
