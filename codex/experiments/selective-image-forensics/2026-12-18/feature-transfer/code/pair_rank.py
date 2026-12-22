"""Post-hoc diagnosis. Same-format hard real/fake pairs with near-tied first scores. No new training."""
from test_heads import *
from scipy.stats import binomtest
def makepairs(rows,p,hard,f,label):
    pairs=[]
    for m in sorted(set(f)):
        for b in range(50):
            a=np.flatnonzero(hard&(f==m)&(np.minimum((p*50).astype(int),49)==b))
            j=a[label[a]==0];k=a[label[a]==1]
            if not len(j) or not len(k):continue
            from scipy.optimize import linear_sum_assignment
            i,u=linear_sum_assignment(abs(p[j,None]-p[k]))
            pairs.extend(zip(j[i],k[u]))
    return np.array(pairs,dtype=int).reshape(-1,2)
def main(s):
    out=s/'results';details=[];summary=[]
    h=json.loads((out/'frozen.json').read_text());c=json.loads((out/'control.json').read_text())
    for tag in ['wild','extra','tellif','hold','holdjpg','seal']:
        rows=read(s/(tag+'-rows.csv'));v=dataset(s,tag)[0]['target']
        # condition on original format even after codec replay
        f=np.array([r['fmt'] for r in read(s/(('hold' if tag=='holdjpg' else tag)+'.csv'))])
        cases=read(out/(tag+'-cases.csv'))
        for d in DETS:
            q=[r for r in cases if r['detector']==d]
            assert [r['id'] for r in rows]==[r['id'] for r in q]
            p=np.array([float(r['score']) for r in q])
            t=np.array([int(r['y']) for r in q]);hard=abs(p-.5)<=OLD[d]['margin']
            u=makepairs(q,p,hard,f,t)
            a,b=u.T
            assert len(np.unique(u))==len(u)*2 and np.all(f[a]==f[b]) and (abs(p[a]-p[b])<=.0200001).all()
            vals=dict(first=p,local11=v@np.array(h[d]['plain_pooled']['w'])[1:],
                      local5=v@np.array(c[d]['five']['w'])[1:12],
                      fused=np.array([float(r['decision_margin']) for r in q]))
            w={k:np.sign(x[b]-x[a]).astype(int) for k,x in vals.items()}
            for i,(j,k) in enumerate(u):
                details.append(dict(dataset=tag,detector=d,real=rows[j]['id'],fake=rows[k]['id'],fmt=f[j],gap=abs(p[j]-p[k]),
                                  **{k:z[i] for k,z in w.items()}))
            for fmt in ['all']+sorted(set(f[a])):
                mask=np.ones(len(a),bool) if fmt=='all' else f[a]==fmt
                for k,z in w.items():
                    positive=int((z[mask]>0).sum());ties=int((z[mask]==0).sum());n=int(mask.sum())
                    if n==ties:continue
                    ci=binomtest(positive,n-ties).proportion_ci()
                    summary.append(dict(dataset=tag,detector=d,fmt=fmt,method=k,n=n,ties=ties,wins=positive,rate=positive/(n-ties),
                          lo=ci.low,hi=ci.high,mean_gap=abs(p[a]-p[b])[mask].mean()))
                    if fmt=='all':print(tag,d,k,n,positive,ties,*[round(100*x,2) for x in [positive/(n-ties),ci.low,ci.high]])
    dump(out/'rank-pairs.csv',details);dump(out/'rank-summary.csv',summary)
if __name__=='__main__':main(Path(sys.argv[1]))
