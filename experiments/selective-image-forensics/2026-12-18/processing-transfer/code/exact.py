"""Exact short-circuit evaluation of a bounded two-detector fusion rule."""
import numpy as np
from flex import logit
def fused(p,q):
    return logit(p)+.5*np.clip(logit(q),-6.,6.)
def need_peer(p):
    a=logit(p)
    return (a>=-3.)&(a<3.)
def review_exact(p,model):
    if not np.isfinite(p) or not 0<=p<=1:raise ValueError('invalid first score')
    if not need_peer(p):return dict(decision=int(p>=.5),reviewed=False)
    q=float(model())
    if not np.isfinite(q) or not 0<=q<=1:raise ValueError('invalid second score')
    return dict(decision=int(fused(p,q)>=0.),reviewed=True)
def batch_exact(p,run_peer):
    p=np.asarray(p,float)
    if p.ndim!=1 or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('invalid first scores')
    ans=(p>=.5).astype(int)
    idx=np.flatnonzero(need_peer(p))
    if len(idx):
        q=np.asarray(run_peer(idx),float)
        if q.shape!=idx.shape or not np.isfinite(q).all() or (q<0).any() or (q>1).any():raise ValueError('invalid peer scores')
        ans[idx]=(fused(p[idx],q)>=0.).astype(int)
    return ans,idx
def audit(s):
    from compare import TAGS,DETS,OPS,read,dump
    from explore import altmetric
    obs=[];summary=[]
    for tag in TAGS+['stream']:
        ops=OPS if tag!='stream' else ['native','unknown']
        a=read(s/(tag+'.csv'));n=len(a)
        y=np.array([int(t['y']) for t in a])
        ps={}
        for d in DETS:
            r=read(s/f'{tag}-{d}.csv')
            assert [(t['id'],t['view']) for t in r]==[(q['id'],op) for op in ops for q in a]
            ps[d]=np.array([float(t['p']) for t in r]).reshape(len(ops),n)
        for d in DETS:
            peer='bfree' if d=='dda' else 'dda'
            for j,op in enumerate(ops):
                p=ps[d][j];q=ps[peer][j]
                yhat,idx=batch_exact(p,lambda take:q[take]);base=(p>=.5).astype(int)
                actual=np.array([review_exact(x,lambda:u)['decision'] for x,u in zip(p,q)])
                ref=(fused(p,q)>=0).astype(int)
                assert np.array_equal(yhat,ref) and np.array_equal(actual,ref)
                v=altmetric(y,base,ref,0,len(idx))
                obs.append(dict(tag=tag,det=d,view=op,peer=peer,mismatch=int(sum(actual!=ref)),**v))
    for group,tags in [('ABC',TAGS[:3]),('BC',TAGS[1:3]),('D',['known']),('E',['stream'])]:
        for det in ['all']+DETS:
            for view in (['all','native','unknown'] if group=='E' else ['all']):
                z=[i for i in obs if i['tag'] in tags and (det=='all' or i['det']==det) and (view=='all' or i['view']==view)]
                g=np.array([r['gain_pp'] for r in z])
                summary.append(dict(group=group,det=det,view=view,n=sum(r['n'] for r in z),queries=sum(r['nextra'] for r in z),mismatch=sum(r['mismatch'] for r in z),
                    call_pct=100*np.mean([r['nextra']/r['n'] for r in z]),gain_pp=g.mean(),ba=100*np.mean([r['ba'] for r in z]),
                    pos=sum(g>1e-7),zero=sum(abs(g)<=1e-7),neg=sum(g< -1e-7),net=sum(r['net'] for r in z)))
    dump(s/'results/exact.csv',obs);dump(s/'results/exact-summary.csv',summary)
    print('all',sum(r['n'] for r in obs),'calls',sum(r['nextra'] for r in obs),'mismatch',sum(r['mismatch'] for r in obs))
    for r in summary:
        if r['det']=='all' or r['group']=='ABC':print(r['group'],r['det'],r['view'],*[round(float(r[k]),3) for k in ['call_pct','gain_pp','ba','pos','zero','neg']])
if __name__=='__main__':
    from pathlib import Path
    import sys
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1])
