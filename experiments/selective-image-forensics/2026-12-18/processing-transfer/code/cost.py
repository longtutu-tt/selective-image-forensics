"""Freeze the fusion equation, vary the number of calls. No change in the second model."""
from compare import *
from routing import vote
from explore import altmetric
def run(s):
    out=s/'results';allrec=[];boots=[];post=[]
    for tag in TAGS+['stream']:
        seq=OPS if tag!='stream' else ['native','unknown']
        labels=read(s/f'{tag}.csv')
        y=np.array([int(r['y']) for r in labels]);n=len(y)
        ps={d:np.array([float(t['p']) for t in read(s/f'{tag}-{d}.csv')]).reshape(len(seq),n) for d in DETS}
        rng=np.random.default_rng(SEED+5*(TAGS+['stream']).index(tag))
        bootstrap=np.column_stack([rng.choice(np.flatnonzero(y==k),(2000,n//2)) for k in [0,1]])
        methods=['single','all_same','full_avg','peer','replace','random_cost','all_first']
        per={k:[] for k in methods}
        for d in DETS:
            peer='dda' if d!='dda' else 'bfree'
            for j,op in enumerate(seq):
                p=ps[d][j];v=ps[peer][j];idx=np.flatnonzero((p>=.1)&(p<=.9))
                b=(p>=.5).astype(int)
                observe=vote(p,idx,v)
                swap=b.copy();swap[idx]=(v[idx]>=.5)
                hit=np.arange(n)
                full=vote(p,hit,v)
                pr={'single':observe,'all_same':full,'full_avg':(p+v>=1).astype(int),
                    'peer':(v>=.5).astype(int),'replace':swap,'all_first':b}
                for k,q in pr.items():
                    cost=0 if k=='all_first' else len(idx) if k in ['single','replace'] else n
                    r=altmetric(y,b,q,0,cost)
                    allrec.append(dict(tag=tag,det=d,view=op,method=k,**r))
                    delta=((q==y).astype(float)-(b==y).astype(float))*100
                    per[k].append(delta)
                # Exact expectation of replacing a random subset with the same blend at the same cost.
                delta=((full==y).astype(float)-(b==y).astype(float))*100
                per['random_cost'].append(delta*len(idx)/n)
                disagreement=(b!=(v>=.5))
                post.append(dict(tag=tag,det=d,view=op,n=n,eligible=len(idx),disagreement=int(sum(disagreement[idx])),
                         eligible_errors=int(sum(b[idx]!=y[idx])),paired_error=int(sum((b[idx]!=y[idx])&((v[idx]>=.5)!=y[idx]))),
                         peer_wins=int(sum((b[idx]!=y[idx])&((v[idx]>=.5)==y[idx]))),
                         first_wins=int(sum((b[idx]==y[idx])&((v[idx]>=.5)!=y[idx])))))
        for key in methods:
            x=np.mean(per['single'],axis=0)-np.mean(per[key],axis=0)
            boot=x[bootstrap].mean(1)
            boots.append((tag,key,x.mean(),boot))
    vals=[]
    for k in methods:
        for m,tags in [('external',TAGS[:3]),('BC',TAGS[1:3])]+[(tag,[tag]) for tag in TAGS+['stream']]:
            data=[r for r in boots if r[0] in tags and r[1]==k]
            u=np.mean([z[3] for z in data],axis=0)
            vals.append(dict(group=m,method='single',reference=k,diff_pp=np.mean([z[2] for z in data]),
                             lo=np.quantile(u,.025),hi=np.quantile(u,.975)))
    dump(out/'same-formula.csv',allrec)
    dump(out/'equal-cost.csv',vals)
    dump(out/'errors-overlap.csv',post)
if __name__=='__main__':run(Path(sys.argv[1]))
