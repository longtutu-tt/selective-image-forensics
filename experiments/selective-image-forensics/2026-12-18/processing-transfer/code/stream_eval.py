"""Independent paired test on unseen images with unseen processing. No distortion label as input."""
from compare import *
from flex import standard,logit,select,assign
from routing import routes,vote
from rescue import review
from explore import altmetric
from evidence import vectors
from novel import STREAM
def evidence_stream(s):
    dest=s/'results';t='stream'
    rows=read(s/'stream.csv')
    params=json.loads((dest/'real-target.json').read_text())
    model=json.loads((dest/'rank.json').read_text())
    v=vectors(np.load(s/'stream-z.npy'),[r['id'] for r in rows],params)['target']
    std,dist=standard(v,params)
    old=json.loads(Path(__file__).with_name('sparse.json').read_text())
    q={'real':dist,'pair':std@model['pair']}
    for d in ['bfree','drct']:q['old_'+d]=v@old[d]['full']['w'][1:]
    dump(dest/'stream-evidence.csv',[dict(id=r['id'],view=op,**{k:a[i,j] for k,a in q.items()})
        for j,op in enumerate(STREAM) for i,r in enumerate(rows)])
    return std
def report(s):
    std=evidence_stream(s)
    dest=s/'results'
    rows=read(s/'stream.csv');y=np.array([int(r['y']) for r in rows])
    n=len(y);obs=[];summary=[];boot=[];source=[]
    rng=np.random.default_rng(SEED)
    sample=np.column_stack([rng.choice(np.flatnonzero(y==i),(5000,n//2)) for i in [0,1]])
    keys=[(op,r['id']) for op in STREAM for r in rows]
    score={}
    for d in DETS:
        t=read(s/f'stream-{d}.csv')
        assert [(r['view'],r['id']) for r in t]==keys
        score[d]=np.array([float(r['p']) for r in t]).reshape(2,n)
    t=read(dest/'stream-evidence.csv')
    loc={k:np.array([float(r[k]) for r in t]).reshape(2,n) for k in ['real','pair','old_bfree','old_drct']}
    for j,op in enumerate(STREAM):
        x={k:v[j] for k,v in loc.items()}
        p={k:v[j] for k,v in score.items()}
        full=[]
        for d,first in p.items():
            base=(first>=.5).astype(int)
            helper='bfree' if d=='dda' else 'dda'
            peer=p[helper]
            ids=candidates(first)
            cand=np.flatnonzero((first>=.1)&(first<=.9))
            methods={'base':base}
            cost={'base':(0,0)}
            for mode in ['real','pair','old','consensus']:
                methods[mode]=decide(first,ids,evidence(mode,x,p,d,ids))
                cost[mode]=(0,3*len(ids)) if mode=='consensus' else (len(ids),0)
            methods['single']=vote(first,cand,peer)
            methods['full_avg']=((first+peer)>=1).astype(int)
            cost['single']=(0,len(cand));cost['full_avg']=(0,n)
            routes0=routes(first,x,std[:,j],SEED)
            for method in ['confidence','random','real','pair','anchor']:
                ix=routes0[method][:int(.1*n)]
                k=method+'_10'
                methods[k]=vote(first,ix,peer)
                cost[k]=(len(ids) if method in ['real','pair','anchor'] else 0,len(ix))
                if method=='anchor':
                    _,_,neg,pos=select(first);cost[k]=(len(ids)+len(neg)+len(pos),len(ix))
            q,idx,action,_=review(first,lambda i:peer[i])
            methods['rescue']=q;cost['rescue']=(0,len(idx))
            for k,u in methods.items():
                summary.append(dict(view=op,det=d,peer=helper,method=k,**altmetric(y,base,u,*cost[k])))
                if k=='single':
                    v=((base!=y).astype(int)-(u!=y).astype(int))*100
                    full.append(v)
                    rnd=v[sample].mean(1)
                    boot.append(dict(view=op,det=d,method=k,gain_pp=v.mean(),lo=np.quantile(rnd,.025),hi=np.quantile(rnd,.975)))
                for src in sorted(set(r['src'] for r in rows)):
                    m=np.array([r['src']==src for r in rows])
                    source.append(dict(view=op,det=d,method=k,src=src,n=int(m.sum()),err=sum(u[m]!=y[m]),net=sum(u[m]==y[m])-sum(base[m]==y[m])))
            for i,r in enumerate(rows):
                obs.append(dict(id=r['id'],det=d,view=op,y=y[i],score=first[i],**{k:q[i] for k,q in methods.items()}))
        v=np.mean(full,axis=0);rnd=v[sample].mean(1)
        boot.append(dict(view=op,det='all',method='single',gain_pp=v.mean(),lo=np.quantile(rnd,.025),hi=np.quantile(rnd,.975)))
        if j==0:raw=v
        else:
            diff=v-raw
            rd=diff[sample].mean(1)
            boot.append(dict(view='unknown_minus_native',det='all',method='single',gain_pp=diff.mean(),lo=np.quantile(rd,.025),hi=np.quantile(rd,.975)))
    for k,x in [('cases',obs),('metrics',summary),('intervals',boot),('sources',source)]:dump(dest/f'stream-{k}.csv',x)
    print('stream',len(rows),boot[-2:])
if __name__=='__main__':report(Path(sys.argv[1]))
