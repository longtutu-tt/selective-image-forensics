"""Equal-budget second opinion. All selection and blending are label-free."""
from flex import *
def routes(p,x,v,seed):
    top,idx,neg,pos=select(p)
    b=(p>=.5).astype(int)
    margin=logit(p)
    sign=1.-2*b[top]
    priority=-abs(margin[top])
    out={'confidence':top,'random':np.random.default_rng(seed).permutation(top)}
    if min(len(neg),len(pos))>=6:anchor=orient(v,neg,pos)
    else:anchor=np.zeros(len(p))
    for name,ev in [('real',x['real']),('pair',x['pair']),('anchor',anchor)]:
        conflict=(percentile(ev[top])-.5)*sign
        out[name]=top[np.argsort(-(priority+2*conflict),kind='stable')]
        out[name+'_only']=top[np.argsort(-conflict,kind='stable')]
    return out
def vote(p,idx,peer,keep=False):
    q=(p>=.5).astype(int)
    value=logit(p[idx])+.5*np.clip(logit(peer[idx]),-6,6)
    if keep:return assign(q,idx,value)
    q[idx]=(value>=0).astype(int)
    return q
def review_single(score,run_peer):
    if not np.isfinite(score) or not 0<=score<=1:raise ValueError('invalid first score')
    if not .1<=score<=.9:return dict(decision=int(score>=.5),reviewed=False)
    peer=float(run_peer())
    if not np.isfinite(peer) or not 0<=peer<=1:raise ValueError('invalid peer score')
    return dict(decision=int(logit(score)+.5*np.clip(logit(peer),-6,6)>=0),reviewed=True)
def apply_budget(paths,p,run_peer,method='confidence',fraction=.10,keep=False,reader=center):
    p=np.asarray(p,dtype=float);n=len(p)
    if len(paths)!=n or not 0<=fraction<=.30 or method not in ['confidence','real','anchor','pair']:raise ValueError('input or route')
    k=int(n*fraction+.5)
    top,idx,neg,pos=select(p)
    used=np.array([],int)
    if method=='confidence' or not k:chosen=top[:k]
    else:
        params=load_real()
        used=np.r_[top,neg,pos] if method=='anchor' else top
        v=np.zeros((n,11));e=np.zeros(n)
        v[used],e[used]=standard(np.stack([sparse.vector(reader(paths[i]),params)[1] for i in used]),params)
        pair=v@json.loads(Path(__file__).with_name('rank.json').read_text())['pair'] if method=='pair' else np.zeros(n)
        chosen=routes(p,dict(real=e,pair=pair),v,0)[method][:k]
    a=np.zeros(n)
    if len(chosen):
        q=np.array(run_peer(chosen),float)
        if q.shape!=chosen.shape or not np.isfinite(q).all() or (q<0).any() or (q>1).any():raise ValueError('peer output')
        a[chosen]=q
    return vote(p,chosen,a,keep),chosen,used
def run(s,tag,ds):
    from explore import parse,OPS,vectors,altmetric,dump,SEED
    out=s/'results'
    rows,y,loc,scores=parse(s,tag,ds)
    p=json.loads((out/'real-target.json').read_text())
    vec=vectors(np.load(s/(tag+'-z.npy')),[r['id'] for r in rows],p)['target']
    v,_=standard(vec,p)
    n=len(y);res=[];obs=[];mixed=[]
    for j,op in enumerate(OPS+['mixed','mixed128']):
        if j<10:which=np.full(n,j)
        else:which=np.random.default_rng(SEED).permutation(n)%10
        perm=np.arange(n)
        x={k:a[which,perm] for k,a in loc.items()};u={k:a[which,perm] for k,a in scores.items()}
        for d,score in u.items():
            helper='dda' if d!='dda' else 'bfree'
            if helper not in u:continue
            aux=u[helper]
            base=(score>=.5).astype(int)
            case={};cnt={}
            active=np.flatnonzero((score>=.1)&(score<=.9))
            single=vote(score,active,aux)
            case['single']=single
            cnt['single']=(0,len(active))
            width=n if op!='mixed128' else 128
            for start in range(0,n,width):
                ids=perm[start:start+width];p0=score[ids]
                top,eligible,neg,pos=select(p0)
                order=routes(p0,{k:a[ids] for k,a in x.items()},v[ids,which[ids]],SEED+start)
                for budget in [5,10,20,30]:
                    count=int(len(ids)*budget/100+.5)
                    for mode,indices in order.items():
                        for fixed in [False,True]:
                            k=mode+'_'+str(budget)+('_K' if fixed else '')
                            pick=indices[:count]
                            t=vote(p0,pick,aux[ids],fixed)
                            case.setdefault(k,base.copy())[ids]=t
                            used=0 if mode in ('confidence','random') else len(top)+(len(neg)+len(pos) if mode.startswith('anchor') else 0)
                            cnt[k]=cnt.get(k,np.zeros(2,int))+np.array([used,len(pick)])
            for k,q in case.items():
                rec=dict(tag=tag,det=d,helper=helper,view=op,method=k,**altmetric(y,base,q,*cnt[k]))
                (res if j<10 else mixed).append(rec)
            for i,r in enumerate(rows):
                obs.append(dict(id=r['id'],view=op,det=d,decisions=''.join(str(q[i]) for q in case.values())))
    if len(ds)==4:
        (out/'route-order.json').write_text(json.dumps(list(case),indent=2),encoding='utf8',newline='\n')
        dump(out/(tag+'-route-metrics.csv'),res)
        dump(out/(tag+'-route-cases.csv'),obs)
        dump(out/(tag+'-route-mixed.csv'),mixed)
    for d in ds:
        print(tag,d,' '.join(k+'='+str(round(float(np.mean([r['gain_pp'] for r in res if r['det']==d and r['method']==k])),2)) for k in ['single','confidence_10','random_10','anchor_10','real_10','pair_10','confidence_10_K'] if any(r['det']==d for r in res)))
    return res
if __name__=='__main__':
    import sys
    from compare import DETS
    for t in sys.argv[2:]:run(Path(sys.argv[1]),t,DETS)
