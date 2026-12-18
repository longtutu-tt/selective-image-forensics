"""Additional strategies, using scores only. No benchmark labels in this module."""
from real_review import *
def logit(x):
    z=np.clip(np.asarray(x,dtype=float),1e-6,1-1e-6)
    return np.log(z/(1-z))
def assign(first,idx,values):
    q=first.copy()
    n=int(first[idx].sum())
    order=np.lexsort((idx,-q[idx],-values))
    q[idx]=0;q[idx[order[:n]]]=1
    return q
def select(p,budget=.3):
    top=candidates(p,budget)
    ids=top[(p[top]>=.1)&(p[top]<=.9)]
    rest=np.setdiff1d(np.arange(len(p)),top)
    neg=rest[np.argsort(p[rest],kind='stable')]
    pos=rest[np.argsort(-p[rest],kind='stable')]
    neg=neg[p[neg]<=.1][:24];pos=pos[p[pos]>=.9][:24]
    return top,ids,neg,pos
def standard(v,params):
    e=distances(v,params)
    k=e.argmin(-1)
    return np.clip((v-np.array(params['centers'])[k])/np.array(params['scales'])[k],-5,5),e.min(-1)
def orient(v,neg,pos):
    a=v[neg];b=v[pos]
    u=np.concatenate([a,b])
    mu=u.mean(0);sd=np.maximum(u.std(0),.2)
    z=(v-mu)/sd
    a=z[neg];b=z[pos]
    w=np.concatenate([a-a.mean(0),b-b.mean(0)])
    cov=.5*w.T@w/len(w)+.5*np.eye(v.shape[-1])
    return z@np.linalg.solve(cov,b.mean(0)-a.mean(0))
def evaluate(p,x,v,peers,d,budget=.3):
    top,idx,neg,pos=select(p,budget)
    b=(p>=.5).astype(int);ell=logit(p)
    out={};cost={}
    def patch(k,r,extra=0):
        nonlocal out,cost
        out[k]=assign(b,idx,ell[idx]+2*(percentile(r[idx])-.5))
        cost[k]=(len(idx)+extra,0)
    for m in ['real','pair']:patch('cap_'+m,x[m])
    a=x['old_bfree'][idx];c=x['old_drct'][idx]
    old=np.zeros(len(p));old[idx]=.5*(percentile(a)+percentile(c))
    patch('cap_old',old)
    if min(len(pos),len(neg))>=6 and len(idx):
        anchor=orient(v,neg,pos)
        sign=np.sign(x['real'][pos].mean()-x['real'][neg].mean())
        patch('anchor',anchor,len(pos)+len(neg))
        patch('oriented',sign*x['real'],len(pos)+len(neg))
        out['anchor_rank']=decide(p,top,anchor[top]);cost['anchor_rank']=(len(top)+len(neg)+len(pos),0)
    else:
        for k in ['anchor','oriented','anchor_rank']:out[k]=b.copy();cost[k]=(0,0)
    helper='dda' if d!='dda' else 'bfree'
    if helper in peers:
        aux=peers[helper]
        out['helper']=(aux>=.5).astype(int);cost['helper']=(0,len(p))
        out['full_avg']=((p+aux)>=1).astype(int);cost['full_avg']=(0,len(p))
        for k,keys in [('one',[helper]),('three',[a for a in peers if a!=d])]:
            if k=='three' and len(keys)!=3:continue
            u=ell[idx]+.5*np.mean([np.clip(logit(peers[z][idx]),-6,6) for z in keys],axis=0)
            out[k+'_K']=assign(b,idx,u)
            t=b.copy();t[idx]=(u>=0).astype(int)
            out[k+'_threshold']=t
            cost[k+'_K']=cost[k+'_threshold']=(0,len(idx)*len(keys))
    return out,cost
def apply_peer(scores,score_subset,budget=.30,keep_k=True):
    """The user supplies a function from eligible image indices to a second frozen AI score."""
    p=np.asarray(scores,float)
    _,ids,_,_=select(p,budget)
    b=(p>=.5).astype(int)
    if not len(ids):return b,ids
    s=np.asarray(score_subset(ids),float)
    if s.shape!=ids.shape or not np.isfinite(s).all() or (s<0).any() or (s>1).any():raise ValueError('invalid peer scores')
    z=logit(p[ids])+.5*np.clip(logit(s),-6,6)
    if keep_k:return assign(b,ids,z),ids
    b[ids]=(z>=0).astype(int)
    return b,ids
def apply_local(paths,scores,mode='cap_real',budget=.3,reader=center):
    p=np.asarray(scores,dtype=float)
    top,idx,neg,pos=select(p,budget)
    b=(p>=.5).astype(int)
    if len(p)!=len(paths):raise ValueError('mismatched lengths')
    if mode not in ['cap_real','anchor','cap_pair','oriented']:raise ValueError(mode)
    if not len(idx) or b[idx].sum() in [0,len(idx)]:return b,np.array([],int)
    ids=idx
    if mode in ['anchor','oriented']:
        if min(len(neg),len(pos))<6:return b,np.array([],int)
        ids=np.r_[idx,neg,pos]
    params=load_real()
    vec=np.stack([sparse.vector(reader(paths[i]),params)[1] for i in ids])
    v=np.zeros((len(p),11));e=np.zeros(len(p))
    v[ids],e[ids]=standard(vec,params)
    if mode=='anchor':r=orient(v,neg,pos)
    elif mode=='oriented':r=e*np.sign(e[pos].mean()-e[neg].mean())
    elif mode=='cap_pair':
        h=json.loads(Path(__file__).with_name('rank.json').read_text(encoding='utf8'))
        r=v@h['pair']
    else:r=e
    return assign(b,idx,logit(p[idx])+2*(percentile(r[idx])-.5)),ids
