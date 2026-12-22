"""Resample original photos, sharing draws across all views and backbones. Re-select and re-rank per draw."""
from compare import *
from flex import logit
from routing import vote
METHODS=['real','pair','old','cap_real','cap_pair','confidence_10','one_threshold','one_K','single','full_avg']
def ranks(x):
    j=np.argsort(x,axis=1,kind='stable')
    v=np.take_along_axis(x,j,axis=1);m=v.shape[1]
    unique=np.ones_like(v,bool);unique[:,1:]=v[:,1:]!=v[:,:-1]
    left=np.maximum.accumulate(np.where(unique,np.arange(m),0),axis=1)
    last=np.ones_like(v,bool);last[:,:-1]=unique[:,1:]
    right=np.minimum.accumulate(np.where(last,np.arange(1,m+1),m)[:,::-1],axis=1)[:,::-1]
    result=np.zeros_like(x,dtype=float)
    np.put_along_axis(result,j,(left+right)/(2*m),axis=1)
    return result
def gain(y,b,z,orderkey,mask=None):
    # Stable tie order follows input row order, with original AI before real.
    if mask is None:mask=np.ones_like(y,bool)
    n=(mask&b).sum(1)
    order=np.lexsort((orderkey,~b,-np.where(mask,z,-np.inf)),axis=1)
    hit=np.take_along_axis(y,order,axis=1)
    u=(hit&(np.arange(b.shape[1])[None,:]<n[:,None])).sum(1)
    return 2*(u-(b&y&mask).sum(1))
def simulate(y,p,aux,x,idx):
    # Each draw contains exactly half real and half synthetic.
    m,n=idx.shape;top=int(n*.3+.5);short=int(n*.10+.5)
    order=np.argsort(abs(p[idx]-.5),axis=1,kind='stable')[:,:top]
    sel=np.take_along_axis(idx,order,axis=1)
    t=y[sel].astype(bool);score=p[sel];b=score>=.5;rank=ranks(score)
    hits={}
    for key in ['real','pair','old']:
        if key=='old':
            e=ranks(.5*(ranks(x['old_bfree'][sel])+ranks(x['old_drct'][sel])))
        else:e=ranks(x[key][sel])
        hits[key]=gain(t,b,rank+.5*e,order)
    ell=logit(score)
    eleg=(score>=.1)&(score<=.9)
    for key in ['real','pair']:
        e=ranks(np.where(eleg,x[key][sel],np.inf))
        val=ell+2*(e*top/np.maximum(eleg.sum(1),1)[:,None]-.5)
        hits['cap_'+key]=gain(t,b,val,order,eleg)
    value=ell+.5*np.clip(logit(aux[sel]),-6,6)
    delta=((np.asarray(value>=0)==t).astype(int)-(b==t).astype(int))
    hits['confidence_10']=delta[:,:short].sum(1)
    hits['one_threshold']=(delta*eleg).sum(1)
    hits['one_K']=gain(t,b,value,order,eleg)
    active=(p>=.1)&(p<=.9);base=(p>=.5)
    q=vote(p,np.flatnonzero(active),aux)
    for k,u in [('single',q),('full_avg',(p+aux>=1))]:
        diff=(base!=y).astype(int)-(u!=y).astype(int)
        hits[k]=diff[idx].sum(1)
    return np.stack([hits[k] for k in METHODS],axis=1)*100./n
def run(s,tag,ds=DETS,N=2000):
    dest=s/'results';rows,y,loc,scores=parse(s,tag,ds)
    n=len(y);assert sum(y)*2==n
    rng=np.random.default_rng(SEED+TAGS.index(tag))
    samples=np.column_stack([rng.choice(np.flatnonzero(y==i),(N,n//2)) for i in [0,1]])
    rng.permuted(samples,axis=1,out=samples)
    samples=np.vstack([np.arange(n),samples])
    out=np.empty((len(ds),len(OPS),N+1,len(METHODS)))
    lookup={}
    if len(ds)==4:
        for suffix in ['metrics','flex-metrics','route-metrics']:
            for r in read(dest/f'{tag}-{suffix}.csv'):
                if r.get('budget','30')=='30':lookup[r['det'],r['view'],r['method']]=float(r['gain_pp'])
    for i,d in enumerate(ds):
        for j,op in enumerate(OPS):
            x={k:v[j] for k,v in loc.items()}
            peer='bfree' if d=='dda' else 'dda'
            allv=np.vstack([simulate(y,scores[d][j],scores[peer][j],x,samples[m:m+200]) for m in range(0,len(samples),200)])
            if lookup:
                for k,key in enumerate(METHODS):
                    assert abs(lookup[d,op,key]-allv[0,k])<1e-8,(d,op,key,lookup[d,op,key],allv[0,k])
            out[i,j]=allv
        print('bootstrap',tag,d,flush=True)
    np.save(s/(tag+'-boot.npy'),out)
    return out
def summarize(s):
    buf={tag:np.load(s/(tag+'-boot.npy')) for tag in TAGS}
    buf['external']=np.mean([buf[t] for t in TAGS[:3]],axis=0)
    buf['BC']=np.mean([buf[t] for t in TAGS[1:3]],axis=0)
    combined=[]
    for group,z in buf.items():
        for i,d in enumerate(DETS+['all']):
            for j,op in enumerate(OPS+['all']):
                a=z[i] if d!='all' else z.mean(0)
                a=a[j] if op!='all' else a.mean(0)
                for k,key in enumerate(METHODS):
                    for compare in (['base','single'] if key in ['confidence_10','one_K','one_threshold','full_avg'] else ['base']):
                        delta=a[:,k]-(a[:,METHODS.index(compare)] if compare!='base' else 0)
                        lo,hi=np.quantile(delta[1:],[.025,.975])
                        combined.append(dict(group=group,det=d,view=op,method=key,reference=compare,gain_pp=delta[0],lo=lo,hi=hi))
    dump(s/'results/intervals.csv',combined)
if __name__=='__main__':
    s=Path(sys.argv[1])
    for tag in sys.argv[2:]:
        if tag=='summary':summarize(s)
        else:run(s,tag)
