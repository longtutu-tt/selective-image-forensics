"""One shared ranking model, with real-only alternatives kept separate."""
from evidence import *
from scipy.special import expit,logsumexp
from scipy.optimize import minimize
def prep(s):
    z=np.load(s/'dev-z.npy');ids=read(s/'dev.csv')
    params=json.loads((s/'results/real-target.json').read_text())
    v=vectors(z,[r['id'] for r in ids],params)['target']
    np.savez_compressed(s/'results/dev-vectors.npz',v=v,src=[r['src'] for r in ids],y=[int(r['y']) for r in ids])
def prep_views(x,p):
    i=distances(x,p).argmin(-1)
    a=np.array(p['centers']);b=np.array(p['scales'])
    return {'standard':np.clip((x-a[i])/b[i],-5,5),'oracle_rank':np.clip((x-a)/b,-5,5),
            'direct':np.clip((x-a[0])/b[0],-5,5)}
def learn(x,y,src,worst=False):
    # Each source / transform combination receives the same weight before the robust objective.
    pairs=[]
    for key in sorted(set(src)):
        a=x[(src==key)&(y==0)]
        b=x[(src==key)&(y==1)]
        assert len(a)>0 and len(b)>0
        dif=b[:,None]-a[None,:]
        for d in dif.reshape(-1,x.shape[1],x.shape[2]).transpose(1,0,2):
            pairs.append(d.copy())
    def f(w):
        losses=[];gr=[]
        for d in pairs:
            m=d@w
            losses.append(np.logaddexp(0,-m).mean())
            gr.append(-(expit(-m)@d)/len(d))
        losses=np.array(losses)
        if worst:
            p=np.exp(5*losses-logsumexp(5*losses))
            value=(logsumexp(5*losses)-np.log(len(losses)))/5
        else:p=np.ones(len(losses))/len(losses);value=losses.mean()
        return value+.015*w@w,p@np.stack(gr)+.03*w
    ans=minimize(f,np.zeros(x.shape[-1]),jac=True,method='L-BFGS-B',options={'maxiter':500,'gtol':1e-8,'ftol':1e-13})
    assert ans.success
    return ans.x.tolist()
def train(dest):
    p=json.loads((dest/'real-target.json').read_text())
    dev=dict(np.load(dest/'dev-vectors.npz'))
    v,y,src=[dev[k] for k in ('v','y','src')]
    u=prep_views(v,p)
    return {'pair':learn(u['standard'],y,src),'robust':learn(u['standard'],y,src,True),
            'unaug':learn(u['direct'][:,:1],y,src),'direct':learn(u['direct'],y,src),
            'oracle_rank':learn(u['oracle_rank'],y,src)}
def fit_heads(s):
    prep(s);dest=s/'results';model=train(dest)
    p=dest/'rank.json'
    p.write_text(json.dumps(model,indent=2),encoding='utf8',newline='\n')
    print('rank',sha(p.read_bytes()),flush=True)
def apply(s,tag):
    dest=s/'results';model=json.loads((dest/'rank.json').read_text())
    p=json.loads((dest/'real-target.json').read_text())
    ids=[r['id'] for r in read(s/(tag+'.csv'))]
    z=np.load(s/(tag+'-z.npy'))
    v=vectors(z,ids,p)['target']
    u=prep_views(v,p)
    q={k:u[{'pair':'standard','robust':'standard','unaug':'direct'}.get(k,k)]@w for k,w in model.items()}
    dump(dest/(tag+'-rank.csv'),[dict(id=k,view=op,**{name:v[i,j] for name,v in q.items()})
        for j,op in enumerate(OPS) for i,k in enumerate(ids)])
    print('rank',tag,len(ids))
if __name__=='__main__':
    for tag in sys.argv[2:]:
        if tag=='fit':fit_heads(Path(sys.argv[1]))
        else:apply(Path(sys.argv[1]),tag)
