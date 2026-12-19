from condition import *
import route,hashlib,pandas as pd,sys,json
from peer import D,choose
from scipy.optimize import minimize
V=['native','recode','webp']
def key(id):return hashlib.sha256(('condition7'+id).encode()).hexdigest()
def load0(s,k):
    a=s/'bank';return pd.read_csv(a/f'{k}.csv'),np.load(a/f'{k}.npy')
def load(s,k):
    a=s/'bank';t,x=load0(s,k);n=len(t)
    assert np.array_equal(t.id,pd.read_csv(a/f'{k}-chain.csv').id)
    if k in 'hijk':P=np.load(a/f'{k}-P.npy')
    else:
        scores=[]
        for d in D:
            z=pd.read_csv(a/f'{k}-{d}.csv')
            assert np.array_equal(z.id,np.tile(t.id,3)) and np.array_equal(z.view,np.repeat(V,n))
            scores.append(z.p.to_numpy().reshape(3,n).T)
        P=np.stack(scores,2)
    assert np.isfinite(P).all() and np.all((P>=0)&(P<=1))
    return t,x,P
def train_a(s):
    rows=[];a=[];b=[];o=s/'results'
    for k in 'hijk':
        t,x=load0(s,k)
        ids=t[t.y==0].id.map(key).sort_values().index
        cut=len(ids)*3//4
        a.append(x[ids[:cut]]);b.append(x[ids[cut:]])
        for j,i in enumerate(ids):rows.append(dict(id=t.id.iloc[i],tag=k,role='fit' if j<cut else 'cal'))
    pd.DataFrame(rows).to_csv(o/'real-only.csv',index=False)
    train,cal=[np.vstack(q).reshape(-1,16,25) for q in [a,b]]
    ps={k:fit(train,cal,k) for k in ['conditional','r39','no_n','no_d','blank','content']}
    np.savez_compressed(o/'conditional.npz',**ps['conditional'])
    np.savez_compressed(o/'a-models.npz',**{k+'__'+f:v for k,par in ps.items() for f,v in par.items()})
    return ps
def pool(s):
    rr=[]
    for k in 'hijk':
        t,x,P=load(s,k)
        idx=t.id.map(lambda i:hashlib.sha256(('peer6'+i).encode()).hexdigest()).sort_values().index
        for j,i in enumerate(idx):
            v=j%3
            rr.append(dict(tag=k,rank=j,id=t.id.iloc[i],y=t.y.iloc[i],src=t.src.iloc[i],part=t.part.iloc[i],row=t.row.iloc[i],
                 view=['native','unknown','recode'][v],**dict(zip(D,P[i,v])),**{'x'+str(n):f for n,f in enumerate(raw39(x[i,v]))}))
    return pd.DataFrame(rr).sort_values(['rank','tag']).reset_index(drop=True)
def learn(t):
    P=t[D].to_numpy();y=t.y.to_numpy();X=t[['x'+str(j) for j in range(39)]].to_numpy()
    sta,strong,_=choose(P,y);fit0={};fit1={};platt={}
    for j,d in enumerate(D):
        fit0[d]=route.fit_one(P,y,X,d)
        fit1[d]=route.fit_one(P,y,X,d,True)
        l=logit(P[:,j])
        def loss(w):
            g=l*w[0]+w[1]
            return (np.logaddexp(g,0)-y*g).mean()+.001*(w@w)
        u=minimize(loss,[1.,0.],bounds=[(.01,None),(None,None)])
        assert u.success;platt[d]=u.x.tolist()
    return dict(strong=strong,static=sta,full=fit0,only=fit1,platt=platt)
def train_b(s):
    o=s/'results';t=pool(s)
    p=t[t.tag.isin(['h','i'])].iloc[:256];old=pd.read_csv(s/'bank/prior.csv').iloc[:256]
    assert np.array_equal(p.id,old.id) and np.allclose(p[D],old[D]) and np.array_equal(p.view,old.view)
    p.to_csv(o/'public256.csv',index=False);t.iloc[:256].to_csv(o/'mixed256.csv',index=False)
    cfg={'prior':learn(p),'mixed':learn(t.iloc[:256])}
    for name,q in cfg.items():
        np.savez_compressed(o/('route.npz' if name=='prior' else 'mixed.npz'),**{d+'_'+j:v for d,par in q['full'].items() for j,v in par.items()})
    (o/'map.json').write_text(json.dumps({k:{m:v for m,v in q.items() if m not in ['full','only']} for k,q in cfg.items()},indent=2))
    return cfg
if __name__=='__main__':
    s=Path(sys.argv[1]);(s/'results').mkdir(exist_ok=True);train_a(s);print(train_b(s)['prior']['strong'])
