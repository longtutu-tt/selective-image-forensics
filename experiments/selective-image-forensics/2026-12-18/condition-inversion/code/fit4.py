from views import *
from micro import *
from scipy.optimize import minimize_scalar
from sklearn.covariance import LedoitWolf
from scipy.special import logsumexp
TAGS=['fresh','bench','small','known','stream','ext']
MODELS=['drct','bfree','resnetnd','dda']
def loc(s,t):return s if t in ['ext','repaired','cal'] else s.parent/'phase3'
def loadset(s,t):
    f=loc(s,t);rows=read(f/(t+'.csv'))
    dest=s/'data'/(t+'.npy')
    if dest.exists():z=np.load(dest).astype(float)
    else:
        z=describe(np.load(f/f'{t}-z.npy'))
        dest.parent.mkdir(exist_ok=True)
        np.save(dest,z.astype('f'))
    assert len(z)==len(rows)
    return rows,z
def evidence(s,t,d,rows):
    data=read(loc(s,t)/f'{t}-{d}.csv')
    n=len(rows);ops=OPS if len(data)==n*10 else ['native','unknown']
    assert len(data)==n*len(ops)
    assert all(a['id']==rows[i%n]['id'] and a['view']==ops[i//n] for i,a in enumerate(data))
    return np.array([float(a['p']) for a in data]).reshape(len(ops),n).T
def fit(s):
    rows,z=loadset(s,'real');train=[];val=[]
    for src in sorted(set(r['src'] for r in rows)):
        a=sorted([i for i,r in enumerate(rows) if r['src']==src],key=lambda i:sha(('cal4'+rows[i]['id']).encode()))
        train+=a[:200];val+=a[200:]
    m=dict(loc=z[train,0].mean(0),scale=z[train,0].std(0).clip(.00001))
    x=encode(z[train],m);v=encode(z[val],m)
    mus=x.mean(0);cov=LedoitWolf().fit((x-mus).reshape(-1,39))
    w=cov.precision_@mus.T
    m.update(shift=mus-mus[0],postw=w,postb=-.5*(mus*w.T).sum(1))
    a=(v@w+m['postb']).reshape(-1,10);y=np.tile(np.arange(10),len(v))
    def loss(k):return np.mean(logsumexp(k*a,axis=1)-k*a[np.arange(len(y)),y])
    m['temp']=minimize_scalar(loss,bounds=(.005,2),method='bounded').x
    maps=[];noise=[]
    for i in range(10):
        u=x[:,i]-mus[i];target=x[:,0]-mus[0]
        mat=np.eye(39)+np.linalg.solve(u.T@u+40*np.eye(39),u.T@(target-u))
        maps.append(np.vstack([mat,mus[0]-mus[i]@mat]))
        noise.append(((u@mat-target)**2).mean(0))
    m.update(maps=np.stack(maps),noise=np.stack(noise))
    a=v.reshape(-1,39);p=soft(a,m)
    avg,inv,safe,c,ent=restore(a,p,m)
    explicit=restore(a,np.eye(10)[y],m)[1]
    out=[];cf=[]
    for k,op in enumerate(OPS):
        mask=y==k;pred=p[mask].argmax(1)
        row=dict(view=op,hit=np.mean(pred==k),certainty=p[mask].max(1).mean(),trust=c[mask].mean())
        for name,rec in zip(['raw','shift','inverse','trusted','oracle_inverse'],[a,avg,inv,safe,explicit]):
            row[name]=np.sqrt(((rec[mask]-v[:,0])**2).mean())
        out.append(row)
        for j,key in enumerate([agg+'_'+key for agg in ['avg','median','sd'] for key in NAMES]):
            cf.append(dict(view=op,feature=key,offset=m['shift'][k,j],trust=c[mask,j].mean(),before=((a[mask,j]-v[:,0,j])**2).mean(),after=((inv[mask,j]-v[:,0,j])**2).mean()))
    dump(s/'results/recovery.csv',out);dump(s/'results/coordinates.csv',cf)
    np.savez(s/'results/maps.npz',**m)
    print(m['temp'],np.mean(p.argmax(1)==y),np.mean(p.max(1)),flush=True)
    return m
def filters(s,m):
    from PIL import ImageFilter
    n=160;arr=np.memmap(s/'cal-views.rgb',mode='r',dtype='uint8',shape=(10,n,STEP))
    rng=np.random.default_rng(914)
    filt=[]
    for k in range(10):
        H=np.eye(3)*1e6;g=np.zeros(3)
        if k not in [0,6]:
            for j in range(0,n,2):
                ids=rng.choice(512*512,4096,replace=False)
                b=arr[k,j];im=Image.frombytes('RGB',(512,512),b.tobytes())
                a=b.reshape(-1,3)[ids].astype('d')
                r=(arr[0,j].reshape(-1,3)[ids]-a).ravel()
                mat=np.stack([(a-np.asarray(im.filter(ImageFilter.GaussianBlur(rad))).reshape(-1,3)[ids]).ravel() for rad in [.65,1.25,2.4]],1)
                H+=mat.T@mat;g+=mat.T@r
        filt.append(np.linalg.solve(H,g))
    m['filters']=np.stack(filt);np.savez(s/'results/maps.npz',**m)
    print(m['filters'],flush=True)
if __name__=='__main__':
    s=Path(sys.argv[1]);m=fit(s)
    if len(sys.argv)<3:filters(s,m)
