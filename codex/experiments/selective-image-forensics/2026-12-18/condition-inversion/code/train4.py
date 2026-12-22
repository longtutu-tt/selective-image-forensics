from fit4 import *
from review import *
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression,Ridge
def train(x,y,C=.1,ridge=False):
    a=x.mean(0);s=x.std(0).clip(.12)
    model=Ridge(alpha=500) if ridge else LogisticRegression(C=C,class_weight='balanced',max_iter=500,tol=1e-8)
    model.fit((x-a)/s,y);w=model.coef_.ravel()/s
    return np.r_[w,float(np.ravel(model.intercept_)[0])-a@w]
def data4(s,t):
    rows,z=loadset(s,t)
    probe=s/'data'/(t+'-probe.npy')
    if not probe.exists():
        a=np.load(loc(s,t)/f'{t}-z.npy')[...,[0,22,33,55],:]
        np.save(probe,np.concatenate([a.mean(-2),a.std(-2)],-1))
    return rows,z,np.load(probe).astype(float)
def fitheads(q,y,ids):
    ii=ids[:,None]*10+np.arange(10)
    return dict(head_native=train(q['x'][ids*10],y[ids*10],.1),
        head_aug=train(q['x'][ii.ravel()],y[ii.ravel()],.01),
        head_postonly=train(q['postonly'][ii.ravel()],y[ii.ravel()],.01),
        head_invonly=train(q['invonly'][ii.ravel()],y[ii.ravel()],.01),
        head_joint=train(q['joint'][ii.ravel()],y[ii.ravel()],.01))
def main(s):
    m=readmodel(s/'results/maps.npz')
    rows,z,probe=data4(s,'dev')
    cal=read(s/'cal.csv');assert len(cal)==160
    m['bias']=np.stack([logit(evidence(s,'cal',d,cal)) for d in MODELS])
    m['bias']=(m['bias']-m['bias'][:,:,:1]).mean(1)
    q=inputs(z.reshape(-1,39),m)
    y=np.repeat([int(r['y']) for r in rows],10)
    folds=np.empty(len(y),int);h=np.empty((len(y),8))
    for k,(ii,jj) in enumerate(StratifiedKFold(n_splits=5,shuffle=True,random_state=414).split(z,y[::10])):
        idx=(jj[:,None]*10+np.arange(10)).ravel()
        folds[idx]=k;h[idx]=local({k:v[idx] for k,v in q.items()},fitheads(q,y,ii))
    m.update(fitheads(q,y,np.arange(len(rows))))
    ell=np.stack([logit(evidence(s,'dev',d,rows)).ravel() for d in MODELS])
    pr=probe.reshape(-1,26)
    for kind in ['scalar','plain','postonly','invonly','joint']:
        gx=np.stack([gateinp(kind,a,h,q,q['pr']@m['bias'][i]) for i,a in enumerate(ell)])
        params=[];scouts=[];oofs=[]
        for i in range(4):
            pick=np.arange(4)!=i
            x=gx[pick].reshape(3*len(y),-1);truth=np.tile(y,3)
            params.append(train(x,truth,.005))
            if kind=='joint':
                f=np.tile(folds,3);p=np.zeros(len(f))
                for k in range(5):
                    p[f==k]=linear(x[f==k],train(x[f!=k],truth[f!=k],.005))
                cur=ell[pick].ravel()
                gains=((p>=0)==truth).astype(float)-((cur>=0)==truth)
                scout=scoutinp(cur,np.tile(pr,(3,1)))
                scouts.append(train(scout,gains,ridge=True))
                oofs.append(gains.mean())
        m['gate_'+kind]=np.stack(params)
    m['scout']=np.stack(scouts)
    print('development only:',oofs,'params',sum(np.size(v) for v in m.values()))
    np.savez_compressed(s/'results/compact.npz',**m)
    np.savez_compressed(s/'results/oof.npz',folds=folds,h=h,ell=ell,y=y)
if __name__=='__main__':main(Path(sys.argv[1]))
