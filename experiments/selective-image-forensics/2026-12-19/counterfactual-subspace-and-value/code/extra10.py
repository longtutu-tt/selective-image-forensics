"""Sensitivity to random directions and to routing a batch containing rare fakes."""
from run10 import *
def randomspace(s,o):
    par=loadfile(o/'subspace.npz');c=loadfile(s/'frozen/conditional.npz')
    def gram(X,Y):
        change=(white(Y,par,c)-white(X,par,c)).reshape(-1,12)
        m=change.T@change
        return m/np.trace(m)
    t=pd.read_csv(s/'bank/t.csv');x=np.load(s/'bank/t.npy')[t[t.y==0].sort_values('pair').index]
    g=dict(recode=gram(x[:,0],x[:,1]),webp=gram(x[:,0],x[:,2]))
    q=pd.read_csv(s/'bank/q.csv');x=np.load(s/'bank/q.npy')[q[q.y==0].sort_values('pair').index]
    sham=np.load(s/'bank/sham.npy')
    for h,name in enumerate(['bicubic','bilinear','lanczos']):g[name]=gram(x[:,0],sham[:,h,0])
    rng=np.random.default_rng(100916)
    rows=[]
    for j in range(1001):
        U=projection('remove6',par) if j==0 else np.linalg.qr(rng.normal(size=(12,6)))[0]
        rows.append(dict(projection='trained' if j==0 else 'random',rep=j,**{k:100*np.trace(U.T@m@U) for k,m in g.items()}))
    pd.DataFrame(rows).to_csv(o/'random-space.csv',index=False)
def cross(s,o):
    c=pd.read_csv(o/'cases.csv.gz');c=c[c.view=='recode']
    pri=pd.read_csv(o/'selection.csv.gz');pri=pri[pri.view=='recode']
    cfg=loadfile(o/'recode.npz')
    # Preserve all real images and sample 3 or 32 fakes. Re-run the complete top-k.
    records=[]
    for (family,d),block in c.groupby(['family','det']):
        h=D.index(d);a=block[block.method=='base']
        b=block[block.method=='full'];assert np.array_equal(a.id,b.id)
        u=a.score.to_numpy();z=b.score.to_numpy()
        y=a.y.to_numpy()
        f=np.flatnonzero(y==1)
        g=pri[(pri.family==family)&(pri.det==d)]
        for amount in [3,32]:
            take=f[np.random.default_rng(10333+amount).random((200,len(f))).argsort(1)[:,:amount]]
            n=290+amount
            enabled=np.zeros((len(take),len(y)),bool);enabled[:,y==0]=True
            enabled[np.arange(len(take))[:,None],take]=True
            for md in ['base','value','near','score','full']:
                if md not in ['base','full']:
                    p=g[g.method==md];assert np.array_equal(p.pair,a.pair) and np.array_equal(p.y,a.y)
                    order=np.argsort(-p.priority.to_numpy(),kind='stable')
                    mask=np.zeros_like(enabled);mask[:,order]=enabled[:,order]&(enabled[:,order].cumsum(1)<=n//10)
                else:mask=enabled if md=='full' else np.zeros_like(enabled)
                q=np.where(mask,z,u)
                for kind in ['cut','safe']:
                    key=f'{kind}_{md}_'+('100' if md=='full' else '10')
                    positive=(q>cfg[key][h])&enabled
                    records.append(dict(family=family,det=d,method=md,rule=kind,fakes=amount,real=290,
                        fpr=100*positive[:,y==0].mean(),tpr=100*positive[:,y==1].sum(1).mean()/amount,rep=200))
    pd.DataFrame(records).to_csv(o/'prevalence.csv',index=False)
if __name__=='__main__':
    s=Path(sys.argv[1]);randomspace(s,s/'results');cross(s,s/'results')
