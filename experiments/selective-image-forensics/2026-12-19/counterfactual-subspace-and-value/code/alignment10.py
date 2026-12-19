"""Secondary diagnostic. Gauge loss of matched reconstruction changes."""
from run10 import *
def analyze(s,o):
    t,X,_=load(s,'t')
    c=loadfile(s/'frozen/conditional.npz');par=loadfile(o/'subspace.npz')
    g=t[t.y==0].sort_values('pair').index
    rng=np.random.default_rng(10031)
    weights=rng.multinomial(290,np.ones(290)/290,5000)
    rows=[];direction=[]
    def item(tag,view,D):
        e=(D@par['eig'])**2
        a=e.sum((1,2));r=e[:,:,6:].sum((1,2));b=100*(weights@r)/(weights@a)
        lo,hi=np.quantile(b,[.025,.975])
        rows.append(dict(source=tag,view=view,total=a.mean(),retained=r.mean(),fraction=100*r.sum()/a.sum(),lo=lo,hi=hi))
        for j,h in enumerate(e.mean((0,1))):direction.append(dict(source=tag,view=view,direction=j+1,energy=h))
    real0=white(X[g,0],par,c)
    for j,v in enumerate(V):
        x=white(X[:,j],par,c);real=x[g]
        if j>0:item('processing',v,real-real0)
        for name in sorted(set(t.src)-{'real'}):
            fake=t[t.src==name].sort_values('pair').index
            assert np.array_equal(t.pair.iloc[fake],t.pair.iloc[g])
            item(name,v,x[fake]-real)
    pd.DataFrame(rows).to_csv(o/'alignment.csv',index=False)
    pd.DataFrame(direction).to_csv(o/'directions.csv',index=False)
if __name__=='__main__':analyze(Path(sys.argv[1]),Path(sys.argv[1])/'results')
