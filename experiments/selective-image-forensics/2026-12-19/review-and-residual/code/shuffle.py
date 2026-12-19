"""After-the-fact mechanism diagnostic. Labels only enter evaluation."""
from sidetrain import *
def main(s):
    r=s/'results';data=pd.read_csv(r/'side-cases.csv.gz');ev=pd.read_csv(r/'side-evidence.csv.gz')
    gate=dict(np.load(r/'all-side.npz'))
    rng=np.random.default_rng(1319);rows=[];pooled=[];votes=[]
    for t in TEST:
        lab=pd.read_csv(s/'data'/f'{t}.csv')
        n=len(lab);wt=np.zeros((4000,n));key=lab.src.astype(str)+'_'+lab.y.astype(str)
        for k in key.unique():
            ix=np.flatnonzero(key.to_numpy()==k)
            wt[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=len(wt))/n
        z=data[data.tag==t]
        for name in ['aligned','transfer','cross','res']:
            source='aligned' if name=='transfer' else name
            param=gate[source+('_out' if name=='transfer' else '_gates')]
            g=[]
            for v in z.view.unique():
                target=ev[(ev.tag==t)&(ev.view==v)];q=target[source].to_numpy()
                for i,d in enumerate(D):
                    a=z[(z.view==v)&(z.det==d)]
                    assert np.array_equal(a.id,target.id) and np.array_equal(a.id,lab.id)
                    y=a.y.to_numpy();p=a['first'].to_numpy()
                    ii=np.flatnonzero(a.selected);b=p>=.5;actual=a[name].to_numpy()
                    assert np.array_equal(actual[ii],fuse(p[ii],q[ii],param[i])>=0)
                    shuf=(b==y).astype(float);zero=shuf.copy()
                    moved=fuse(p[ii,None],q[None,ii],param[i])>=0
                    shuf[ii]=(moved==y[ii,None]).mean(1)
                    zero[ii]=((fuse(p[ii],np.zeros(len(ii)),param[i])>=0)==y[ii])
                    arr=np.stack([b==y,actual==y,shuf,zero],1).astype(float)*100
                    g.append((v,d,arr))
                    votes.append(dict(tag=t,view=v,det=d,method=name,n=len(ii),possible=len(ii)**2,flips=sum(b!=actual),
                                  same_decision_rate=(moved==actual[ii,None]).mean()))
            for view in ['all']+list(z.view.unique()):
                for d in ['all']+D:
                    arr=np.mean([a for v,j,a in g if (view=='all' or view==v) and (d=='all' or d==j)],axis=0)
                    b,p,h,u=arr.mean(0);gap=arr[:,1]-arr[:,2];lo,hi=np.percentile(wt@gap,[2.5,97.5])
                    rows.append(dict(tag=t,view=view,det=d,method=name,observed=p-b,shuffled=h-b,zero_residual=u-b,
                        paired_minus_shuffled=p-h,low=lo,high=hi))
    pd.DataFrame(rows).to_csv(r/'side-shuffle.csv',index=False)
    pd.DataFrame(votes).to_csv(r/'side-votes.csv',index=False)
if __name__=='__main__':main(Path(sys.argv[1]))
