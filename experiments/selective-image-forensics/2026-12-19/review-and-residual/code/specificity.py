from sidetrain import *
def main(s):
    r=s/'results';ev=pd.read_csv(r/'side-evidence.csv.gz');dd=pd.read_csv(r/'side-cases.csv.gz')
    rng=np.random.default_rng(55198);out=[];extra=[];wt=np.empty(0)
    model=dict(np.load(r/'residual.npz'))
    for t in TEST:
        sub=dd[dd.tag==t];lab=pd.read_csv(s/'data'/f'{t}.csv')
        n=len(lab);wt=np.zeros((4000,n))
        key=lab.src.astype(str)+'_'+lab.y.astype(str)
        for k in key.unique():
            ii=np.flatnonzero(key.to_numpy()==k)
            wt[:,ii]=rng.multinomial(len(ii),np.full(len(ii),1/len(ii)),size=len(wt))/n
        for v in sub.view.unique():
            z=ev[(ev.tag==t)&(ev.view==v)]
            assert np.array_equal(lab.id,z.id)
            aux=z.aligned.to_numpy()
            for j,d in enumerate(D):
                a=sub[(sub.det==d)&(sub.view==v)]
                p=a['first'].to_numpy()
                y=a.y.to_numpy()
                ii=np.flatnonzero(a.selected)
                u=aux[ii]
                g=model['gates'][j]
                pc=p[ii]
                for name,b in [('constant',np.full(len(ii),u.mean())),('centered',u-u.mean()),('centered_nobias',u-u.mean())]:
                    gate=g.copy()
                    if name=='centered_nobias':gate[0]=0.
                    pred=p>=.5
                    pred[ii]=fuse(pc,b,gate)>=0
                    actual=a.aligned.to_numpy()
                    extra.append(dict(tag=t,det=d,view=v,method=name,delta=100*((pred==y).mean()-((p>=.5)==y).mean()),
                            changes=(actual!=pred).sum(),fix=((pred==y)&(a.base.to_numpy()!=y)).sum(),harm=((pred!=y)&(a.base.to_numpy()==y)).sum()))
            if v not in ['recode','webp']:continue
            base=ev[(ev.tag==t)&(ev.view=='unknown')]
            assert np.array_equal(z.id,base.id)
            changes=[]
            for name in ['res','aligned']:
                x=base[name].to_numpy();q=z[name].to_numpy()
                changes.append(np.signbit(x)!=np.signbit(q))
            change=100*(changes[0].astype(float)-changes[1].astype(float))
            low,hi=np.percentile(wt@change,[2.5,97.5])
            out.append(dict(tag=t,view=v,n=n,reduced_flips=change.mean(),lo=low,hi=hi))
    pd.DataFrame(out).to_csv(r/'sign.csv',index=False)
    pd.DataFrame(extra).to_csv(r/'center.csv',index=False)
    print(pd.DataFrame(out).round(3))
    print(pd.DataFrame(extra).query("tag in ['h','i']").groupby(['tag','view','method']).delta.mean().unstack().round(3))
if __name__=='__main__':main(Path(sys.argv[1]))
