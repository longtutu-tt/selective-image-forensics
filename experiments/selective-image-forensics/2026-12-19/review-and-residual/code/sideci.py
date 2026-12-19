from sidetrain import *
def main(s):
    out=s/'results';z=pd.read_csv(out/'side-cases.csv.gz');met=pd.read_csv(out/'side-metrics.csv')
    meth=met.method.unique().tolist()
    rng=np.random.default_rng(1195);rows=[];diff=[];chains=[];pairs=[('aligned',q) for q in ['res','q75','bias','raw','no_bias','concat','joint']]+[('joint','concat'),('no_bias','bias')]
    for tag in TEST:
        lab=pd.read_csv(s/f'data/{tag}.csv')
        key=lab.src.astype(str)+'_'+lab.y.astype(str);n=len(lab);wt=np.zeros((4000,n))
        for g in key.unique():
            ii=np.where(key==g)[0]
            wt[:,ii]=rng.multinomial(len(ii),np.full(len(ii),1/len(ii)),size=len(wt))/n
        a=z[z.tag==tag];vs=a.view.unique().tolist()
        pred=a[meth].to_numpy().reshape(4,len(vs),n,len(meth))
        y=lab.y.to_numpy()[None,None,:,None]
        assert np.array_equal(a.id,np.tile(lab.id,4*len(vs)))
        assert np.array_equal(a.y,np.tile(lab.y,4*len(vs)))
        right=(pred==y).astype(float)
        for j,d in enumerate(D+['all']):
            for k,v in enumerate(vs+['all']):
                h=right if d=='all' else right[j:j+1]
                if v!='all':h=h[:,k:k+1]
                c=h.mean((0,1))*100;correct=c.mean(0);reps=wt@c
                low,hi=np.percentile(reps-reps[:,:1],[2.5,97.5],axis=0)
                for i,m in enumerate(meth):
                    rows.append(dict(tag=tag,det=d,view=v,method=m,base=correct[0],accuracy=correct[i],gain=correct[i]-correct[0],lo=low[i],hi=hi[i]))
                for m,ref in pairs:
                    i,l=meth.index(m),meth.index(ref)
                    lo,up=np.percentile(reps[:,i]-reps[:,l],[2.5,97.5])
                    diff.append(dict(tag=tag,det=d,view=v,method=m,ref=ref,delta=correct[i]-correct[l],lo=lo,hi=up))
            if tag in ['i','h']:
                for k in range(2,len(vs)):
                    p=right if d=='all' else right[j:j+1]
                    change=(p[:,k]-p[:,1]).mean(0)*100
                    effect=change-change[:,:1]
                    lo,hi=np.percentile(wt@effect,[2.5,97.5],axis=0)
                    for i,m in enumerate(meth):
                        chains.append(dict(tag=tag,det=d,view=vs[k],method=m,base_change=change[:,0].mean(),method_change=change[:,i].mean(),
                           loss_avoided=effect[:,i].mean(),lo=lo[i],hi=hi[i]))
    for key,arr in [('side-summary',rows),('side-contrast',diff),('side-pair',chains)]:
        pd.DataFrame(arr).to_csv(out/f'{key}.csv',index=False)
    for t in met.itertuples():
        q=z[(z.tag==t.tag)&(z.det==t.det)&(z.view==t.view)]
        b=q.base==q.y;a=q[t.method]==q.y
        assert sum(b&~a)==t.harm and sum(~b&a)==t.fix and abs(a.mean()*100-t.acc)<1e-8
        assert sum(q[t.method]&(q.y==0))==t.fp and sum((q[t.method]==0)&(q.y==1))==t.fn
    print('sidecar checks',len(z),'aligned and total methods',len(met),'contrasts',len(diff))
if __name__=='__main__':main(Path(sys.argv[1]))
