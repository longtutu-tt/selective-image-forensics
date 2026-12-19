"""Post hoc controls, reported separately. No fitting on L, J or K as targets."""
from evaluate import *
from mixture import merge,regress
from scipy.optimize import minimize
from scipy.special import expit
def direction(X,Z,src,ids):
    x=X[ids];lab=src[ids];scale=x.std(0).clip(1e-5);x=x/scale
    a=x[lab=='Real'].mean(0);g=sorted(set(lab)-{'Real'})
    b=np.stack([x[lab==v].mean(0) for v in g])
    beta=np.linalg.solve(np.cov(x.T,ddof=0)+.3*np.eye(x.shape[1]),(b-a).T)
    return merge((Z/scale)@beta-.5*((a+b)*beta.T).sum(1))
def sensitivity(s):
    o=s/'results';a=s/'bank'
    lab=pd.read_csv(a/'l.csv');n=len(lab);y=lab.y.to_numpy()
    r,f=[lab[lab.y==i].sort_values('pair').index.to_numpy() for i in (0,1)]
    j=pd.read_csv(a/'j.csv');src=j.src.to_numpy();gens=sorted(set(src)-{'Real'})
    raw=np.load(a/'j.npy')[:,2];test=np.load(a/'l.npy')
    cs=pd.read_csv(o/'l-cases.csv.gz');P=cs.p.to_numpy().reshape(4,n);I=[shortlist(p) for p in P];b=P>=.5
    def compare(z):
        q=b.copy()
        for h,ii in enumerate(I):q[h,ii]=rerank(P[h,ii],z[ii])
        return dict(wins=(z[f]>z[r]).sum()+.5*(z[f]==z[r]).sum(),auc=auc(y,z),gain=100*((q==y).mean()-(b==y).mean()))
    rng=np.random.default_rng(6192);subsets=[]
    for shot in [1,2,4,8,16,32,50]:
        for tr in range(20 if shot<50 else 1):
            ids=np.concatenate([rng.choice(np.where(src==v)[0],shot if v!='Real' else shot*8,replace=False) for v in gens+['Real']])
            subsets.append((shot,tr,ids))
    mu,sd,m=regress(a)
    x=((raw-mu)/sd).clip(-5,5);xt=((test-mu)/sd).clip(-5,5)
    rows=[]
    for key,mat in [('mix',m),('raw',np.eye(249)[:,:39]),('plain',np.eye(249)[:,39:])]:
        X=x@mat;Z=xt@mat
        for shot,tr,ids in subsets:
            xx=direction(X,Z,src,ids)
            rows.append(dict(method=key,n=16*shot,trial=tr,**compare(xx)))
        if key=='mix':
            assert np.allclose(xx,pd.read_csv(o/'l-scores.csv.gz')['mix'])
    pd.DataFrame(rows).to_csv(o/'few.csv',index=False)
    # Strict head refit. All scaling and nuisance subtraction here use old genuine images ONLY.
    rx=np.vstack([np.load(a/f'{k}.npy')[pd.read_csv(a/f'{k}.csv').y==0] for k in dev])
    center=rx.mean((0,1));scale=rx.std((0,1)).clip(1e-5)
    def scale_x(q):return ((q-center)/scale).clip(-5,5)
    rx=scale_x(rx);dd=(rx-rx.mean(1,keepdims=True)).reshape(-1,249)
    u=dd[:,:39];op=np.linalg.solve(u.T@u+.1*len(dd)*np.eye(39),u.T@dd[:,39:])
    mat=np.eye(249);mat[:39,39:]=-op;detail=[]
    for key,w in [('mix',mat[:,39:]),('raw',mat[:,:39]),('plain',np.eye(249)[:,39:])]:
        X=scale_x(raw)@w;Z=scale_x(test)@w
        for g in gens:
            mask=lab.src.to_numpy()[f]==g
            for name,keep in [('all',src!='-'),('out',src!=g)]:
                z=direction(X,Z,src,keep)
                gap=z[f][mask]-z[r][mask]
                detail.append(dict(method=key,condition=name,gen=g,n=len(gap),wins=(gap>0).sum()+.5*(gap==0).sum()))
    pd.DataFrame(detail).to_csv(o/'heldout.csv',index=False)
    # Compare frozen 39-D and residual readouts for the L cohort.
    w=rng.multinomial(len(r),np.ones(len(r))/len(r),size=5000)/len(r)
    contrasts=[]
    def comparison(m1,m2,values,scope):
        diff=values[m1]-values[m2];v=.5*(diff[r]+diff[f]);lo,hi=100*np.quantile(w@v,[.025,.975])
        contrasts.append(dict(scope=scope,method=m1,ref=m2,gain=100*v.mean(),lo=lo,hi=hi))
    values={m:(cs[m].to_numpy().reshape(4,n)==y).mean(0) for m in ['mix','raw_mix','unadjusted','pooled','multi_mix','phase_mix','mix_single','main','chosen','fixed','base']}
    for m in ['raw_mix','unadjusted','pooled','multi_mix','phase_mix','mix_single','main']:comparison('mix',m,values,'L')
    pd.DataFrame(contrasts).to_csv(o/'l-extra-contrasts.csv',index=False)
def platt(s):
    a=s/'bank';o=s/'results';cal=pd.read_csv(a/'calibration.csv').iloc[:256]
    lab=cal.y.to_numpy();params={};tab=[]
    for d in D:
        l=logit(cal[d].to_numpy())
        def loss(x):
            h=x[0]*l+x[1]
            return np.mean(np.logaddexp(h,0)-lab*h)+.001*x@x
        res=minimize(loss,[1.,0.],bounds=[(.01,None),(None,None)],method='L-BFGS-B')
        assert res.success;params[d]=res.x
    pd.DataFrame([dict(det=d,slope=u,intercept=v,threshold=expit(-v/u)) for d,(u,v) in params.items()]).to_csv(o/'platt.csv',index=False)
    def trans(d,p):return params[d][0]*logit(p)+params[d][1]
    maps=json.loads((o/'pairs.json').read_text())['256']
    rng=np.random.default_rng(6881);intervals=[]
    for tag in 'jkl':
        df=pd.read_csv(o/('l-cases.csv.gz' if tag=='l' else 'cases.csv.gz'))
        if tag=='l':df['view']='recode'
        else:df=df[df.tag==tag]
        for view,group in df.groupby('view'):
            by={d:group[group.det==d].reset_index(drop=True) for d in D}
            y=by[D[0]].y.to_numpy();n=len(y);out=[]
            for d,t in by.items():
                p=t.p.to_numpy();q=by[maps[d]].p.to_numpy()
                assert np.array_equal(t.id,by[maps[d]].id)
                l=trans(d,p);h=trans(maps[d],q);base=p>=.5
                rev=l>=0;sel=np.argsort(abs(l),kind='stable')[:n//10]
                chosen=rev.copy();chosen[sel]=l[sel]+.5*h[sel].clip(-6,6)>=0
                out.append((chosen==y).astype(float)-(rev==y))
                for m,yy in [('base',base),('cal',rev),('cal_peer',chosen),('chosen',t.chosen.to_numpy())]:
                    tab.append(dict(tag=tag,view=view,det=d,method=m,auc=auc(y,p),**stats(y,base,yy)))
            v=np.mean(out,axis=0)
            if tag=='l':v=pd.Series(v).groupby(by[D[0]].pair).mean().to_numpy()
            w=rng.multinomial(len(v),np.ones(len(v))/len(v),5000)/len(v)
            lo,hi=100*np.quantile(w@v,[.025,.975]);intervals.append(dict(tag=tag,view=view,gain=100*v.mean(),lo=lo,hi=hi))
    pd.DataFrame(tab).to_csv(o/'calibrated.csv',index=False);pd.DataFrame(intervals).to_csv(o/'calibrated-ci.csv',index=False)
if __name__=='__main__':
    s=Path(sys.argv[1]);sensitivity(s);platt(s)
