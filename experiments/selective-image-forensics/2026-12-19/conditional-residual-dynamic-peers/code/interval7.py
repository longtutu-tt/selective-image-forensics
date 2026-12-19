from compare7 import *
def ci(s):
    o=s/'results';a=pd.read_csv(o/'cases.csv.gz');pm=pd.read_csv(o/'perms.csv.gz')
    methods=a.columns.tolist()[a.columns.get_loc('base'):]
    evidence=pd.read_csv(o/'evidence.csv.gz')
    extras=[('conditional',z) for z in ['conditional_shuffle','r39','prior39','no_n','no_d','blank']]+[('dynamic',z) for z in ['strong','static','score_only','oldfixed','route_shuffle','random','best_after']]+[('mixed','mixed_strong'),('mixed','mixed_static'),('caldynamic','calstrong'),('caldynamic','platt'),('calstrong','platt'),('prior39','prior39_shuffle'),('r39','r39_shuffle')]
    rng=np.random.default_rng(20261219);rows=[];tests=[];rankci=[]
    for k in 'mn':
        t,x=load0(s,k);r,f=paired(t);n=len(t)
        w=rng.multinomial(len(r),np.ones(len(r))/len(r),size=5000)/len(r)
        def calc(sub,v,d):
            assert np.array_equal(sub.id.to_numpy().reshape(-1,n),np.broadcast_to(t.id.to_numpy(),(len(sub)//n,n)))
            c=acc(sub.y.to_numpy()[:,None],sub[methods].to_numpy()).reshape(-1,n,len(methods)).mean(0)
            paired0=.5*(c[r]+c[f]);m=c.mean(0);sample=w@paired0
            for u,ref in [(name,'base') for name in methods]+extras:
                i,j=methods.index(u),methods.index(ref)
                lo,hi=100*np.quantile(sample[:,i]-sample[:,j],[.025,.975])
                rows.append(dict(tag=k,view=v,det=d,method=u,ref=ref,acc=100*m[i],gain=100*(m[i]-m[j]),lo=lo,hi=hi))
        z=a[a.tag==k]
        for v,sub in list(z.groupby('view'))+[('all',z)]:
            calc(sub,v,'all')
            for d,ss in sub.groupby('det'):calc(ss,v,d)
            pp=pm[pm.tag==k]
            if v!='all':pp=pp[pp.view==v]
            for name,tt in pp.groupby('method'):
                null=tt.groupby('repeat').gain.mean().to_numpy()
                obs=100*((sub[name]==sub.y).mean()-(sub.base==sub.y).mean())
                tests.append(dict(tag=k,view=v,method=name,obs=obs,null=null.mean(),diff=obs-null.mean(),
                    p_one=(1+(null>=obs-1.e-9).sum())/(1+len(null))))
        for v,es in evidence[evidence.tag==k].groupby('view'):
            assert np.array_equal(t.id,es.id)
            vals={}
            for m in es.columns[4:]:
                z0=es[m].to_numpy();vals[m]=(z0[f]>z0[r])+.5*(z0[f]==z0[r])
            if k=='m':
                zz=loo39(s,k,t,x[:,V.index(v)]);wins=np.zeros(len(f))
                for g,val in zz.items():
                    mask=t.src.to_numpy()[f]==g
                    df=val[f[mask]]-val[r[mask]];wins[mask]=(df>0)+.5*(df==0)
                vals['leave39']=wins
            for m,ref in [(m,'zero') for m in vals]+[('conditional',u) for u in vals if u!='conditional']:
                u=vals[m]-vals.get(ref,0.);lo,hi=100*np.quantile(w@u,[.025,.975])
                rankci.append(dict(tag=k,view=v,method=m,ref=ref,rate=100*u.mean(),lo=lo,hi=hi))
    write(rows,o,'intervals');write(tests,o,'null');write(rankci,o,'rankci')
if __name__=='__main__':ci(Path(sys.argv[1]))
