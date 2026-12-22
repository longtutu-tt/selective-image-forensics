from evaluate import *
def ci_table(s):
    o=s/'results';df=pd.read_csv(o/'cases.csv.gz');pm=pd.read_csv(o/'permutations.csv.gz')
    summary=[];per=[];rng=np.random.default_rng(5346)
    methods=df.columns.tolist()[df.columns.get_loc('base'):]
    contrasts=[('main','shuffled'),('main','multi'),('main','raw'),('main','plain'),('chosen','strong'),('chosen','fixed'),('chosen','random')]
    for tag,z in df.groupby('tag'):
        n=z.id.nunique();W=rng.multinomial(n,np.ones(n)/n,size=5000)/n
        def calc(t,view,d):
            assert np.all(t.id.to_numpy().reshape(-1,n)==t.id.to_numpy()[:n])
            yy=t.y.to_numpy()[:,None];A=accuracy(yy,t[methods].to_numpy()).reshape(-1,n,len(methods)).mean(0)
            samples=W@A;mn=A.mean(0);lower,upper=np.quantile(100*(samples-samples[:,:1]),[.025,.975],axis=0)
            for i,m in enumerate(methods):
                summary.append(dict(tag=tag,view=view,det=d,method=m,ref='base',acc=100*mn[i],gain=100*(mn[i]-mn[0]),lo=lower[i],hi=upper[i]))
            for m,r in contrasts:
                i,j=methods.index(m),methods.index(r);lo,hi=np.quantile(100*(samples[:,i]-samples[:,j]),[.025,.975])
                summary.append(dict(tag=tag,view=view,det=d,method=m,ref=r,acc=100*mn[i],gain=100*(mn[i]-mn[j]),lo=lo,hi=hi))
        for v,t in list(z.groupby('view'))+[('all',z)]:
            calc(t,v,'all')
            for d,g in t.groupby('det'):calc(g,v,d)
            delta=100*((t.main==t.y).mean()-(t.base==t.y).mean())
            h=pm[pm.tag==tag];h=h if v=='all' else h[h.view==v]
            pv=h.groupby('repeat').gain.mean().to_numpy()
            per.append(dict(tag=tag,view=v,gain=delta,null=pv.mean(),excess=delta-pv.mean(),
                p1=(1+sum(pv>=delta-1e-9))/(1+len(pv)),null_lo=np.quantile(pv,.025),null_hi=np.quantile(pv,.975)))
    pd.DataFrame(summary).to_csv(o/'intervals.csv',index=False);pd.DataFrame(per).to_csv(o/'null.csv',index=False)
if __name__=='__main__':ci_table(Path(sys.argv[1]))
