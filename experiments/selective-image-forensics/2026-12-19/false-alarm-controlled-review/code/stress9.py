"""Secondary controls. Same routing indices, same realized test FPR (diagnostic)
and view-blind upper-envelope thresholds (deployable given calibration)."""
from evaluate9 import *
from scipy.stats import binom
def tier(z,target):
    k=int(np.floor(target*len(z)))
    return np.sort(z)[len(z)-k-1]
def common(o):
    c=pd.read_csv(o/'cases.csv.gz')
    rows=[];stats=[]
    weights=np.random.default_rng(910395).multinomial(400,np.ones(400)/400,5000)/400
    for (v,d,f),g in c.groupby(['view','det','family']):
        first=g[g.method=='base'].reset_index(drop=True)
        take=np.argsort(abs(first.u.to_numpy()),kind='stable')[:80]
        ask=np.zeros(len(first),bool);ask[take]=True
        y=first.y.to_numpy()
        for m,t in g.groupby('method'):
            assert np.array_equal(t.id,first.id)
            # Counterfactual only. Same 80 indices selected without labels for both branches.
            z=np.where(ask,t.score,t.u);th=tier(z[y==0],.05);p=z>th
            rows.append(pd.DataFrame(dict(view=v,method=m,det=d,family=f,pair=t.pair.to_numpy(),y=y,pred=p.astype(int))))
    z=pd.concat(rows,ignore_index=True)
    for (v,y),g in z.groupby(['view','y']):
        a=g.pivot_table(index='pair',columns='method',values='pred')
        for name,ref in [(md,'base') for md in ALL]+[(md,'strong') for md in ['switch','dynamic','overlap','random']]:
            diff=100*(a[name]-a[ref]).to_numpy()
            lo,hi=np.quantile(weights@diff,[.025,.975])
            stats.append(dict(view=v,metric='fpr' if y==0 else 'tpr',method=name,ref=ref,value=100*a[name].mean(),delta=diff.mean(),lo=lo,hi=hi))
    pd.DataFrame(stats).to_csv(o/'common.csv',index=False)
def stress(s,o):
    common(o)
    cfg=params(o,'recode');f=s/'frozen'
    t,x,p=load(s,'r');beta=cfg['beta'];a=par(f)
    full=[scores(cfg,x[:,v],p[:,v],f,raw(x[:,v],a,beta),v,'r',0) for v in range(3)]
    records=[];design=[];add={}
    # Independent of scores; one calibration view per scene for the mixture.
    rng=np.random.default_rng(91096);assign=rng.integers(0,3,500)
    for md in ['base','contrast','strong','switch','overlap','plattmix']:
        for h,d in enumerate(D):
            cal=np.stack([item[d][md][1][300:800] for item in full])
            thresholds=[cut(z,.05) for z in cal]
            # One-sided binomial tolerance for a single continuous score.
            pos=int(binom.ppf(1-.05/3,500,.95))+1
            safe=max(np.sort(z)[pos-1] for z in cal)
            policies=dict(jpeg=thresholds[1],mixed=cut(cal[assign,np.arange(500)],.05),envelope=max(thresholds),tolerance=safe)
            for name,q in policies.items():
                key='cut_5_'+md+'_'+name
                if key not in add:add[key]=np.zeros(4)
                add[key][h]=q
                design.append(dict(method=md,det=d,rule=name,threshold=q,statistic=pos if name=='tolerance' else 476))
                for v,view in enumerate(V):
                    pack=full[v][d]
                    for family,ix in groups(t,'r'):
                        b,ask,nb,z,u,ch=methodscore(pack,md,ix,h,q)
                        fp,tp,calls=index(t.y.to_numpy()[ix],b,ask)
                        records.append(dict(method=md,det=d,rule=name,view=view,family=family,fpr=fp,tpr=tp,calls=calls))
    np.savez_compressed(o/'blind.npz',**add)
    pd.DataFrame(design).to_csv(o/'blind-thresholds.csv',index=False)
    pd.DataFrame(records).to_csv(o/'blind.csv',index=False)
if __name__=='__main__':
    s=Path(sys.argv[1]);stress(s,s/'results')
