from compare import *
from flex import evaluate,standard
from evidence import vectors
EX=['cap_real','cap_pair','anchor','oriented','anchor_rank','one_K','one_threshold','three_K','three_threshold','helper','full_avg','cap_old']
def altmetric(y,b,q,nlocal,nextra):
    n=len(y)
    fp=int(((y==0)&(q==1)).sum());fn=int(((y==1)&(q==0)).sum())
    fixed=int(((b!=y)&(q==y)).sum());broken=int(((b==y)&(q!=y)).sum())
    n0=sum(y==0);n1=sum(y==1)
    v=(b!=y).astype(float)-(q!=y).astype(float)
    return dict(n=n,real=n0,fake=n1,nlocal=nlocal,nextra=nextra,fixed=fixed,broken=broken,
                net=fixed-broken,fp=fp,fn=fn,acc=1-(fp+fn)/n,ba=1-.5*(fp/n0+fn/n1),
                gain_pp=50.*(v[y==0].mean()+v[y==1].mean()))
def alt_run(s,tag,ds):
    dest=s/'results'
    rows,y,loc,scores=parse(s,tag,ds)
    n=len(y)
    data=[];obs=[];mixt=[]
    params=json.loads((dest/'real-target.json').read_text())
    z=np.load(s/(tag+'-z.npy'))
    vec=vectors(z,[r['id'] for r in rows],params)['target']
    v,e=standard(vec,params)
    assert np.allclose(loc['real'].T,e)
    for j,op in enumerate(OPS):
        x={k:a[j] for k,a in loc.items()};p={k:a[j] for k,a in scores.items()}
        for d,score in p.items():
            base=(score>=.5).astype(int)
            pr,cost=evaluate(score,x,v[:,j],p,d)
            for k,q in pr.items():
                if k not in ['one_threshold','three_threshold','helper','full_avg']:assert q.sum()==base.sum()
                data.append(dict(tag=tag,view=op,det=d,method=k,**altmetric(y,base,q,*cost[k])))
            obs.extend(dict(id=r['id'],det=d,view=op,**{k:q[i] for k,q in pr.items()}) for i,r in enumerate(rows))
    for mode in ['balanced_mix','chain_mix']:
        inds=np.arange(n);which=np.random.default_rng(SEED).permutation(n)%10
        if mode=='chain_mix':which=np.array([0,2,2,2,3,4,5,6,9,9])[which]
        x={k:a[which,inds] for k,a in loc.items()};p={k:a[which,inds] for k,a in scores.items()}
        for d,score in p.items():
            base=(score>=.5).astype(int)
            for size in [32,128,n]:
                qs={};costs={}
                for j in range(0,n,size):
                    ids=inds[j:j+size]
                    pr,cost=evaluate(score[ids],{k:a[ids] for k,a in x.items()},v[ids,which[ids]],{k:a[ids] for k,a in p.items()},d)
                    for k,q in pr.items():
                        qs.setdefault(k,base.copy())[ids]=q
                        costs[k]=costs.get(k,np.zeros(2,int))+np.array(cost[k])
                for k,q in qs.items():
                    mixt.append(dict(tag=tag,scheme=mode,det=d,method=k,batchsize=size,**altmetric(y,base,q,*costs[k])))
    if len(ds)==4:
        for name,tab in [('flex-metrics',data),('flex-cases',obs),('flex-mixed',mixt)]:dump(dest/(tag+'-'+name+'.csv'),tab)
    for d in ds:
        print(tag,d,' '.join(k+'='+str(round(float(np.mean([r['gain_pp'] for r in data if r['det']==d and r['method']==k])),2)) for k in EX if k in pr))
    return data
if __name__=='__main__':
    for tag in sys.argv[2:]:
        alt_run(Path(sys.argv[1]),tag.split(':')[0],tag.split(':')[1].split(',') if ':' in tag else DETS)
