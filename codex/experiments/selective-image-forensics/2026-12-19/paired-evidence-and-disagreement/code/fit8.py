from train7 import load0,learn
from signal8 import *
import switch8 as sw,shutil,pandas as pd,sys,json
from peer import D
def prepare(old,out):
    o=old/'results';out.mkdir(parents=True,exist_ok=True)
    for n in ['conditional.npz','texture.npz','a-models.npz','public256.csv','mixed256.csv','real-only.csv','route.npz','mixed.npz','map.json']:
        shutil.copyfile(o/n,out/n)
    shutil.copyfile(old/'bank/prior39.npz',out/'prior39.npz')
    t=pd.read_csv(o/'real-only.csv')
    sets={'fit':[],'cal':[]}
    for k in 'hijk':
        a,x=load0(old,k)
        for role in sets:
            ids=t[(t.tag==k)&(t.role==role)].id
            ix=a.set_index('id').index.get_indexer(ids)
            assert min(ix)>=0 and not a.y.iloc[ix].any()
            sets[role].append(x[ix])
    for k,n in [('fit',750),('cal',250)]:
        x=np.concatenate(sets[k]);assert len(x)==n
        np.save(out/f'{k}.npy',x.reshape(-1,16,25))
def fitall(f,out):
    out.mkdir(parents=True,exist_ok=True)
    cond,tex=[readpar(f/name) for name in ['conditional.npz','texture.npz']]
    train,cal=[np.load(f/(k+'.npy')) for k in ['fit','cal']]
    np.savez_compressed(out/'projection.npz',**project(train,cal,cond,tex))
    rows=[]
    for name,source,prior in [('switch','public256','route'),('mixed-switch','mixed256','mixed')]:
        t=pd.read_csv(f/(source+'.csv'));assert len(t)==256 and t.id.is_unique
        P=t[D].to_numpy();y=t.y.to_numpy();X=t[['x'+str(j) for j in range(39)]].to_numpy()
        base=sw.choose(P,y)[1];store={}
        for d in D:
            par=sw.fit(P,y,X,d,base[d])
            old=sw.get(f/(prior+'.npz'),d)
            from route import fit_one
            for field,v in fit_one(P,y,X,d).items():assert np.allclose(v,old[field],atol=1e-6)
            for j,(n,u,w) in zip(par['names'],par['counts']):
                rows.append(dict(fit=source,det=d,default=base[d],challenger=j,n=n,disagree=u,win=w))
            store.update({d+'_'+k:v for k,v in par.items()})
        np.savez_compressed(out/(name+'.npz'),**store)
    pd.DataFrame(rows).to_csv(out/'fit-counts.csv',index=False)
if __name__=='__main__':
    s=Path(sys.argv[1]);f=s/'frozen'
    if len(sys.argv)>2:prepare(Path(sys.argv[2]),f)
    fitall(f,s/'results')
