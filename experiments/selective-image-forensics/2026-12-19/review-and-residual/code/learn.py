import sys
import pandas as pd
from utility import *
TAGS=['fresh','bench','small','known','stream','ext','reserve','h']
def batches(s,subset):
    for src,ls in [('older',TAGS[:-1]),('new',['h'])]:
        if not set(ls)&set(subset):continue
        a=pd.read_csv(s/'data'/(src+'.csv.gz'))
        for t in ls:
            if t not in subset:continue
            tab=a[a.tag==t];lab=pd.read_csv(s/'data'/f'{t}.csv')
            z=np.load(s/'data'/f'{t}.npy').astype(float)
            ops=tab.view.unique()
            assert z.shape==(len(lab),len(ops),39)
            for j,v in enumerate(ops):
                c=tab[tab.view==v]
                data={d:c[c.det==d].reset_index(drop=True) for d in DETS}
                for d,r in data.items():
                    assert np.array_equal(r.id,lab.id) and np.array_equal(r.y,lab.y)
                    p=r['first'].to_numpy();ii=np.flatnonzero(r.side.notna())
                    assert np.array_equal(r.base,p>=.5)
                    assert len(ii)==len(p)//10 and np.isfinite(r.loc[ii,'score_flip']).all()
                    assert np.allclose(np.sort(abs(logit(p[ii]))),np.sort(abs(logit(p)))[:len(ii)],atol=1e-8)
                    yield t,v,d,r,ii,z[:,j],data
def actions(p,r,ii,local):
    x=logit(p[ii])
    ff=(x+logit(r.score_flip.to_numpy()[ii]))>=0
    iv=(x+logit(r.score_inverse.to_numpy()[ii]))>=0
    iv=np.where(r.side.to_numpy()[ii]<512,iv,x>=0)
    return np.c_[x>=0,ff,iv,local]
def ridge(x,y):
    mean=x.mean(0);sd=x.std(0).clip(.10)
    u=(x-mean)/sd
    mat=np.linalg.solve(u.T@u+.25*len(y)*np.eye(x.shape[1]),u.T@(y-y.mean(0)))/sd[:,None]
    return np.vstack([mat,y.mean(0)-mean@mat])
def fit(s):
    m=dict(np.load(s/'data/prior.npz'))
    x={d:[] for d in DETS};y={d:[] for d in DETS};ids=set()
    for t,v,d,r,ii,z,_ in batches(s,TAGS[:4]):
        p=r['first'].to_numpy();ids.update(r.id[ii]);truth=r.y.to_numpy()[ii]
        vec,local=design(p[ii],z[ii],r.side.to_numpy()[ii],r.fit.to_numpy()[ii],m)
        pred=actions(p,r,ii,local)
        gain=(pred==truth[:,None]).astype(float)
        x[d].append(vec);y[d].append(gain[:,1:]-gain[:,:1])
    params={};summ=[]
    for d in DETS:
        for name in ['margin','compact','rich']:
            xx=np.vstack([q[name] for q in x[d]]);yy=np.vstack(y[d])
            w=ridge(xx,yy)
            params[d+'_'+name]=w
            if name=='rich':
                for j,k in enumerate(KEYS[1:]):
                    summ.append(dict(d=d,method=k,n=len(yy),fix=(yy[:,j]>0).sum(),harm=(yy[:,j]<0).sum()))
                cross=[i for i in DETS if i!=d]
                params[d+'_out']=ridge(np.vstack([q[name] for h in cross for q in x[h]]),np.vstack([v for h in cross for v in y[h]]))
        print(d,len(yy),w.shape)
    print('distinct selected IDs across four:',len(ids))
    (s/'results').mkdir(exist_ok=True)
    pd.DataFrame(summ).to_csv(s/'results/training.csv',index=False)
    np.savez_compressed(s/'results/gates.npz',**params)
    return params
if __name__=='__main__':fit(Path(sys.argv[1]))
