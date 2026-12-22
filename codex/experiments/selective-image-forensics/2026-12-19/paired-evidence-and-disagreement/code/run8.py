from train7 import load,V
from signal8 import *
from peer import D,logit,fuse
from fit8 import fitall
import numpy as np,pandas as pd,sys,route,switch8 as sw
def aligned(t):
    r,f=[t[t.y==i].sort_values('pair').index.to_numpy() for i in [0,1]]
    assert np.array_equal(t.pair.iloc[r],np.arange(240)) and np.array_equal(t.pair.iloc[f],np.arange(240))
    return r,f
def models(f,o):
    cond,tex,old,supervised=[readpar(f/(k+'.npz')) for k in ['conditional','texture','a-models','prior39']]
    r39={k[5:]:v for k,v in old.items() if k.startswith('r39__')}
    m=readpar(o/'projection.npz')
    def score(x):
        ev=evidence(x,cond,tex,m)
        u=std(raw39(x),supervised['center'],supervised['scale']).clip(-5,5)
        z=u@supervised['weight']+supervised['bias']
        ev.update(r39=infer(x,r39),r39_low=infer(x,r39,'lower'),both=infer(x,cond),prior39=np.logaddexp.reduce(z,axis=-1)-np.log(z.shape[-1]))
        return ev,patch_score(x,cond)
    return score
def baseline(y,p,pred,ii):
    b=(p>=.5)==y;r=pred==y
    return dict(n=len(y),n_review=len(ii),base=100*b.mean(),acc=100*r.mean(),gain=100*(r.astype(float)-b).mean(),
        fix=sum(r&~b),harm=sum(~r&b),fp=sum(pred&(y==0)),fn=sum(~pred&(y==1)))
def run(s,o):
    f=s/'frozen';fitall(f,o);score=models(f,o)
    rng=np.random.default_rng(819979)
    metrics=[];rank=[];records=[];peers=[];masks=[];quality=[];null=[];signals=[];diag=[]
    import json
    cal=json.loads((f/'map.json').read_text())['prior']['platt']
    hist=set().union(*(set(pd.read_csv(f/(k+'.csv')).id) for k in ['public256','mixed256','real-only']))
    for k in 'pq':
        t0,x0,P0=load(s,k)
        assert not hist & set(t0.id) and t0.id.is_unique
        hist.update(t0.id)
        tt=pd.read_csv(s/'bank'/f'{k}-chain.csv');tt['pair']=t0.pair
        assert tt.drop(columns='id').groupby('pair').nunique().to_numpy().max()==1
        for v,view in enumerate(V):
            ev0,U=score(x0[:,v])
            signals.append(pd.DataFrame(dict(tag=k,view=view,id=t0.id,y=t0.y,pair=t0.pair,src=t0.src,**ev0)))
            real=t0.y.to_numpy()==0;yy=ev0['lower'][real]
            for md in ['texture','combined']:
                diff=yy-ev0[md][real]
                quality.append(dict(tag=k,view=view,method=md,r2=1-(diff@diff)/(len(yy)*yy.var()),mae=abs(diff).mean()))
            for family in sorted(set(t0.src)-{'real'}):
                common=dict(tag=k,view=view,family=family)
                ix=np.flatnonzero(t0.src.isin(['real',family]))
                t=t0.iloc[ix].reset_index(drop=True);y=t.y.to_numpy();X=raw39(x0[ix,v])
                r,a=aligned(t);ev={name:z[ix] for name,z in ev0.items()}
                for md,z in ev.items():
                    win=(z[a]>z[r]).astype(float)+.5*(z[a]==z[r])
                    rank.append(pd.DataFrame(dict(**common,method=md,pair=np.arange(len(win)),win=win,diff=z[a]-z[r])))
                if k=='q':
                    mask=np.load(s/'bank/q-mask.npy')[:,BLOCKS];delta=U[ix[a]]-U[ix[r]]
                    for j,(m,vec) in enumerate(zip(mask,delta)):
                        if (m>=.25).any() and (m<=.01).any():
                            inside=vec[m>=.25].mean();outside=vec[m<=.01].mean()
                            masks.append(dict(view=view,pair=j,inside=inside,outside=outside,diff=inside-outside))
                for h,d in enumerate(D):
                    group=dict(**common,det=d)
                    p=P0[ix,v,h];ii=shortlist(p);l=logit(p);base=p>=.5
                    pred={'base':base};sizes={'base':[]}
                    for md,z in ev.items():
                        ans=base.copy();ans[ii]=rerank(p[ii],z[ii]);pred[md]=ans
                        assert ans.sum()==base.sum()
                    jj=np.flatnonzero(abs(l)<=.5);ans=base.copy();ans[jj]=l[jj]+.5*np.tanh(ev['lower'][jj])>=0
                    pred['single']=ans;sizes['single']=jj
                    # Randomize evidence among adjacent groups of four ordered by signed first score.
                    sort=ii[np.argsort(l[ii],kind='stable')].reshape(-1,4)
                    z=ev['lower'];perm=rng.random((500,len(sort),4)).argsort(2)
                    alt=z[sort[np.arange(len(sort))[None,:,None],perm]].reshape(500,-1)
                    ids=sort.ravel()
                    sc=l[ids]+.5*np.tanh(alt)
                    q=(-sc).argsort(axis=1,kind='stable').argsort(axis=1)<base[ids].sum()
                    net=(q==y[ids]).sum(1)-(base[ids]==y[ids]).sum()
                    null.append(pd.DataFrame(dict(**group,rep=np.arange(len(net)),net=net)))
                    # Precompute a score table only for offline replay. Routing functions see p and X alone.
                    names=np.array(sorted(set(D)-{d}))
                    joint=np.stack([fuse(p[ii],P0[ix[ii],v,D.index(j)]) for j in names],axis=1)
                    def call(md,nm):
                        q=base.copy();q[ii]=joint[np.arange(len(ii)),np.searchsorted(names,nm)];pred[md]=q
                    par=sw.get(o/'switch.npz',d);default=str(par['base'])
                    chosen,g,prob,val=sw.pick(p[ii],X[ii],par)
                    old=route.prefer(p[ii],X[ii],d,sw.get(f/'route.npz',d))[0]
                    mixed=sw.pick(p[ii],X[ii],sw.get(o/'mixed-switch.npz',d))[0]
                    call('strong',np.repeat(default,len(ii)));call('switch',chosen);call('dynamic',old);call('mixed',mixed)
                    call('random',rng.choice(names,len(ii)))
                    q=base.copy();q[ii]=np.where((joint==y[ii,None]).any(1),y[ii],1-y[ii]);pred['oracle']=q
                    # Supplemental historical controls. Frozen score calibration changes the shortlist.
                    call('oldfixed',np.repeat('bfree' if d=='dda' else 'dda',len(ii)))
                    lc=cal[d][0]*l+cal[d][1];pred['platt']=lc>=0;sizes['platt']=[]
                    ci=np.argsort(abs(lc),kind='stable')[:len(ii)]
                    pc=P0[ix[ci],v,D.index(default)]
                    cp=cal[default][0]*logit(pc)+cal[default][1]
                    pred['calstrong']=pred['platt'].copy();pred['calstrong'][ci]=lc[ci]+.5*cp.clip(-6,6)>=0
                    fixed=pred['strong'][ii]
                    for j,nm in enumerate(par['names']):
                        pt=joint[:,np.searchsorted(names,nm)]
                        peers.append(pd.DataFrame(dict(**group,id=t.id.to_numpy()[ii],pair=t.pair.to_numpy()[ii],default=default,
                            candidate=nm,D=prob[:,j],V=val[:,j],G=g[:,j],disagree=(pt!=fixed).astype(int),
                            good=(pt==y[ii]).astype(int),picked=(chosen==nm).astype(int))))
                    for md,nm in [('switch',chosen),('dynamic',old),('mixed',mixed)]:
                        after=pred[md][ii];ch=nm!=default;dg=after!=fixed;win=after==y[ii]
                        diag.append(dict(**group,method=md,n=len(ii),default=default,changes=sum(ch),effective=sum(dg),
                                    wins=sum(dg&win),losses=sum(dg&~win)))
                    for md,q in pred.items():
                        metrics.append(dict(**group,method=md,**baseline(y,p,q,sizes.get(md,ii))))
                    info=pd.DataFrame(dict(**group,id=t.id,pair=t.pair,y=y,p=p,review=np.isin(np.arange(len(y)),ii).astype(int),
                                        **{md:q.astype(int) for md,q in pred.items()}))
                    for name,vals in [('choice',chosen),('prev',old),('other',mixed)]:
                        info[name]='';info.loc[ii,name]=vals
                    records.append(info)
    for name,rows in [('metrics.csv',metrics),('projection.csv',quality),('switches.csv',diag),('mask.csv',masks)]:
        pd.DataFrame(rows).to_csv(o/name,index=False)
    for name,rows in [('ranks',rank),('cases',records),('candidates',peers),('permutations',null),('signals',signals)]:
        pd.concat(rows,ignore_index=True).to_csv(o/(name+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':
    s=Path(sys.argv[1]);run(s,Path(sys.argv[2]) if len(sys.argv)>2 else s/'results')
