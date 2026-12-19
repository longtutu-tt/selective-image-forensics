from gate9 import *
from prepare9 import V,project9
from train7 import load
from side9 import loc
from patches import raw39
import pandas as pd,sys
from collections import defaultdict
ALL=['base']+A+B+['plattmix']
LINES=['base','contrast','lower','strong','switch','plattmix','overlap']
def index(y,pred,asked):
    return (100*pred[y==0].mean(),100*pred[y==1].mean(),100*asked.mean())
def scores(cfg,X,P,f,z,v,k,seed):
    scale=cfg['scale'];u=normalize(P,scale);pl=cfg['platt'];pp=logit(P)*pl[:,0]+pl[:,1]
    xx=raw39(X)
    by={}
    for h,det in enumerate(D):
        first=P[:,h];out={}
        out['base']=(u[:,h],u[:,h],0,None)
        for name in A:
            delta=.5*np.tanh(standard(z[name],cfg['loc_'+name]))
            out[name]=(u[:,h],u[:,h]+delta,.5,None)
        for name in B+['plattmix']:
            if name=='random':
                pick=np.random.default_rng(91001+100*seed+10*v+h).choice(sorted(set(D)-{det}),len(P))
            else:pick=choose(name,det,first,xx,scale,cfg['ref'],cfg['acc'],cfg['default'][h],f)
            assert (pick!=det).all()
            j=np.array([D.index(n) for n in pick])
            if name=='plattmix':
                out[name]=(pp[:,h],pp[:,h]+.5*pp[np.arange(len(P)),j].clip(-6,6),3.,j)
            else:
                out[name]=(u[:,h],u[:,h]+.5*np.tanh(u[np.arange(len(P)),j]),.5,j)
        by[det]=out
    return by
def reference(s,o,mode,X,P,Z,v):
    f=s/'frozen';pilot=slice(0,300);cal=slice(300,800)
    scale=sizes(P[pilot]);m=json.loads((f/'map.json').read_text())['prior']
    hist=pd.read_csv(f/'public256.csv')
    cfg=dict(beta=np.load(o/'slope.npy'),scale=scale,platt=np.array([m['platt'][d] for d in D]),
        default=np.array([m['strong'][d] for d in D]),acc=((hist[D].to_numpy()>=.5)==hist.y.to_numpy()[:,None]).mean(0),
        ref=np.c_[normalize(P[pilot],scale),raw39(X[pilot])])
    cfg.update({'loc_'+md:loc(Z[md][pilot]) for md in A})
    full=scores(cfg,X,P,f,Z,v,'r',0)
    rows=[]
    for a in [1,5,10]:
        for md in ALL:
            vals=[]
            for det in D:
                uc,sc,h,_=full[det][md]
                thr=cut(sc[cal],a/100)
                vals.append(thr)
                rows.append(dict(view=mode,alpha=a,det=det,method=md,threshold=thr,fp=sum(sc[cal]>thr),n=500,
                             band=sum((uc[cal]+h>thr)&(uc[cal]-h<=thr))))
            cfg[f'cut_{a}_{md}']=np.array(vals)
        assert np.allclose(cfg[f'cut_{a}_base'],[cut(normalize(P[cal],scale)[:,h],a/100) for h in range(4)])
    np.savez_compressed(o/(mode+'.npz'),**cfg)
    return cfg,full,rows
def apply(u,z,h,threshold,cap=.1,order='high'):
    q,ii,nb=bounds(u,h,threshold,cap,order)
    asked=np.zeros(len(q),bool);asked[ii]=True
    q[ii]=z[ii]>threshold
    assert np.all(q<=(z>threshold))
    return q,asked,nb
def methodscore(pack,md,ix,h,threshold):
    l,s,w,pick=pack[md];l=l[ix];s=s[ix];ch=pick[ix] if pick is not None else np.full(len(ix),-1)
    if w==0:return s>threshold,np.zeros(len(ix),bool),0,s,l,ch
    q,asked,nb=apply(l,s,w,threshold)
    return q,asked,nb,s,l,ch
def groups(t,k):
    if k=='r':
        for family in sorted(set(t.src)-{'real'}):
            ix=np.flatnonzero((t.role=='test')&t.src.isin(['real',family]))
            yield family,ix
    else:yield 'all',np.arange(len(t))
def run(s,o):
    o.mkdir(exist_ok=True,parents=True)
    project9(s,o);f=s/'frozen';params0=par(f)
    beta=np.load(o/'slope.npy')
    data={k:load(s,k) for k in ['r','n','q']};t0=data['r'][0]
    assert t0.id.is_unique and t0.scene.nunique()==1200
    assert list(t0.role)==['pilot']*300+['cal']*500+['test']*1600 and not t0.y.iloc[:800].any()
    assert not (set(t0.id)&(set(data['n'][0].id)|set(data['q'][0].id)|set(pd.read_csv(f/'public256.csv').id)))
    assert not (set(t0.scene)&set(data['q'][0].scene))
    chain=pd.read_csv(s/'bank/r-chain.csv');chain['pair']=t0.pair
    assert chain.drop(columns='id').groupby('pair').nunique().to_numpy().max()==1
    outputs=[];metric=[];priors=[];calib=[];ranks=[];legacy=[]
    for v,view in enumerate(V):
        X0=data['r'][1][:,v];P0=data['r'][2][:,v]
        Z0=raw(X0,params0,beta)
        cfg,full,rr=reference(s,o,view,X0,P0,Z0,v);calib.extend(rr)
        for k in ['r','n','q']:
            t,x,p=data[k];X=x[:,v];P=p[:,v]
            Z=Z0 if k=='r' else raw(X,params0,beta)
            modes=[('matched',cfg,full)] if k=='r' else []
            if v==1 and k!='r':
                modes.append(('transfer',cfg,scores(cfg,X,P,f,Z,v,k,'rnq'.index(k))))
            if v!=1:
                if v==0:
                    XR=data['r'][1][:,1];PR=data['r'][2][:,1]
                    cg=reference(s,o,'recode',XR,PR,raw(XR,params0,beta),1)[0]
                else:cg=params(o,'recode')
                modes.append(('transfer',cg,scores(cg,X,P,f,Z,v,k,'rnq'.index(k))))
            for family,ix in groups(t,k):
                y=t.y.to_numpy()[ix];pair=t.pair.to_numpy()[ix];n=len(ix)
                assert y.sum()*2==n
                if k=='r':
                    i=ix[y==0];j=ix[y==1];assert np.array_equal(t.pair.iloc[i],t.pair.iloc[j])
                    for method,z in Z.items():
                        diff=z[j]-z[i]
                        ranks.append(pd.DataFrame(dict(view=view,method=method,family=family,pair=t.pair.iloc[i].to_numpy(),diff=diff,win=(diff>0)+.5*(diff==0))))
                for mode,cf,pack in modes:
                    for h,d in enumerate(D):
                        base=dict(tag=k,view=view,mode=mode,family=family,det=d)
                        items=pack[d]
                        for alpha in ([1,5,10] if mode=='matched' else [5]):
                            for md in ALL:
                                threshold=cf[f'cut_{alpha}_{md}'][h]
                                pred,asked,nb,z,u,peer=methodscore(items,md,ix,h,threshold)
                                width=items[md][2]
                                fullpred=z>threshold
                                near,askn,_=apply(u,z,width,threshold,order='near')
                                eqcut=np.sort(z[y==0])[len(z[y==0])-int(np.floor(alpha*len(z[y==0])/100))-1]
                                equal=z>eqcut
                                # Freeze label-free queue. Match empirical test FPR only for diagnosis.
                                observed=np.where(asked,z,u-width)
                                capcut=np.sort(observed[y==0])[sum(y==0)-int(np.floor(alpha*sum(y==0)/100))-1]
                                eqcap=observed>capcut
                                fpr,tpr,cost=index(y,pred,asked)
                                metric.append(dict(**base,alpha=alpha,method=md,threshold=threshold,n=n,
                                      fpr=fpr,tpr=tpr,calls=cost,band=100*nb/n,blocked=sum(fullpred&~pred),
                                      full_fpr=100*fullpred[y==0].mean(),full_tpr=100*fullpred[y==1].mean(),
                                      near_fpr=100*near[y==0].mean(),near_tpr=100*near[y==1].mean(),
                                      eq_fpr=100*equal[y==0].mean(),eq_tpr=100*equal[y==1].mean(),
                                      eqcap_fpr=100*eqcap[y==0].mean(),eqcap_tpr=100*eqcap[y==1].mean()))
                                if mode=='matched' and alpha==5:
                                    outputs.append(pd.DataFrame(dict(**base,method=md,pair=pair,y=y,id=t.id.to_numpy()[ix],
                                        u=u,score=z,pred=pred.astype('i1'),ask=asked.astype('i1'),peer=np.where(asked,peer,-1),
                                        full=fullpred.astype('i1'),near=near.astype('i1'),eq=equal.astype('i1'),eqcap=eqcap.astype('i1'))))
                                    if md in LINES:prevalence(priors,base,md,u,z,width,threshold,y,fullpred)
                        # Identical in the matched and transfer rows; keep once.
                        if mode=='matched' or k!='r':
                            u,z,_,_=items['plattmix'];sel=np.argsort(abs(u[ix]),kind='stable')[:n//10]
                            ans=u[ix]>=0;ans[sel]=z[ix][sel]>=0
                            for name,what in [('raw0',P[ix,h]>=.5),('platt0',u[ix]>=0),('legacy',ans)]:
                                legacy.append(dict(**base,method=name,fpr=100*what[y==0].mean(),tpr=100*what[y==1].mean(),acc=100*(what==y).mean()))
    for name,rr in [('metrics',metric),('prevalence',priors),('calibration',calib),('legacy',legacy)]:
        pd.DataFrame(rr).to_csv(o/(name+'.csv'),index=False)
    for name,rr in [('cases',outputs),('ranks',ranks)]:
        pd.concat(rr,ignore_index=True).to_csv(o/(name+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
def prevalence(rows,base,md,u,z,w,thr,y,full):
    real=np.flatnonzero(y==0);fake=np.flatnonzero(y==1)
    for count in (4,44):
        # Fixed real pool, matched random fake subsets reused across all policies.
        ix=np.random.default_rng(90100+count).random((200,len(fake))).argsort(1)[:,:count]
        sets=fake[ix];n=len(real)+count
        # Highest eligible u first. Stable ties broken by original position.
        band=(u-w<=thr)&(u+w>thr)
        enabled=np.zeros((len(sets),len(y)),bool);enabled[:,real]=True
        enabled[np.arange(len(sets))[:,None],sets]=True
        order=np.argsort(-u,kind='stable')
        need=(enabled&band)[:,order];taken=need&(need.cumsum(1)<=n//10)
        accept=(u[order]-w>thr)|(taken&full[order])
        positive=accept&enabled[:,order]
        fp=positive[:,y[order]==0].sum(1)/len(real);tp=positive[:,y[order]==1].sum(1)/count
        rows.append(dict(**base,method=md,n_fake=count,n_real=len(real),repeat=len(sets),prevalence=100*count/n,
            fpr=100*fp.mean(),tpr=100*tp.mean(),calls=100*taken.sum(1).mean()/n,overflow=100*np.mean(need.sum(1)>n//10)))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[1])/'results')
