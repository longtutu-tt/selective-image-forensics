from train7 import *
from scipy.stats import rankdata
from peer import fuse
def auc(y,z):
    m=y==1;pos=m.sum()
    return 100*(rankdata(z)[m].sum()-pos*(pos+1)/2)/(pos*(len(y)-pos))
def acc(y,q):return 1.-abs(y-q)
def metrics(y,b,q):
    prev=acc(y,b.astype(float));a=acc(y,q.astype(float));fp=q[y==0].sum();fn=(1.-q[y==1]).sum()
    return dict(base=100*prev.mean(),acc=100*a.mean(),gain=100*(a-prev).mean(),n=len(q),
        fix=a[prev==0].sum(),harm=(1-a[prev==1]).sum(),fp=fp,fn=fn,fpr=100*fp/sum(y==0),fnr=100*fn/sum(y==1))
def supervised(s,x):
    p=dict(np.load(s/'bank/prior39.npz'));u=std(raw39(x),p['center'],p['scale']).clip(-5,5)
    z=u@p['weight']+p['bias']
    return np.logaddexp.reduce(z,axis=-1)-np.log(z.shape[-1])
def paired(t):
    r,f=[t[t.y==i].sort_values('pair').index.to_numpy() for i in [0,1]]
    for z in (r,f):assert np.array_equal(t.pair.iloc[z],np.arange(len(r)))
    return r,f
def loo39(s,k,t,x):
    # No labels from the evaluated generator enter scaling, covariance or direction.
    j,tr=load0(s,'j');a=raw39(tr[:,2]);b=raw39(x)
    keep=sorted(t.src[t.y==1].unique());rr=[]
    for g in keep:
        ids=j.src.to_numpy()!=g
        names=j.src.to_numpy()[ids];u=a[ids];loc,sd=moments(u)
        u=std(u,loc,sd);z=std(b,loc,sd)
        cm=u[names=='Real'].mean(0)
        mean=np.stack([u[names==c].mean(0) for c in sorted(set(names)-{'Real'})])
        beta=np.linalg.solve(np.cov(u.T,ddof=0)+.3*np.eye(39),(mean-cm).T)
        tt=z@beta-.5*((mean+cm)*beta.T).sum(1)
        rr.append((g,np.logaddexp.reduce(tt,axis=-1)-np.log(tt.shape[-1])))
    return dict(rr)
def write(frame,o,name):
    pd.DataFrame(frame).to_csv(o/(name+'.csv'),index=False)
def run(s):
    o=s/'results';o.mkdir(exist_ok=True)
    ps=train_a(s);pol=train_b(s)
    stats=[];gains=[];trials=[];preds=[];ranking=[];routes=[];parts=[];evidence=[];quality=[]
    for k in 'mn':
        lab,X,P=load(s,k);y=lab.y.to_numpy();n=len(y);r,f=paired(lab);src=lab.src.to_numpy()
        rng=np.random.default_rng(202607+ord(k));pri=rng.random((2000,n)).astype('f')
        hashes=pd.read_csv(s/f'bank/{k}-chain.csv')
        assert np.array_equal(hashes.iloc[r,1:],hashes.iloc[f,1:])
        a0={method:infer(X.reshape(-1,16,25),par).reshape(n,3) for method,par in ps.items()}
        for name in ['upper','lower']:a0[name]=infer(X.reshape(-1,16,25),ps['conditional'],name).reshape(n,3)
        a0['prior39']=supervised(s,X)
        for j,v in enumerate(V):
            x=X[:,j];raw=raw39(x);dmap={key:z[:,j] for key,z in a0.items()}
            evidence.append(pd.DataFrame(dict(tag=k,view=v,id=lab.id,y=y,**dmap)))
            if k=='m':loo=loo39(s,k,lab,x)
            for method,z in dmap.items():
                val=(z[f]>z[r])+.5*(z[f]==z[r])
                ranking.append(dict(tag=k,view=v,method=method,wins=val.sum(),total=len(f),rate=100*val.mean(),auc=auc(y,z),flip=100*((z>0)!=(a0[method][:,0]>0)).mean()))
            for g in sorted(set(src[f])):
                m=src[f]==g
                for method,z in {**dmap,**({'leave39':loo[g]} if k=='m' else {})}.items():
                    w=(z[f[m]]>z[r[m]])+.5*(z[f[m]]==z[r[m]])
                    parts.append(dict(tag=k,view=v,method=method,src=g,wins=w.sum(),total=len(w),rate=100*w.mean()))
            for h,d in enumerate(D):
                p=P[:,j,h];l=logit(p);b=p>=.5;ii=shortlist(p);mask=np.zeros(n,bool);mask[ii]=True
                out={'base':b};calls={'base':0}
                def rev(name,t,ids=ii,num=None):
                    q=b.copy();q[ids]=t;out[name]=q;calls[name]=len(ids) if num is None else num
                for method,z in dmap.items():
                    rev(method,rerank(p[ii],z[ii]))
                z=dmap['conditional'];jj=np.flatnonzero(abs(l)<=.5)
                rev('free',l[ii]+.5*np.tanh(z[ii])>=0)
                rev('single',l[jj]+.5*np.tanh(z[jj])>=0,jj)
                # For M use 8-image strata, for N use 8 as well. One random key per image across heads.
                ids=ii[p[ii].argsort(kind='stable')];blocks=ids.reshape(-1,8)
                idx=np.take_along_axis(blocks[None],pri[:,blocks].argsort(axis=2),axis=2).reshape(len(pri),-1)
                for method in ['conditional','r39','prior39']:
                    mat=l[ids]+.5*np.tanh(dmap[method][idx]);perm=(-mat).argsort(axis=1,kind='stable').argsort(axis=1)<b[ii].sum()
                    tmp=b.astype(float);tmp[ids]=perm.mean(0);out[method+'_shuffle']=tmp;calls[method+'_shuffle']=len(ii)
                    delta=100*(acc(y[ids],perm)-acc(y[ids],b[ids])).sum(1)/n
                    trials.append(pd.DataFrame(dict(tag=k,view=v,det=d,method=method,repeat=np.arange(len(delta)),gain=delta)))
                peers=sorted(set(D)-{d})
                q=np.stack([fuse(p,P[:,j,D.index(peer)]) for peer in peers],1)
                for a,peer in enumerate(peers):rev('with_'+peer,q[ii,a])
                def pick(partner,ix=ii):
                    return q[ix,peers.index(partner)]
                def dynamic(name,model,only=False):
                    partner,gain,_=route.prefer(p[ii],raw[ii],d,model['only' if only else 'full'][d],only)
                    select=np.searchsorted(peers,partner)
                    rev(name,q[ii,select])
                    return partner,gain,select
                for which,policy in pol.items():
                    isold=which=='prior'
                    method='dynamic' if isold else 'mixed'
                    rev('strong' if isold else 'mixed_strong',pick(policy['strong'][d]))
                    rev('static' if isold else 'mixed_static',pick(policy['static'][d]))
                    sel,g,a=dynamic(method,policy)
                    if not isold:continue
                    dynamic('score_only',policy,True)
                    rev('positive',np.where(g>0,q[ii,a],b[ii]),num=(g>0).sum())
                    lookup=np.empty(n,int);lookup[ii]=a
                    rr=q[ids[None,:],lookup[idx]]
                    tmp=b.astype(float);tmp[ids]=rr.mean(0);out['route_shuffle']=tmp;calls['route_shuffle']=len(ii)
                    delta=100*(acc(y[ids],rr)-acc(y[ids],b[ids])).sum(1)/n
                    trials.append(pd.DataFrame(dict(tag=k,view=v,det=d,method='dynamic',repeat=np.arange(len(delta)),gain=delta)))
                    for a1,peer in enumerate(peers):
                        m=sel==peer;ix=ii[m]
                        routes.append(dict(tag=k,view=v,det=d,peer=peer,count=m.sum(),strong=peer==policy['strong'][d],
                            expected=g[m].sum(),net=(q[ix,a1]==y[ix]).sum()-(b[ix]==y[ix]).sum()))
                    gains.append(pd.DataFrame(dict(tag=k,view=v,det=d,id=lab.id.iloc[ii],chosen=sel,utility=g,correct=b[ii]==y[ii],
                        partner_correct=q[ii,a]==y[ii],strong=policy['strong'][d])))
                    for budget in (.05,.1,.2):
                        ix=np.argsort(abs(l),kind='stable')[:int(n*budget)]
                        sel,gg,_=route.prefer(p[ix],raw[ix],d,policy['full'][d])
                        for m1,ans in [('dynamic',q[ix,np.searchsorted(peers,sel)]),('strong',pick(policy['strong'][d],ix))]:
                            qq=b.copy();qq[ix]=ans
                            quality.append(dict(tag=k,view=v,det=d,method=m1,budget=budget,**metrics(y,b,qq)))
                rev('oldfixed',pick('bfree' if d=='dda' else 'dda'))
                tmp=b.astype(float);tmp[ii]=q[ii].mean(1);out['random']=tmp;calls['random']=len(ii)
                rev('best_after',q[ii,(q[ii]==y[ii,None]).sum(0).argmax()])
                rev('oracle',np.where((q[ii]==y[ii,None]).any(1),y[ii],b[ii]))
                # Recompute routing and fusion after applying two-parameter calibration.
                policy=pol['prior'];par=policy['platt']
                def cal(t,u):return par[t][0]*logit(u)+par[t][1]
                lc=cal(d,p);c=lc>=0;ix=np.argsort(abs(lc),kind='stable')[:n//10]
                out['platt']=c;calls['platt']=0
                for m1,choices in [('calstrong',np.repeat(policy['strong'][d],len(ix))),('caldynamic',route.prefer(p[ix],raw[ix],d,policy['full'][d])[0])]:
                    qq=c.copy()
                    for target in peers:
                        ia=ix[choices==target]
                        qq[ia]=lc[ia]+.5*cal(target,P[ia,j,D.index(target)]).clip(-6,6)>=0
                    out[m1]=qq;calls[m1]=len(ix)
                for name,q0 in out.items():
                    if name in dmap:assert q0.sum()==b.sum()
                    if name not in ['platt','calstrong','caldynamic','single']:assert np.array_equal(q0[~mask],b[~mask])
                    stats.append(dict(tag=k,view=v,det=d,method=name,n_review=calls[name],**metrics(y,b,q0)))
                record=dict(tag=k,view=v,det=d,id=lab.id,src=src,pair=lab.pair,p=p,y=y,selected=mask.astype(int))
                for name in D:out.setdefault('with_'+name,b)
                preds.append(pd.DataFrame(dict(**record,**{m:q0.astype(float) for m,q0 in out.items()})))
    for key,tab in [('metrics',stats),('routing',routes),('ranking',ranking),('sources',parts),('budget',quality)]:write(tab,o,key)
    for key,tab in [('cases',preds),('gains',gains),('perms',trials),('evidence',evidence)]:
        pd.concat(tab).to_csv(o/f'{key}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':run(Path(sys.argv[1]))
