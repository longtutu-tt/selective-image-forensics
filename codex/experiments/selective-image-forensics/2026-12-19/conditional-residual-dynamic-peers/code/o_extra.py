"""Follow-up on M/N, unchanged heads on O. Effects and CIs clustered by the assigned pairs."""
from compare7 import *
from scipy.stats import spearmanr
def datum(s,k):
    if k!='o':
        lab,X,P=load(s,k);return lab,X[:,1],P[:,1]
    lab,X=load0(s,k)
    scores=[]
    for d in D:
        t=pd.read_csv(s/f'bank/o-{d}.csv');assert np.array_equal(t.id,lab.id) and t.view.eq('recode').all()
        scores.append(t.p)
    assert np.array_equal(lab.id,pd.read_csv(s/'bank/o-hashes.csv').id)
    return lab,X[:,0],np.stack(scores,axis=-1)
def extra(s):
    a=s/'bank';o=s/'results';ps=train_a(s);pol=train_b(s)
    rng=np.random.default_rng(553176)
    rows=[];routes=[];ranks=[];cases=[];sources=[];meta=[];pairs=[];rates=[];vectors=[];allperm=[]
    for k in 'mno':
        lab,x,P=datum(s,k);y=lab.y.to_numpy();n=len(y);r,f=paired(lab)
        chain=pd.read_csv(a/f'{k}-chain.csv')
        assert np.array_equal(lab.id,chain.id) and np.array_equal(chain.iloc[r,1:],chain.iloc[f,1:])
        w=rng.multinomial(len(r),np.ones(len(r))/len(r),5000)/len(r)
        def ci(t):
            lo,hi=np.quantile(w@t,[.025,.975])
            return dict(value=100*t.mean(),lo=100*lo,hi=100*hi)
        pri=rng.random((2000,n))
        raw=raw39(x);signals={name:infer(x,p) for name,p in ps.items()}
        signals['prior39']=supervised(s,x)
        signals['upper']=infer(x,ps['conditional'],'upper')
        for name,ref in [('lower','conditional'),('blank_low','blank'),('r39_low','r39'),('no_n_low','no_n'),('no_d_low','no_d')]:
            signals[name]=infer(x,ps[ref],'lower')
        signals['smooth']=-raw[:,0]
        vectors.append(pd.DataFrame(dict(tag=k,id=lab.id,y=y,**signals)))
        x2=raw[:,[0,1]]
        gap=np.linalg.norm(((x2[f]-x2[r])/x2.std(0).clip(1.e-5)),axis=1)
        tight=gap<=np.median(gap)
        allhits={}
        for name,z in signals.items():
            h=(z[f]>z[r])+.5*(z[f]==z[r]);allhits[name]=h
            ranks.append(dict(tag=k,method=name,ref='zero',total=len(r),wins=h.sum(),tight=100*h[tight].mean(),
                  auc=auc(y,z),**ci(h)))
            for source in sorted(lab.src[y==1].unique()):
                ix=lab.src.to_numpy()[f]==source
                sources.append(dict(tag=k,src=source,method=name,n=ix.sum(),wins=h[ix].sum(),rate=100*h[ix].mean()))
        for method in ['conditional','blank_low','r39_low','no_n_low','no_d_low','smooth']:
            ranks.append(dict(tag=k,method='lower',ref=method,total=len(r),**ci(allhits['lower']-allhits[method])))
        for c in (0,1):
            ix=y==c
            meta.append(dict(tag=k,y=c,rho_grad=spearmanr(signals['lower'][ix],raw[ix,0]).statistic,
                 rho_contrast=spearmanr(signals['lower'][ix],raw[ix,1]).statistic,rho_resize=spearmanr(signals['lower'][ix],chain.side.to_numpy()[ix]).statistic))
        delta={};nulls={}
        for h,d in enumerate(D):
            p=P[:,h];b=p>=.5;ii=shortlist(p);l=logit(p)
            ids=ii[p[ii].argsort(kind='stable')];blocks=ids.reshape(-1,8)
            idx=np.take_along_axis(blocks[None],pri[:,blocks].argsort(axis=2),axis=2).reshape(len(pri),-1)
            out={'base':b};picked={}
            def put(name,v):
                q=b.copy();q[ii]=v;out[name]=q
            for name,z in signals.items():
                put(name,rerank(p[ii],z[ii]))
                if name in ['lower','conditional']:
                    mat=l[ids]+.5*np.tanh(z[idx]);pmt=(-mat).argsort(axis=1,kind='stable').argsort(axis=1)<b[ii].sum()
                    nulls.setdefault(name,[]).append(100*(acc(y[ids],pmt)-acc(y[ids],b[ids])).sum(1)/n)
                    tmp=b.astype(float);tmp[ids]=pmt.mean(0);out[name+'_shuffle']=tmp
            sing=abs(l)<=.5
            out['single']=np.where(sing,l+.5*np.tanh(signals['conditional'])>=0,b)
            out['low_single']=np.where(sing,l+.5*np.tanh(signals['lower'])>=0,b)
            peer=sorted(set(D)-{d});Q=np.stack([fuse(p,P[:,D.index(t)]) for t in peer],1)
            a1=pol['prior'];a2=pol['mixed']
            choices={'strong':np.repeat(a1['strong'][d],len(ii)),'static':np.repeat(a1['static'][d],len(ii)),
                     'old':np.repeat('bfree' if d=='dda' else 'dda',len(ii))}
            for name,policy in [('dynamic',a1),('mixed',a2),('score_only',a1)]:
                only=name=='score_only'
                sel,util,_=route.prefer(p[ii],raw[ii],d,policy['only' if only else 'full'][d],only)
                choices[name]=sel
                if name=='dynamic':put('positive',np.where(util>0,Q[ii,np.searchsorted(peer,sel)],b[ii]))
            choices['consensus']=np.where(choices['dynamic']==choices['mixed'],choices['dynamic'],choices['strong'])
            for name,ch in choices.items():
                pid=np.searchsorted(peer,ch)
                put(name,Q[ii,pid])
                if name in ['dynamic','mixed','consensus']:
                    perm=np.empty(n,int);perm[ii]=pid;v=Q[ids[None,:],perm[idx]]
                    nulls.setdefault(name,[]).append(100*(acc(y[ids],v)-acc(y[ids],b[ids])).sum(1)/n)
                    tmp=b.astype(float);tmp[ids]=v.mean(0);out[name+'_shuffle']=tmp
                    switch=ch!=choices['strong']
                    old=out['strong'][ii]==y[ii];now=out[name][ii]==y[ii]
                    routes.append(dict(tag=k,det=d,method=name,n=len(ii),switched=switch.sum(),
                         corrected=(~old&now).sum(),spoiled=(old&~now).sum(),equal_switched=(switch&(old==now)).sum()))
            tmp=b.astype(float);tmp[ii]=Q[ii].mean(1);out['random']=tmp
            put('best_after',Q[ii,(Q[ii]==y[ii,None]).sum(0).argmax()])
            put('oracle',np.where((Q[ii]==y[ii,None]).any(1),y[ii],b[ii]))
            for name,q in out.items():
                values=acc(y,q);delta.setdefault(name,[]).append(values)
                rows.append(dict(tag=k,det=d,method=name,**metrics(y,b,q)))
            flag=np.zeros(n,bool);flag[ii]=True
            record=dict(tag=k,id=lab.id,y=y,pair=lab.pair,det=d,p=p,selected=flag.astype(int))
            for name,sel in choices.items():
                names=np.full(n,'',dtype='<U10');names[ii]=sel;record['pick_'+name]=names
            cases.append(pd.DataFrame(dict(**record,**{q:v.astype(float) for q,v in out.items()})))
        diffs=[(m,'base') for m in delta]+[('lower',u) for u in ['lower_shuffle','r39_low','blank_low','conditional','smooth']]+[('conditional',u) for u in ['r39','prior39','conditional_shuffle']]+[(m,u) for m in ['dynamic','mixed','consensus'] for u in ['strong',m+'_shuffle','random']]
        for m,u in diffs:
            vec=np.mean(delta[m],axis=0)-np.mean(delta[u],axis=0);change=.5*(vec[r]+vec[f])
            row=dict(tag=k,method=m,ref=u,acc=100*np.mean(delta[m]),**ci(change))
            if m in nulls and u=='base':
                v=np.mean(nulls[m],axis=0)
                row.update(p_one=(1+(v>=row['value']-1e-8).sum())/(len(v)+1),null=v.mean())
                allperm.append(pd.DataFrame(dict(tag=k,method=m,repeat=np.arange(len(v)),gain=v)))
            rates.append(row)
    for name,table in [('repeat-metrics',rows),('repeat-rank',ranks),('repeat-ci',rates),('repeat-src',sources),('switches',routes),('corr',meta)]:
        write(table,o,name)
    for name,table in [('repeat-cases',cases),('repeat-evidence',vectors),('repeat-null',allperm)]:
        pd.concat(table).to_csv(o/f'{name}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':extra(Path(sys.argv[1]))
