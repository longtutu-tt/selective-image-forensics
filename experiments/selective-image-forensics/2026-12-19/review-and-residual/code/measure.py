from learn import *
def assess(s,subset):
    m=dict(np.load(s/'data/prior.npz'))
    w=dict(np.load(s/'results/gates.npz'))
    obs=[];stats=[];cases=[];trace=[];checks=[];votes=[];dif=[]
    methods=['adaptive','local','no_patch','margin','no_comp','observed_only','all_or_none','transfer']+['minus_'+key for key in GROUPS]
    for t,v,d,r,ii,z,data in batches(s,subset):
        y=r.y.to_numpy();n=len(r);p=r['first'].to_numpy()
        b=p>=.5;l=logit(p);base=b==y
        peer='dda' if d!='dda' else 'bfree';q=data[peer]['first'].to_numpy()
        eligible=(p>=.1)&(p<=.9);ix=np.where(eligible)[0]
        hit=np.zeros(n,bool);hit[ii]=True
        def vote(u):return l+.5*logit(u).clip(-6,6)>=0
        full=vote(q);vals={'base':b,'single':np.where(eligible,full,b),'peer':q>=.5,'replace':np.where(eligible,q>=.5,b),'full':full,'repeat':vote(p)}
        calls={'base':0,'single':len(ix),'peer':n,'replace':len(ix),'full':n,'repeat':len(ii)}
        assert np.array_equal(vals['repeat'],b)
        # Analytic expected accuracy under activity-matched selection and random permutation of paired scores
        random=base.astype(float)+(1.*(full==y)-base)*eligible.mean()
        shuffled=base.astype(float)
        if len(ix):
            ref=np.sort(.5*logit(q[ix]).clip(-6,6))
            pf=1-np.searchsorted(ref,-l[ix],side='left')/len(ix)
            shuffled[ix]=np.where(y[ix]==1,pf,1-pf)
        for hd,other in data.items():
            u=other['first'].to_numpy()
            h=np.where(eligible,vote(u),b)
            dif.append(dict(tag=t,view=v,det=d,helper=hd,delta=100*((h==y).mean()-base.mean()),total=len(ix),helper_wins=(((u>=.5)==y)&eligible&~base).sum(),first_wins=(((u>=.5)!=y)&eligible&base).sum()))
        def add(name,arr,num):
            a=b.copy();a[ii]=arr;vals[name]=a;calls[name]=num
        add('peer10',full[ii],len(ii))
        add('peer_take',q[ii]>=.5,len(ii))
        add('peer_equal',l[ii]+logit(q[ii])>=0,len(ii))
        p0=p[ii];vec=z[ii];side=r.side.to_numpy()[ii];err=r.fit.to_numpy()[ii]
        features,local=design(p0,vec,side,err,m)
        pred=actions(p,r,ii,local)
        for k in ('flip','inverse')+ (('padonly',) if t=='h' else ()):
            sc=r['score_'+k].to_numpy()[ii];num=len(ii)
            add(k,l[ii]+logit(sc)>=0,num)
            add(k+'_matched',l[ii]+.5*logit(sc).clip(-6,6)>=0,num)
        add('geometry',pred[:,2],sum(side<512))
        add('geometric_switch',np.where(side<512,pred[:,2],pred[:,1]),len(ii))
        add('raw_local',local[:,0],0);add('all_local',local[:,-1],0)
        pr=soft(encode(vec,m),m)
        add('real_bias',l[ii]-pr@m['bias'][DETS.index(d)]>=0,0)
        vals['real_bias_all']=(l-soft(encode(z,m),m)@m['bias'][DETS.index(d)]>=0);calls['real_bias_all']=0
        for j,k in enumerate(KEYS):
            if j>3:add('only_'+k,pred[:,j],0)
        selected={}
        for mode in methods:
            key={'no_patch':'compact','margin':'margin','transfer':'out'}.get(mode,'rich')
            action,score,_=decide(p0,vec,side,err,m,w[d+'_'+key],mode)
            chosen=pred[np.arange(len(ii)),action]
            add(mode,chosen,((action==1)|(action==2)).sum())
            if mode in ('adaptive','local','no_patch','transfer','margin','no_comp'):
                selected[mode]=action
                if mode=='adaptive':
                    budget=calls['adaptive'];order=np.argsort(abs(l[ii]),kind='stable')[:budget]
                    for key,proposal in [('cost_flip',pred[:,1]),('cost_peer',full[ii])]:
                        take=b[ii].copy();take[order]=proposal[order];add(key,take,budget)
                    ind=np.isin(action,[1,2])
                    add('same_calls_flip',np.where(ind,pred[:,1],b[ii]),budget)
                    add('same_calls_peer',np.where(ind,full[ii],b[ii]),budget)
                for j,k in enumerate(KEYS):
                    mask=action==j
                    if mask.any():
                        q1=(chosen==y[ii])[mask];old=base[ii][mask]
                        votes.append(dict(tag=t,view=v,det=d,mode=mode,action=k,number=mask.sum(),expected=score[mask].sum() if j else 0,fix=(q1&~old).sum(),harm=(~q1&old).sum()))
        # Nondeployable union; it uses labels. No such label is fed to the gate.
        add('oracle_diag',np.where((pred==y[ii,None]).any(1),y[ii],b[ii]),np.nan)
        record=dict(tag=t,view=v,det=d,id=r.id,y=y,first=p,peer_score=q,eligible=eligible.astype(int),selected=hit.astype(int),random=random,shuffled=shuffled)
        for k,h in vals.items():
            rec=dict(tag=t,view=v,det=d,method=k,n=n,acc=100*(h==y).mean(),delta=100*((h==y).mean()-base.mean()),fix=sum(~base&(h==y)),harm=sum(base&(h!=y)),fp=sum(h&(y==0)),fn=sum((~h)&(y==1)),calls=calls[k])
            stats.append(rec);record[k]=h.astype(int)
        cases.append(pd.DataFrame(record))
        tr=dict(tag=t,view=v,det=d,id=r.id.to_numpy()[ii],y=y[ii],side=side,fit=err)
        for key,a in selected.items():tr[key]=np.array(KEYS)[a]
        trace.append(pd.DataFrame(tr))
        obs.append(dict(tag=t,view=v,det=d,n=n,count=len(ix),random=100*(random-base).mean(),shuffled=100*(shuffled-base).mean(),errors=(eligible&~base).sum(),peer_right=((q>=.5)==y)[ix].sum(),peer_wrong_too=(eligible&~base&((q>=.5)!=y)).sum()))
    out=s/'results'
    for label,rows in [('counts',stats),('expectation',obs),('action',votes),('partners',dif)]:
        pd.DataFrame(rows).to_csv(out/(label+'.csv'),index=False)
    pd.concat(cases).to_csv(out/'decisions.csv.gz',index=False)
    pd.concat(trace).to_csv(out/'chosen.csv.gz',index=False)
    hist=pd.read_csv(s/'data/historical.csv')
    hs=hist[hist.method.isin(['single','confidence_10'])].copy()
    hs['method']=hs.method.replace({'confidence_10':'peer10'})
    data=hs.merge(pd.DataFrame(stats),on=['tag','view','det','method'],how='left',validate='1:1')
    print('agreements with historical replay',len(data),sum((data.fixed==data.fix)&(data.broken==data.harm)))
    assert (data.fixed==data.fix).all() and (data.broken==data.harm).all()
    print('ABC',pd.DataFrame(obs).query("tag in ['fresh','bench','small']")[['random','shuffled']].mean().to_dict())
if __name__=='__main__':assess(Path(sys.argv[1]),TAGS if 'all' in sys.argv else TAGS[:-1])
