"""Supplement. No model selection or refitting on external data."""
from test_heads import *
USE=[3,4,5,6,11]
def controls(z,rows):
    p=OLD['bfree']
    a=np.clip((z-np.asarray(p['loc'],dtype='f'))/np.asarray(p['scale'],dtype='f'),-8,8)
    ctx=a[:,nb,:2]
    med=np.nanmedian(np.where(near[None,:,:,None]>0,ctx,np.nan),axis=2)
    order=np.argsort(-abs(a[:,:,:2]-med).sum(2),axis=1,kind='stable')
    b=np.arange(len(a))[:,None]
    tgt=a[b,order[:,:16]]
    pool=a[b,order[:,16:]]
    dis=abs(tgt[:,:,None,:2]-pool[:,None,:,:2]).sum(-1)
    idx=np.argsort(dis,axis=2,kind='stable')[:,:,:3]
    rand=np.array([np.argsort(np.random.default_rng(int(r['id'][:16],16)^SEED).random((16,48)),axis=1)[:,:3] for r in rows])
    def dif(kk):
        ref=np.median(pool[b[:,:,None],kk][:,:,:,USE],axis=2)
        return np.median(tgt[:,:,USE]-ref,axis=1)
    return np.concatenate([np.median(tgt[:,:,2:],axis=1),dif(idx),dif(rand)],axis=1)
def make(z,rows):
    return np.vstack([controls(z[j:j+128],rows[j:j+128]) for j in range(0,len(rows),128)])
def freeze(s):
    rows=training_data(s)
    z=np.load(s.parent/'tiles.npz')['z']
    vec=make(z[:4000],rows[:4000])
    assert np.array_equal(np.load(s/'old-vectors.npz')['target'][:4000],vec[:,:11])
    rows=rows[:4000]
    y=np.array([int(r['y']) for r in rows])
    sel=read(s/'results/development.csv')
    ix={v['id']:i for i,v in enumerate(rows)}
    five=[v-1 for v in USE]
    sets={'five':five,'control':five+list(range(12,17)),'randctrl':five+list(range(17,22)),
          'diff':list(range(12,17)), 'other6':[i for i in range(1,12) if i not in five]}
    heads={}
    for d in DETS:
        p=np.array([float(r[d]) for r in rows])
        x=np.column_stack([lp(p),vec])
        use,cal=([ix[t['id']] for t in sel if t['det']==d and t['kind']==kind] for kind in ['fit','cal'])
        el=np.isin(np.arange(len(y)),cal)
        assert len(use)==128 and not y[el].any()
        heads[d]={k:trainone(x,y,p,use,el,[0]+v) for k,v in sets.items()}
    path=s/'results/control.json'
    path.write_text(json.dumps(heads,indent=2,sort_keys=True),encoding='utf8',newline='\n')
    print(sha(path.read_bytes()))
def assess(s,tag):
    dest=s/'results'
    heads=json.loads((dest/'control.json').read_text())
    cases=read(dest/(tag+'-cases.csv'))
    if tag=='oldB':
        ix=[j for j,r in enumerate(training_data(s)) if r['cohort']=='B' and r['dataset']!='synthbuster']
        z=np.load(s.parent/'tiles.npz')['z'][ix]
    else:z=np.load(s/(tag+'-z.npy'))[:,0]
    vec=make(z,cases[:len(z)])
    metrics=[];comp=[];records=[];per=[];directions=[]
    for d in DETS:
        rows=[r for r in cases if r['detector']==d]
        assert len(rows)==len(z) and [r['id'] for r in rows]==[r['id'] for r in cases[:len(z)]]
        def col(k):return np.array([int(r[k]) for r in rows])
        p=np.array([float(r['score']) for r in rows])
        y=col('y');hard=col('hard')>0;base=col('base');old=col('plain_pooled')
        assert np.array_equal(np.where(hard,old_score(vec[:,:11],p,d)>=OLD[d]['threshold'],base),old)
        x=np.column_stack([lp(p),vec])
        post={k:pred(h,x)-h['threshold'] for k,h in heads[d].items()}
        pr={k:np.where(hard,v>=0,base) for k,v in post.items()}
        pr['agree5']=np.where(pr['five']==pr['control'],pr['five'],base)
        pr['budget5']=matched(pr['five'],base,post['five'],hard,sum(pr['agree5']!=base))
        pr['only_ai']=np.maximum(base,old)
        pr.update(base=base,plain_pooled=old)
        g=np.array([r['source'] for r in rows])
        for k,v in pr.items():
            assert not np.any((v!=base)&~hard)
            metrics.append(dict(dataset=tag,detector=d,method=k,**stats(y,base,v,hard)))
            for f in (0,1):
                m=(base==f)&(v!=base)
                directions.append(dict(dataset=tag,detector=d,method=k,from_class=f,n=sum(m),correct=sum(m&(v==y)),harm=sum(m&(v!=y))))
            for src in sorted(set(g)):
                m=g==src
                per.append(dict(dataset=tag,source=src,detector=d,method=k,**stats(y[m],base[m],v[m],hard[m])))
        for u,v in [('five','control'),('randctrl','control'),('other6','plain_pooled'),('plain_pooled','control'),('budget5','agree5'),('five','agree5'),('plain_pooled','five'),('plain_pooled','only_ai')]+[('base',q) for q in pr if q!='base']:
            comp.append(dict(dataset=tag,detector=d,baseline=u,method=v,**compare(y,pr[u],pr[v])))
        for j,r in enumerate(rows):
            records.append(dict(detector=d,id=r['id'],**{k:v[j] for k,v in pr.items()}))
    for name,x in [('metrics',metrics),('pairs',comp),('sources',per),('cases',records),('directions',directions)]:
        dump(dest/(tag+'-control-'+name+'.csv'),x)
    print(tag,len(records))
if __name__=='__main__':
    for t in sys.argv[2:]:
        if t=='freeze':freeze(Path(sys.argv[1]))
        else:assess(Path(sys.argv[1]),t)
