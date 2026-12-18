from views import *
from real_review import distances,percentile
MODES=['target','random','all']
def normalize(z,common):
    return np.clip((z-np.asarray(common['loc'],np.float32))/np.asarray(common['scale'],np.float32),-8,8)
def vectors(z,ids,common):
    pool={mode:[] for mode in MODES}
    for j in range(0,len(z),64):
        a=normalize(z[j:j+64],common)
        n,t=a.shape[:2]
        g=a[:,:,:,:2].reshape(n,t,8,8,2)
        pad=np.pad(g,((0,0),(0,0),(1,1),(1,1),(0,0)),constant_values=np.nan)
        ctx=np.stack([pad[:,:,k:k+8,l:l+8] for k in range(3) for l in range(3) if (k,l)!=(1,1)])
        med=np.nanmedian(ctx,axis=0).reshape(n,t,64,2)
        target=np.argsort(-abs(a[:,:,:,:2]-med).sum(-1),axis=-1,kind='stable')[:,:,:16]
        rand=np.stack([np.random.default_rng(int(v[:16],16)^20261218).permutation(64)[:16] for v in ids[j:j+64]])[:,None,:]
        for mode,idx in [('target',target),('random',rand),('all',None)]:
            x=a[:,:,:,2:]
            if idx is not None:x=np.take_along_axis(x,idx[:,:,:,None],axis=2)
            pool[mode].append(np.median(x,axis=2))
    return {k:np.concatenate(v) for k,v in pool.items()}
def robust(a):
    loc=np.median(a,axis=0)
    return loc,np.maximum(np.median(abs(a-loc),axis=0)*1.4826,.001)
def fit(real,common):
    loc,sd=robust(real)
    x=np.clip((real-loc)/sd,-4,4)
    precision=np.stack([np.linalg.inv(.75*(q.T@q/len(q))+.25*np.eye(q.shape[1])) for q in x.transpose(1,0,2)])
    model=dict(**common,centers=loc.tolist(),scales=sd.tolist(),precision=precision.tolist(),
               offset=[0.]*len(OPS),spread=[1.]*len(OPS),views=OPS)
    ds=np.stack([distances(real[:,k],model)[:,k] for k in range(len(OPS))],axis=1)
    a,b=robust(ds)
    model.update(offset=a.tolist(),spread=b.tolist())
    return model
def prepare(s):
    dest=s/'results';dest.mkdir(exist_ok=True)
    z=np.load(s/'real-z.npy')
    rows=read(s/'real.csv')
    assert len(set(t['id'] for t in rows))==len(rows)==1000
    loc,scale=robust(z[:,0].reshape(-1,13))
    common=dict(loc=loc.tolist(),scale=scale.tolist(),mode='full')
    v=vectors(z,[r['id'] for r in rows],common)
    np.savez_compressed(dest/'real-vectors.npz',**v)
    for mode in MODES:
        model=fit(v[mode],common)
        p=dest/('real-'+mode+'.json')
        p.write_text(json.dumps(model,indent=2),encoding='utf8',newline='\n')
        print(mode,sha(p.read_bytes()),flush=True)
    # Historical labels are isolated in this comparator. No supervised parameters enter fit().
    import shutil
    shutil.copy2(dest/'real-target.json',Path(__file__).with_name('real.json'))
def evalvec(s,tag):
    dest=s/'results'
    models={k:json.loads((dest/('real-'+k+'.json')).read_text()) for k in MODES}
    common=models['target']
    ids=[r['id'] for r in read(s/(tag+'.csv'))]
    z=np.load(s/(tag+'-z.npy'))
    v=vectors(z,ids,common)
    assert len(ids)==len(z)
    a=distances(v['target'],common)
    scores={'real':a.min(-1),'native':a[:,:,0],'oracle':np.diagonal(a,axis1=1,axis2=2),'nearest':a.argmin(-1)}
    for k in ['random','all']:scores[k]=distances(v[k],models[k]).min(-1)
    old=json.loads(Path(__file__).with_name('sparse.json').read_text())
    for d in ['bfree','drct']:
        h=old[d]['full']
        assert np.allclose(h['loc'],common['loc']) and np.allclose(h['scale'],common['scale'])
        scores['old_'+d]=v['target']@np.array(h['w'][1:])
    dump(dest/(tag+'-evidence.csv'),[dict(id=k,view=op,**{name:v[i,j] for name,v in scores.items()})
          for j,op in enumerate(OPS) for i,k in enumerate(ids)])
    print('evidence',tag,len(ids))
if __name__=='__main__':
    for tag in sys.argv[2:]:
        if tag=='fit':prepare(Path(sys.argv[1]))
        else:evalvec(Path(sys.argv[1]),tag)
