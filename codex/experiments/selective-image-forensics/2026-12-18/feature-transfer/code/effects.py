"""Compare aligned target features, within-image distortions and repeated scene identifiers."""
from build import *
from paired import views
from scipy.stats import rankdata
def diff(y,x):
    k=y.sum()
    return (rankdata(x)[y==1].sum()-k*(k+1)/2)/(k*(len(y)-k))
def estimate(z,ref,dt,ids=None):
    loc,scale=ref
    st=np.clip((z-loc)/scale,-8,8)
    med,dx,allp=context(st)
    if ids is None:ids=np.argsort(-dx,axis=1,kind='stable')[:,:16]
    err=np.abs(st[:,:,2:]-allp[-1]).mean(2)
    part=np.median(np.take_along_axis(err,ids,axis=1),axis=1)
    return part,ids
def trial(s,tag):
    data=read(s/(tag+'-rows.csv'))
    orig=np.load(s/(tag+'-z.npy'))
    seq=views[:orig.shape[1]]
    ref=(np.array(OLD['bfree']['loc'],'f'),np.array(OLD['bfree']['scale'],'f'))
    dfs=[]
    for i in range(0,len(data),80):
        z=orig[i:i+80];items=data[i:i+80]
        fixed=estimate(z[:,0],ref,0)[1]
        for j,k in enumerate(seq):
            curr=z[:,j]
            observed,ids=estimate(curr,ref,0)
            anchored=estimate(curr,ref,0,fixed)[0]
            for q,t in enumerate(items):
                if tag=='effects':
                    g=t['dataset'];y=int(t['y']);scene=t['id']
                else:
                    g=t['gen'];y=int(g!='real');scene=t['scene']
                dfs.append(dict(group=g,y=y,scene=scene,id=t['id'],view=k,raw=float(observed[q]),
                         fixed=float(anchored[q]),overlap=len(set(ids[q])&set(fixed[q]))))
    dump(s/'results'/(tag+'-long.csv'),dfs)
    return dfs
def scan(s):
    d=trial(s,'effects');q=trial(s,'scenes');out=s/'results'
    age=[];pair=[];drift=[]
    rng=np.random.default_rng(SEED)
    timeline=['native','jpeg95','jpeg75','resize384','resize256','resize384_jpeg95']
    # Repeated draws are paired by image, within dataset and label.
    for g in SOURCES[:3]:
        scores=[v for v in d if v['group']==g]
        native=[v for v in scores if v['view']=='native']
        y=np.array([v['y'] for v in native])
        assert len(native)==240
        for mode in ['raw','fixed']:
            orig=np.array([v[mode] for v in native])
            def gap(x):return np.median(x[y==1])-np.median(x[y==0])
            g0=gap(orig)
            perm=[rng.choice(np.flatnonzero(y==t),size=(4000,120)) for t in [0,1]]
            def draw(x):return np.median(x[perm[1]],axis=1)-np.median(x[perm[0]],axis=1)
            init=draw(orig)
            for view in timeline:
                t=[v for v in scores if v['view']==view]
                assert [v['id'] for v in t]==[v['id'] for v in native]
                vals=np.array([v[mode] for v in t])
                delta=draw(vals)
                age.append(dict(source=g,method=mode,view=view,real_n=sum(y==0),fake_n=sum(y==1),
                    med_real=np.median(vals[y==0]),med_fake=np.median(vals[y==1]),gap=gap(vals),
                    lo=np.quantile(delta,.025),hi=np.quantile(delta,.975),auc=diff(y,vals),
                    shift=gap(vals)-g0,shift_lo=np.quantile(delta-init,.025),shift_hi=np.quantile(delta-init,.975),
                    mean_common_tiles=np.mean([v['overlap'] for v in t])))
    for gen in sorted(set(v['group'] for v in q)-{'real'}):
        for mode in ['raw','fixed']:
            save0=None
            for view in timeline[:4]:
                real={v['scene']:v[mode] for v in q if v['view']==view and v['group']=='real'}
                fake={v['scene']:v[mode] for v in q if v['view']==view and v['group']==gen}
                ix=sorted(fake)
                x=np.array([fake[k]-real[k] for k in ix])
                assert len(x)==100
                if save0 is None:save0=x
                samples=rng.choice(x,(4000,len(x)))
                lo,hi=np.quantile(np.median(samples,axis=1),[.025,.975])
                pair.append(dict(gen=gen,method=mode,view=view,n=len(ix),gap=np.median(x),positive=sum(x>0),
                    lo=lo,hi=hi,flipped=sum((x>0)!=(save0>0)),mean=np.mean(x)))
    plan=json.loads((out/'frozen.json').read_text())
    z=np.load(s/'effects-z.npy')
    rr=read(s/'effects-rows.csv')
    for det in DETS:
        for method in ['plain_pooled','stable_pooled']:
            h=plan[det][method]; ww=np.array(h['w'][1:])
            v0=None
            for i,view in enumerate(timeline):
                v=np.concatenate([raw_vector(z[j:j+100,i]) for j in range(0,len(z),100)])
                if v0 is None:v0=v
                t=(v-v0)@ww
                for lab in ['0','1']:
                    x=t[[r['y']==lab for r in rr]]
                    drift.append(dict(detector=det,method=method,view=view,label=lab,n=len(x),
                           rms=np.sqrt(np.mean(x*x)),mae=np.mean(abs(x))))
    for k,x in [('paired_treatment',age),('scene_pairs',pair),('oldB_drift',drift)]:dump(out/(k+'.csv'),x)

if __name__=='__main__':scan(Path(sys.argv[1]))
