from views import *
from micro import *
import pandas as pd
DETS=['drct','bfree','resnetnd','dda']
cols=['tag','view','det','id','y','first','base','side','kernel','fit','score_flip','score_inverse']
def prepare(s):
    t=s.parent/'phase3';f=s.parent/'phase4'
    o=s/'data';o.mkdir(exist_ok=True)
    a=pd.read_csv(f/'results/second-pass.csv.gz',float_precision='round_trip')[cols]
    a.to_csv(o/'older.csv.gz',index=False)
    for tag,df in a.groupby('tag',sort=False):
        folder=f if tag in ['ext','reserve'] else t
        labels=pd.read_csv(folder/f'{tag}.csv')
        labels[['id','y','src']].to_csv(o/f'{tag}.csv',index=False)
        ops=df.view.unique()
        for v in ops:
            for d in DETS:
                ss=df[(df.det==d)&(df.view==v)]
                assert np.array_equal(ss.id,labels.id)
        if tag=='reserve':
            a1=np.memmap(f/'reserve-views.rgb',mode='r',dtype='u1',shape=(3,400,STEP))
            zz=np.stack([[pixels_descriptor(b.tobytes()) for b in line] for line in a1]).transpose(1,0,2)
        else:zz=np.load(f/'data'/f'{tag}.npy')
        assert zz.shape==(len(labels),len(ops),39)
        np.save(o/f'{tag}.npy',zz.astype('f'))
    m=readmodel(f/'results/compact.npz')
    np.savez_compressed(o/'prior.npz',**{k:m[k] for k in ['loc','scale','postw','postb','temp','shift','maps','noise','head_native','bias']})
    old=Path('../third/release/results')
    raw=pd.read_csv(old/'methods.csv')
    z=raw[raw.method.isin(['single','confidence_10','pair_10','real_10','pair','real','random_10'])]
    z.to_csv(o/'historical.csv',index=False)
def new(s):
    o=s/'data';n=480
    lab=pd.read_csv(s/'h.csv')
    lab.to_csv(o/'h.csv',index=False);np.save(o/'h.npy',np.load(s/'h.npy').astype('f'))
    vals=[]
    for d in DETS:
        p=pd.read_csv(s/f'h-{d}.csv',float_precision='round_trip')
        assert len(p)==3*n and np.array_equal(p.id,np.tile(lab.id,3))
        p=p[['view','id','p']].rename(columns={'p':'first'}).assign(tag='h',det=d,y=np.tile(lab.y,3))
        p['base']=(p['first']>=.5).astype(int)
        m=pd.read_csv(s/f'check-{d}-meta.csv')
        rr=pd.read_csv(s/f'check-{d}-{d}.csv',float_precision='round_trip')
        assert len(rr)==3*len(m)==432 and np.array_equal(rr.id,np.tile(m.id,3))
        for op in ['flip','inverse','padonly']:
            m['score_'+op]=rr[rr.view==op].p.to_numpy()
        m=m.drop(columns='id').rename(columns={'origid':'id'})
        p=p.merge(m,how='left',on=['view','id'],validate='1:1')
        assert p.side.notna().sum()==144
        vals.append(p)
    pd.concat(vals).to_csv(o/'new.csv.gz',index=False)
    import shutil
    shutil.copyfile(s/'h-chain.csv',o/'h-chain.csv')
if __name__=='__main__':
    s=Path(sys.argv[1])
    if 'new' in sys.argv:new(s)
    else:prepare(s)
