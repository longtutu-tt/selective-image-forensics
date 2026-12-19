"""Counterfactual evaluation only. Never imported by the policy."""
from views import *
from novel import novel
from lattice import project
import pandas as pd
def inspect(task):
    s,i,key,v,side,k=task
    with (s/'h-views.rgb').open('rb') as f:
        f.seek(i*STEP);a=f.read(STEP)
        f.seek((i+{'native':0,'unknown':1,'recode':2}[v]*480)*STEP);b=f.read(STEP)
    assert sha(a)==key
    ref=Image.frombytes('RGB',(256,256),(s/'ref'/key).read_bytes()) if v=='native' else novel(a,True)
    orig=Image.frombytes('RGB',(512,512),b)
    iv=Image.fromarray(project(b,int(side),k))
    def err(x):return float(np.mean((np.asarray(x.resize(ref.size,Image.Resampling.LANCZOS),float)-np.asarray(ref,float))**2))
    return dict(id=key,view=v,actual=ref.width,side=side,kernel=k,match=int(ref.width==side),regular=err(orig),inverse_mse=err(iv))
def analyze(s):
    out=s/'results'
    raw=pd.read_csv(s/'data/pixelcheck.csv')
    z=pd.read_csv(out/'decisions.csv.gz').query("tag=='h' and selected==1").copy()
    tr=pd.read_csv(out/'chosen.csv.gz').query("tag=='h'")
    a=z.merge(raw,on=['id','view'],validate='m:1').merge(tr[['id','view','det','adaptive']].rename(columns={'adaptive':'choice'}),on=['id','view','det'],validate='1:1')
    assert len(a)==576
    a['benefit']=a.regular-a.inverse_mse
    a['fix']=(a.inverse==a.y)&(a.base!=a.y)
    a['harm']=(a.inverse!=a.y)&(a.base==a.y)
    data=[]
    for v,f in a.groupby('view'):
        for sel,b in [('all',f),('selected_inverse',f[f.choice=='inverse'])]:
            for key,q in [('all',b),('pixel_better',b[b.benefit>1e-10]),('same_or_worse',b[b.benefit<=1e-10]),('side_correct',b[b.match==1])]:
                data.append(dict(view=v,selection=sel,subset=key,n=len(q),images=q.id.nunique(),fix=q.fix.sum(),harm=q.harm.sum(),net=q.fix.sum()-q.harm.sum(),avg_gain=q.benefit.mean()))
    df=pd.DataFrame(data);df.to_csv(out/'pixel-evidence.csv',index=False);print(df.round(3).to_string(index=False))
if __name__=='__main__':
    s=Path(sys.argv[1])
    if 'extract' in sys.argv:
        z=pd.read_csv(s/'data/new.csv.gz').query("side.notna()")
        if len(sys.argv)>3:sys.path.append(sys.argv[3])
        import pyarrow.parquet as pq
        (s/'ref').mkdir(exist_ok=True)
        lab=pd.read_csv(s/'h.csv')
        for part,g in lab.groupby('part'):
            sel=dict(zip(g.row,g.id));j=0
            for batch in pq.ParquetFile(s.parent/'phase3'/f'bench{part}.parquet').iter_batches(32):
                if j+batch.num_rows<min(sel):j+=batch.num_rows;continue
                for r in batch.to_pylist():
                    j+=1
                    if j in sel:
                        with Image.open(io.BytesIO(r['image']['bytes'])) as im:
                            ref=im.convert('RGB')
                            assert sha(ref.resize((512,512),Image.Resampling.BICUBIC).tobytes())==sel[j]
                            (s/'ref'/sel[j]).write_bytes(ref.tobytes())
                if j>=max(sel):break
        assert (z.groupby(['id','view']).side.nunique()==1).all()
        z=z.drop_duplicates(['id','view'])
        lookup={r['id']:i for i,r in enumerate(read(s/'h.csv'))}
        with ProcessPoolExecutor(4) as pool:
            rows=list(pool.map(inspect,[(s,lookup[r.id],r.id,r.view,r.side,r.kernel) for r in z.itertuples()],chunksize=5))
        dump(s/'data/pixelcheck.csv',rows)
    analyze(s)
