"""Read-only quantitative replay from distributed predictions, with no original pixels or GPU."""
import csv,sys,json,hashlib
from pathlib import Path
import numpy as np
def read(f):
    with f.open(encoding='utf8',newline='') as x:return list(csv.DictReader(x))
def run(root):
    s=root/'results'
    if (root/'SHA256SUMS.txt').is_file():
        for line in (root/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
            h,f=line.split('  ',1);assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,f
    total=0;unique=set();tested=set();seen=0
    ds=['bfree','drct','dda','resnetnd']
    ops=['native','jpeg95','jpeg75','jpeg50','webp75','resize','crop','blur','sharpen','chain']
    for tag in ['fresh','bench','small','known']:
        labels=read(root/(tag+'.csv'))
        n=len(labels);Y=np.array([int(x['y']) for x in labels],int)
        assert Y.sum()*2==n
        ids=[x['id'] for x in labels]
        assert len(ids)==len(set(ids)) and unique.isdisjoint(ids)
        unique.update(ids)
        methods=read(s/(tag+'-metrics.csv'))+read(s/(tag+'-flex-metrics.csv'))+read(s/(tag+'-route-metrics.csv'))
        data={(r['det'],r['view'],r['method']):r for r in methods if int(r.get('budget','30'))==30}
        pre={}
        for d in ds:
            rows=read(root/f'{tag}-{d}.csv')
            assert [r['id'] for r in rows]==ids*10 and len(rows)==n*10
            for j,k in enumerate(ops):
                chunk=rows[j*n:(j+1)*n]
                assert all(r['view']==k for r in chunk)
                pre[d,k]=np.array([float(r['p']) for r in chunk])
        seen+=n*10*len(ds)
        order=json.loads((s/'route-order.json').read_text())
        main_known=set()
        for suffix in ['cases','flex-cases','route-cases']:
            tab=read(s/(tag+'-'+suffix+'.csv'))
            index={}
            for r in tab:
                if r['view'] in ops:index.setdefault((r['det'],r['view']),[]).append(r)
            for (d,view),rows in index.items():
                assert [r['id'] for r in rows]==ids
                score=pre[d,view]
                b=(score>=.5).astype(int)
                top=np.argsort(abs(score-.5),kind='stable')[:int(n*.3+.5)]
                mask=np.isin(np.arange(n),top)
                if suffix=='cases':
                    assert [int(r['sent']) for r in rows]==mask.astype(int).tolist()
                    assert all(float(r['p'])==score[i] for i,r in enumerate(rows))
                outputs=order if suffix=='route-cases' else [k for k in rows[0] if k not in ['id','p','det','view','sent','y']]
                for j,key in enumerate(outputs):
                    if suffix=='route-cases':q=np.array([int(r['decisions'][j]) for r in rows])
                    else:q=np.array([int(r[key]) for r in rows])
                    r=data[d,view,key]
                    assert (np.isin(q,[0,1])).all()
                    fp=sum((q==1)&(Y==0));fn=sum((q==0)&(Y==1))
                    fixed=sum((q==Y)&(b!=Y));broken=sum((q!=Y)&(b==Y))
                    for k,v in [('fp',fp),('fn',fn),('fixed',fixed),('broken',broken),('net',fixed-broken)]:assert int(r[k])==v,(tag,view,d,key,k)
                    assert abs(float(r['ba'])-1+(fp+fn)/n)<1e-9
                    assert abs(float(r['gain_pp'])-100*(fixed-broken)/n)<1e-9
                    if key not in ['helper','full_avg','single']:assert not np.any(q[~mask]!=b[~mask])
                    if suffix=='cases' or key.endswith('_K') or key in ['cap_real','cap_pair','cap_old','anchor','anchor_rank','oriented']:
                        assert b.sum()==q.sum()
                    if key=='single':
                        aux=pre['bfree' if d=='dda' else 'dda',view]
                        u=np.clip(score,1e-6,1-1e-6);v=np.clip(aux,1e-6,1-1e-6)
                        z=np.log(u/(1-u))+.5*np.clip(np.log(v/(1-v)),-6,6)
                        expected=np.where((score>=.1)&(score<=.9),z>=0,b)
                        assert np.array_equal(expected,q)
                    total+=1;tested.add((tag,d,view,key));main_known.add((d,view,key))
        assert main_known==set(data)
        print(tag,n,'source images, all 40 conditions passed')
    print('score records',seen,'metric rows verified',total,'different images',len(unique))
    if (s/'intervals.csv').exists():
        lookup={(r['group'],r['det'],r['view'],r['method']):float(r['gain_pp']) for r in read(s/'overview.csv')}
        chk=0
        for r in read(s/'intervals.csv'):
            k=(r['group'],r['det'],r['view'],r['method'])
            if k not in lookup:continue
            val=lookup[k]-lookup[(*k[:-1],r['reference'])]
            assert abs(val-float(r['gain_pp']))<1.e-8,k
            chk+=1
        print('interval point estimates checked',chk)
if __name__=='__main__':run(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1])
