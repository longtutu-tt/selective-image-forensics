"""Recompute counts and paired point estimates from published decisions. Standard library only."""
import sys,csv,hashlib,math,statistics
from pathlib import Path
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def validate(folder):
    root=folder/'results'
    n=0;npair=0;keys=set()
    def same(r,k,a):
        assert math.isclose(float(r[k]),a,abs_tol=1e-10),(r,k,a)
    if (folder/'SHA256SUMS.txt').exists():
        for entry in (folder/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
            value,name=entry.split('  ',1)
            assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==value,name
    for tag in ['wild','extra','tellif','hold','holdjpg','oldB','seal']:
        main=read(root/(tag+'-cases.csv'))
        ids=[r['id'] for r in main if r['detector']=='bfree']
        assert len(ids)==len(set(ids))
        if tag not in ['oldB','holdjpg']:
            assert keys.isdisjoint(ids)
            keys.update(ids)
        for suffix in ['','-control','-gate','-swap']:
            stem=tag+suffix+'-'
            if not (root/(stem+'metrics.csv')).exists():continue
            cur=read(root/(stem+'cases.csv'))
            assert [(r['detector'],r['id']) for r in cur]==[(r['detector'],r['id']) for r in main]
            raw=[dict(a,**b) for a,b in zip(main,cur)]
            met=read(root/(stem+'metrics.csv'))
            mt={}
            for r in met:
                d=r['detector'];k=r['method'];g=r.get('group','all')
                z=[v for v in raw if v['detector']==d and (g=='all' or v['orig_format']==g)]
                alt=k in ['base92','first92','both92'];bt='base92' if alt else 'base'
                fp=fn=broken=fixed=sent=bad=real=0
                for v in z:
                    truth=int(v['y']);b=int(v[bt]);q=int(v[k]);h=int(v['hard92' if alt else 'hard'])
                    assert q in [0,1] and (q==b or h==1)
                    assert int(v['base'])==int(float(v['score'])>=.5)
                    real+=truth==0;fp+=truth==0 and q==1;fn+=truth==1 and q==0
                    fixed+=b!=truth and q==truth;broken+=b==truth and q!=truth;sent+=h;bad+=h and b!=truth
                fake=len(z)-real;ba=1-.5*(fp/real+fn/fake)
                for col,val in dict(fp=fp,fn=fn,net=fixed-broken,changes=fixed+broken,broken=broken,fixed=fixed,
                        sent=sent,sent_mistakes=bad,err=fp+fn,real=real,fake=fake,acc=1-(fp+fn)/len(z),ba=ba).items():same(r,col,val)
                mt[d,g,k]=(fp+fn,ba)
                n+=1
            for r in read(root/(stem+'pairs.csv')):
                d=r['detector'];g=r.get('group','all')
                u=mt[d,g,r['baseline']];v=mt[d,g,r['method']]
                same(r,'delta',u[0]-v[0]);same(r,'ba_diff',v[1]-u[1]);npair+=1
        print(tag,len(ids),'ok')
        extra=read(root/(tag+'-equalK-cases.csv'))
        assert [r['id'] for r in main]==[r['id'] for r in extra]
        for r in read(root/'equalK-metrics.csv'):
            if r['dataset']!=tag:continue
            data=[(int(a['y']),int(a['base']),int(b['k_'+r['method']]),int(a['hard'])) for a,b in zip(main,extra) if a['detector']==r['detector']]
            assert sum(v-b for y,b,v,h in data)==0 and all(h or b==v for y,b,v,h in data)
            same(r,'fp',sum((y==0 and v==1) for y,b,v,h in data))
            same(r,'fn',sum((y==1 and v==0) for y,b,v,h in data))
            same(r,'net',sum((y!=b)-(y!=v) for y,b,v,h in data));n+=1
    assert len(keys)==10355
    print('unique original external images',len(keys),'metric rows',n,'paired point estimates',npair)
    for name in ['classic','full','five']:
        print('median ms',name,statistics.median(float(r[name]) for r in read(root/'cpu-latency.csv')))
if __name__=='__main__':
    validate(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1])
