"""Codec interventions on a frozen decision, no extra backbone call for veto."""
from test_heads import *
from paired import process,STEP
def recoded(s,tag,rows):
    if tag=='hold':
        assert [r['paired'] for r in read(s/'holdjpg.csv')]==[r['id'] for r in rows]
        return np.load(s/'holdjpg-z.npy')[:,0]
    path=s/(tag+'-q92.npy')
    if not path.exists():
        jobs=((r,('file',s/(tag+'.rgb'),i),['jpeg92']) for i,r in enumerate(rows))
        with ProcessPoolExecutor(6) as pool:
            z=np.stack([r[1][0] for r in pool.map(process,jobs,chunksize=4)])
            np.save(path,z)
    return np.load(path)
def run_gate(s,tag):
    out=s/'results'
    v,rows=dataset(s,tag)
    t=recoded(s,tag,rows)
    tx=np.vstack([raw_vector(t[i:i+128]) for i in range(0,len(rows),128)])
    y=np.array([int(r['label']) for r in rows])
    g=np.array([r['fmt'] for r in rows]); data=[];pairs=[];cases=[]
    for d in DETS:
        def model(p,a):
            h=abs(p-.5)<=OLD[d]['margin']
            diff=old_score(a,p,d)-OLD[d]['threshold']
            return np.where(h,diff>=0,p>=.5).astype('i'),h,diff
        p=np.array([float(r[d]) for r in rows])
        b=(p>=.5).astype('i')
        native,hard,post=model(p,v['target'])
        local=model(p,tx)[0]
        veto=np.where(native==local,native,b)
        count=np.sum(veto!=b)
        same=matched(native,b,post,hard,count)
        pr=dict(base=b,plain=native,local92=local,veto=veto,equal_count=same)
        hh=hard
        if tag=='hold':
            alt=read(s/'holdjpg-scores.csv')
            pp=np.array([float(r[d]) for r in alt])
            pr['base92']=(pp>=.5).astype('i')
            pr['first92'],hh,_=model(pp,v['target'])
            pr['both92']=model(pp,tx)[0]
            check=read(out/'holdjpg-cases.csv')
            assert np.array_equal(pr['both92'],[int(r['plain_pooled']) for r in check if r['detector']==d])
        for i,r in enumerate(rows):
            cases.append(dict(detector=d,id=r['id'],orig_format=g[i],hard92=int(hh[i]) if tag=='hold' else '',
                         **{k:t[i] for k,t in pr.items()}))
        for fmt in ['all','JPEG','PNG']:
            m=g==fmt if fmt!='all' else np.ones(len(y),bool)
            if len(set(y[m]))<2:continue
            for key,q in pr.items():
                alt=key in ['first92','base92','both92']
                data.append(dict(dataset=tag,group=fmt,detector=d,method=key,**stats(y[m],(pr['base92'] if alt else b)[m],q[m],(hh if alt else hard)[m])))
            tests=[('base','plain'),('base','veto'),('plain','veto'),('equal_count','veto'),('plain','local92')]
            if tag=='hold':tests.extend([('base92','both92'),('plain','first92'),('plain','both92'),('first92','both92'),('local92','both92'),('base','base92')])
            for j,k in tests:pairs.append(dict(dataset=tag,group=fmt,detector=d,baseline=j,method=k,**compare(y[m],pr[j][m],pr[k][m])))
    for key,vals in [('cases',cases),('pairs',pairs),('metrics',data)]:dump(out/(tag+'-gate-'+key+'.csv'),vals)
    print('gate',tag,len(rows),flush=True)
if __name__=='__main__':
    for t in sys.argv[2:]:run_gate(Path(sys.argv[1]),t)
