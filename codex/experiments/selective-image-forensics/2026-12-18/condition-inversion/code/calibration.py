from views import *
def convert(task):
    f,hashes=task
    raw=f.read_bytes()
    xs=[]
    for k in OPS:
        x=process(raw,k)
        assert sha(x)==hashes[k]
        xs.append(x)
    return xs
def make(s):
    t=s.parent/'phase3'
    rows=read(t/'real.csv');h=read(t/'real-hashes.csv')
    take=[]
    for g in sorted(set(r['src'] for r in rows)):
        ids=sorted([j for j,r in enumerate(rows) if r['src']==g],key=lambda j:sha(('cal4'+rows[j]['id']).encode()))
        take.extend(ids[:40])
    dump(s/'cal.csv',[rows[i] for i in take])
    dump(s/'cal-hashes.csv',[h[i] for i in take])
    with (s/'cal-views.rgb').open('wb') as o,ProcessPoolExecutor(5) as pool:
        for j,xs in enumerate(pool.map(convert,[(s.parent/'phase2/train'/rows[i]['id'],h[i]) for i in take],chunksize=2)):
            for k,x in enumerate(xs):
                o.seek((k*len(take)+j)*STEP);o.write(x)
    print('calibration',len(take),flush=True)
if __name__=='__main__':make(Path(sys.argv[1]))
