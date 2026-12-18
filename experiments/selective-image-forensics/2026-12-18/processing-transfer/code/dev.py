from views import *
def main(s,cache):
    p=s.parent/'phase2'
    chosen={r['id'] for r in read(p/'results/development.csv') if r['kind']=='fit'}
    rows=[dict(id=r['id'],src=r['dataset'],y=r['y']) for r in read(s.parent/'manifest.csv')[:4000] if r['id'] in chosen]
    assert len(rows)==len(chosen)==240
    bank={}
    for cohort,kind,buf in blobs(cache):
        if cohort!='A':break
        if kind!='rgb':buf=decode(buf)[0]
        k=sha(buf)
        if k in chosen:bank[k]=buf
    assert len(bank)==240
    with (s/'dev.rgb').open('wb') as f:
        for r in rows:f.write(bank[r['id']])
    dump(s/'dev.csv',rows)
    create(s,'dev')
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
