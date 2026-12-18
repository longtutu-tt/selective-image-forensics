"""Check plugin exchange decisions and scores against logged runs, including one raw-pixel replay."""
from build import *
from paired import STEP
import sparse,swap
def pieces(f,n):
    with f.open('rb') as b:
        for _ in range(n):yield b.read(STEP)
def main(s):
    out=s/'results';res=[]
    for t in ['wild','extra','tellif','hold','holdjpg','seal']:
        rows=read(out/(t+'-cases.csv'))
        ctrl=read(out/(t+'-swap-cases.csv'))
        z=np.load(s/(t+'-z.npy'))[:,0]
        for d in DETS:
            v=[r for r in rows if r['detector']==d]
            p=np.array([float(r['score']) for r in v])
            b=(p>=.5).astype(int);h=abs(p-.5)<=OLD[d]['margin']
            expected=np.array([int(r['swap']) for r in ctrl if r['detector']==d])
            cfg=sparse.params(d)
            if t=='seal':
                q=swap.apply_batch(cfg,p,pieces(s/(t+'.rgb'),len(p)))
            else:
                vec=np.vstack([raw_vector(z[i:i+100]) for i in range(0,len(z),100)])
                rank=expit(np.column_stack([lp(p),vec])@cfg['w']+cfg['b'])
                q=swap.exchange(b,h,rank)
            assert np.array_equal(q,expected)
            res.append(dict(dataset=t,detector=d,n=len(q),raw_pixels=int(t=='seal'),K=int(sum(b[h])),n_sent=int(sum(h)),mismatch=int(sum(q!=expected))))
    dump(out/'batch-check.csv',res)
    print('OK',sum(r['n'] for r in res))
if __name__=='__main__':main(Path(sys.argv[1]))
