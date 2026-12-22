from dataset import *
from probe import descriptor
import shutil
def take(b):return sha(b),descriptor(b)
if __name__=='__main__':
    s=Path(sys.argv[1]);a=s/'bank';rows=read(s/'l-hashes.csv');xs=[]
    with ProcessPoolExecutor(5) as pool,(s/'l-views.rgb').open('rb') as f:
        for start in range(0,len(rows),150):
            for r,(idx,x) in zip(rows[start:start+150],pool.map(take,(f.read(STEP) for _ in rows[start:start+150]),chunksize=6),strict=True):
                assert r['recode']==idx;xs.append(x)
    np.save(a/'l.npy',np.stack(xs))
    for m in ['','-hashes','-chain']:shutil.copyfile(s/f'l{m}.csv',a/f'l{m}.csv')
    print('L',len(xs))
