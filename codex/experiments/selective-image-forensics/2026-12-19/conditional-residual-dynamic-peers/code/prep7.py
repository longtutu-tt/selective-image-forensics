from pathlib import Path
import sys,shutil,numpy as np,pandas as pd,hashlib
from peer import D
s=Path(sys.argv[1]);a=s/'bank';t=s.parent/'phase6/bank'
if 'scores' in sys.argv:
    for k in 'mn':
        for d in D:shutil.copyfile(s/f'{k}-{d}.csv',a/f'{k}-{d}.csv')
    sys.exit()
for k in 'hi':
    tmp=pd.read_csv(s.parent/'phase5/data'/('new.csv.gz' if k=='h' else 'i-scores.csv.gz'))
    b=tmp[tmp.view!='webp'].pivot(index=['id','view'],columns='det',values='first')
    ids=pd.read_csv(a/f'{k}.csv').id
    b=b.loc[pd.MultiIndex.from_product([ids,['native','unknown','recode']],names=['id','view'])]
    np.save(a/f'{k}-P.npy',b[D].to_numpy().reshape(len(ids),3,4))
for k in 'jk':
    ids=pd.read_csv(a/f'{k}.csv').id
    b=[]
    for d in D:
        df=pd.read_csv(t/f'{k}-{d}.csv')
        assert np.array_equal(df.id,np.tile(ids,3)) and np.array_equal(df.view,np.repeat(['native','unknown','recode'],len(ids)))
        b.append(df.p.to_numpy().reshape(3,-1).T)
    np.save(a/f'{k}-P.npy',np.stack(b,2))
shutil.copyfile(t/'calibration.csv',a/'prior.csv')
shutil.copyfile(t.parent/'results/raw39.npz',a/'prior39.npz')
print('prepared')
