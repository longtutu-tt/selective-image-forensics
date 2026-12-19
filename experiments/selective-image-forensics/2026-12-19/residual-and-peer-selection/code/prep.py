from dataset import *
from peer import D
import pandas as pd,shutil
s=Path(sys.argv[1]);p=s.parent/'phase5';a=s/'bank';sel=[]
for k,filename in [('h','new'),('i','i-scores')]:
    lab=pd.read_csv(p/f'data/{k}.csv');fr=pd.read_csv(p/f'data/{filename}.csv.gz')
    mat=fr.pivot(index=['id','view'],columns='det',values='first')
    lab['order']=lab.id.map(lambda i:sha(('peer6'+i).encode()))
    for j,r in enumerate(lab.sort_values('order').iloc[:256].to_dict('records')):
        view=['native','unknown','recode'][j%3]
        z=mat.loc[(r['id'],view)]
        sel.append(dict(tag=k,rank=j,view=view,**r,**{d:z[d] for d in D}))
pd.DataFrame(sel).sort_values(['rank','tag']).to_csv(a/'calibration.csv',index=False)
shutil.copyfile(p/'results/residual.npz',a/'fifth.npz')
np.save(a/'constant.npy',np.load(p/'results/all-side.npz')['bias'])
for k in 'jk':
    for name in ['','-chain','-hashes']+['-'+d for d in D]:
        src=s/(k+name+'.csv')
        shutil.copyfile(src,a/(k+(name or '-source')+'.csv'))
ids=[set(pd.read_csv(a/f'{k}.csv').id) for k in ['stream','known','ext','h','i','j','k']]
assert len(set.union(*ids))==sum(map(len,ids))
assert not (history(s)&(ids[-1]|ids[-2]))
print('ids',list(map(len,ids)))
