from pathlib import Path
import shutil,sys,numpy as np,pandas as pd
def prepare(s):
    t=s.parent/'phase3';f=s.parent/'phase4';a=s/'data'
    for key,root in [('dev',t),('i',s)]:
        if key=='i' and 'dev' in sys.argv:return
        shutil.copyfile(root/f'{key}.csv',a/f'{key}.csv')
        shutil.copyfile(f/'data/dev.npy' if key=='dev' else s/'i.npy',a/f'{key}.npy')
        tabs=[];lab=pd.read_csv(a/f'{key}.csv')
        for d in ['drct','bfree','resnetnd','dda']:
            df=pd.read_csv(root/f'{key}-{d}.csv')
            assert len(df)==len(lab)*(10 if key=='dev' else 4)
            for v,g in df.groupby('view'):assert np.array_equal(g.id,lab.id)
            tabs.append(df[['id','view','p']].rename(columns={'p':'first'}).assign(det=d,tag=key))
        pd.concat(tabs).to_csv(a/f'{key}-scores.csv.gz',index=False)
    shutil.copyfile(s/'i-chain.csv',a/'i-chain.csv')
    seen=set()
    for key in ['dev','fresh','bench','small','known','stream','ext','reserve','h','i']:
        ids=set(pd.read_csv(a/f'{key}.csv').id)
        assert not ids&seen
        seen|=ids
    print('unique',len(seen))
if __name__=='__main__':prepare(Path(sys.argv[1]))
