"""Outer photo folds refit covariance, prototypes, and solver on training photos only."""
import numpy as np
from sklearn.model_selection import KFold
from revision_common import *
from run_stability_revision import arrays
from eval_step1_continuous_cal import DifferentialContinuousCalibrator

def main():
    records=[];summ=[]
    for prefix in ['pebigg','pe']:
        sv=load_source_views(prefix,with_ids=True)
        sg=load_source_views('pebigg',with_ids=True)
        # Match the fixed Fold-A IDs used in the main paired controls.
        sv={g:{k:v[np.isin(x['sample_id'],sg[g]['sample_id'][:len(sg[g]['sample_id'])//2])] for k,v in x.items()} for g,x in sv.items()}
        grid=np.load(ROOT/'features'/f'{prefix}_proto_fmt.npz')['z_grid'].astype(float)
        folds={g:list(KFold(5,shuffle=True,random_state=20261222).split(x['clean'])) for g,x in sv.items()}
        gf=list(KFold(5,shuffle=True,random_state=20261222).split(grid))
        for fold in range(5):
            fa={g:f[fold][0] for g,f in folds.items()};fv={g:f[fold][1] for g,f in folds.items()}
            args=arrays(prefix,sv,fa,grid[gf[fold][0]]);cal=DifferentialContinuousCalibrator(**args)
            for g,x in sv.items():
                ix=fv[g];assert set(x['sample_id'][ix]).isdisjoint(x['sample_id'][fa[g]])
                src=[x['clean'][ix]]*3+[x['comp1'][ix]];dst=[x[v][ix] for v in ['proc','comp1','comp2','comp2']]
                zs=np.vstack(src);zd=np.vstack(dst);actual=(zd-zs)@cal.w
                predicted=cal.score_all(zd)['offset_b']-cal.score_all(zs)['offset_b']
                for a,p in zip(actual,predicted):records.append(dict(backbone=prefix,fold=fold,source=g,observed=float(a),predicted=float(p)))
            print('Outer fold',prefix,fold+1,'/5',flush=True)
    for prefix in ['pebigg','pe']:
        for g in ['all','coco','laion5b','aivr20k_real']:
            x=[r for r in records if r['backbone']==prefix and (g=='all' or r['source']==g)]
            y=np.array([r['observed'] for r in x]);p=np.array([r['predicted'] for r in x])
            summ.append(dict(backbone=prefix,source=g,n_pairs=len(y),outer_folds=5,r2=float(1-np.mean((p-y)**2)/np.var(y)),rmse=float(np.sqrt(np.mean((p-y)**2)))))
    writecsv('nested_photo_validation.csv',summ)

if __name__=='__main__':main()
