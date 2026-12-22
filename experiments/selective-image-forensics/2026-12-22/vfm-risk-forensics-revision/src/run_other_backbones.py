from sklearn.linear_model import LogisticRegression
import numpy as np
from revision_common import *
from run_kill_tests import _load
from audit_pebigg_reddit_mechanism import fit_35grid_variant

def main():
    common=load_source_views('pebigg',with_ids=True)
    ids={g:(x['sample_id'][:len(x['sample_id'])//2],x['sample_id'][len(x['sample_id'])//2:]) for g,x in common.items()}
    rows=[];meta=[]
    for prefix,mode in [('dino','probe'),('siglip2','say'),('siglip2','probe')]:
        grid=np.load(ROOT/'features'/f'{prefix}_proto_fmt.npz');zg=grid['z_grid'].astype(float)
        if mode=='say':w=np.load(ROOT/'features'/f'{prefix}_say_directions.npz')['w_say'].astype(float)
        else:
            if prefix=='dino':
                tr=_load(prefix,'openfake_train_clean');ta=_load(prefix,'openfake_train_aug')
                xt=np.vstack([tr['z_5crop'],ta['z_5crop']]);yt=np.r_[tr['label'],ta['label']]
            else:
                tr=_load(prefix,'openfake_train_sub');xt=tr['z_5crop'];yt=tr['label']
            w=LogisticRegression(C=1,max_iter=1000).fit(xt,yt).coef_[0].astype(float)
        w/=np.linalg.norm(w);see_u=SeeCalibrator(zg,list(grid['cond_names']),w)
        print('Fitting',prefix,mode,flush=True)
        bundles=fit_loso_calibrators(prefix,see_u,subset_ids_by_src=ids,photo_group_cv=True)
        sv=load_source_views(prefix,with_ids=True);gated={}
        for excl,mp in bundles.items():
            use_gate=(prefix=='siglip2' and mp['calibrator'].val_r2<.55)
            if use_gate:
                zclean=np.vstack([v['clean'][np.isin(v['sample_id'],mp['fold_a_photo_ids'])] for v in sv.values()])
                gated[excl]=fit_35grid_variant(zg,w,orth=True,z_sem_extra=zclean,orig_idx=see_u.ref_idx)
            meta.append(dict(backbone=prefix,mode=mode,excluded=excl or 'none',r2=mp['calibrator'].val_r2,fallback35=use_gate,n_fit=len(mp['fold_a_photo_ids']),n_cal=mp['n_cal'],validation='photo_grouped_solver_cv',supervised_direction=(mode=='probe')))
        for suite in SUITES+CF_SUITES:
            excl=SUITE_EXCLUDE.get(suite);mp=bundles[excl];d=dataset(prefix,suite,set(mp['fold_a_photo_ids'])|set(mp['cal_photo_ids']))
            for name,a in [('Raw',0.),('Half',.5),('DiffCal',1.)]:
                cb=score(mp,mp['Z_cal'],a);sc=score(mp,d['z_5crop'],a)
                for kind in ['Pool','Grp']:
                    for alpha in [.05,.01]:
                        tau=threshold(cb,mp['cal_src_tags'],kind,alpha)
                        rows.append(dict(backbone=prefix,direction=mode,suite=suite,method=name,calibration=kind,alpha=alpha,**metrics(d['label'],sc,tau)))
            if excl in gated:
                cb=gated[excl](mp['Z_cal'])[0];sc=gated[excl](d['z_5crop'])[0]
                for kind in ['Pool','Grp']:
                    for alpha in [.05,.01]:
                        rows.append(dict(backbone=prefix,direction=mode,suite=suite,method='Fallback35',calibration=kind,alpha=alpha,**metrics(d['label'],sc,threshold(cb,mp['cal_src_tags'],kind,alpha))))
        writecsv('other_backbones_controls.csv',rows);writecsv('other_backbones_fit.csv',meta)
        print('Finished',prefix,mode,flush=True)

if __name__=='__main__':main()
