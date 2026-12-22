"""Recompute matched controls without overwriting baseline assets."""
import pickle,time
import numpy as np
from revision_common import *

def main():
    sv=load_source_views('pebigg',with_ids=True)
    ids={k:(v['sample_id'][:len(v['clean'])//2],v['sample_id'][len(v['clean'])//2:]) for k,v in sv.items()}
    bundles={};meta=[]
    for cv in ['historical','photo_grouped']:
        for prefix in ['pebigg','pe']:
            t=time.time();print('Fitting',cv,prefix,flush=True)
            if '--reuse-fits' in sys.argv:
                m=models()[(cv,prefix)]
            else:
                m=fit_loso_calibrators(prefix,see(prefix),subset_ids_by_src=ids,photo_group_cv=(cv=='photo_grouped'))
            bundles[(cv,prefix)]=m
            for excl,mp in m.items():
                c=mp['calibrator']
                meta.append(dict(validation=cv,backbone=prefix,excluded=excl or 'none',n_fit=len(mp['fold_a_photo_ids']),n_cal=mp['n_cal'],r2=c.val_r2,temperature=c.lam,ridge=c.eta,n_prototypes=c.n_prototypes,elapsed_s=time.time()-t))
            print('Fitted',prefix,round(time.time()-t,2),'s',flush=True)
    with (REV/'private/models.pkl').open('wb') as f:pickle.dump(bundles,f)
    np.savez_compressed(REV/'private/calibration_ids.npz',**{k+'_'+fold:v[i] for k,v in ids.items() for i,fold in enumerate(['A','B'])})
    if '--reuse-fits' not in sys.argv:writecsv('fit_metadata.csv',meta)
    rows=[];quantiles=[];stress=[];snap={}
    for (cv,prefix),bundle in bundles.items():
        for suite in SUITES+CF_SUITES:
            mp=bundle[SUITE_EXCLUDE.get(suite)];forbidden=set(mp['fold_a_photo_ids'])|set(mp['cal_photo_ids'])
            d=dataset(prefix,suite,forbidden)
            for name,a in [('Raw',0.),('Half',.5),('DiffCal',1.)]:
                cb=score(mp,mp['Z_cal'],a);s=score(mp,d['z_5crop'],a)
                snap[f'{cv}_{prefix}_{suite}_{name}']=s
                snap[f'{cv}_{prefix}_{suite}_y']=d['label']
                for kind in ['Pool','Grp']:
                    for alpha in [.05,.01]:
                        tau=threshold(cb,mp['cal_src_tags'],kind,alpha)
                        rows.append(dict(validation=cv,backbone=prefix,suite=suite,method=name,calibration=kind,alpha=alpha,threshold=tau,**metrics(d['label'],s,tau)))
            if suite=='cf_webp50':
                for name,a in [('Raw',0.),('Half',.5),('DiffCal',1.)]:
                    cb=score(mp,mp['Z_cal'],a)
                    for kind in ['Pool','Grp']:
                        for alpha in [.05,.01]:
                            def oldq(v):return np.quantile(v,min(1,np.ceil((len(v)+1)*(1-alpha))/len(v)),method='higher')
                            old=oldq(cb) if kind=='Pool' else max(oldq(cb[mp['cal_src_tags']==g]) for g in np.unique(mp['cal_src_tags']))
                            new=threshold(cb,mp['cal_src_tags'],kind,alpha)
                            quantiles.append(dict(validation=cv,backbone=prefix,method=name,calibration=kind,alpha=alpha,old_threshold=old,new_threshold=new,old_fpr=float(np.mean(snap[f'{cv}_{prefix}_{suite}_{name}']>old)),new_fpr=float(np.mean(snap[f'{cv}_{prefix}_{suite}_{name}']>new))))
        # Two declared fixed maps test the headline under consistent conditions.
        for excl in [None,'laion5b']:
            mp=bundle[excl]
            real=dataset(prefix,'cf_webp50')['z_5crop'];fake=dataset(prefix,'wildfake_chain');fake=fake['z_5crop'][fake['label']==1]
            for name,a in [('Raw',0.),('Half',.5),('DiffCal',1.)]:
                for kind in ['Pool','Grp']:
                    tau=threshold(score(mp,mp['Z_cal'],a),mp['cal_src_tags'],kind)
                    fpr=float(np.mean(score(mp,real,a)>tau));tpr=float(np.mean(score(mp,fake,a)>tau))
                    stress.append(dict(validation=cv,backbone=prefix,excluded=excl or 'none',method=name,calibration=kind,n_real=len(real),n_fake=len(fake),fpr=fpr,tpr=tpr,ppv5=ppv_at_pi(tpr=tpr,fpr=fpr,pi=.05),traffic='real CF-WebP50; generated WF-Chain; pi=5%; hypothetical'))
    writecsv('matched_controls.csv',rows);writecsv('quantile_changes.csv',quantiles);writecsv('consistent_ppv.csv',stress)
    np.savez_compressed(REV/'private/evaluation_scores.npz',**snap)
    print('Finished matched controls',len(rows),'rows',flush=True)

if __name__=='__main__':main()
