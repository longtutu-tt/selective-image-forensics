"""Repeated photo splits on existing data. These are not new platform cohorts."""
import time
import numpy as np
from revision_common import *
from run_kill_tests import _load
from eval_step1_continuous_cal import DifferentialContinuousCalibrator

def arrays(prefix,sv,fa,grid_override=None):
    proto=np.load(ROOT/'features'/f'{prefix}_proto_fmt.npz')
    grid=proto['z_grid'].astype(float) if grid_override is None else grid_override
    base=see(prefix)
    see_u=base if grid_override is None else SeeCalibrator(grid,list(proto['cond_names']),base.w_unit)
    d=grid.shape[-1];zr=grid[:,see_u.ref_idx,:]
    src=[np.repeat(zr[:,None,:],grid.shape[1],axis=1).reshape(-1,d)]
    dst=[grid.reshape(-1,d)];cl=[zr];dc=[];za=[dst[0]]
    gr=[np.repeat(np.array([f'prototype_photo_{i}' for i in range(len(zr))]),grid.shape[1])]
    for k,v in sv.items():
        ix=fa[k];zc=v['clean'][ix];cl.append(zc);za.append(zc)
        for vn in ['proc','comp1','comp2']:
            src.append(zc);dst.append(v[vn][ix]);za.append(dst[-1]);gr.append(v['sample_id'][ix])
            if vn!='proc':dc.append(dst[-1]-zc)
        src.append(v['comp1'][ix]);dst.append(v['comp2'][ix]);gr.append(v['sample_id'][ix])
    return dict(see_ref=see_u,z_grid=grid,z_fit_src=np.vstack(src),z_fit_dst=np.vstack(dst),z_clean_unique=np.vstack(cl),d_comp=np.vstack(dc),z_all_fold_a=np.vstack(za),validation_groups=np.concatenate(gr))

def main():
    rows=[];summ=[]
    for prefix,trials in [('pebigg',30),('pe',50)]:
        sv=load_source_views(prefix,with_ids=True)
        if prefix=='pe':
            sg=load_source_views('pebigg',with_ids=True)
            sv={k:{a:(b[np.isin(v['sample_id'],sg[k]['sample_id'])] if len(b)==len(v['sample_id']) else b) for a,b in v.items()} for k,v in sv.items()}
        test={suite:_load(prefix,suite)['z_5crop'] for suite in CF_SUITES}
        for trial in range(trials):
            started=time.time();rng=np.random.default_rng(8000+trial)
            fa={};fb={}
            for k,v in sv.items():
                perm=rng.permutation(len(v['clean']));h=len(perm)//2;fa[k]=perm[:h];fb[k]=perm[h:]
            args=arrays(prefix,sv,fa);cal=DifferentialContinuousCalibrator(**args)
            rng=np.random.default_rng(9000+trial);z=[];tags=[]
            for k,v in sv.items():
                # iid views within each source, without fixed view counts.
                vi=rng.integers(0,4,len(fb[k]));bank=np.stack([v[n][fb[k]] for n in ['clean','proc','comp1','comp2']],axis=1)
                z.append(bank[np.arange(len(vi)),vi]);tags.extend([k]*len(vi))
                assert set(v['sample_id'][fa[k]]).isdisjoint(v['sample_id'][fb[k]])
            z=np.vstack(z);tags=np.array(tags);cb=cal.score_all(z)
            for method,a in [('Raw',0.),('Half',.5),('DiffCal',1.)]:
                scb=cb['raw']-a*cb['offset_b']
                for kind in ['Pool','Grp']:
                    tau=threshold(scb,tags,kind)
                    fprs=[]
                    for suite,zt in test.items():
                        sc=cal.score_all(zt);fpr=float(np.mean(sc['raw']-a*sc['offset_b']>tau));fprs.append(fpr)
                        rows.append(dict(backbone=prefix,trial=trial,method=method,calibration=kind,suite=suite,fpr=fpr))
                    rows.append(dict(backbone=prefix,trial=trial,method=method,calibration=kind,suite='CF-Max',fpr=max(fprs)))
            writecsv('stability_trials.csv',rows)
            print(prefix,trial+1,'/',trials,'seconds',round(time.time()-started,2),flush=True)
    for prefix,trials in [('pebigg',30),('pe',50)]:
        for method in ['Raw','Half','DiffCal']:
            for kind in ['Pool','Grp']:
                for suite in CF_SUITES+['CF-Max']:
                    v=np.array([r['fpr'] for r in rows if (r['backbone'],r['method'],r['calibration'],r['suite'])==(prefix,method,kind,suite)])
                    summ.append(dict(backbone=prefix,method=method,calibration=kind,suite=suite,n_trials=len(v),mean=float(v.mean()),std=float(v.std()),p95=float(np.percentile(v,95)),maximum=float(v.max()),fraction_above_5=float(np.mean(v>.05))))
    writecsv('stability_summary.csv',summ)

if __name__=='__main__':main()
