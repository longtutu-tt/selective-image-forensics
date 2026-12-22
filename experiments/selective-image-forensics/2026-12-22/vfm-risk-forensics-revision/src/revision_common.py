import csv,json,pickle,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,roc_curve
ROOT=Path('D:/research/vfm-risk-forensics')
REV=Path(__file__).resolve().parent.parent
OUT=REV/'results'
from run_kill_tests import SeeCalibrator,conformal_quantile,ppv_at_pi,_load
from eval_step1_continuous_cal import fit_loso_calibrators,load_source_views,group_conformal_quantile,tpr_at_exact_fpr
from run_full_benchmark import BINARY_SUITES,CF_SUITES,SUITE_EXCLUDE
SUITES=BINARY_SUITES+['openfake_reddit_cap1024','mllml_clean','mllml_matched768','mllml_chain']

def writecsv(name,rows):
    if not rows:return
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def writejson(name,x):
    (OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf8')
def see(prefix):
    direction=np.load(ROOT/'features'/f'{prefix}_say_directions.npz')['w_say'].astype(float)
    direction/=np.linalg.norm(direction)
    d=np.load(ROOT/'features'/f'{prefix}_proto_fmt.npz')
    return SeeCalibrator(d['z_grid'].astype(float),list(d['cond_names']),direction)
def models():
    with (REV/'private/models.pkl').open('rb') as f:return pickle.load(f)
def score(mp,z,strength=1.):
    d=mp['calibrator'].score_all(z)
    return d['raw']-strength*d['offset_b']
def threshold(s,g,kind,alpha=.05):
    return conformal_quantile(s,alpha) if kind=='Pool' else group_conformal_quantile(s,g,alpha)
def pauc(y,s):
    if len(np.unique(y))<2:return None
    x,t,_=roc_curve(y,s,drop_intermediate=False)
    # Integrate each ROC segment separately, preserving vertical jumps.
    # Collapsing duplicate FPR coordinates would overestimate step area.
    dx=np.diff(x);left=np.maximum(x[:-1],.01);right=np.minimum(x[1:],.05)
    keep=(dx>0)&(right>left)
    slope=np.diff(t)[keep]/dx[keep]
    tl=t[:-1][keep]+slope*(left[keep]-x[:-1][keep])
    tr=t[:-1][keep]+slope*(right[keep]-x[:-1][keep])
    return float(np.sum((right[keep]-left[keep])*(tl+tr)/2)/.04)
def metrics(y,s,tau):
    y=np.asarray(y);r=y==0;f=y==1
    fpr=float(np.mean(s[r]>tau))
    tpr=float(np.mean(s[f]>tau)) if np.any(f) else None
    return dict(n_real=int(r.sum()),n_fake=int(f.sum()),fpr=fpr,tpr=tpr,
        auc=float(roc_auc_score(y,s)) if np.any(f) else None,
        oracle_tpr_cap5=tpr_at_exact_fpr(y,s,.05) if np.any(f) else None,
        local_mean_tpr_1to5=pauc(y,s),ppv5=ppv_at_pi(tpr=tpr,fpr=fpr,pi=.05) if np.any(f) else None)
def dataset(prefix,suite,forbidden=()):
    d=_load(prefix,suite)
    if suite=='ai_vs_real':d['label']=(1-d['label']).astype(int)
    keep=~np.isin(d['sample_id'].astype(str),list(forbidden))
    if 'reddit' in suite:
        _,ix=np.unique(_load('pebigg',suite)['z_5crop'],axis=0,return_index=True)
        keep &= np.isin(np.arange(len(keep)),ix)
    return {k:v[keep] if isinstance(v,np.ndarray) and v.ndim and len(v)==len(keep) else v for k,v in d.items()}
