import json
import numpy as np
from scipy.stats import hypergeom
from revision_common import *

def main():
    bs=models();z=np.load(ROOT/'features/real_wechat_200_all_models.npz')['pebigg_wx']
    manifest=json.loads((ROOT/'data/real_wechat_200/matched_manifest.json').read_text('utf8'));y=np.array([r['label'] for r in manifest]);real=np.flatnonzero(y==0);fake=np.flatnonzero(y==1)
    splits=[np.random.default_rng(20261222+i).permutation(real) for i in range(50)]
    rows=[];summ=[];exact=[]
    for cv in ['historical','photo_grouped']:
        mp=bs[(cv,'pebigg')][None]
        for method,a in [('Raw',0.),('Half',.5),('DiffCal',1.)]:
            scores=score(mp,z,a);cal=score(mp,mp['Z_cal'],a)
            for kind in ['Pool','Grp','WechatOnly']:
                for n in [0,25,40]:
                    if kind=='WechatOnly' and n==0:continue
                    sub=[]
                    for i,perm in enumerate(splits):
                        held=np.setdiff1d(real,perm[:n]);platform=conformal_quantile(scores[perm[:n]],.05) if n else -np.inf
                        base=threshold(cal,mp['cal_src_tags'],kind) if kind!='WechatOnly' else -np.inf
                        tau=max(base,platform);fpr=float(np.mean(scores[held]>tau));tpr=float(np.mean(scores[fake]>tau))
                        r=dict(validation=cv,method=method,calibration=kind,n_platform=n,split=i,n_real_test=len(held),n_fake_test=len(fake),fpr=fpr,tpr=tpr);rows.append(r);sub.append(r)
                    summ.append(dict(validation=cv,method=method,calibration=kind,n_platform=n,splits=50,mean_fpr=float(np.mean([r['fpr'] for r in sub])),mean_tpr=float(np.mean([r['tpr'] for r in sub])),fraction_fpr_above5=float(np.mean([r['fpr']>.05 for r in sub]))))
        for n,j in [(25,25),(40,39),(40,40)]:
            for method,a in [('Raw',0.),('Half',.5),('DiffCal',1.)]:
                s=score(mp,z,a);sr=s[real];sf=s[fake]
                below_fake=np.sum(sr[:,None]<sf[None,:],axis=0)
                expected_tpr=float(hypergeom.sf(j-1,len(real),below_fake,n).mean())
                below_real=np.sum(sr[:,None]<sr[None,:],axis=0)
                expected_fpr=float(hypergeom.sf(j-1,len(real)-1,below_real,n).mean())
                exact.append(dict(validation=cv,method=method,n_platform=n,ascending_rank=j,expected_fpr=expected_fpr,expected_tpr=expected_tpr,n_real_total=len(real),n_fake=len(fake),averaging='all equiprobable no-replacement calibration subsets; conditional on this cohort'))
    writecsv('wechat_paired_splits.csv',rows);writecsv('wechat_paired_summary.csv',summ);writecsv('wechat_exact_averages.csv',exact)
    print('WeChat paired split rows',len(rows),flush=True)

if __name__=='__main__':main()
