import numpy as np
from revision_common import *
from run_kill_tests import _load

def main():
    bs=models();meta=np.load(ROOT/'features/mllml_meta.npz');rows=[];conf=[]
    for content in ['Texture','Structure','Hybrid']:
        for label in [0,1]:
            m=np.char.find(meta['source'].astype(str),content)>=0;m&=meta['label']==label
            for codec in ['JPEG','PNG']:conf.append(dict(content=content,label=label,codec=codec,n=int(np.sum(m&(meta['codec']==codec)))))
    rng=np.random.default_rng(20261222)
    for cv in ['historical','photo_grouped']:
        mp=bs[(cv,'pebigg')][None]
        clean=_load('pebigg','mllml_clean');chain=_load('pebigg','mllml_chain')
        assert np.array_equal(clean['sample_id'],chain['sample_id']);assert np.array_equal(clean['source'],meta['source'])
        r0=score(mp,clean['z_5crop'],0);r1=score(mp,chain['z_5crop'],0)
        for content in ['All','Texture','Structure','Hybrid']:
            for label in [0,1]:
                m=clean['label']==label
                if content!='All':m&=np.char.find(meta['source'].astype(str),content)>=0
                for method,a in [('Raw',0.),('Half',.5),('DiffCal',1.)]:
                    s0=score(mp,clean['z_5crop'],a);s1=score(mp,chain['z_5crop'],a)
                    delta=np.abs(s1[m]-s0[m])-np.abs(r1[m]-r0[m])
                    boot=np.concatenate([delta[rng.integers(0,len(delta),(500,len(delta)))].mean(1) for _ in range(20)])
                    lo,hi=np.percentile(boot,[2.5,97.5])
                    rows.append(dict(validation=cv,content=content,label=label,method=method,n=int(m.sum()),mean_raw_drift=float(np.mean(r1[m]-r0[m])),mean_corrected_drift=float(np.mean(s1[m]-s0[m])),mean_abs_raw=float(np.mean(np.abs(r1[m]-r0[m]))),mean_abs_corrected=float(np.mean(np.abs(s1[m]-s0[m]))),delta_abs=float(delta.mean()),ci_low=float(lo),ci_high=float(hi)))
    writecsv('processing_response.csv',rows);writecsv('content_codec_counts.csv',conf)
    print('Mechanism rows',len(rows),flush=True)

if __name__=='__main__':main()
