"""Supplementary exact expected FPR via randomized tie handling.
Pure diagnostic: uses test negatives, no deployment setting is chosen here."""
from pathlib import Path
import numpy as np,pandas as pd,sys
def tied(neg,pos,w):
    n=len(neg);idx=np.argsort(neg,kind='stable')
    # Tied observations at the crossing threshold are accepted fractionally.
    j=(np.cumsum(w[:,idx],axis=1)>=int(np.ceil(.95*n))).argmax(1)
    t=neg[idx[j]][:,None];hit=(w*(neg>t)).sum(1);same=(w*(neg==t)).sum(1)
    a=(.05*n-hit)/same
    assert np.all((a>=-1e-7)&(a<=1+1e-7))
    assert np.allclose(hit+same*a,.05*n)
    pred=(w*(pos>t)).sum(1)+a*(w*(pos==t)).sum(1)
    return 100*pred/n
def correct(o):
    c=pd.read_csv(o/'cases.csv.gz');n=290
    rng=np.random.default_rng(100519)
    W=np.vstack([np.ones(n,int),rng.multinomial(n,np.ones(n)/n,5000)]).astype(np.int16)
    out=[];groups=[];boots={}
    for (v,md,d,fam),g in c.groupby(['view','method','det','family']):
        x=g.pivot(index='pair',columns='y',values='score').sort_index()
        neg=x[0].to_numpy();pos=x[1].to_numpy()
        weights=W if v=='recode' else W[:1]
        sims=np.concatenate([tied(neg,pos,weights[k:k+500]) for k in range(0,len(weights),500)])
        if (v,md) not in boots:boots[v,md]=[]
        boots[v,md].append(sims)
        groups.append(dict(view=v,method=md,det=d,family=fam,tpr=sims[0],expected_fpr=5,n_unique=len(np.unique(neg))))
    pd.DataFrame(groups).to_csv(o/'tie-groups.csv',index=False)
    for (v,md),l in boots.items():
        x=np.mean(l,0);base=np.mean(boots[v,'base'],0);top=np.mean(boots[v,'full'],0)
        for ref in ['base','near','score','remove0','random','value']:
            diff=x-np.mean(boots[v,ref],0)
            lo,hi=np.quantile(diff[1:],[.025,.975]) if len(diff)>1 else (np.nan,np.nan)
            out.append(dict(view=v,method=md,ref=ref,tpr=x[0],delta=diff[0],lo=lo,hi=hi,
                recovery=100*(x[0]-base[0])/(top[0]-base[0]) if top[0]-base[0]>1 else np.nan))
    pd.DataFrame(out).to_csv(o/'tie-corrected.csv',index=False)
if __name__=='__main__':correct(Path(sys.argv[1])/'results')
