from compare import *
from scipy.stats import rankdata
def mean(x):return float(np.mean(x))
def summary(s):
    out=s/'results';tab=[];score=[];coverage=[];diag=[];cross=[]
    for tag in TAGS:
        rows,y,loc,p=parse(s,tag,DETS)
        allr=[]
        for suffix in ['metrics','flex-metrics','route-metrics']:
            group=read(out/f'{tag}-{suffix}.csv')
            allr.extend([r for r in group if r.get('budget','30')=='30'])
        m={(r['det'],r['view'],r['method']):r for r in allr}
        for r in allr:
            d,op,k=r['det'],r['view'],r['method']
            b=m[d,op,'base']
            data={x:r[x] for x in ['tag','det','view','method']}
            data.update(n=int(r['n']),fixed=int(r['fixed']),broken=int(r['broken']),net=int(r['net']),
                        fp=int(r['fp']),fn=int(r['fn']),fp_less=int(b['fp'])-int(r['fp']),fn_less=int(b['fn'])-int(r['fn']),
                        baseline=100*float(b['ba']),ba=100*float(r['ba']),gain_pp=float(r['gain_pp']))
            data['extra']=int(r.get('nextra',3*int(r.get('review',0)) if k=='consensus' else 0))
            data['patch']=int(r.get('nlocal',int(r.get('review',0)) if k not in ['base','consensus'] else 0))
            tab.append(data)
        for d in DETS:
            tt=read(s/f'{tag}-{d}.csv')
            fast=np.array([float(r['fast']) for r in tt]);val=np.array([float(r['p']) for r in tt])
            test=np.array([int(r['fp32']) for r in tt])==1
            assert np.isfinite(fast).all() and np.isfinite(val).all()
            coverage.append(dict(tag=tag,det=d,n=len(tt),fp32=sum(test),flips=int(sum((fast>=.5)!=(val>=.5))),
                            max_delta=abs(fast-val).max(),outside_gate_flips=sum((abs(fast-.5)>=.1)&((fast>=.5)!=(val>=.5)))))
        for j,op in enumerate(OPS):
            n0=sum(y==0);n1=sum(y==1)
            rank=read(out/(tag+'-rank.csv')) if j==0 else rank
            for k in ['real','oracle','random','all','old_bfree','old_drct','pair','robust']:
                z=loc[k][j]
                auc=(rankdata(z)[y==1].mean()-(n1+1)/2)/n0
                diag.append(dict(tag=tag,view=op,method=k,auc=auc,median_real=np.median(z[y==0]),median_fake=np.median(z[y==1])))
            for d in DETS:
                for peer in DETS:
                    if peer==d:continue
                    from routing import vote
                    from explore import altmetric
                    sc=p[d][j];idx=np.flatnonzero((sc>=.1)&(sc<=.9))
                    pred=vote(sc,idx,p[peer][j])
                    cross.append(dict(tag=tag,view=op,first=d,peer=peer,**altmetric(y,(sc>=.5).astype(int),pred,0,len(idx))))
    dump(out/'methods.csv',tab);dump(out/'score-check.csv',coverage);dump(out/'direction.csv',diag);dump(out/'peer-matrix.csv',cross)
    for group,tags in [('external',TAGS[:3]),('BC',TAGS[1:3])]+[(t,[t]) for t in TAGS]:
        z=[r for r in tab if r['tag'] in tags]
        for det in ['all']+DETS:
            part=z if det=='all' else [r for r in z if r['det']==det]
            for view in ['all']+OPS:
                if det!='all' and view!='all' and group not in ['external','BC']:continue
                a=part if view=='all' else [r for r in part if r['view']==view]
                groups=collections.defaultdict(list)
                for r in a:groups[r['method']].append(r)
                for k,b in groups.items():
                    z0=np.array([r['gain_pp'] for r in b])
                    score.append(dict(group=group,det=det,view=view,method=k,cells=len(b),
                        baseline=mean([r['baseline'] for r in b]),ba=mean([r['ba'] for r in b]),gain_pp=z0.mean(),worst=z0.min(),best=z0.max(),
                        pos=sum(z0>1e-7),zero=sum(abs(z0)<=1e-7),neg=sum(z0< -1e-7),
                        both_improve=sum(r['fp_less']>0 and r['fn_less']>0 for r in b),
                        fpr_reduction=mean([200*r['fp_less']/r['n'] for r in b]),fnr_reduction=mean([200*r['fn_less']/r['n'] for r in b]),
                        extra_pct=mean([100*r['extra']/r['n'] for r in b]),patch_pct=mean([100*r['patch']/r['n'] for r in b])))
    dump(out/'overview.csv',score)
    return score
if __name__=='__main__':summary(Path(sys.argv[1]))
