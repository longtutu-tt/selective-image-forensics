from views import *
from real_review import candidates,decide,percentile
DETS=['bfree','drct','dda','resnetnd']
TAGS=['fresh','bench','small','known']
MAIN=['real','pair','old','robust','consensus']
ALL=MAIN+['native','oracle','random','all','direct','unaug','oracle_rank']
SEED=20261218
def parse(s,tag,detectors):
    out=s/'results'
    rows=read(s/(tag+'.csv'))
    keys=[(r['id'],op) for op in OPS for r in rows]
    n=len(rows);y=np.array([int(r['y']) for r in rows])
    def load(path,cols):
        tab=read(path)
        assert [(r['id'],r['view']) for r in tab]==keys,path
        return {col:np.asarray([float(r[col]) for r in tab]).reshape(len(OPS),n) for col in cols}
    loc=load(out/(tag+'-evidence.csv'),['real','native','oracle','random','all','old_bfree','old_drct'])
    loc.update(load(out/(tag+'-rank.csv'),['pair','robust','direct','unaug','oracle_rank']))
    scores={d:load(s/(tag+'-'+d+'.csv'),['p'])['p'] for d in detectors}
    return rows,y,loc,scores
def evidence(name,x,p,d,ids):
    if name=='old':return .5*(percentile(x['old_bfree'][ids])+percentile(x['old_drct'][ids]))
    if name=='consensus':return np.mean([percentile(t[ids]) for k,t in p.items() if k!=d],axis=0)
    return x[name][ids]
def metric(y,b,q,ids):
    err=b!=y;new=q!=y;fix=sum(err&~new);harm=sum(new&~err)
    fp=sum((y==0)&new);fn=sum((y==1)&new)
    assert q.sum()==b.sum()
    n0=sum(y==0);n1=sum(y==1)
    assert int(fix)-int(harm)==2*(sum((y==0)&err)-fp)
    return dict(n=len(y),real=n0,fake=n1,review=len(ids),K=int(b[ids].sum()),review_errors=int(err[ids].sum()),
                changed=fix+harm,fixed=fix,broken=harm,net=fix-harm,fp=fp,fn=fn,acc=1-new.mean(),
                ba=1-.5*(fp/n0+fn/n1),gain_pp=50*(err[y==0].mean()+err[y==1].mean()-fp/n0-fn/n1))
def run(s,tag,dets):
    records=[];summary=[];mix=[];per=[];rank=[]
    out=s/'results'
    rows,y,loc,scores=parse(s,tag,dets)
    main=[m for m in MAIN if m!='consensus' or len(dets)==4]
    n=len(y)
    source=np.array([r['src'] for r in rows])
    for j,op in enumerate(OPS):
        x={k:v[j] for k,v in loc.items()};p={k:v[j] for k,v in scores.items()}
        for d,score in p.items():
            b=(score>=.5).astype(int);case={}
            for budget in [10,20,30,50,100]:
                ids=candidates(score,budget/100)
                for method in (['base']+ALL if budget==30 else main):
                    if method=='consensus' and len(dets)!=4:continue
                    q=b if method=='base' else decide(score,ids,evidence(method,x,p,d,ids))
                    r=metric(y,b,q,ids)
                    summary.append(dict(tag=tag,view=op,det=d,budget=budget,method=method,**r))
                    if budget==30:
                        case[method]=q
                        if method in ['base']+main:
                            for src in sorted(set(source)):
                                mask=source==src
                                per.append(dict(tag=tag,view=op,det=d,method=method,src=src,n=sum(mask),fake=sum(y[mask]),
                                     errors=sum(q[mask]!=y[mask]),net=sum(b[mask]!=y[mask])-sum(q[mask]!=y[mask])))
                            if method!='base':
                                # Assess whether residual score orders near-tied sent photos correctly.
                                from scipy.optimize import linear_sum_assignment
                                a,b2=[],[]
                                for t in np.unique((score[ids]*50).astype(int)):
                                    z=ids[(score[ids]*50).astype(int)==t]
                                    v0=z[y[z]==0];v1=z[y[z]==1]
                                    if min(len(v0),len(v1))==0:continue
                                    i,k=linear_sum_assignment(abs(score[v0,None]-score[v1]))
                                    a.extend(v0[i]);b2.extend(v1[k])
                                if a:
                                    sec=np.zeros(len(y));sec[ids]=evidence(method,x,p,d,ids)
                                    def win(w):return int(sum(w[b2]>w[a]))
                                    rank.append(dict(tag=tag,view=op,det=d,method=method,pairs=len(a),first=win(score),local=win(sec),ties=int(sum(sec[b2]==sec[a]))))
            mask=np.isin(np.arange(n),candidates(score,.30))
            records.extend(dict(det=d,id=row['id'],y=y[i],view=op,p=score[i],sent=int(mask[i]),**{k:q[i] for k,q in case.items()}) for i,row in enumerate(rows))
    for scheme in ['balanced_mix','chain_mix']:
        # Exactly one observation per image, selected without inspecting score or label.
        inds=np.arange(n)
        which=np.random.default_rng(SEED).permutation(n)%10
        if scheme=='chain_mix':which=np.array([0,2,2,2,3,4,5,6,9,9])[which]
        x={k:v[which,inds] for k,v in loc.items()};p={k:v[which,inds] for k,v in scores.items()}
        for d,score in p.items():
            b=(score>=.5).astype(int)
            for size in [32,128,n]:
                for m in ['base']+main:
                    q=b.copy();chosen=[]
                    for j in range(0,n,size):
                        seg=inds[j:j+size];z=candidates(score[seg],.3)
                        ids=seg[z];chosen.extend(ids.tolist())
                        if m!='base':q[seg]=decide(score[seg],z,evidence(m,x,p,d,ids))
                    mix.append(dict(tag=tag,scheme=scheme,det=d,method=m,batchsize=size,**metric(y,b,q,np.array(chosen))))
    if len(dets)==4:
        for suffix,data in [('metrics',summary),('cases',records),('mixed',mix),('src',per),('ranktest',rank)]:
            if data:dump(out/(tag+'-'+suffix+'.csv'),data)
    for d in dets:
        z=[r for r in summary if r['det']==d and r['budget']==30]
        print(tag,d,[(m,round(np.mean([r['gain_pp'] if m!='base' else 100*r['ba'] for r in z if r['method']==m]),2)) for m in ['base']+main],flush=True)
    return summary
if __name__=='__main__':
    for tag in sys.argv[2:]:
        run(Path(sys.argv[1]),tag.split(':')[0],tag.split(':')[1].split(',') if ':' in tag else DETS)
