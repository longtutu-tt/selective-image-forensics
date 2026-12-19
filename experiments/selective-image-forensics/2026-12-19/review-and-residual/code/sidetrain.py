from sidecar import *
import sys,pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
TRAIN=['dev','fresh','bench','small','known']
TEST=['stream','ext','reserve','h','i']
NAMES={'raw':('raw',0),'q75':('one',0),'cross':('cross',0),'res':('all',0),'aligned':('all',2),'concat':('join',0),'joint':('join',2)}
def load_data(s,keys):
    a=s/'data';out={}
    prior=pd.read_csv(a/'older.csv.gz')
    frames={'dev':pd.read_csv(a/'dev-scores.csv.gz'),'h':pd.read_csv(a/'new.csv.gz')}
    if 'i' in keys:frames['i']=pd.read_csv(a/'i-scores.csv.gz')
    for k in keys:
        lab=pd.read_csv(a/f'{k}.csv');zs=np.load(a/f'{k}.npy').astype(float)
        res=np.load(s/'side'/f'{k}.npy').astype(float)
        a0=frames[k] if k in frames else prior[prior.tag==k]
        views=a0.view.unique().tolist()
        n=len(lab);nv=len(views);pr=[]
        assert res.shape==(n,nv,90) and zs.shape==(n,nv,39)
        for d in D:
            t=a0[a0.det==d]
            assert np.array_equal(t.id,np.tile(lab.id,nv)) and np.array_equal(t.view,np.repeat(views,n))
            pr.append(t['first'].to_numpy().reshape(nv,n).T)
        out[k]=dict(labels=lab,y=lab.y.to_numpy(),views=views,raw=zs,one=res[:,:,24:48],cross=res[:,:,72:],all=res,join=np.concatenate([zs,res],2),p=np.stack(pr,-1))
    return out
def fit_head(data,groups,feature,lam):
    z=np.vstack([data[k][feature] for k in groups]);nv=z.shape[1]
    y=np.concatenate([data[k]['y'] for k in groups])
    w=np.concatenate([.5/np.bincount(data[k]['y'])[data[k]['y']] for k in groups])/len(groups)
    mu=w@z.mean(1);sd=np.sqrt(w@((z-mu)**2).mean(1)).clip(1e-5)
    x=((z-mu)/sd).clip(-5,5)
    mu1=w@x.mean(1)
    x=x-mu1
    a=x.reshape(-1,x.shape[-1]);r=(x-x.mean(1,keepdims=True)).reshape(a.shape)
    wt=np.repeat(w/nv,nv)
    h=a.T@(wt[:,None]*a)+lam*(r.T@(wt[:,None]*r))+.1*np.eye(a.shape[1])
    weight=2*np.linalg.solve(h,a.T@(wt*np.repeat(2*y-1,nv)))
    return dict(center=mu,scale=sd,weights=weight,bias=-mu1@weight)
def candidates(p):
    sel=np.zeros(p.shape,dtype=bool)
    for j in range(p.shape[1]):
        u=np.argsort(abs(logit(p[:,j])),kind='stable')[:len(p)//10];sel[u,j]=True
    return sel
def train_gate(data,scores,dets):
    zz=[];ps=[];ys=[];wt=[]
    for k in TRAIN:
        z=data[k];y=z['y']
        for d in dets:
            p=z['p'][:,:,d];ii,jj=np.where(candidates(p))
            zz.extend(scores[k][ii,jj]);ps.extend(p[ii,jj]);ys.extend(y[ii]);wt.extend(np.full(len(ii),1/len(ii)))
    w=np.array(wt);w/=sum(w)
    l=logit(np.array(ps));u=np.tanh(zz);y=np.asarray(ys)
    h=np.c_[np.ones(len(y)),u,u*np.exp(-abs(l))]
    def loss(a):
        p=l+h@a
        return (w@(np.logaddexp(p,0)-y*p)+.015*(a@a),h.T@(w*(expit(p)-y))+.03*a)
    result=minimize(loss,np.zeros(3),jac=True,method='BFGS',tol=1.e-8)
    assert np.max(abs(result.jac))<1e-5
    return result.x
def train(s):
    data=load_data(s,TRAIN);models={};out=s/'results';logs=[]
    for name,(ft,lam) in NAMES.items():
        score={}
        for key in TRAIN:
            m=fit_head(data,[q for q in TRAIN if q!=key],ft,lam)
            score[key]=infer_side(data[key][ft],m)
        params=fit_head(data,TRAIN,ft,lam)
        params['gates']=np.stack([train_gate(data,score,[j]) for j in range(4)])
        params['out']=np.stack([train_gate(data,score,[i for i in range(4) if i!=j]) for j in range(4)])
        models[name]=params
        for j,d in enumerate(D):
            a,b,c=params['gates'][j]
            logs.append(dict(method=name,det=d,intercept=a,side=b,interaction=c,n_features=len(params['center'])))
        if name=='aligned':
            np.savez_compressed(out/'residual.npz',**{k:v for k,v in params.items() if k!='out'})
    zero={k:np.zeros_like(score[k]) for k in TRAIN}
    models['bias']=np.stack([train_gate(data,zero,[j]) for j in range(4)])
    pd.DataFrame(logs).to_csv(out/'side-gates.csv',index=False)
    np.savez_compressed(out/'all-side.npz',**{name+'_'+key:v for name in NAMES for key,v in models[name].items()},bias=models['bias'])
    return models
def assess(s,models):
    data=load_data(s,TEST);out=s/'results'
    cases=[];scores=[];stats=[];local=[]
    for tag,a in data.items():
        y=a['y'];ids=a['labels'].id.to_numpy();n=len(y);views=a['views']
        targets={name:infer_side(a[ft],models[name]) for name,(ft,lam) in NAMES.items()}
        for j,v in enumerate(views):
            rows={name:u[:,j] for name,u in targets.items()}
            scores.append(pd.DataFrame(dict(tag=tag,view=v,id=ids,y=y,**rows)))
            for name,u in targets.items():
                diff=u[:,j]-u[:,0];prior=1 if v in ['webp','recode'] else 0
                pair=u[:,j]-u[:,prior];stdev=u[:,prior].std()
                local.append(dict(tag=tag,view=v,method=name,auc=100*roc_auc_score(y,u[:,j]),score_sd=u[:,j].std(),
                       mean_abs_native=np.abs(diff).mean(),paired_abs=np.abs(pair).mean(),paired_norm=np.abs(pair).mean()/max(stdev,1e-12),
                       paired_change=(np.signbit(u[:,j])!=np.signbit(u[:,prior])).mean()*100,
                       corr=np.corrcoef(u[:,prior],u[:,j])[0,1]))
        for j,d in enumerate(D):
            p=a['p'][:,:,j];mask=candidates(p);b=p>=.5
            preds={'base':b,'bias':np.where(mask,fuse(p,np.zeros_like(p),models['bias'][j])>=0,b)}
            for name,u in targets.items():
                preds[name]=np.where(mask,fuse(p,u,models[name]['gates'][j])>=0,b)
            preds['transfer']=np.where(mask,fuse(p,targets['aligned'],models['aligned']['out'][j])>=0,b)
            preds['fixed']=np.where(mask,logit(p)+.5*np.tanh(targets['aligned'])>=0,b)
            preds['no_bias']=np.where(mask,fuse(p,targets['aligned'],models['aligned']['gates'][j]*[0,1,1])>=0,b)
            preds['all_inputs']=fuse(p,targets['aligned'],models['aligned']['gates'][j])>=0
            for k,v in enumerate(views):
                part=dict(tag=tag,view=v,id=ids,y=y,det=d,first=p[:,k],selected=mask[:,k].astype(int))
                for name,res in preds.items():
                    q=res[:,k];correct=q==y;orig=b[:,k]==y
                    fp=sum(q&(y==0));fn=sum(~q&(y==1))
                    stats.append(dict(tag=tag,view=v,det=d,method=name,n=n,base=100*orig.mean(),acc=100*correct.mean(),
                        gain=100*(correct.mean()-orig.mean()),fix=sum(correct&~orig),harm=sum(~correct&orig),fp=fp,fn=fn,
                        fpr=100*fp/sum(y==0),fnr=100*fn/sum(y==1)))
                    part[name]=q.astype(int)
                cases.append(pd.DataFrame(part))
    pd.concat(cases).to_csv(out/'side-cases.csv.gz',index=False)
    pd.concat(scores).to_csv(out/'side-evidence.csv.gz',index=False)
    pd.DataFrame(stats).to_csv(out/'side-metrics.csv',index=False)
    pd.DataFrame(local).to_csv(out/'side-stability.csv',index=False)
if __name__=='__main__':
    s=Path(sys.argv[1]);models=train(s)
    if 'trainonly' not in sys.argv:assess(s,models)
