from train4 import *
from sklearn.metrics import roc_auc_score
import pandas as pd
LOCAL=['native_head','subtract','reverse','trusted','augmented','joint','postonly','invonly']
def stats(y,p,b):
    a=(p==y);o=(b==y)
    fp=((p==1)&(y==0)).sum();fn=((p==0)&(y==1)).sum()
    return dict(n=len(y),base=100*o.mean(),acc=100*a.mean(),delta=100*(a.mean()-o.mean()),fp=fp,fn=fn,
        ba=100-50*(fp/(y==0).sum()+fn/(y==1).sum()),fix=(a&~o).sum(),harm=(~a&o).sum(),net=a.sum()-o.sum(),
        changes=(b!=p).sum(),fpr=100*fp/(y==0).sum(),fnr=100*fn/(y==1).sum())
def run(s):
    m=readmodel(s/'results/compact.npz');summ=[];pure=[];drift=[];cases=[];lcase=[];detailed=[];gains=[]
    for t in TAGS:
        rows,z,probe=data4(s,t);n=len(rows)
        y=np.array([int(r['y']) for r in rows]);ids=np.array([r['id'] for r in rows])
        views=OPS if z.shape[1]==10 else ['native','unknown']
        groups={t:np.arange(n)}
        if t=='ext':
            for g in ['png','sd']:groups[g]=np.where([r['group']==g for r in rows])[0]
        first={d:evidence(s,t,d,rows) for d in MODELS}
        for k,op in enumerate(views):
            desc=z[:,k]
            for idx,d in enumerate(MODELS):
                a=first[d][:,k];ell=logit(a)
                p,g,post,h,q=evaluate(desc,a,d,m,probe[:,k]);b=p['base']
                original=logit(first[d][:,0])
                if len(views)==10:p['oracle']=ell>=m['bias'][idx,k]
                cuts=ranking(abs(ell),.3)
                informed=q['pr']@m['bias'][idx]
                drift.append(dict(tag=t,view=op,d=d,real=(ell-original)[y==0].mean(),fake=(ell-original)[y==1].mean(),
                       est_real=informed[y==0].mean(),est_fake=informed[y==1].mean(),error_raw=np.abs(ell-original).mean(),error_corr=np.abs(ell-original-informed).mean(),
                       fit=m['bias'][idx,k] if len(views)==10 else ''))
                for label,ii in groups.items():
                    for key,pred in p.items():
                        summ.append(dict(tag=label,view=op,det=d,method=key,**stats(y[ii],pred[ii],b[ii])))
                for method in ['joint','joint_10','scout','k','plain','scalar','bounded']:
                    mark=p[method]!=b
                    gains.append(dict(tag=t,view=op,det=d,method=method,n=len(y),flips=mark.sum(),expected=g[mark].sum() if method in ['joint','joint_10','scout'] else '',actual=(p[method]==y).sum()-(b==y).sum()))
                cases.append(pd.DataFrame(dict(tag=t,view=op,det=d,id=ids,y=y,first=a,off=informed,g=g,post=post,**{key:u.astype(int) for key,u in p.items()})))
                if idx:continue
                u=dict(zip(LOCAL,h.T))
                u.update(distance=np.linalg.norm(q['x'],axis=1),inv_distance=np.linalg.norm(q['iv'],axis=1))
                lcase.append(pd.DataFrame(dict(tag=t,view=op,id=ids,y=y,**u,**{'p_'+name:q['pr'][:,j] for j,name in enumerate(OPS)},trust=q['cf'].mean(1))))
                for label,ii in groups.items():
                    for name,v in u.items():
                        pure.append(dict(tag=label,view=op,method=name,auc=100*roc_auc_score(y[ii],v[ii]),**(stats(y[ii],v[ii]>=0,h[ii,4]>=0) if name in LOCAL else {})))
                detailed.append(dict(tag=t,view=op,confidence=q['pr'].max(1).mean(),hit=(q['pr'].argmax(1)==k).mean() if op!='unknown' else '',
                       trust=q['cf'].mean(),inverse_rmse=np.sqrt(np.mean((q['iv']-encode(z[:,0],m))**2)),
                       raw_rmse=np.sqrt(np.mean((q['x']-encode(z[:,0],m))**2)),**dict(zip(OPS,q['pr'].mean(0)))))
        print(t,'done',flush=True)
    for key,data in [('metrics',summ),('standalone',pure),('drift',drift),('posterior',detailed),('expected',gains)]:
        pd.DataFrame(data).to_csv(s/f'results/{key}.csv',index=False,float_format='%.10g')
    for key,data in [('cases',cases),('local',lcase)]:
        pd.concat(data).to_csv(s/f'results/{key}.csv.gz',index=False,float_format='%.13g')
def pixels(s):
    r=s/'results'
    mapping=pd.read_csv(r/'pixel-map.csv')
    a=pd.read_csv(r/'cases.csv.gz')
    out=[];pred=[]
    for d in MODELS:
        df=pd.read_csv(s/f'repaired-{d}.csv')
        assert (df.id==mapping.id).all()
        z=mapping.assign(new=df.p).merge(a[a.det==d],left_on=['tag','origid','view','y'],right_on=['tag','id','view','y'],how='left',validate='1:1')
        assert len(z)==len(df) and z['first'].notna().all()
        m0=a[(a.det==d)&(a.view=='native')].set_index('id')['first']
        z['native']=z.origid.map(m0)
        pred.append(z[['tag','view','det','origid','y','first','new','native']])
        for (tag,op),h in z.groupby(['tag','view']):
            b=h.base.to_numpy(bool);v=h.new.to_numpy()>=.5;truth=h.y.to_numpy()
            l=logit(h['first'].to_numpy());l0=logit(h.native.to_numpy());lr=logit(h.new.to_numpy())
            k10=ranking(abs(l),.1);prior=ranking(abs(l),.3)
            g10=prior[np.argsort(-h.g.to_numpy()[prior],kind='stable')[:len(b)//10]]
            for name,take in [('repaired',np.arange(len(h))),('px10',k10),('pxG',g10)]:
                new=b.copy();new[take]=v[take]
                out.append(dict(tag=tag,view=op,det=d,method=name,**stats(truth,new,b),before=h.mse_before.mean(),after=h.mse_after.mean(),
                    psnr=h.delta_psnr.mean(),better=(h.mse_before>h.mse_after).mean(),old_shift=np.abs(l-l0).mean(),new_shift=np.abs(lr-l0).mean()))
    pd.DataFrame(out).to_csv(r/'pixel-summary.csv',index=False)
    pd.concat(pred).to_csv(r/'pixel-scores.csv.gz',index=False)
if __name__=='__main__':
    s=Path(sys.argv[1])
    if 'pixel' in sys.argv:pixels(s)
    else:run(s)
