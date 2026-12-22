from patchscore import *
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import sklearn,scipy,platform,json
PRIMARY=SOURCES[:3]
def save(path,entries):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=entries[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(entries)
def auc(y,x):
    p=int(y.sum());n=len(y)-p
    if min(p,n)==0:return ''
    return (rankdata(x)[y==1].sum()-p*(p+1)/2)/(p*n)
def cut(p,dev):
    margin=np.abs(p-.5)
    return np.sort(margin[dev])[round(.2*dev.sum())-1]
def logit(s):
    a=np.clip(s,1e-6,1-1e-6)
    return np.log(a/(1-a))
def aggregate(pred,mask,y,base,hard):
    error=(pred!=y)&mask
    fixed=mask&(base!=y)&~error
    broken=mask&(base==y)&error
    fp=np.sum(error&(y==0));fn=np.sum(error&(y==1));count=mask.sum()
    return dict(n=count,real=np.sum(mask&(y==0)),fake=np.sum(mask&(y==1)),sent=np.sum(mask&hard),
                initial_error=np.sum(mask&(base!=y)),sent_error=np.sum(mask&hard&(base!=y)),
                fixed=fixed.sum(),broken=broken.sum(),net=fixed.sum()-broken.sum(),
                fp=fp,fn=fn,error=error.sum(),accuracy=1-error.sum()/count)
def pvalues(x,ref):
    a=np.sort(x[ref])
    return (1+len(a)-np.searchsorted(a,x,side='left'))/(1+len(a))
def fit_heads(features,p,train,test,y,seed):
    cols={'first':logit(p),'local':features['stable_target'],'direct':features['direct_target'],
          'random':features['stable_random'],'equal':features['equal_target'],'distance':features['distance_target'],
          'all':features['stable_all']}
    use=np.random.default_rng(seed).choice(np.flatnonzero(train),128,replace=False)
    models={'recal':['first'],'plus_patch':['first','local'],'plus_direct':['first','direct'],
            'plus_both':['first','direct','local'],'plus_random':['first','random'],
            'plus_equal':['first','equal'],'plus_dist':['first','distance'],'plus_all':['first','all']}
    results={}
    for key,names in models.items():
        x=np.stack([cols[k] for k in names],axis=1)
        head=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500,tol=1.e-7))
        head.fit(x[use],y[use])
        out=p.copy()
        out[test]=head.predict_proba(x[test])[:,1]
        results[key]=out
    return results,use
def weights(group,n,rng):
    # Each set of rows is already restricted to one source and label.
    u,k=np.unique(group,return_inverse=True)
    return rng.multinomial(len(u),np.full(len(u),1/len(u)),size=n)[:,k].astype(np.int16)
def boots_auc(w,y,x):
    values,inv=np.unique(x,return_inverse=True)
    order=np.argsort(inv)
    starts=np.flatnonzero(np.r_[True,np.diff(inv[order])!=0])
    pos=np.add.reduceat((w*y)[:,order],starts,axis=1)
    neg=np.add.reduceat((w*(1-y))[:,order],starts,axis=1)
    denom=pos.sum(1)*neg.sum(1)
    return (pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(1)/np.where(denom==0,np.nan,denom)
def ci(rows,det,metric,method,point,vals):
    a,b=np.nanpercentile(vals,[2.5,97.5])
    rows.append(dict(detector=det,metric=metric,method=method,value=point,lo=a,hi=b))
def intervals(det,scores,hard,g,y,bl,preds,base,selection,cirows):
    rng=np.random.default_rng(SEED)
    nboot=5000
    keys=['first','stable_target','stable_random','stable_all','equal_target','distance_target',
          'direct_target','error_target','signed_target','recal','plus_patch','plus_direct','plus_both']
    series={k:[] for k in keys}
    net={k:np.zeros(nboot) for k in preds}
    for s in PRIMARY:
        inds=np.flatnonzero(selection&(g==s))
        t=y[inds]
        w=np.zeros((nboot,len(inds)),np.int16)
        for a in (0,1):
            subset=t==a
            w[:,subset]=weights(bl[inds[subset]],nboot,rng)
        for k,v in preds.items():
            delta=(base[inds]!=t).astype(int)-(v[inds]!=t).astype(int)
            net[k]+=w@delta
        h=hard[inds];w=w[:,h];t=t[h]
        for k in keys:
            x=scores[k][inds[h]]
            series[k].append((auc(t,x),boots_auc(w,t,x)))
    for k,ls in series.items():
        a=np.mean([v[0] for v in ls]);b=np.mean([v[1] for v in ls],axis=0)
        series[k]=(a,b)
        ci(cirows,det,'hard_source_macro_auc',k,a,b)
    for x,z in [('stable_target','stable_random'),('stable_target','equal_target'),
                ('stable_target','distance_target'),('stable_target','stable_all'),
                ('plus_patch','recal'),('plus_both','plus_direct')]:
        a=series[x];b=series[z]
        ci(cirows,det,'macro_auc_difference',x+'-'+z,a[0]-b[0],a[1]-b[1])
    for k,v in preds.items():
        count=lambda pred:np.sum(selection&(pred!=y))
        ci(cirows,det,'net_vs_first',k,count(base)-count(v),net[k])
        if k in ['plus_patch','plus_both','plus_direct','plus_random']:
            ci(cirows,det,'net_vs_recal',k,count(preds['recal'])-count(v),net[k]-net['recal'])
    ci(cirows,det,'net_vs_direct','plus_both',count(preds['plus_direct'])-count(preds['plus_both']),net['plus_both']-net['plus_direct'])

def run(root,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=read(root/'manifest.csv')
    g,y,a,ref,bl=metadata(rows)
    b=~a
    primary=b&(g!='synthbuster')
    policies=[];quality=[];details=[];cirows=[];selection=[];repeats=[];reject=[];fits=[];summary=[]
    dr=read(root/'drct-b.csv')
    assert [t['id'] for t in dr]==[t['id'] for t in rows if t['cohort']=='B']
    for r,t in zip(rows[a.sum():],dr):r.update(drct=t['center'],dfull=t['full'])
    x5=np.array([[float(t[k]) for k in ['center','tl','tr','bl','br']] for t in dr])
    for det in ['bfree','drct']:
        p=np.array([float(t[det]) for t in rows])
        f=np.array([float(t[det[0]+'full']) for t in rows])
        assert np.isfinite(p).all() and np.isfinite(f).all()
        base=(p>=.5).astype(int)
        for hold in ['pooled']+SOURCES:
            train=a&(g!=hold)
            calibration=train&~ref
            boundary=cut(p,train)
            h=abs(p-.5)<=boundary
            test=b if hold=='pooled' else b&(g==hold)
            v=test&h
            cal=calibration&h
            with np.load(root/(hold+'.npz')) as data:
                fs=dict(data)
            results,use=fit_heads(fs,p,cal,v,y,SEED)
            real=calibration&(y==0)
            prob_all=pvalues(fs['stable_target'],real)
            prob_hard=pvalues(fs['stable_target'],real&h)
            preds={'base':base,'real_all':np.where(v&(prob_all<=.05),1,base),
                   'real_hard':np.where(v&(prob_hard<=.05),1,base),
                   'switch_view':np.where(v,f>=.5,base)}
            preds.update({k:(q>=.5).astype(int) for k,q in results.items()})
            if det=='drct':
                multi=base.copy();multi[b]=np.where(v[b],x5.mean(1)>=.5,base[b])
                preds['five_crops']=multi
            fits.append(dict(detector=det,leave_out=hold,margin=boundary,cal_total=calibration.sum(),
                             real_all=real.sum(),real_hard=(real&h).sum(),hard_development=cal.sum(),
                             fit_real=(y[use]==0).sum(),fit_fake=y[use].sum(),test=test.sum(),sent=v.sum()))
            data={'first':p,**fs,**results}
            subsets={'primary':primary,'B_all':b,**{s:b&(g==s) for s in SOURCES}} if hold=='pooled' else {hold:test}
            for s,mask in subsets.items():
                prefix=dict(detector=det,fit=hold,set=s)
                for k,pr in preds.items():
                    assert not (test&~h&(pr!=base)).any()
                    policies.append({**prefix,'method':k,**aggregate(pr,mask,y,base,h)})
                for split,m in [('hard',mask&h),('all',mask),('easy',mask&~h)]:
                    if not m.any():continue
                    for k,score in data.items():
                        if k in results and split!='hard':continue
                        quality.append({**prefix,'slice':split,'metric':k,'n0':int(sum(m&(y==0))),
                                        'n1':int(sum(m&(y==1))),'auc':auc(y[m],score[m]),
                                        'real_median':np.median(score[m&(y==0)]) if (m&(y==0)).any() else '',
                                        'fake_median':np.median(score[m&(y==1)]) if (m&(y==1)).any() else ''})
                for key,pr in [('real_all',prob_all),('real_hard',prob_hard)]:
                    conflict=mask&h&((pr<=.05)!=(base==1))
                    keep=mask&~conflict
                    reject.append({**prefix,'method':key,'n':mask.sum(),'retained':keep.sum(),
                          'risk':np.mean(base[keep]!=y[keep]),'rejected_real':sum(conflict&(y==0)),
                          'rejected_fake':sum(conflict&(y==1)),'hard_real_alarm':sum(mask&h&(y==0)&(pr<=.05)),
                          'hard_real':sum(mask&h&(y==0)),'hard_fake_alarm':sum(mask&h&(y==1)&(pr<=.05)),
                          'hard_fake':sum(mask&h&(y==1))})
            if hold!='pooled':continue
            for i,r in enumerate(rows):
                line=dict(detector=det,cohort=r['cohort'],dataset=r['dataset'],id=r['id'],y=y[i],
                          cluster=bl[i],split='reference_or_unused' if ref[i] else ('calibration' if a[i] else 'test'),
                          selected_fit=int(i in use),first=p[i],view=f[i],hard=int(h[i]))
                line.update({k:(float(x[i]) if not ref[i] else '') for k,x in fs.items()})
                line.update(p_all=prob_all[i] if b[i] else '',p_hard=prob_hard[i] if b[i] else '')
                line.update({k:(float(x[i]) if b[i] else '') for k,x in results.items()})
                line.update({'class_'+k:(int(x[i]) if b[i] else '') for k,x in preds.items() if k!='five_crops'})
                details.append(line)
            print(det,'main',primary.sum(),'sent',(h&primary).sum(),flush=True)
            intervals(det,data,h,g,y,bl,preds,base,primary,cirows)
            for n in range(30):
                rr,_=fit_heads(fs,p,cal,v,y,SEED+n)
                for k,pp in rr.items():
                    repeats.append(dict(detector=det,seed=SEED+n,method=k,
                                  net=int(np.sum(primary&(base!=y))-np.sum(primary&((pp>=.5)!=y))),
                                  extra=int(np.sum(primary&((rr['recal']>=.5)!=y))-np.sum(primary&((pp>=.5)!=y)))))
            for mask,cohort in [(primary,'B_primary'),(a,'A')]:
                scores={'margin':-abs(p-.5),'view_disagreement':abs(p-f)}
                if cohort=='A':
                    aug=np.array([float(t[det[0]+'15'] or 'nan') for t in rows])
                    scores['resize_disagreement']=abs(p-aug)
                if cohort=='B_primary' and det=='drct':
                    std=np.zeros(len(rows));std[b]=x5.std(1)
                    scores['five_crop_std']=std
                error=(base!=y)&mask
                for k,score in scores.items():
                    order=np.flatnonzero(mask)[np.argsort(-score[mask],kind='stable')]
                    for ratio in [.1,.2,.3]:
                        count=round(mask.sum()*ratio)
                        caught=sum(error[order[:count]])
                        selection.append(dict(detector=det,cohort=cohort,criterion=k,budget=ratio,
                            n=mask.sum(),k=count,total_errors=error.sum(),caught=caught,recall=caught/error.sum(),
                            random_expected=count*error.sum()/mask.sum(),
                            aurc=np.mean(error[order[::-1]].cumsum()/np.arange(1,mask.sum()+1))))
        print('done',det,flush=True)
    for k,values in [('policies',policies),('quality',quality),('intervals',cirows),('selection',selection),
                     ('subsamples',repeats),('rejection',reject),('splits',fits),('per_image',details)]:
        save(out/(k+'.csv'),values)
    (out/'versions.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
              scipy=scipy.__version__,sklearn=sklearn.__version__,platform=platform.platform()),indent=2))
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
