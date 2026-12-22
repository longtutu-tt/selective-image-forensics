from learn import *
def summary(s):
    out=s/'results'
    counts=pd.read_csv(out/'counts.csv')
    a=pd.read_csv(out/'decisions.csv.gz')
    groups={'ABC':TAGS[:3],'D':['known'],'E':['stream'],'F':['ext'],'G':['reserve'],'EFG':TAGS[4:7],'H':['h']}
    methods=counts.method.unique().tolist()
    samps=4000;rng=np.random.default_rng(20261219);weights={};labels={}
    for t in a.tag.unique():
        lab=pd.read_csv(s/f'data/{t}.csv').sort_values('id')
        key=lab.src.astype(str)+'_'+lab.y.astype(str)
        wt=np.zeros((samps,len(lab)),np.float32)
        for k in key.unique():
            ix=np.where(key.to_numpy()==k)[0]
            wt[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=samps)/len(lab)
        weights[t]=wt;labels[t]=lab.id.to_numpy()
    ans=[];agg=[];diff=[]
    pairs=[('peer10','flip_matched'),('peer10','inverse_matched'),('single','random'),('single','shuffled'),('single','replace'),('single','full'),('adaptive','flip'),('adaptive','no_patch'),('adaptive','margin'),('adaptive','no_comp'),('adaptive','observed_only'),('adaptive','all_or_none'),('adaptive','cost_flip'),('adaptive','same_calls_flip'),('adaptive','peer10'),('transfer','adaptive'),('inverse','padonly'),('local','raw_local')]+[('adaptive','minus_'+k) for k in GROUPS]
    for group,ts in groups.items():
        if any(t not in weights for t in ts):continue
        part=a[a.tag.isin(ts)]
        cols=[k for k in methods if not part[k].isna().any()]+['random','shuffled']
        perf=part[cols].eq(part.y,axis=0).astype(float)
        for k in ['random','shuffled']:perf[k]=part[k]
        calls=counts[counts.tag.isin(ts)].copy()
        calls['usage']=100*calls.calls/calls.n
        for view in ['all']+([] if group=='EFG' else list(part.view.unique())):
            for d in ['all']+DETS+(['sans_resnet'] if group in ['ABC','H'] and view=='all' else []):
                if group in ['ABC','D'] and view!='all' and d!='all':continue
                def pick(df):
                    sub=df if view=='all' else df[df.view==view]
                    return sub if d=='all' else sub[sub.det!='resnetnd'] if d=='sans_resnet' else sub[sub.det==d]
                sample=pick(part);met=pick(calls)
                info=met.groupby('method')[['fix','harm','calls','fp','fn']].sum()
                use=met.groupby(['tag','method']).usage.mean().groupby('method').mean()
                v=[];boot=[]
                for t in ts:
                    sub=sample[sample.tag==t]
                    by=perf.loc[sub.index].groupby(sub.id).mean()
                    assert np.array_equal(labels[t],by.index)
                    mat=by.to_numpy()*100.
                    v.append(mat.mean(0));boot.append(weights[t]@mat)
                z=np.mean(v,0);rep=np.mean(boot,0);base=z[0];n=sum(len(labels[t]) for t in ts)
                assert cols[0]=='base'
                lo,hi=np.quantile(rep-rep[:,:1],[.025,.975],axis=0)
                for j,method in enumerate(cols):
                    ref=method if method not in ['random','shuffled'] else 'single'
                    row=dict(group=group,view=view,det=d,method=method,n_images=n,n_decisions=len(sample),base=base,acc=z[j],delta=z[j]-base,lo=lo[j],hi=hi[j],call_rate=use[ref])
                    if ref==method:row.update(info.loc[ref].to_dict())
                    agg.append(row)
                for method,ref in pairs:
                    if method not in cols or ref not in cols:continue
                    j,h=cols.index(method),cols.index(ref)
                    left,right=np.quantile(rep[:,j]-rep[:,h],[.025,.975])
                    diff.append(dict(group=group,view=view,det=d,method=method,ref=ref,delta=z[j]-z[h],lo=left,hi=right))
    pd.DataFrame(agg).to_csv(out/'summary.csv',index=False,float_format='%.10g')
    pd.DataFrame(diff).to_csv(out/'contrast.csv',index=False,float_format='%.10g')
if __name__=='__main__':summary(Path(sys.argv[1]))
