"""Recalculate counts, label changes, paired metrics and consistency from per-image files."""
from eval4 import *
def verify(s):
    r=s/'results'
    detail=pd.read_csv(r/'cases.csv.gz')
    local=pd.read_csv(r/'local.csv.gz')
    pix=pd.read_csv(r/'pixel-scores.csv.gz')
    audit=pd.read_csv(r/'second-pass.csv.gz')
    assert len(detail)==76400 and len(audit)==81200
    assert not audit.duplicated(['tag','id','view','det']).any()
    assert audit.id.nunique()==3270
    groups=pd.read_csv(s/'ext.csv').set_index('id')['group']
    def split(z):
        out={}
        for key,f in z.groupby(['tag','view','det']):
            out[key]=f
            if key[0]=='ext':
                for g in ['png','sd']:out[(g,)+key[1:]]=f[f.id.map(groups)==g]
        return out
    local['det']='independent'
    count=0
    for src,table in [(detail,'metrics'),(audit,'second-metrics'),(local,'standalone')]:
        index=split(src)
        for a in pd.read_csv(r/(table+'.csv')).itertuples():
            t=index[(a.tag,a.view,getattr(a,'det','independent'))]
            y=t.y.to_numpy()
            if table=='standalone':
                assert abs(roc_auc_score(y,t[a.method])*100-a.auc)<1e-6
                if 'distance' in a.method:count+=1;continue
                b=(t.augmented>=0).to_numpy();p=(t[a.method]>=0).to_numpy()
            else:b=t.base.to_numpy();p=t[a.method].to_numpy()
            assert abs(100*(y==p).mean()-a.acc)<1e-6 and len(y)==a.n
            assert a.fix==sum((b!=y)&(p==y)) and a.harm==sum((b==y)&(p!=y))
            assert sum((p==1)&(y==0))==a.fp and sum((p==0)&(y==1))==a.fn
            assert a.fix-a.harm==a.net and a.changes==a.fix+a.harm
            if a.method=='k' and a.tag not in ['png','sd']:assert sum(p)==sum(b)
            count+=1
    sm=pd.read_csv(r/'pixel-summary.csv')
    for a in sm.itertuples():
        g=pix[(pix.tag==a.tag)&(pix.view==a.view)&(pix.det==a.det)]
        idx=detail[(detail.tag==a.tag)&(detail.view==a.view)&(detail.det==a.det)].set_index('id')
        old=g['first'].to_numpy()>=.5
        new=old.copy();y=g.y.to_numpy()
        sel=np.argsort(abs(logit(g['first'].to_numpy())),kind='stable')
        if a.method=='px10':sel=sel[:len(g)//10]
        if a.method=='pxG':
            ii=sel[:int(.3*len(g))]
            sel=ii[np.argsort(-idx.loc[g.origid].g.to_numpy()[ii],kind='stable')[:len(g)//10]]
        new[sel]=g.new.to_numpy()[sel]>=.5
        assert sum((old!=y)&(new==y))==a.fix and sum((old==y)&(new!=y))==a.harm
        count+=1
    total=0
    for table,report in [('metrics','ci'),('second-metrics','second-ci')]:
        f=pd.read_csv(r/(table+'.csv'))
        f=f[~f.tag.isin(['png','sd'])].copy()
        f['tag']=f.tag.replace(dict(zip(TAGS+['reserve'],['ABC','ABC','ABC','D','E','F','G'])))
        by={}
        for a in pd.read_csv(r/(report+'.csv')).itertuples():
            key=a.group,a.view,a.det
            if key not in by:
                q=f[f.tag==a.group]
                if a.view=='processed':q=q[q.view!='native']
                elif a.view!='all':q=q[q.view==a.view]
                if a.det!='all':q=q[q.det==a.det]
                by[key]=q.groupby('method').acc.mean()
            q=by[key]
            assert abs(q[a.method]-q[a.ref]-a.delta)<1e-6
            total+=1
    print('OK decisions',len(audit),'rows',count,'interval centers',total,'pixel rows',len(sm))
if __name__=='__main__':verify(Path(sys.argv[1]))
