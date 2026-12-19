from o_extra import *
import condition
def audit(s,rgb=False):
    o=s/'results'
    z=pd.read_csv(o/'repeat-cases.csv.gz');stat=pd.read_csv(o/'repeat-metrics.csv')
    q0=pd.read_csv(o/'cases.csv.gz');q0=q0[q0.view=='recode']
    assert len(z)==10240
    count=0;events=0
    for k in 'mno':
        lab,x,P=datum(s,k)
        n=len(lab)
        for h,d in enumerate(D):
            t=z[(z.tag==k)&(z.det==d)];b=P[:,h]>=.5;y=lab.y.to_numpy();ix=shortlist(P[:,h])
            assert np.array_equal(t.id,lab.id) and np.array_equal(t.base,b)
            if k!='o':
                orig=q0[(q0.tag==k)&(q0.det==d)]
                for col in ['base','lower','dynamic','conditional','prior39','mixed','static','strong','score_only','single','oracle']:
                    assert np.array_equal(orig[col],t[col])
            for entry in stat[(stat.tag==k)&(stat.det==d)].itertuples():
                row=t[entry.method].to_numpy();err=abs(row-y);prev=b!=y
                assert np.allclose([err[y==0].sum(),err[y==1].sum(),(1.-err[prev]).sum(),err[~prev].sum(),100*(prev.mean()-err.mean())],
                    [entry.fp,entry.fn,entry.fix,entry.harm,entry.gain])
                count+=1
            for m in ['dynamic','mixed','consensus','strong','score_only']:
                choices=t['pick_'+m].to_numpy()[ix]
                assert (choices!=d).all()
                q=np.array([P[i,D.index(c)] for i,c in zip(ix,choices)])
                assert np.array_equal(fuse(P[ix,h],q),t[m].to_numpy()[ix]);events+=len(ix)
            if rgb and k=='o':
                blobs=np.memmap(s/'o-views.rgb',mode='r',dtype='u1').reshape(n,512*512*3)
                ans,_,_=condition.review(blobs,P[:,h],path=o/'conditional.npz')
                assert np.array_equal(ans,t.conditional)
                def peer(c,i):return P[i,D.index(c)]
                for name,fn in [('dynamic','route'),('mixed','mixed')]:
                    ans,_,choices,_=route.review(blobs,P[:,h],d,peer,o/(fn+'.npz'))
                    assert np.array_equal(ans,t[name]) and np.array_equal(choices,t['pick_'+name].to_numpy()[ix])
    print('extra checked',count,'rows and',events,'peer decisions')
if __name__=='__main__':audit(Path(sys.argv[1]),'rgb' in sys.argv)
