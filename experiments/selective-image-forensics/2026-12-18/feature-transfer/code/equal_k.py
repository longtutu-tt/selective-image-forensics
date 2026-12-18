"""Post-hoc ablation. Keep the review set, number of positives, and training budget fixed."""
from test_heads import *
from swap import exchange
def main(s):
    out=s/'results'
    plan=json.loads((out/'frozen.json').read_text())
    summary=[];paired=[]
    for tag in ['oldB','wild','tellif','extra','hold','holdjpg','seal']:
        vec,meta=dataset(s,tag);cases=read(out/(tag+'-cases.csv'));swap=read(out/(tag+'-swap-cases.csv'))
        rows=[]
        for d in DETS:
            z=[r for r in cases if r['detector']==d]
            b=np.array([int(r['base']) for r in z])
            hard=np.array([int(r['hard']) for r in z])==1
            t=np.array([int(r['y']) for r in z])
            p=np.array([float(r['score']) for r in z])
            scores,post,_=__import__('test_heads').scores(plan,p,vec,d)
            pr={'base':b}
            for k in ['first','plain_pooled','all','random','drop_color','drop_spatial','stable_pooled']:
                pr[k]=exchange(b,hard,post[k])
            assert np.array_equal(pr['plain_pooled'],[int(r['swap']) for r in swap if r['detector']==d])
            for k,v in pr.items():
                q=stats(t,b,v,hard)
                summary.append(dict(dataset=tag,detector=d,method=k,**q))
                if k!='plain_pooled':paired.append(dict(dataset=tag,detector=d,baseline=k,method='plain_pooled',**compare(t,v,pr['plain_pooled'])))
            for i,r in enumerate(z):
                rows.append(dict(detector=d,id=r['id'],**{'k_'+k:v[i] for k,v in pr.items()}))
            print(tag,d,*[int((b!=t).sum()-(pr[k]!=t).sum()) for k in pr])
        dump(out/(tag+'-equalK-cases.csv'),rows)
    dump(out/'equalK-metrics.csv',summary);dump(out/'equalK-pairs-fixed.csv',paired)
if __name__=='__main__':main(Path(sys.argv[1]))
