"""Verify exported head, split boundaries, individual decisions, rerun latency and make a summary."""
from study import *
from plugin import review,review_file
from sklearn.metrics import roc_auc_score
import tempfile
def verify(root,out,cache):
    rows=read(root/'manifest.csv');g,y,a,r,bl=metadata(rows)
    assert len({q['id'] for q in rows})==7498
    for pair in [(a,~a),(r,a&~r)]:
        p,q=pair
        assert not set(bl[p&(g=='synthbuster')])&set(bl[q&(g=='synthbuster')])
    assert len(rows)==7498 and sum(r&(y==0))==1000
    summary=[];timing=read(out/'latency.csv')
    paths={p.stem:p for p in (cache/'bfree-frozen-replication-20261212/tiles').glob('*/*.rgb')}
    rng=np.random.default_rng(SEED);times=[]
    allcases=read(out/'plugin_cases.csv')
    heads={k:json.loads((out/(k+'.json')).read_text()) for k in ['bfree','drct']}
    for t in timing:
        key=t['id'];raw=paths[key].read_bytes()
        assert sha(raw)==key
        tic=time.perf_counter_ns()
        z=features(raw);review(heads['bfree'],.5,z)
        times.append(dict(id=key,forced_plugin_ms=(time.perf_counter_ns()-tic)/1.e6))
    save(out/'plugin_timing.csv',times)
    full=read(out/'per_image.csv')
    for d in ['bfree','drct']:
        cases=[q for q in allcases if q['detector']==d and q['set']!='synthbuster']
        assert len(cases)==2998
        predictions={q['id']:q for q in cases}
        assert len(predictions)==2998
        detail=[t for t in full if t['detector']==d and t['split']=='test' and t['dataset']!='synthbuster']
        assert len(detail)==len(cases)
        assert all((float(t[d+'_archive'])>=.5)==(float(t[d+'_observed'])>=.5) for t in timing)
        matched=0
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            for item in timing[:24]:
                key=item['id'];path=Path(tmp)/'test.png'
                Image.frombytes('RGB',(512,512),paths[key].read_bytes()).save(path,compress_level=0)
                val=review_file(path,float(predictions[key]['first']),out/(d+'.json'))
                assert val['decision']==int(predictions[key]['decision'])
                matched+=val['reviewed']
        print(d,'24 png cases verified including',matched,'reviewed',flush=True)
        pm={v['method']:v for v in read(out/'policies.csv') if v['set']=='primary' and v['fit']=='pooled' and v['detector']==d}
        for key in ['base','recal','plus_patch','plus_direct','plus_both','real_all','real_hard','plus_random']:
            v=pm[key]
            assert sum(int(t['class_'+key])!=int(t['y']) for t in detail)==int(v['error'])
        for key in ['first','stable_target','stable_random','plus_patch']:
            vals=[]
            for s in PRIMARY:
                use=[t for t in detail if t['dataset']==s and int(t['hard'])]
                vals.append(roc_auc_score([int(t['y']) for t in use],[float(t[key]) for t in use]))
            expected=next(float(t['value']) for t in read(out/'intervals.csv') if t['detector']==d and t['metric']=='hard_source_macro_auc' and t['method']==key)
            assert abs(expected-np.mean(vals))<1e-8
        vals=[t for t in read(out/'fp_controls.csv') if t['detector']==d and t['head']=='raw11_16']
        v=next(t for t in vals if t['set']=='primary')
        assert sum(int(q['decision'])!=int(q['label']) for q in cases)==int(v['error'])
        n=len(cases)
        assert sum(int(t['reviewed']) for t in cases)==int(v['sent'])
        for view in ['pooled','exclude']:
            for s in PRIMARY:
                line=next(t for t in vals if t['set']==s and t['hold']==(s if view=='exclude' else view))
                summary.append(dict(detector=d,reference=view,set=s,n=line['n'],sent=line['sent'],
                  original_errors=line['initial_error'],new_errors=line['error'],fixed=line['fixed'],broken=line['broken'],net=line['net']))
        ms=np.array([v['forced_plugin_ms'] for v in times]);query=np.array([float(c[d+'_ms']) for c in timing])
        estimated=query.mean()+ms.mean()*int(v['sent'])/n
        print(d,'head mean p50 p95',ms.mean(),np.percentile(ms,[50,95]),'baseline, estimate, all',query.mean(),estimated,query.mean()+ms.mean())
    save(out/'source_transfer.csv',summary)
    print('All checks passed')
if __name__=='__main__':verify(*(Path(p) for p in sys.argv[1:4]))
