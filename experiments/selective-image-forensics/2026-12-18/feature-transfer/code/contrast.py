from effects import *
from itertools import combinations
def main(s):
    out=s/'results';allrows=read(out/'scenes-long.csv')
    tab=[];cross=[];rng=np.random.default_rng(SEED)
    y={r['gen']:[] for r in read(s/'scenes-rows.csv')}
    for r in read(s/'scenes-rows.csv'):y[r['gen']].append(min(int(r['width']),int(r['height'])))
    dump(out/'dimensions.csv',[dict(source=k,n=len(y[k]),minimum=min(y[k]),median=np.median(y[k]),maximum=max(y[k])) for k in sorted(y)])
    for mode in ['raw','fixed']:
        vals={(r['group'],r['view'],r['scene']):float(r[mode]) for r in allrows}
        for i in sorted(set(y)-{'real'}):
            names=sorted(set(r['scene'] for r in allrows if r['group']==i))
            for a in ['jpeg95','jpeg75','resize384']:
                def dif(op):
                    return np.array([vals[i,op,n]-vals['real',op,n] for n in names])
                x=dif('native');xx=dif(a);delta=xx-x
                idx=rng.integers(len(x),size=(5000,len(x)))
                samples=np.median(xx[idx],axis=1)-np.median(x[idx],axis=1)
                tab.append(dict(method=mode,gen=i,view=a,n=len(names),change=np.median(xx)-np.median(x),
                          lo=np.quantile(samples,.025),hi=np.quantile(samples,.975),median_change=np.median(delta)))
        for i,j in combinations(sorted(set(y)-{'real'}),2):
            names=sorted(set(r['scene'] for r in allrows if r['group']==i)&set(r['scene'] for r in allrows if r['group']==j))
            for a in ['native','jpeg95','jpeg75','resize384']:
                x=np.array([vals[i,a,n]-vals[j,a,n] for n in names])
                z=np.median(rng.choice(x,(5000,len(x))),axis=1)
                cross.append(dict(method=mode,left=i,right=j,view=a,n=len(x),median=np.median(x),
                                  lo=np.quantile(z,.025),hi=np.quantile(z,.975),positive=sum(x>0)))
    dump(out/'paired_change.csv',tab);dump(out/'same_prompt.csv',cross)
if __name__=='__main__':main(Path(sys.argv[1]))
