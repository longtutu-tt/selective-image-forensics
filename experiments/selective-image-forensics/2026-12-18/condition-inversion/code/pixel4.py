from fit4 import *
def fix(task):
    root,tag,id,i,j,k,n,op,y,p,hh,filters=task
    with (root/(tag+'-views.rgb')).open('rb') as f:
        f.seek(i*STEP);base=f.read(STEP);f.seek((k*n+i)*STEP);buf=f.read(STEP)
    assert sha(buf)==hh and sha(base)==id
    rep=pixel_restore(buf,p,filters)
    def mse(x):return float(np.mean((np.frombuffer(x,'u1').astype('f')-np.frombuffer(base,'u1'))**2,dtype='d'))
    rid=sha((tag+op+id).encode())
    a,b=mse(buf),mse(rep)
    return rep,dict(id=rid,fixed=sha(rep)),dict(id=rid,tag=tag,origid=id,view=op,y=y,mse_before=a,mse_after=b,delta_psnr=10*np.log10(max(a,1e-12)/max(b,1e-12)) if a>0 else '')
def main(s):
    m=readmodel(s/'results/maps.npz');tasks=[]
    for t in ['ext']+TAGS[:4]:
        rows,z=loadset(s,t);h=read(loc(s,t)/(t+'-hashes.csv'));n=len(rows)
        ids=list(range(n))
        if t!='ext':
            ids=sum([sorted([i for i,r in enumerate(rows) if r['y']==y],key=lambda j:sha(('px4'+rows[j]['id']).encode()))[:40] for y in ['0','1']],[])
        for k in ([0,1] if t=='ext' else [2,5,9]):
            op=(['native','unknown'] if t=='ext' else OPS)[k]
            p=soft(encode(z[:,k],m),m)
            for i in ids:
                tasks.append((loc(s,t),t,rows[i]['id'],i,len(tasks),k,n,op,rows[i]['y'],p[i],h[i][op],m['filters']))
    hashes=[];mapping=[]
    with (s/'repaired-views.rgb').open('wb') as o,ProcessPoolExecutor(5) as pool:
        for buf,h,row in pool.map(fix,tasks,chunksize=4):
            o.write(buf);hashes.append(h);mapping.append(row)
            if len(hashes)%400==0:print(len(hashes),flush=True)
    dump(s/'results/pixel-map.csv',mapping);dump(s/'repaired-hashes.csv',hashes)
if __name__=='__main__':main(Path(sys.argv[1]))
