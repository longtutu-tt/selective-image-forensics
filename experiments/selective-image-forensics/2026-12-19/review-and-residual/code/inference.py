from backbones import *
from micro import logit
from lattice import estimate,project,pad
import gc
def gen(s,d):
    rows=read(s/'h.csv');n=len(rows);assert n==480
    views=['native','unknown','recode'];a=read(s/f'h-{d}.csv')
    assert len(a)==3*n
    inp=np.memmap(s/'h-views.rgb',mode='r',dtype='u1',shape=(3,n,STEP))
    rec=[];hashes=[]
    with (s/f'check-{d}-views.rgb').open('wb') as out:
        for j,v in enumerate(views):
            b=a[j*n:(j+1)*n]
            for i in np.argsort(abs(logit(np.array([float(r['p']) for r in b]))),kind='stable')[:n//10]:
                buf=inp[j,i].tobytes();key=sha((v+rows[i]['id']).encode())
                assert b[i]['id']==rows[i]['id'] and b[i]['view']==v
                side,kern,fit=estimate(buf)
                u=np.frombuffer(buf,np.uint8).reshape(512,512,3)[:,::-1].tobytes()
                iv=pad(project(buf,side,kern))
                simple=pad(np.asarray(Image.frombytes('RGB',(512,512),buf).resize((side,side),Image.Resampling.LANCZOS)))
                for k,x in enumerate([u,iv,simple]):
                    out.seek((len(rec)+k*3*(n//10))*STEP);out.write(x)
                rec.append(dict(origid=rows[i]['id'],id=key,view=v,side=side,kernel=kern,fit=fit))
                hashes.append(dict(id=key,flip=sha(u),inverse=sha(iv),padonly=sha(simple)))
    dump(s/f'check-{d}-hashes.csv',hashes);dump(s/f'check-{d}-meta.csv',rec)
if __name__=='__main__':
    s,md,other=map(Path,sys.argv[1:4])
    for d in ['drct','bfree','resnetnd','dda']:
        OPS[:]=['native','unknown','recode']
        test(s,md,other,d,['h'])
        gen(s,d)
        OPS[:]=['flip','inverse','padonly']
        test(s,md,other,d,['check-'+d])
        gc.collect();torch.cuda.empty_cache()
