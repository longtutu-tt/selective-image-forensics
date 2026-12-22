from control7 import *
from texture7 import texture_review
import time
s=Path(sys.argv[1]);o=s/'results';control(s)
out=[]
for k in 'mno':
    lab,x,P=datum(s,k);n=len(lab);y=lab.y.to_numpy()
    data=np.memmap(s/f'{k}-views.rgb',mode='r',dtype='u1').reshape(-1,n,512*512*3)[0 if k=='o' else 1]
    for h,d in enumerate(D):
        p=P[:,h];start=time.perf_counter()
        pred,ii,z=texture_review(data,p,o/'texture.npz')
        ms=1000*(time.perf_counter()-start);xx=raw39(x[ii])[:,[0,1,2,3,7,8,26,27,28,29,33,34]]
        with np.load(o/'texture.npz') as par:
            u=std(xx,par['mu'],par['sd']);v=np.c_[u,u*u]@par['beta']+par['bias']
        assert np.allclose(z,v) and np.array_equal(pred[ii],rerank(p[ii],v))
        out.append(dict(tag=k,det=d,ms=ms,**metrics(y,p>=.5,pred)))
write(out,o,'runtime-texture')
print('matched',len(out),'runtime',sum(t['ms'] for t in out)/sum(t['n'] for t in out))
