from views import *
from sidecar import residual
def calc(task):
    f,start=task
    with f.open('rb') as p:p.seek(start*STEP);buf=p.read(STEP)
    return residual(buf),sha(buf)
def run(s):
    a=s/'side';a.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as ex:
        for tag in ['dev','fresh','bench','small','known','h','stream','ext','reserve','i']:
            root=s if tag in ['h','i'] else s.parent/('phase4' if tag in ['ext','reserve'] else 'phase3')
            if (a/f'{tag}.npy').exists():continue
            hashes=read(root/f'{tag}-hashes.csv');n=len(hashes)
            ops=list(hashes[0])[1:]
            assert len(ops) in [2,3,4,10]
            task=((root/f'{tag}-views.rgb',i) for i in range(n*len(ops)))
            t=time.time();z=[]
            for i,(v,h) in enumerate(ex.map(calc,task,chunksize=12)):
                assert h==hashes[i%n][ops[i//n]];z.append(v)
            x=np.stack(z).reshape(len(ops),n,-1).transpose(1,0,2)
            assert x.shape[-1]==90 and np.isfinite(x).all()
            np.save(a/f'{tag}.npy',x)
            print(tag,x.shape,round(time.time()-t,2),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
