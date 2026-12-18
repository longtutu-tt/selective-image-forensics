from verify import verify
import compare,train4,eval4
from fit4 import *
def run_all(s):
    old=readmodel(s/'results/compact.npz')
    fitted=fit(s)
    fitted['filters']=old['filters']
    np.savez(s/'results/maps.npz',**fitted)
    train4.main(s)
    new=readmodel(s/'results/compact.npz')
    print('max absolute parameter difference',max(abs(np.asarray(old[k])-new[k]).max() for k in new))
    eval4.run(s);eval4.pixels(s)
    import subprocess
    for tail in [[],['audit']]:
        subprocess.run([sys.executable,str(Path(__file__).with_name('compare.py')),str(s)]+tail,check=True)
    verify(s)
if __name__=='__main__':run_all(Path(sys.argv[1]))
