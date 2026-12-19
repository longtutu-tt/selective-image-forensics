"""Collect scored views after all four GPU jobs finish and rebuild summaries."""
from evaluate9 import *
from summary9 import summary
from stress9 import stress
from resplit9 import resplit
from local9 import local
from verify9 import checkresults
import shutil
def plugin(s):
    dst=s/'plugin';f=dst/'frozen';f.mkdir(exist_ok=True,parents=True)
    for name in ['switch.npz','route.npz','texture.npz','a-models.npz','conditional.npz']:shutil.copyfile(s/'frozen'/name,f/name)
    for name in ['native','recode','webp','blind']:shutil.copyfile(s/f'results/{name}.npz',dst/f'{name}.npz')
    for name in ['gate9','side9','signal8','condition','switch8','route','peer','patches','micro','extract']:
        shutil.copyfile(Path(__file__).parent/(name+'.py'),dst/(name+'.py'))
def go(s):
    for d in D:
        src=s/f'r-{d}.csv'
        assert len(pd.read_csv(src))==7200
        shutil.copyfile(src,s/'bank'/src.name)
    o=s/'results'
    run(s,o);summary(o);stress(s,o);resplit(s,o);local(s,o);checkresults(s);plugin(s)
if __name__=='__main__':go(Path(sys.argv[1]))
