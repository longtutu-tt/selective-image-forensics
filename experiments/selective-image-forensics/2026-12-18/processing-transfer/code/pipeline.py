"""Offline replay from per-picture scores and local evidence."""
from compare import *
import explore,routing,intervals
def process_tag(s,tag):
    run(s,tag,DETS)
    explore.alt_run(s,tag,DETS)
    routing.run(s,tag,DETS)
    intervals.run(s,tag)
if __name__=='__main__':
    s=Path(sys.argv[1])
    for tag in sys.argv[2:]:
        if tag=='summary':
            intervals.summarize(s);continue
        n=len(read(s/(tag+'.csv')))*10
        for d in DETS:
            f=s/f'{tag}-{d}.csv'
            start=time.time()
            while not (f.exists() and len(read(f))==n):
                if time.time()-start>2400:raise TimeoutError(f)
                time.sleep(8)
        process_tag(s,tag)
