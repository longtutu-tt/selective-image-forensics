from backbones import *
import gc
s,md,other=map(Path,sys.argv[1:4])
OPS[:]=['flip','inverse']
for name in ['drct','bfree','resnetnd','dda']:
    tag='audit-'+name
    while not (s/(tag+'-hashes.csv')).exists() or not (s/'reserve-dda.csv').exists() or len(read(s/'reserve-dda.csv'))!=1200:time.sleep(3)
    test(s,md,other,name,[tag])
    gc.collect();torch.cuda.empty_cache()
