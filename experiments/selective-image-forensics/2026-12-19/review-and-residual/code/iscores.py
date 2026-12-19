from backbones import *
import gc
s,md,other=map(Path,sys.argv[1:4])
OPS[:]=['native','unknown','recode','webp']
for d in ['drct','bfree','resnetnd','dda']:
    test(s,md,other,d,['i'])
    gc.collect();torch.cuda.empty_cache()
