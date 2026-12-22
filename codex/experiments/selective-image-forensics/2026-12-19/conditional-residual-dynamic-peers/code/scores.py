from backbones import *
import gc
s,md,other=map(Path,sys.argv[1:4])
OPS[:]=['recode'] if sys.argv[4]=='o' else ['native','recode','webp']
for d in ['drct','bfree','resnetnd','dda']:
    test(s,md,other,d,sys.argv[4:])
    gc.collect();torch.cuda.empty_cache()
