from backbones import *
import gc
OPS[:]=['native','unknown']
for name in ['drct','bfree','resnetnd','dda']:
    test(*map(Path,sys.argv[1:4]),name,['stream'])
    gc.collect();torch.cuda.empty_cache()
