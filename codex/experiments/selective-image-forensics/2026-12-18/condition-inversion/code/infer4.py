from backbones import *
import gc
s,md,other=map(Path,sys.argv[1:4])
for name in ['drct','bfree','resnetnd','dda']:
    if 'dev' in sys.argv[4:]:
        OPS[:]=list(read(s.parent/'phase3/dev-hashes.csv')[0])[1:]
        test(s.parent/'phase3',md,other,name,['dev'])
    for t in sys.argv[4:]:
        if t=='dev':continue
        OPS[:]=list(read(s/(t+'-hashes.csv'))[0])[1:]
        test(s,md,other,name,[t])
    gc.collect();torch.cuda.empty_cache()
