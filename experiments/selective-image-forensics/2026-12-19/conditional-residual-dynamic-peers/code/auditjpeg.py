from cohort import *
import pandas as pd
from PIL.JpegImagePlugin import get_sampling
s=Path(sys.argv[1]);sys.path.extend(sys.argv[2:])
import pyarrow.parquet as pq
t=pd.read_csv(s/'n.csv');hs={}
for part in [0,8]:
    ids=dict(zip(t[t.part==part].row,t[t.part==part].id));j=0
    for batch in pq.ParquetFile(s/f'n{part}.parquet').iter_batches(48):
        for z in batch.to_pylist():
            j+=1
            if j not in ids:continue
            with Image.open(io.BytesIO(z['image']['bytes'])) as im:
                hs[ids[j]]=(sha(json.dumps(im.quantization,sort_keys=True).encode()),get_sampling(im))
out=pd.DataFrame([dict(id=u,qhash=hs[u][0],sampling=hs[u][1]) for u in t.id])
out.to_csv(s/'bank/jpeg-meta.csv',index=False)
print(out.qhash.value_counts().head(),pd.crosstab(out.sampling,t.y))
