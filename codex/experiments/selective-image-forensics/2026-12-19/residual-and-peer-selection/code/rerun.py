"""Run from the unpacked bundle. No image, GPU, network or detector required."""
import sys,os,tempfile,shutil,hashlib
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from evaluate import evaluate
from inference6 import ci_table
from test_l import extra
from sensitivity import sensitivity,platt
from leak import test
from verify import verify
from small import small
import pandas as pd,numpy as np
def replay(s):
    with tempfile.TemporaryDirectory() as tmp:
        dst=Path(tmp);shutil.copytree(s/'bank',dst/'bank')
        evaluate(dst);ci_table(dst);extra(dst);sensitivity(dst);platt(dst);test(dst);small(dst);verify(dst)
        n=0;rows=0;maximum=0
        for p in (dst/'results').glob('*'):
            original=s/'results'/p.name;n+=1
            if p.suffix=='.npz':
                x=np.load(original);y=np.load(p)
                assert set(x.files)==set(y.files)
                for col in x.files:
                    maximum=max(maximum,float(np.max(abs(x[col]-y[col]))))
                    np.testing.assert_allclose(x[col],y[col],rtol=1e-7,atol=1e-8)
            elif p.suffix in ['.csv','.gz']:
                x=pd.read_csv(original);y=pd.read_csv(p)
                pd.testing.assert_frame_equal(x,y,check_exact=False,atol=1e-7,rtol=1e-7)
                rows+=len(x)
            else:assert p.read_text('utf8').strip()==original.read_text('utf8').strip()
        print('matches',n,'CSV rows',rows,'max refit abs',maximum)
if __name__=='__main__':replay(Path(sys.argv[1]))
