"""Rebuild all tables in a temporary folder, no access to original images required."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
from interval7 import *
from verify7 import verify
from verify_extra import audit,extra
from control7 import control
import tempfile,shutil
def rerun(s):
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        shutil.copytree(s/'bank',folder/'bank')
        run(folder);ci(folder);verify(folder);extra(folder);audit(folder);control(folder)
        n=0;rows=0;diff=0
        for p in (folder/'results').glob('*'):
            orig=s/'results'/p.name;n+=1
            if p.suffix=='.npz':
                old=np.load(orig);new=np.load(p)
                assert set(old.files)==set(new.files)
                for var in old.files:
                    if old[var].dtype.kind=='U':assert str(old[var])==str(new[var])
                    else:
                        diff=max(diff,float(np.max(abs(old[var]-new[var]))))
                        np.testing.assert_allclose(old[var],new[var],rtol=1e-7,atol=1e-8)
                old.close();new.close()
            elif p.suffix in ['.csv','.gz']:
                a,b=pd.read_csv(orig),pd.read_csv(p)
                pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1e-7,rtol=1e-7)
                rows+=len(a)
            else:assert json.loads(p.read_text())==json.loads(orig.read_text())
        print('verified files',n,'CSV rows',rows,'maximum refit delta',diff)
if __name__=='__main__':rerun(Path(sys.argv[1]))
