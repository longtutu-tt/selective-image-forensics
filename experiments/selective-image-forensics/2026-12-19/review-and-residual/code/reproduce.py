from pathlib import Path
import numpy as np,sys,subprocess
s=Path(sys.argv[1]).resolve();here=Path(__file__).parent
before=dict(np.load(s/'results/all-side.npz'))
for script,tail in [('verify5',['replay']),('pixeltest',[]),('sidetrain',[]),('sideci',[]),('shuffle',[]),('specificity',[])]:
    subprocess.run([sys.executable,str(here/f'{script}.py'),str(s),*tail],check=True)
params=dict(np.load(s/'results/all-side.npz'))
print('residual: max parameter change',max(abs(params[k]-v).max() for k,v in before.items()))
