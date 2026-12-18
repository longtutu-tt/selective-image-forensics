"""Reproduce the statistical analyses without raw images, GPUs or detector checkpoints."""
import sys,shutil,subprocess,hashlib,gzip,csv,math,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def main(output):
    dest=Path(output).resolve()
    dest.mkdir(exist_ok=False,parents=True)
    work=dest/'scratch';work.mkdir()
    source=ROOT/'cache'
    for path in source.glob('*.gz'):
        with gzip.open(path,'rb') as f,(work/path.stem).open('wb') as o:shutil.copyfileobj(f,o)
    shutil.copyfile(source/'tiles.npz',work/'tiles.npz')
    for script in ['patchscore','study','diagnostics','uncertain','sensitivity','controls','vector']:
        subprocess.run([sys.executable,'-X','utf8',str(HERE/(script+'.py')),str(work),str(dest)],check=True)
    same=0
    for f in (ROOT/'results').glob('*.csv'):
        p=dest/f.name
        if not p.exists():continue
        if p.read_bytes()==f.read_bytes():same+=1;continue
        with f.open(encoding='utf8') as a,p.open(encoding='utf8') as b:
            for i,(l,r) in enumerate(zip(csv.reader(a),csv.reader(b),strict=True)):
                for x,y in zip(l,r,strict=True):
                    if x==y:continue
                    if not math.isclose(float(x),float(y),abs_tol=1.e-6,rel_tol=1.e-6):
                        raise AssertionError((f.name,i,x,y))
        same+=1
    print('Compared',same,'summary files.')
if __name__=='__main__':main(sys.argv[1])
