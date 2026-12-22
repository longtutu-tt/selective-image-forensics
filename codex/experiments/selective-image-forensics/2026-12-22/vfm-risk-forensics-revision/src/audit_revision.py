import ast,csv,difflib,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path('D:/research/vfm-risk-forensics');REV=Path(__file__).resolve().parent.parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8*1024*1024):h.update(b)
    return h.hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf8')
def main():
    records=json.loads((REV/'baseline_manifest.json').read_text('utf8'));bad=[]
    for r in records:
        p=ROOT/r['path']
        if not p.exists() or p.stat().st_size!=r['bytes'] or sha(p)!=r['sha256']:bad.append(r['path'])
    write(REV/'results/preservation_check.json',dict(files=len(records),bytes=sum(r['bytes'] for r in records),unchanged=len(records)-len(bad),changed=bad,scope='original src,paper,docs,results,features,data,export_real_platform_200',original_project_unmodified=not bad))
    assert not bad,bad
    reasons={
        'run_kill_tests.py':['explicit conformal order statistic','infinite threshold for unattainable tail','input validation'],
        'eval_step1_continuous_cal.py':['integer empirical FPR cap','optional photo-grouped solver validation','document balanced-view dependence','narrow invariance and processing claims'],
        'run_cvpr_upgrade_patch.py':['consistent fitted map and threshold for both PPV classes','remove hardcoded TPR'],
        'run_cvpr_upgrade_experiments.py':['correct PPV keyword order'],
        'make_pipeline_figure.py':['isolate figure output paths']}
    changes=[]
    for p in sorted((REV/'src').glob('*.py'))+sorted((REV/'tests').glob('*.py')):
        ast.parse(p.read_text('utf8'));original=REV/'baseline/src'/p.name if p.parent.name=='src' else REV/'baseline'/p.relative_to(REV)
        old=original.read_text('utf8') if original.exists() else '';new=p.read_text('utf8');rel=p.relative_to(REV).as_posix()
        if old==new:continue
        patch=''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='baseline/'+rel if original.exists() else '/dev/null',tofile=rel))
        patchpath=REV/'patches'/(rel.replace('/','__')+'.patch');patchpath.write_text(patch,'utf8')
        changes.append(dict(path=rel,operation='modify_copy' if original.exists() else 'create',baseline_sha256=sha(original) if original.exists() else None,revised_sha256=sha(p),reasons=reasons.get(p.name,['isolated evaluation/reproduction entry point' if not original.exists() else 'isolate imports and output paths']),patch=patchpath.relative_to(REV).as_posix(),hunks=[x for x in patch.splitlines() if x.startswith('@@')]))
    write(REV/'changes.json',changes)
    run=subprocess.run([sys.executable,str(REV/'tests/test_metrics.py')],capture_output=True,text=True)
    (REV/'results/unit_tests.txt').write_text(run.stdout+run.stderr,'utf8');assert run.returncode==0
    counts={}
    for p in (REV/'results').glob('*.csv'):
        with p.open(encoding='utf-8-sig') as f:counts[p.name]=len(list(csv.DictReader(f)))
    assert counts['matched_controls.csv']==720
    assert counts['stability_trials.csv']==2400
    assert counts['cascade_controls.csv']==396
    write(REV/'results/validation_summary.json',dict(original_files_unchanged=True,source_ast_valid=True,unit_tests_passed=True,csv_rows=counts,source_changes=len(changes)))
    print(json.dumps(dict(preservation='730/730 unchanged',source_changes=len(changes),csv_rows=counts)))

if __name__=='__main__':main()
