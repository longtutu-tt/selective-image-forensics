"""Recreate all fitted classifiers from development aggregates, never from external labels."""
from within import *
def export(s):
    bank={}
    sel=read(s/'results/development.csv')
    rows=training_data(s)[:4000];ix={r['id']:j for j,r in enumerate(rows)}
    vec=dict(np.load(s/'old-vectors.npz'))
    z=np.load(s.parent/'tiles.npz')['z'][:4000]
    ctr=make(z,rows)
    dz=np.load(s/'cal-z.npy')
    bank['source']=np.array([t['dataset'] for t in read(s/'cal-rows.csv')])
    pre=np.stack([np.concatenate([raw_vector(dz[i:i+100,j]) for i in range(0,len(dz),100)]) for j in range(4)],axis=1)
    bank['delta']=pre[:,1:]-pre[:,:1]
    for d in DETS:
        i=[ix[r['id']] for r in sel if r['det']==d]
        bank[d+'_p']=np.array([float(rows[j][d]) for j in i])
        for k in vec:bank[d+'_'+k]=vec[k][i]
        bank[d+'_ctr']=ctr[i]
    np.savez_compressed(s/'results/dev-input.npz',**bank)

def verify(out):
    data=dict(np.load(out/'dev-input.npz'))
    sel=read(out/'development.csv')
    a=json.loads((out/'frozen.json').read_text());c=json.loads((out/'control.json').read_text())
    count=0;peak=0
    for d in DETS:
        t=[r for r in sel if r['det']==d]
        el=np.array([r['kind']=='cal' for r in t])
        use=np.flatnonzero(~el)
        g=np.array([r['source'] for r in t]);y=np.array([int(r['label']) for r in t])
        p=data[d+'_p'];x=np.column_stack([lp(p),data[d+'_target']])
        heads={}
        for src in ['pooled']+SOURCES:
            sub=use[g[use]!=src];tail=el&(g!=src)
            dx=data['delta'][data['source']!=src].reshape(-1,11)
            for name,u in [('plain',None),('stable',np.column_stack([np.zeros(len(dx)),dx]))]:
                heads[name+'_'+src]=trainone(x,y,p,sub,tail,list(range(12)),u)
        for key,remove in {**GROUPS,**{k:[i] for i,k in enumerate(NAMES[2:])}}.items():
            heads['drop_'+key]=trainone(x,y,p,use,el,[0]+[i+1 for i in range(11) if i not in remove])
        heads['first']=trainone(x,y,p,use,el,[0])
        for k in ['random','all']:
            heads[k]=trainone(np.column_stack([lp(p),data[d+'_'+k]]),y,p,use,el,list(range(12)))
        five=[2,3,4,5,10]
        sets={'five':five,'control':five+list(range(12,17)),'randctrl':five+list(range(17,22)),
              'diff':list(range(12,17)), 'other6':[i for i in range(1,12) if i not in five]}
        for k,cols in sets.items():
            heads[k]=trainone(np.column_stack([lp(p),data[d+'_ctr']]),y,p,use,el,[0]+cols)
        expected={**a[d],**c[d]}
        assert expected.keys()==heads.keys()
        for k,h in heads.items():
            for key in h:
                peak=max(peak,float(np.max(np.abs(np.array(expected[k][key])-h[key]))))
            count+=1
    print('heads',count,'max abs difference',peak)
    assert peak<1e-5
if __name__=='__main__':
    if '--export' in sys.argv:export(Path(sys.argv[1]))
    verify(Path(sys.argv[1])/'results' if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'results')
