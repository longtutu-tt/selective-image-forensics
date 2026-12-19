from light import *
import pandas as pd,sys
from peer import D,choose
import json
dev=['stream','h','i','known','ext']
def train(a):
    arr=[np.load(a/f'{k}.npy') for k in dev]
    y=[pd.read_csv(a/f'{k}.csv').y.to_numpy() for k in dev]
    w=np.concatenate([.5/np.bincount(z)[z] for z in y])/len(y)
    g=np.repeat(np.arange(len(y)),list(map(len,y)))
    y=np.concatenate(y);raw=np.vstack(arr);mu=w@raw.mean(1)
    sd=np.sqrt(w@((raw-mu)**2).mean(1)).clip(1.e-5);x=((raw-mu)/sd).clip(-5,5)
    diff=x-x.mean(1,keepdims=True);delta=diff[y==0].reshape(-1,x.shape[-1]);rw=np.repeat(2*w[y==0]/3,3)
    u=delta[:,:39];op=np.linalg.solve(u.T@(rw[:,None]*u)+.1*np.eye(39),u.T@(rw[:,None]*delta[:,39:]))
    mat=np.eye(x.shape[-1]);mat[:39,39:]=-op
    masks={'main':mat[:,39:],'plain':np.eye(249)[:,39:],'raw':np.eye(249)[:,:39],
           'multi':np.eye(249)[:,39:129],'phase':np.eye(249)[:,129:],
           'd_multi':mat[:,39:129],'d_phase':mat[:,129:],'no_align':mat[:,39:],
           'all':np.eye(249)}
    pars={};stats=[]
    for name,m in masks.items():
        z=x@m
        avg=w@z.mean(1)
        scale=np.sqrt(w@((z-avg)**2).mean(1)).clip(1.e-5)
        z=z/scale;within=z.copy()
        for gi in np.unique(g):
            ii=g==gi;within[ii]-=np.einsum('i,ijk->jk',w[ii]/w[ii].sum(),z[ii])
        wt=np.repeat(w/3,3);r=(z-z.mean(1,keepdims=True)).reshape(-1,z.shape[-1])
        v=within.reshape(r.shape)
        h=v.T@(wt[:,None]*v)+.1*np.eye(v.shape[1])
        if name!='no_align':h+=2*r.T@(wt[:,None]*r)
        coef=2*np.linalg.solve(h,v.T@(wt*np.repeat(2*y-1,3)))/scale
        # Fold nuisance regression and head, exactly, into the one scalar readout.
        pars[name]=dict(center=mu,scale=sd,weight=m@coef,bias=-avg@coef)
        assert np.allclose(score(raw,pars[name]),(x@m-avg)@coef)
    # Genuine-only variant uses its own normalization, map and distance. No fake labels as negatives.
    rx=raw[y==0];cm=rx.mean((0,1));cs=rx.std((0,1)).clip(1e-5)
    rx=((rx-cm)/cs).clip(-5,5);dd=(rx-rx.mean(1,keepdims=True)).reshape(-1,249)
    a1=dd[:,:39];b1=dd[:,39:]
    proj=np.linalg.solve(a1.T@a1+.1*len(dd)*np.eye(39),a1.T@b1)
    ex=rx[:,:,39:]-rx[:,:,:39]@proj;em=ex.mean((0,1));es=ex.std((0,1)).clip(1e-5)
    norm=np.log(.05+np.mean(((ex-em)/es)**2,axis=2))
    pars['real']=dict(center=cm,scale=cs,proj=proj,em=em,es=es,mean=norm.mean(),sd=norm.std())
    return pars
def distance(raw,p):
    x=((raw-p['center'])/p['scale']).clip(-5,5)
    r=(x[...,39:]-x[...,:39]@p['proj']-p['em'])/p['es']
    return (np.log(.05+np.mean(r*r,axis=-1))-p['mean'])/p['sd']
def fit(s):
    a=s/'bank';b=s/'results';b.mkdir(exist_ok=True)
    cal=pd.read_csv(a/'calibration.csv')
    rows=[];maps={}
    for n in [32,64,128,256,512]:
        q=cal.iloc[:n];pair,best,tab=choose(q[D],q.y);maps[n]=pair
        for r in tab:r.update(picked=int(pair[r['det']]==r['peer']),strong=int(best[r['det']]==r['peer']))
        rows+=tab
        if n==256:maps['strong']=best
    pd.DataFrame(rows).to_csv(b/'matrix.csv',index=False)
    (b/'pairs.json').write_text(json.dumps(maps,indent=2))
    ps=train(a)
    np.savez_compressed(b/'light.npz',**ps['main'])
    np.savez_compressed(b/'heads.npz',**{k+'_'+n:val for k,par in ps.items() for n,val in par.items()})
    return ps,maps
if __name__=='__main__':print(fit(Path(sys.argv[1]))[1])
