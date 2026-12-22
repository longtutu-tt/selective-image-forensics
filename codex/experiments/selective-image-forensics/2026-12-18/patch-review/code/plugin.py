"""Exploratory 11-channel post-hoc head. No inference-time dependencies beyond NumPy and Pillow."""
from extract import features
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image
def representation(z,params):
    a=np.clip((z-np.asarray(params['loc'],dtype='f'))/np.asarray(params['scale'],dtype='f'),-8,8)
    grid=a[:,:2].reshape(8,8,2)
    padded=np.pad(grid,((1,1),(1,1),(0,0)),constant_values=np.nan)
    neighbors=[padded[i:i+8,j:j+8] for i in range(3) for j in range(3) if (i,j)!=(1,1)]
    typical=np.nanmedian(np.stack(neighbors),axis=0).reshape(64,2)
    ids=np.argsort(-np.abs(a[:,:2]-typical).sum(1),kind='stable')[:16]
    return np.median(a[ids,2:],axis=0),ids
def review(params,first,z):
    if not 0<=first<=1:raise ValueError('Expected AI score in [0,1]')
    if abs(first-.5)>params['margin']:
        return dict(first=first,reviewed=False,decision=int(first>=.5))
    v,ids=representation(z,params)
    p=np.clip(first,1e-6,1-1.e-6)
    x=np.r_[np.log(p/(1-p)),v]
    val=np.dot((x-params['mean'])/params['std'],params['coef'])+params['bias']
    score=float(1/(1+np.exp(-np.clip(val,-80,80))))
    return dict(first=first,reviewed=True,head_score=score,threshold=params['threshold'],
                decision=int(score>=params['threshold']),tile_indices=ids.tolist())
def review_file(path,first,model):
    params=json.loads(Path(model).read_text(encoding='utf8'))
    if abs(first-.5)>params['margin']:return review(params,first,None)
    with Image.open(path) as im:
        if min(im.size)<512:raise ValueError('The experiment used a 512 by 512 center crop. Do not silently resize.')
        x,y=(im.width-512)//2,(im.height-512)//2
        z=features(im.convert('RGB').crop((x,y,x+512,y+512)).tobytes())
    return review(params,first,z)
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('model',choices=['bfree','drct'])
    a.add_argument('score',type=float,help='Frozen AI score on the same RGB center area')
    a.add_argument('image')
    args=a.parse_args()
    print(json.dumps(review_file(args.image,args.score,Path(__file__).with_name(args.model+'.json')),indent=2))
