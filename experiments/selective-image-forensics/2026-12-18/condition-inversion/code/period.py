"""Diagnostic only. Assumes resizing occurred. No rejection or inverse."""
import numpy as np
def phase(rgb):
    a=np.frombuffer(rgb,np.uint8).reshape(512,512,3)
    x=np.concatenate([a[:,3::7,1],a[4::7,:,1].T],axis=1).astype('f')
    cols=np.arange(220,489);u=np.minimum(cols,512-cols)
    votes=[]
    for j in [2,3,4]:
        xj=np.abs(np.diff(x,j,axis=0))
        z=np.mean(xj/(.5+xj.mean(0)),axis=1)
        t=np.fft.rfft(z-z.mean(),512)*np.exp(-1j*np.pi*np.arange(257)*(j+1)/512)
        b=t.real
        scale=np.median(abs(b[24:]))+.1
        q=b[u]/scale
        if j%2==0:q*=np.sign(cols-256)
        q[cols%32==0]*=.05
        votes.append(q)
    agg=votes[0]+2*votes[1]+.65*votes[2]
    return int(cols[agg.argmax()]),float(agg.max())
