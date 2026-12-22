"""Exploratory 49-scalar control. Learns to predict a genuine-only residual readout from texture."""
from condition import rerank,check,shortlist,std,np,Path
from micro import pixels_descriptor
def texture_review(buffers,p,path=None):
    p=check(p);ii=shortlist(p);ans=p>=.5
    if len(p)!=len(buffers):raise ValueError('input mismatch')
    if not len(ii):return ans,ii,np.empty(0)
    xx=np.stack([pixels_descriptor(buffers[i]) for i in ii])[:,[0,1,2,3,7,8,26,27,28,29,33,34]]
    with np.load(path or Path(__file__).with_name('texture.npz')) as m:
        u=std(xx,m['mu'],m['sd'])
        z=np.c_[u,u*u]@m['beta']+m['bias']
    ans[ii]=rerank(p[ii],z)
    return ans,ii,z
