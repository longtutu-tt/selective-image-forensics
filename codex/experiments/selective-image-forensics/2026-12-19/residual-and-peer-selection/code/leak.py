"""Can a separate low-capacity readout still recover controlled nuisance parameters?"""
from evaluate import *
from mixture import regress
def test(s):
    a=s/'bank';o=s/'results';mu,sd,m=regress(a)
    tt={};zz={};pars=train(a)
    for k in 'jkl':
        meta=pd.read_csv(a/f'{k}-chain.csv')
        xx=np.load(a/f'{k}.npy')
        if k!='l':xx=xx[:,2]
        x=((xx-mu)/sd).clip(-5,5)
        zz[k]=dict(raw=x[:,:39],plain=x[:,39:],adjusted=x@m,main_score=score(xx,pars['main'])[:,None],
                   plain_score=score(xx,pars['plain'])[:,None],no_align_score=score(xx,pars['no_align'])[:,None])
        tt[k]=np.c_[meta.side,meta.q1,meta.q2,meta.brightness,meta.saturation,meta.codec=='WEBP']
    rows=[]
    for key,xx in zz['j'].items():
        center=xx.mean(0);scale=xx.std(0).clip(1e-5);x=(xx-center)/scale
        mu=tt['j'].mean(0)
        w=np.linalg.solve(x.T@x+.1*len(x)*np.eye(x.shape[1]),x.T@(tt['j']-mu))
        for k in 'kl':
            pred=((zz[k][key]-center)/scale)@w+mu
            y=tt[k];r2=1-((pred-y)**2).mean(0)/y.var(0)
            rows.append(dict(tag=k,method=key,side=r2[0],q1=r2[1],q2=r2[2],bright=r2[3],sat=r2[4],webp_auc=auc(y[:,-1],pred[:,-1])))
    pd.DataFrame(rows).to_csv(o/'leak.csv',index=False)
if __name__=='__main__':test(Path(sys.argv[1]))
