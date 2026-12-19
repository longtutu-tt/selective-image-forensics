from o_extra import *
import condition
def control(s,rgb=False):
    a=s/'bank';o=s/'results';ps=train_a(s);par=ps['conditional']
    train=[];cal=[]
    for k in 'hijk':
        lab,x=load0(s,k)
        ix=lab[lab.y==0].id.map(key).sort_values().index;split=len(ix)*3//4
        train.append(x[ix[:split]]);cal.append(x[ix[split:]])
    def design0(x,method):
        u=raw39(x)
        if method=='texture':return u[:,[0,1,2,3,7,8,26,27,28,29,33,34]]
        return u
    train,cal=[np.vstack(z).reshape(-1,16,25) for z in (train,cal)]
    models={}
    for name in ['texture','all39']:
        xt=design0(train,name);mu,sd=moments(xt)
        h=std(xt,mu,sd);h=np.c_[h,h*h]
        u=std(design0(cal,name),mu,sd);u=np.c_[u,u*u]
        yi=infer(train,par,'lower');yc=infer(cal,par,'lower')
        center=h.mean(0);h-=center
        beta=np.linalg.solve(h.T@h+.05*len(h)*np.eye(h.shape[1]),h.T@yi)
        bias=yi.mean()-center@beta
        v=yc-u@beta-bias
        models[name]=(mu,sd,beta,bias,np.median(v),v.std())
    mu0,sd0,beta0,bias0,_,_=models['texture']
    np.savez_compressed(o/'texture.npz',mu=mu0,sd=sd0,beta=beta0,bias=bias0)
    rng=np.random.default_rng(71041);out=[];binary=[];c0=pd.read_csv(o/'repeat-cases.csv.gz');count=0
    for k in 'mno':
        lab,x,P=datum(s,k);n=len(x);y=lab.y.to_numpy();r,f=paired(lab)
        w=rng.multinomial(len(r),np.ones(len(r))/len(r),size=5000)/len(r)
        def ci(z):return tuple(100*np.quantile(w@z,[.025,.975]))
        u=infer(x,par,'lower');ev={'lower':u}
        for name,(mu,sd,beta,bias,c,dev) in models.items():
            h=std(design0(x,name),mu,sd);h=np.c_[h,h*h]
            pred=h@beta+bias
            ev['explained_'+name]=pred;ev['left_'+name]=(u-pred-c)/dev
        for method,z in ev.items():
            win=(z[f]>z[r])+.5*(z[f]==z[r]);lo,hi=ci(win)
            diffs=[]
            for h,d in enumerate(D):
                p=P[:,h];ii=shortlist(p);q=p>=.5;prev=q==y
                q[ii]=rerank(p[ii],z[ii]);delta=(q==y).astype(float)-prev
                diffs.append(delta)
                binary.append(dict(tag=k,det=d,method=method,fix=(delta==1).sum(),harm=(delta==-1).sum(),net=delta.sum()))
            v=np.mean(diffs,axis=0);a1,b1=ci(.5*(v[r]+v[f]))
            out.append(dict(tag=k,method=method,wins=win.sum(),rate=100*win.mean(),rlo=lo,rhi=hi,gain=v.mean()*100,lo=a1,hi=b1))
        if rgb:
            data=np.memmap(s/f'{k}-views.rgb',mode='r',dtype='u1').reshape(-1,n,512*512*3)[0 if k=='o' else 1]
            for h,d in enumerate(D):
                b=c0[(c0.tag==k)&(c0.det==d)];p=P[:,h]
                for m,mode in [('lower','fixed'),('low_single','single')]:
                    ans,_,_=condition.review(data,p,mode,o/'conditional.npz','lower')
                    assert np.array_equal(ans,b[m]);count+=1
                strong=json.loads((o/'map.json').read_text())['prior']['strong'][d]
                called=[]
                def peer(name,ix):
                    called.extend(ix);return P[ix,D.index(name)]
                ans,ii,sel,g=route.review(data,p,d,peer,o/'route.npz',False,o/'mixed.npz',strong)
                assert len(called)==len(set(called))==n//10 and np.array_equal(ans,b.consensus)
                assert np.array_equal(sel,b.pick_consensus.to_numpy()[ii]);count+=1
            print('plugin checks',k,count,flush=True)
    write(out,o,'texture');write(binary,o,'texture-counts')
if __name__=='__main__':control(Path(sys.argv[1]),'rgb' in sys.argv)
