import hashlib
import numpy as np
from revision_common import *

def train_views(mp,prefix):
    sv=load_source_views(prefix,with_ids=True);ids=set(mp['fold_a_photo_ids']);zs=[];tags=[]
    for g,v in sv.items():
        ix=np.isin(v['sample_id'],list(ids))
        for vn in ['clean','proc','comp1','comp2']:zs.append(v[vn][ix]);tags.extend([g]*int(ix.sum()))
    return np.vstack(zs),np.array(tags)
def uniform(ids):
    return np.array([int.from_bytes(hashlib.sha256(('cascade-fixed-seed-20261222|'+str(x)).encode()).digest()[:8],'big')/2**64 for x in ids])

def main():
    bs=models();rows=[];gates=[];plans={}
    for cv in ['historical','photo_grouped']:
        for excl in [None,'laion5b','aivr20k_real']:
            ml=bs[(cv,'pe')][excl];mg=bs[(cv,'pebigg')][excl]
            assert np.array_equal(ml['cal_photo_ids'],mg['cal_photo_ids'])
            zl,ga=train_views(ml,'pe');zg,gg=train_views(mg,'pebigg');assert np.array_equal(ga,gg)
            for method,a in [('Raw',0.),('Half',.5),('DiffCal',1.)]:
                al=score(ml,zl,a);ag=score(mg,zg,a)
                mu_l,sd_l=float(al.mean()),float(al.std());mu_g,sd_g=float(ag.mean()),float(ag.std())
                norml=lambda z:(score(ml,z,a)-mu_l)/sd_l
                normg=lambda z:(score(mg,z,a)-mu_g)/sd_g
                ac=(al-mu_l)/sd_l;center=threshold(ac,ga,'Grp')
                slb=norml(ml['Z_cal']);sgb=normg(mg['Z_cal']);tags=ml['cal_src_tags']
                for budget in [.1,.2,.5]:
                    width=float(np.quantile(np.abs(ac-center),budget))
                    for router in ['margin','random']:
                        route=lambda s,ids: np.abs(s-center)<=width if router=='margin' else uniform(ids)<budget
                        rb=route(slb,ml['cal_photo_ids']);tau=threshold(np.where(rb,sgb,slb),tags,'Grp')
                        key='|'.join(map(str,[cv,excl,method,budget,router]))
                        plans[key]=dict(mu_l=mu_l,sd_l=sd_l,mu_g=mu_g,sd_g=sd_g,center=center,width=width,tau=tau,budget=budget,router=router,method=method)
                        gates.append(dict(validation=cv,excluded=excl or 'none',method=method,router=router,nominal_budget=budget,width=width,center=center,threshold=tau,foldB_call=float(rb.mean())))
                        for suite in SUITES:
                            if SUITE_EXCLUDE.get(suite)!=excl:continue
                            dl=dataset('pe',suite,set(ml['fold_a_photo_ids'])|set(ml['cal_photo_ids']));dg=dataset('pebigg',suite,set(mg['fold_a_photo_ids'])|set(mg['cal_photo_ids']))
                            assert np.array_equal(dl['sample_id'],dg['sample_id']);assert np.array_equal(dl['label'],dg['label'])
                            sl=norml(dl['z_5crop']);sg=normg(dg['z_5crop']);r=route(sl,dl['sample_id']);y=dl['label']
                            cr=float(r[y==0].mean());cf=float(r[y==1].mean())
                            rows.append(dict(validation=cv,suite=suite,method=method,router=router,nominal_budget=budget,call_real=cr,call_fake=cf,call_pi5=.95*cr+.05*cf,call_balanced=float(r.mean()),**metrics(y,np.where(r,sg,sl),tau)))
    writecsv('cascade_gates.csv',gates);writecsv('cascade_controls.csv',rows)
    writejson('cascade_plans.json',plans)
    print('Cascade rows',len(rows),flush=True)

if __name__=='__main__':main()
