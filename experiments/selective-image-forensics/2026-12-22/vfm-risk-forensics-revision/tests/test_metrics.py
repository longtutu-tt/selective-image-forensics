import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run_kill_tests import conformal_quantile,ppv_at_pi
from eval_step1_continuous_cal import tpr_at_exact_fpr,group_conformal_quantile

class MetricsTests(unittest.TestCase):
    def test_order(self):
        for n in [1,5,19,20,25,40,99,125,300,550]:
            for alpha in [.01,.05,.1,.5]:
                k=int(np.ceil((n+1)*(1-alpha)))
                expected=k-1 if k<=n else np.inf
                self.assertEqual(conformal_quantile(np.arange(n)[::-1],alpha),expected)
    def test_invalid(self):
        for v in [[],[np.nan],[np.inf],[[1,2]]]:
            with self.assertRaises(ValueError):conformal_quantile(v,.05)
        for a in [0,1,-.1]:
            with self.assertRaises(ValueError):conformal_quantile([0,1],a)
    def test_ties(self):
        self.assertEqual(conformal_quantile(np.ones(40),.05),1)
        self.assertEqual(tpr_at_exact_fpr(np.r_[np.zeros(99),np.ones(2)],np.r_[np.arange(99),94,95],.05),.5)
    def test_group(self):
        self.assertEqual(group_conformal_quantile(np.r_[np.arange(40),100+np.arange(40)],np.repeat(['a','b'],40),.05),138)
    def test_ppv(self):
        self.assertAlmostEqual(ppv_at_pi(tpr=.8,fpr=.05,pi=.05),.04/.0875)
    def test_oracle_cap(self):
        for n in [19,25,40,99,100,348]:
            s=np.arange(n,dtype=float); allowed=int(np.floor(n*.05))
            threshold=np.sort(s)[n-allowed-1]
            self.assertLessEqual(np.mean(s>threshold),.05+1e-12)
    def test_local_area(self):
        from revision_common import pauc
        rng=np.random.default_rng(19)
        y=np.r_[np.zeros(500),np.ones(500)]
        s=rng.normal(size=1000)
        ranks=np.searchsorted(np.sort(-s[y==0]),-s[y==1])
        expected=np.clip((.05-ranks/500)/.04,0,1).mean()
        self.assertAlmostEqual(pauc(y,s),expected)

if __name__=='__main__':unittest.main()
