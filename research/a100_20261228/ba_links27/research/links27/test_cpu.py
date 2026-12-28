"""Protocol checks on CPU, independent of stored weights or GPU allocation."""
import ast,sys,unittest
from pathlib import Path
import torch
from kin27 import checks,audit,oracle
from ov27 import METHODS,gen,projectors,Small
from torch.nn import functional as F
class Suite(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11);torch.set_num_threads(1)
    def test_schedule(self):
        mod=ast.parse(Path(__file__).with_name('dispatch.py').read_text())
        order=next(ast.literal_eval(n.value)for n in mod.body if isinstance(n,ast.Assign)and getattr(n.targets[0],'id',None)=='ORDER')
        self.assertEqual([x.split('_')[0] for x in order],[f'{i:02}'for i in range(1,13)]+['12a'])
        self.assertEqual(len(order),len(set(order)))
    def test_identities(self):
        self.assertLess(checks()['kron_error'],1e-10)
    def test_order(self):
        audit()
        for row in oracle():
            self.assertEqual(row['accuracy'],1.)
            if row['d']>1:
                self.assertEqual(row['pair'],1.)
                self.assertEqual(row['linear_pair'],0.)
    def test_norm(self):
        m=Small('KIN').blocks[2]
        v,o=m.v.weight,m.o.weight
        full=v.reshape(8,32,256).transpose(1,2)@o.T.reshape(8,32,256)
        torch.testing.assert_close(projectors(v,o),torch.linalg.matrix_norm(full,ord=2).sum())
    def test_backward(self):
        for task in ('KIN','Z5','S5'):
            net=Small(task)
            for mode in list(METHODS)+(['O2','O3','O4'] if task=='KIN' else []):
                b=gen(23,3,4,task,mode,'cpu')
                self.assertEqual('graph' in b,mode=='O2')
                net.zero_grad()
                loss=F.cross_entropy(net(b,mode,3),b['y']);loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in net.parameters()))
if __name__=='__main__':unittest.main()
