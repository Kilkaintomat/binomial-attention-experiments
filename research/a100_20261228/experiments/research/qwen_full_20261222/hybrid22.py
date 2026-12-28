from model import Small
from data22 import CLASSES,MAZE
import torch
class Hybrid(Small):
    def __init__(self,cfg):
        super().__init__(CLASSES[cfg['task']],1,cfg.get('scope','both'))
        self.cfg=cfg
    def forward(self,x,src=None,legal=None,r=1,loops=1,observe=None):
        assert loops==1
        n=(x.shape[1]-5)//9 if self.cfg['task'] in MAZE else 1
        for i,s in self.states.items():
            s.r=1 if self.cfg.get('scope')=='last' and i==3 else r
            s.observe=(lambda layer,a:observe(layer,None,a,None)) if observe else None
        support=None
        if self.cfg['task']=='masked':
            support=(legal.gather(2,src[:,None].expand(-1,n,-1)),legal)
        z=super().forward(x,n,support)
        for s in self.states.values():s.observe=None
        return z,0.
