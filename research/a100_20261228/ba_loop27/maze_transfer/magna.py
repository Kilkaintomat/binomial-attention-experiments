"""Dense backend port of MAGNALayer, upstream b37162830b5fe2582316390ca7853b4f30bbd129.

Same incoming-edge normalization, PPR recurrence, projections, sample-STD norms,
FFN and dropout locations. The adapter supplies the original reachability inputs
and target readout. No top-k pruning or external edge deletion is used.
"""
import torch
from torch import nn
from torch.nn import functional as F


class STDLayerNorm(nn.Module):
    def __init__(self,num_features,eps=1e-6):
        super().__init__();self.a_2=nn.Parameter(torch.ones(num_features));self.b_2=nn.Parameter(torch.zeros(num_features));self.eps=eps
    def forward(self,x):return self.a_2*(x-x.mean(-1,keepdim=True))/(x.std(-1,keepdim=True)+self.eps)+self.b_2


class PositionwiseFeedForward(nn.Module):
    def __init__(self,model_dim,d_hidden,dropout=.1):
        super().__init__();self.w_1=nn.Linear(model_dim,d_hidden);self.w_2=nn.Linear(d_hidden,model_dim);self.dropout=nn.Dropout(dropout)
        gain=nn.init.calculate_gain('relu');nn.init.xavier_normal_(self.w_1.weight,gain=gain);nn.init.xavier_normal_(self.w_2.weight,gain=gain)
    def forward(self,x):return self.w_2(self.dropout(F.relu(self.w_1(x))))


class MAGNABlock(nn.Module):
    def __init__(self,width=128,heads=4,alpha=.15,hops=4,feat_drop=0.,attn_drop=0.):
        super().__init__();self.width=width;self.heads=heads;self.alpha=alpha;self.hops=hops
        self.feat_drop=nn.Dropout(feat_drop);self.attn_drop=nn.Dropout(attn_drop);self.leaky_relu=nn.LeakyReLU(.2)
        self.fc=nn.Linear(width,width,bias=False);self.fc_out=nn.Linear(width,width,bias=False);self.res_fc=nn.Identity()
        self.attn_h=nn.Parameter(torch.empty(1,heads,width//heads));self.attn_t=nn.Parameter(torch.empty(1,heads,width//heads))
        self.graph_norm=STDLayerNorm(width);self.feed_forward=PositionwiseFeedForward(width,4*width);self.ff_norm=STDLayerNorm(width)
        gain=nn.init.calculate_gain('tanh');nn.init.xavier_normal_(self.fc.weight,gain=gain)
        nn.init.xavier_normal_(self.attn_t,gain=gain);nn.init.xavier_normal_(self.attn_h,gain=gain)
    def forward(self,x,mask,valid):
        b,n,d=x.shape
        v=self.fc(self.feat_drop(self.graph_norm(x))).reshape(b,n,self.heads,d//self.heads)
        eh=(v.tanh()*self.attn_h).sum(-1).transpose(1,2)
        et=(v.tanh()*self.attn_t).sum(-1).transpose(1,2)
        scores=self.leaky_relu(et[:,:,:,None]+eh[:,:,None,:])
        # Padding has a self-loop in the supplied mask, then is zeroed explicitly.
        a=scores.masked_fill(~mask[:,None],-torch.inf).softmax(-1)
        v=v.transpose(1,2)*valid[:,None,:,None];z=v
        for _ in range(self.hops):z=self.feat_drop((1-self.alpha)*(self.attn_drop(a)@z)+self.alpha*v)
        y=x+self.feat_drop(self.fc_out(z.transpose(1,2).reshape(b,n,d)))
        return (y+self.feat_drop(self.feed_forward(self.ff_norm(y))))*valid[...,None]
