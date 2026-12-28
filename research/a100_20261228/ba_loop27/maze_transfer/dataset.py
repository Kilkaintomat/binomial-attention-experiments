"""Same eight features as TaskData, with compact undirected grid edges on disk."""
import hashlib
import numpy as np
import torch
from .data import DATA, adjacency, grid_edges
from .models import positional_mask
from .restore import read, sha


class MazeSet:
    def __init__(self,name,data_dir=DATA):
        self.name=name
        self.meta=read(data_dir/f'{name}.json')
        path=data_dir/f'{name}.npz'
        if sha(path)!=self.meta['sha256']:
            raise ValueError('Data archive differs')
        with np.load(path) as f:
            self.data=dict(f)
        self.size=self.meta['size']
        self.n=self.size**2
        self.rr,self.cc=np.divmod(np.arange(self.n),self.size)
        self.ids=self.data['ids']
        self.y=np.unpackbits(self.data['y'],axis=1,count=self.n)
        self.positions=positional_mask(self.n)
        self.mask_sha=hashlib.sha256(self.positions.tobytes()).hexdigest()
        # Precompute compact passage features; materialize dense corridors on demand.
        left,right=grid_edges(self.size)
        active=np.unpackbits(self.data['edges'],axis=1,count=len(left)).astype(bool)
        self.passages=np.zeros((len(self.ids),self.n,4),dtype=bool)
        horizontal=right-left==1
        for select,ch_rev,ch_fwd in [(horizontal,2,3),(~horizontal,0,1)]:
            self.passages[:,left[select],ch_fwd]=active[:,select]
            self.passages[:,right[select],ch_rev]=active[:,select]

    def __len__(self):
        return len(self.ids)

    def graph(self,indices):
        return adjacency(self.data['edges'][indices],self.size)

    def batch(self,indices,device,seq=False):
        x=np.zeros((len(indices),self.n,8),np.float32)
        x[:,:,:4]=self.passages[indices]
        x[:,:,4]=self.rr
        x[:,:,5]=self.cc
        x[np.arange(len(indices)),self.data['start'][indices],6]=1
        x[np.arange(len(indices)),self.data['goal'][indices],7]=1
        if seq:
            mask=torch.as_tensor(self.positions,device=device).expand(len(indices),-1,-1)
        else:
            mask=torch.as_tensor(self.graph(indices),device=device)
        return {'x':torch.as_tensor(x,device=device),'y':torch.as_tensor(self.y[indices],device=device,dtype=torch.long),'mask':mask}
