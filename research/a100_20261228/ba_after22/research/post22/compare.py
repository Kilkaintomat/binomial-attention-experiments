from tiny import *
class Track:
    def __init__(self):self.rows={}
    def prepare(self,x,d,mode):
        self.d=d;self.mode=mode
        p=[]
        for a in x:
            loc={a[j]:j for j in range(14,542,4)}
            path=[len(a)-1,loc[a[-1]]]
            for k in range(d):path.append(loc[a[path[-1]+2]])
            path.append(path[-1]+2);p.append(path)
        z=torch.tensor(p,device='cuda')
        self.links=[(z[:,:1],z[:,1:2]),(z[:,1:-2],z[:,2:-1]),(z[:,-2:-1],z[:,-1:])]
    def __call__(self,i,b,a,t):
        for k,(u,v) in enumerate(self.links):
            r=a.transpose(1,2)[torch.arange(len(a),device=a.device)[:,None],u].float()
            hit=(r.argmax(-1)==v[:,:,None]).float()
            s=r.gather(-1,v[:,:,None,None].expand(-1,-1,r.size(2),1))[...,0]
            z=torch.stack([s,hit,r[...,0],-(r*r.clamp_min(1e-30).log()).sum(-1),torch.ones_like(s)],-1).sum((0,1))
            key=(self.d,self.mode,i,k);self.rows[key]=self.rows.get(key,0)+z
def diagnostics(net,fmt,dest,label):
    obs=Track();test(net,fmt,range(1,9),tracker=obs)
    out=[]
    for (d,o,i,k),vals in obs.rows.items():
        for h,(s,hit,sink,entropy,n) in enumerate(vals.tolist()):
            out.append(dict(depth=d,order=o,layer=i,head=h,kind='qcv'[k],s=s/n,argmax=hit/n,sink=sink/n,entropy=entropy/n))
    table(dest/('heads_'+label+'.csv'),out)
def final(net,c,dest):
    method=c['method'];fmt=c['fmt']
    diagnostics(net,fmt,dest,'after')
    grid=[(1,l) for l in (1,2,4,8)] if method=='L' else [(r,1) for r in range(1,65)] if method in ('B-lin','B-MLP') else [(1,1)]
    scores=[];rank=[]
    for r,l in grid:
        a=test(net,fmt,[12,16,32],r,l)
        rank.append((a[0]['acc'],-r,-l));scores+=a
        table(dest/'grid.csv',scores)
    _,r,l=max(rank);r,l=-r,-l
    rows=test(net,fmt,range(1,9),r,l)
    table(dest/'selected.csv',rows+[z for z in scores if z['r']==r and z['L']==l])
    return rows,dict(r=r,L=l)
