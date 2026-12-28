from common26 import *
import random,torch,numpy as np
from soft22 import Net,F
from tiny import verify
from train import schedule

def cases(d,idx,order,names):
    r=random.Random(idx)
    # Draw the same colours and orders in all name regimes.
    pool=r.sample(range(128,320),8)
    col=r.sample(range(4),4)
    if names=='fixed':pool=list(range(128,136))
    elif names=='unseen':pool=random.Random(idx+99).sample(range(320,384),8)
    rows=[]
    for j in range(1+d):
        for k in r.sample(range(4),4):
            rows.append([pool[j*4+k],3 if j else 2,pool[k] if j else 16+col[k],1])
    if order=='shuffle':r.shuffle(rows)
    facts=sum(rows,[])+[4]
    return [(facts+[pool[4*d+i]],col[i])for i in range(4)]
def predict(m,x,device):
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
        return m(torch.as_tensor(x,device=device))[0][:,0].float()
@torch.no_grad()
def check26(m,d,names,order,device,dest=None):
    rows=[row for i in range(64)for row in cases(d,610000000+1000*d+i,order,names)]
    for x,y in rows:verify(x,y,d)
    x,y=map(np.asarray,zip(*rows))
    x2=x.copy();ix=(x>=16)&(x<=19);x2[ix]=16+(x[ix]-15)%4
    for xx,v in zip(x2,y):verify(xx.tolist(),(int(v)+1)%4,d)
    m.eval();output=[]
    for values in [x,x2]:
        output.append(np.concatenate([predict(m,values[j:j+32],device).cpu().numpy()for j in range(0,len(x),32)]))
    z,w=output;assert np.isfinite(z).all() and np.isfinite(w).all()
    if dest:np.savez_compressed(dest/f'{names}_{order}.npz',pred=z,gold=y,rotated=w)
    pred=z.argmax(1);right=pred==y;repl=w.argmax(1)
    return dict(order=order,names=names,n=len(x),acc=float(right.mean()),all4=float(right.reshape(-1,4).all(1).mean()),
            rotated_acc=float((repl==(y+1)%4).mean()),equivariant=float((repl==(pred+1)%4).mean()),
            query_change=float((pred!=np.roll(pred.reshape(-1,4),1,1).ravel()).mean()),
            logit_change=float(np.abs(z-np.roll(z.reshape(-1,4,4),1,1).reshape(-1,4)).mean()),hash=digest(x,y))
def run_small(dest,c,device='cuda',smoke=False):
    d=c['depth'];nm=c['names'];nq=c['questions'];seed=c['seed']
    torch.set_num_threads(2);torch.manual_seed(seed)
    net=Net(dict(task='vt',dim=256,blocks=4,length=18+16*d,method='V0',padding='dense')).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)
    steps=2 if smoke else 4000
    init=digest(*(p.detach().cpu().numpy()for p in net.parameters()))
    ck=dest/'resume.pt';trace=[];start=0;stream='0'*64
    if ck.exists():
        a=torch.load(ck,map_location=device,weights_only=False)
        net.load_state_dict(a['net']);opt.load_state_dict(a['opt']);start,trace,stream=a['state']
    for i in range(start,steps):
        rng=random.Random(seed*100000+i);cells=[]
        for j in range(32//nq):
            g=cases(d,650000000+seed*1000000+32*i+j,'direct' if j%2==0 else 'shuffle',nm)
            cells.extend(g if nq==4 else [g[rng.randrange(4)]])
        x,y=map(np.asarray,zip(*cells));stream=digest(bytes.fromhex(stream),x,y)
        net.train();target=torch.tensor(y,device=device)
        opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=.0003*schedule(i+1,steps)
        z=predict(net,x,device);loss=F.cross_entropy(z,target);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        if (i+1)%100==0 or i in (0,steps-1):
            u=dict(step=i+1,loss=loss.item(),batch_acc=(z.argmax(-1)==target).float().mean().item())
            trace.append(u);table(dest/'trace.csv',trace);report26(dest,**u)
        if (i+1)%1000==0:save(ck,dict(net=net.state_dict(),opt=opt.state_dict(),state=(i+1,trace,stream)))
    obs=[check26(net,d,n,o,device,dest) for n in ('fixed','random','unseen')for o in ('direct','shuffle')]
    table(dest/'metrics.csv',obs)
    save(dest/'model.pt',net.state_dict())
    finish26(dest,depth=d,questions=nq,names=nm,seed=seed,stream=stream,init=init,
             direct=obs[2]['acc'],shuffle=obs[3]['acc'],passed=min(obs[2]['acc'],obs[3]['acc'])>=.95)
if __name__=='__main__':run_small(*task())
