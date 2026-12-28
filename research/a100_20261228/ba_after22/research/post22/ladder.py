"""Component diagnostics. Exact-length readout isolates routing from binomial weights."""
from two import *
class Components(nn.Module):
    def __init__(self,method):
        super().__init__();self.method=method
        self.keys=nn.Embedding(384,32)
        self.query=nn.Linear(32,32)
        self.read=nn.Linear(32,32)
        self.letters=nn.Embedding(2,16)
        self.encoder=nn.GRU(16,64,batch_first=True)
        self.decoder=nn.GRUCell(16,64)
        self.start=nn.Parameter(torch.randn(16)*.01)
        self.w=nn.Linear(64,2)
    def forward(self,batch,lev):
        x,gold,both,colors,src,word=[torch.as_tensor(v,device=self.start.device) for v in batch]
        # Identify the eight definition rows and sort by subject on both sides.
        b=len(x);idx=torch.arange(b,device=x.device)[:,None]
        defs=(x==2).nonzero()[:,1].view(b,8)
        names,order=x[idx,defs-1].sort(1)
        value=x[idx,defs+1].gather(1,order)-16
        source=(x[:,113,None]==names).long().argmax(-1)
        nums=[];loss=[]
        keys=self.read(self.keys(names))
        for r in [0,1]:
            k=(x[:,0:112]==5+r).nonzero()[:,1].view(b,8)
            sort=x[idx,k+1].argsort(1)
            target=x[idx,k+3].gather(1,sort)
            truth=(target[:,:,None]==names[:,None,:]).float()
            if lev in (2,4):
                logits=self.query(self.keys(target))@keys.transpose(-1,-2)/math.sqrt(32)
                loss.append(F.cross_entropy(logits.flatten(0,1),truth.argmax(-1).flatten()))
                nums.append(logits.softmax(-1))
            else:nums.append(truth)
        a=torch.stack(nums,1)
        if lev in (3,4):
            g=self.encoder(self.letters(word))[1][0]
            seq=[]
            for j in range(word.size(1)):
                g=self.decoder(self.start.expand(b,-1),g);seq.append(self.w(g))
            logits=torch.stack(seq,1)
            loss.append(F.cross_entropy(logits.flatten(0,1),word.flip(1).reshape(-1)))
            gate=logits.softmax(-1)
        else:gate=F.one_hot(word.flip(1),2).float()
        z=F.one_hot(value,8).float()
        if self.method=='kron8':
            z=z[:,:,None,:]*torch.eye(8,device=x.device)[0][None,None,:,None]
        for j,w in enumerate(gate.unbind(1)):
            if self.method=='step':
                z=torch.einsum('bh,bhij->bij',w,a)@z
            elif self.method=='ov-lr':
                # Word-controlled rank-one mixing in the two relation channels.
                v=z[:,None].expand(-1,2,-1,-1)
                z=torch.einsum('bh,bhij,bhjd->bid',w,a,v)
            else:
                # Hard order gives one external state transition per symbol.
                t=torch.zeros((2,8,8),device=x.device);t[:,(j+1)%8,j%8]=1.
                z=torch.einsum('bh,bhij,bjzd,hsz->bisd',w,a,z,t)
        if self.method=='kron8':z=z[:,:,word.size(1)%8]
        p=z[torch.arange(b,device=x.device),source]
        return p.argmax(-1),sum(loss)
def oracle(d,c,device='cuda'):
    lev=c['level'];torch.manual_seed(11);m=Components(c['method']).to(device)
    if lev>1:
        opt=torch.optim.AdamW(m.parameters(),lr=.003);start=0
        if (d/'resume.pt').exists():
            a=torch.load(d/'resume.pt',map_location=device,weights_only=True)
            m.load_state_dict(a['m']);opt.load_state_dict(a['opt']);start=a['step']
        for i in range(start,2000):
            k=list(CASES)[i%3];n=random.Random(11+i).randint(1,3 if k=='alternating' else 6)
            batch=rows(k,n,'direct' if i%2 else 'shuffle',32,71000000+i*40)
            opt.zero_grad(set_to_none=True)
            _,loss=m(batch,lev);loss.backward();opt.step()
            if (i+1)%1000==0:save(d/'resume.pt',dict(step=i+1,m=m.state_dict(),opt=opt.state_dict()))
    out=[]
    with torch.no_grad():
        for fmt,ks in CASES.items():
            for k in ks:
                for o in ('direct','shuffle'):
                    batch=val(fmt,k,o);pred,_=m(batch,lev)
                    acc,pair=calc(pred.cpu().numpy(),batch[1])
                    out.append(dict(k=k,family=fmt,order=o,acc=acc,pair=pair if (k>1 or fmt!='word') else None))
    table(d/'metrics.csv',out);floor=min(r['acc'] for r in out)
    finish(d,passed=floor>=.95,worst=floor)
