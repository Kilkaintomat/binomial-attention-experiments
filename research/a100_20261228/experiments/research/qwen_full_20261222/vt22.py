import itertools, string, random
from transformers import AutoTokenizer
import torch

class VT:
    def __init__(self,path='pretrained'):
        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.enc=lambda s:tokenizer.encode(s,add_special_tokens=False)
        self.name=[]
        for a,b in itertools.product(string.ascii_uppercase,repeat=2):
            token=self.enc(' '+a+b)
            if len(token)==1:self.name.append(token[0])
        assert len(set(self.name))>=132
        # Equalise the combinatorial RNG stream with the 544-name 2B pool.
        if len(self.name)<544:
            for c in string.ascii_uppercase:
                t=self.enc(' '+c)
                if len(t)==1 and t[0] not in self.name:self.name.append(t[0])
                if len(self.name)==544:break
        assert len(set(self.name))>=544
        self.name=self.name[:544]
        self.options=[self.enc(' '+s) for s in ('red','blue','green','gold')]
        assert all(len(t)==1 for t in self.options)
        self.options=[t[0] for t in self.options]
        self.start=self.enc('Each variable has one color. Follow the assignments. Answer with red, blue, green or gold.')
        self.copy=self.enc(' copies')
        self.assign=self.enc(' =')
        self.end=self.enc(';')
        assert len(self.copy)==len(self.assign)==len(self.end)==1
        self.query=self.enc(' What is the color of')
        self.suffix=self.enc('? Answer:')
        self.decode=tokenizer.decode
        print('VT name pool, answers',len(self.name),self.options,flush=True)
    def row(self,seed,d,shuffle):
        g=random.Random(seed)
        z=g.sample(self.name,132)
        entities=[z[i*33:i*33+33] for i in range(4)]
        cols=g.sample(self.options,4)
        k=g.randrange(4)
        rows=[(i,0,[entities[i][0],*self.assign,cols[i],*self.end]) for i in range(4)]
        for j in range(1,33):
            for i in g.sample(range(4),4):
                rows.append((i,j,[entities[i][j],*self.copy,entities[i][j-1],*self.end]))
        if shuffle:g.shuffle(rows)
        x=self.start.copy();pos={}
        for i,j,seq in rows:
            pos[i,j]=len(x)+2
            x+=seq
        x+=self.query
        q=len(x)
        x+=[entities[k][d]]+self.suffix
        # The target key is the parent token in the queried assignment; decoys
        # have exactly the same syntactic role and level in the other chains.
        locs=[pos[i,d] for i in [k]+[j for j in range(4) if j!=k]]
        assert x[locs[0]]==entities[k][d-1]
        return x,self.options.index(cols[k]),q,locs
    def make(self,start,depths,device):
        data=[self.row(start+i,d,i%2==1) for i,d in enumerate(depths)]
        x,y,q,idx=zip(*data)
        assert len(set(q))==1
        return torch.tensor(x,device=device),torch.tensor(y,device=device),q[0],torch.tensor(idx,device=device)

if __name__=='__main__':
    data=VT()
    for d in (1,2,4,8,16,32):
        for sh in (False,True):
            x,*_=data.row(2001,d,sh)
            assert data.enc(data.decode(x))==x
    print('Qwen3.5-2B tokenizer, complete templated inputs PASS',len(x))
