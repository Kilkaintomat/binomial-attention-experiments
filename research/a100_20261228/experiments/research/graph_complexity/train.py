"""One deterministic job, resumable updates and paired free generation on one GPU."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import Qwen3ForCausalLM
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'language_transport_20261105'/'code'))
from engine import load, save_checkpoint, restore, batch_loss
from plan import spec
from data import WordTokenizer
from common import read, rows, append, atomic, freeze, digest
from attention import install, operator_row
import re

class Tokens(WordTokenizer):
    def __init__(self,path):
        self.words=read(path)
        self.ids={w:i for i,w in enumerate(self.words)}
        self.pad_token_id,self.bos_token_id,self.eos_token_id=0,1,2
    def encode(self,text):
        result=[]
        for w in re.findall(r"v\d{3}|object\d+|[\w]+|[^\s\w]",text):
            if w in self.ids: result.append(self.ids[w])
            else: result.extend(self.ids[f'<b{x}>'] for x in w.encode())
        return result

def dataset(path,tok):
    output=[]
    for row in rows(path):
        prompt=[1]+tok.encode(row['prompt']);answer=tok.encode(row['answer'])+[2]
        assert len(prompt)==row['meta']['input_tokens']
        output.append((prompt,answer,row))
    return output

def model_for(job,tok):
    conf=spec('scratch','vt',job['method'],job['seed'])
    conf['r']=job['r']
    model,_=load(conf)
    if job['layers']!=4:
        conf=model.config; conf.num_hidden_layers=job['layers']
        torch.manual_seed(job['seed']); model=Qwen3ForCausalLM(conf).cuda()
        install(model,job['method'],list(range(job['layers']-2,job['layers'])),job['r'])
    model.resize_token_embeddings(len(tok),mean_resizing=False)
    return model

def padded(seq):
    lens=torch.tensor([len(x) for x in seq],device='cuda')
    tensor=pad_sequence([torch.tensor(x) for x in seq],batch_first=True,padding_value=0).cuda()
    mask=torch.arange(tensor.shape[1],device='cuda')[None,:]<lens[:,None]
    return tensor,mask,lens

def answer_loss(model,batch):
    x,mask,_=padded([p+a for p,a,_ in batch])
    hs=model.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state
    targets=[torch.tensor(a,device='cuda') for p,a,_ in batch]
    relevant=torch.cat([hs[i,len(p)-1:len(p)-1+len(a)] for i,(p,a,_) in enumerate(batch)])
    y=torch.cat(targets);logits=model.lm_head(relevant).float()
    ce=F.cross_entropy(logits,y,reduction='none').split([len(a) for a in targets])
    return torch.stack([x.mean() for x in ce]), int((logits.argmax(-1)==y).sum()),len(y)

@torch.no_grad()
def predict(model,batch):
    seq=[p.copy() for p,a,r in batch];outputs=[[] for _ in seq]
    # All selected benchmark labels comprise at most four entity IDs or one term.
    for _ in range(10):
        x,mask,lens=padded(seq)
        h=model.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state
        nxt=model.lm_head(h[torch.arange(len(seq),device='cuda'),lens-1]).argmax(-1).tolist()
        for i,k in enumerate(nxt):
            if outputs[i] and outputs[i][-1]==2:continue
            outputs[i].append(k);seq[i].append(k)
        if all(z[-1]==2 for z in outputs):break
    return outputs

@torch.no_grad()
def evaluate(model,pool,n=None,method=None):
    model.eval();out=[]
    for start in range(0,len(pool) if n is None else min(n,len(pool)),4):
        b=pool[start:start+4] if n is None else pool[start:min(start+4,n)]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            ce,nok,nt=answer_loss(model,b); seq=predict(model,b)
        for j,(p,a,row) in enumerate(b):
            cand=seq[j];ok=cand==a
            if row['meta'].get('answer_set'):
                ok=cand[-1:]==[2] and sorted(cand[:-1])==sorted(a[:-1])
            out.append(dict(id=row['id'],correct=ok,answer_ids=a,prediction=cand,answer_loss=ce[j].item(),
                            greedy_token_correct=sum(x==y for x,y in zip(cand,a)),answer_tokens=len(a),
                            meta=row['meta']))
    model.train()
    return out

def summary(records):
    return {'n':len(records),'em':sum(z['correct'] for z in records)/len(records),
            'answer_loss':sum(z['answer_loss'] for z in records)/len(records),
            'token_accuracy':sum(z['greedy_token_correct'] for z in records)/sum(z['answer_tokens'] for z in records)}

def record_jsonl(path,records):
    tmp=path.with_suffix('.partial')
    with tmp.open('w') as f:
        for x in records:f.write(json.dumps(x,separators=(',',':'))+'\n')
    tmp.replace(path)

def run(job,until,micro):
    folder=HERE/'runs'/job['id'];folder.mkdir(parents=True,exist_ok=True)
    data=HERE/'datasets'/job['task']
    meta=read(data/'manifest.json')
    for split in ('train','validation','test'):
        assert digest(data/(split+'.jsonl'))==meta['splits'][split]['sha256']
    assert digest(data/'vocab.json')==meta['vocab_sha256']
    tok=Tokens(data/'vocab.json')
    freeze(folder/'config.json',dict(job=job,dataset_sha=digest(data/'manifest.json'),torch=str(torch.__version__),
        upstream='12cb0112d752978a40a2a37500d5cbb1caa64c12',warmup=.05,weight_decay=.01,bf16=True,
        trainer_sha=digest(Path(__file__))))
    if (folder/'done.json').exists():return
    tr=dataset(data/'train.jsonl',tok);val=dataset(data/'validation.jsonl',tok)
    random.Random(788).shuffle(val)
    model=model_for(job,tok);model.train()
    params=list(model.parameters())
    opt=torch.optim.AdamW(params,lr=job['lr'],weight_decay=.01)
    ck=folder/'checkpoint_last.pt';step=0
    st=dict(tokens=0,examples=0,seconds=0.,answer_tokens=0,parameters=sum(p.numel() for p in params),peak_bytes=0)
    if ck.exists():
        d=restore(ck,model,opt);step,st=d['step'],d['stats'];del d
    history=folder/'training.jsonl'
    if history.exists():
        hist=[]
        for line in history.open():
            try: rec=json.loads(line)
            except ValueError:break
            if rec['step']<=step:hist.append(rec)
        record_jsonl(history,hist)
    bins=defaultdict(list)
    for v in tr:bins[(len(v[0])-1)//80].append(v)
    keys=list(bins);weights=[len(bins[k]) for k in keys]
    phase=job['phase'];steps=job['steps'];batch_size=job['batch']
    if phase=='smoke':
        # Reproduce archived answer-only CE numerically before training either arm.
        raw=[dict(prompt=z[2]['prompt'],answer=z[2]['answer'],diagnostics={}) for z in tr[:2]]
        with torch.no_grad():
            native=answer_loss(model,tr[:2])[0].mean()
            ref=batch_loss(model,tok,raw,'cuda')[0]
        if not torch.allclose(native,ref,atol=2e-5,rtol=2e-5):raise ValueError((native.item(),ref.item()))
    torch.cuda.reset_peak_memory_stats()
    while step<min(until,steps):
        rng=random.Random(job['seed']*100000000+step)
        batch=rng.choices(bins[rng.choices(keys,weights)[0]],k=batch_size) if phase!='smoke' else tr[:batch_size]
        lr=job['lr']*min(1.,(step+1)/max(1,steps//20))*(.1+.45*(1+math.cos(math.pi*step/steps)))
        for g in opt.param_groups:g['lr']=lr
        tic=time.perf_counter();opt.zero_grad(set_to_none=True);total=0.
        for start in range(0,batch_size,micro):
            sub=batch[start:start+micro]
            with torch.autocast('cuda',dtype=torch.bfloat16): losses,_,_=answer_loss(model,sub)
            loss=losses.sum()/batch_size
            if not torch.isfinite(loss):raise FloatingPointError('loss')
            loss.backward();total+=loss.detach().item()
        gn=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step();torch.cuda.synchronize();step+=1
        st['seconds']+=time.perf_counter()-tic;st['examples']+=batch_size
        st['tokens']+=sum(len(p)+len(a) for p,a,_ in batch)
        st['answer_tokens']+=sum(len(a) for p,a,_ in batch)
        st['peak_bytes']=max(st['peak_bytes'],torch.cuda.max_memory_allocated())
        rec=dict(step=step,loss=total,lr=lr,grad_norm=float(gn),micro=micro,tokens_per_second=st['tokens']/st['seconds'],**st)
        append(history,rec)
        if step in (1,8,32) or step%100==0:print(job['id'],step,round(total,4),flush=True)
        if step%100==0 or step in (8,32,steps,until):
            save_checkpoint(ck,model,opt,step,st);atomic(folder/'status.json',rec)
        if phase=='main' and job['method']=='binomial' and (step%250==0 or step==32):
            snap=folder/f'compute_{step}.pt'
            if not snap.exists():
                tmp=snap.with_suffix('.tmp');torch.save({'state':model.state_dict(),'step':step,'seconds':st['seconds']},tmp);tmp.replace(snap)
        if step%500==0 or step==steps:
            metric=summary(evaluate(model,val,n=64))
            atomic(folder/f'val_{step}.json',dict(step=step,**st,**metric))
    if step!=steps:return
    if phase=='smoke':
        solved=summary(evaluate(model,tr,n=batch_size))
        if solved['em']<.75:raise ValueError(f'Tiny memorization failed: {solved}')
        atomic(folder/'done.json',dict(step=step,**st,tiny=solved));return
    if phase=='pilot':
        atomic(folder/'done.json',dict(step=step,**st,validation=read(folder/f'val_{step}.json')));return
    test=dataset(data/'test.jsonl',tok); results=evaluate(model,test)
    record_jsonl(folder/'test.jsonl',results)
    final=summary(results)
    if phase=='main' and job['method']=='binomial':
        peer=folder.parent/job['id'].replace('_binomial_','_baseline_')/'done.json'
        if not peer.exists():raise RuntimeError('Awaiting completed baseline for compute comparison')
        target=read(peer)['seconds']
        snapshots=[]
        for p in folder.glob('compute_*.pt'):
            j=int(p.stem.split('_')[1]);snapshots.append((j,p))
        # History supplies timings without repeatedly loading weights from NFS.
        costs={x['step']:x['seconds'] for x in rows(history)}
        j,path=min(snapshots,key=lambda x:abs(costs[x[0]]-target))
        selected=torch.load(path,map_location='cpu',weights_only=True);model.load_state_dict(selected['state'])
        cr=evaluate(model,test);record_jsonl(folder/'compute_test.jsonl',cr)
        atomic(folder/'matched_compute.json',dict(step=j,seconds=costs[j],baseline_seconds=target,
                                                  relative_gap=abs(costs[j]-target)/target,**summary(cr)))
    atomic(folder/'done.json',dict(step=step,test=final,**st))
    print(job['id'],'DONE',final,flush=True)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('id');args.add_argument('--until',type=int,default=10**9);args.add_argument('--micro',type=int,default=8)
    a=args.parse_args();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    configs=read(HERE/'manifest.json')['jobs']
    try: run(next(j for j in configs if j['id']==a.id),a.until,a.micro)
    except torch.cuda.OutOfMemoryError as e:
        print('CUDA OOM:',e,flush=True);sys.exit(75)
