"""One validation-selected Maze run, with original optimization schedule and full-state resume."""
import argparse
import datetime
import hashlib
import json
import math
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from transport_reasoning.config import digest
from transport_reasoning.evaluation import loss_for, sync
from transport_reasoning.training import atomic_checkpoint, restore_rng, setup

from .data import DATA, grid_edges
from .dataset import MazeSet
from .models import build, stock_config
from .restore import PROTOCOL, ROOT, read, save, sha

METHODS=('MAGNA-graph','Diffuser-seq','F4-seq','F4-mix','F4-pool8')
STOP=False


def stop_requested(*args):
    global STOP
    STOP=True


def code_hash():
    files=list(Path('src/transport_reasoning').rglob('*.py'))
    files.extend(Path('maze_transfer')/f'{s}.py' for s in ('models','magna','diffuser','data','dataset','restore','train'))
    h=hashlib.sha256()
    for p in sorted(files):
        h.update(str(p).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def config_for(method,seed,microbatch=64):
    if method not in METHODS or seed not in read(PROTOCOL)['seeds'] or microbatch<=0 or 64%microbatch:
        raise ValueError('Unknown training condition or incompatible microbatch')
    raw=read(ROOT/'origin/F4-graph'/f'seed_{seed}'/'config.json')
    raw.pop('routing',None)
    pools={'F4-mix':[['pool8',50000],['pool12',50000]],'F4-pool8':[['pool8',100000]]}
    specs=pools.get(method,[['train8',10000]])
    return {**raw,'max_seconds':86400,'train_count':sum(x[1] for x in specs),'architecture':method,
            'train_sets':specs,'protocol_sha256':sha(PROTOCOL),'microbatch':microbatch}


class DeviceData:
    """Resident features and labels; larger pools materialize corridor masks per batch."""
    def __init__(self,name,count,device,seq):
        data=MazeSet(name)
        self.count=count
        self.digest=data.meta['sha256']
        self.ids_digest=digest(data.ids[:count].tolist())
        self.seq=seq
        self.device=device
        self.n=data.n
        assert 0<count<=len(data)
        self.x=torch.empty((count,self.n,8),dtype=torch.float32,device=device)
        self.y=torch.as_tensor(data.y[:count],device=device,dtype=torch.float32)
        self.mask=None
        if seq:
            self.mask=torch.as_tensor(data.positions,device=device)[None]
        elif count<=10000:
            self.mask=torch.empty((count,self.n,self.n),device=device,dtype=torch.bool)
        for start in range(0,count,512):
            ix=np.arange(start,min(start+512,count))
            batch=data.batch(ix,device,seq)
            self.x[start:start+len(ix)]=batch['x']
            if self.mask is not None and not seq:
                self.mask[start:start+len(ix)]=batch['mask']
        l,r=grid_edges(data.size)
        self.left=torch.as_tensor(l,device=device)
        self.right=torch.as_tensor(r,device=device)
        self.ch=torch.as_tensor(np.where(r-l==1,3,1),device=device)
        self.eye=torch.eye(self.n,dtype=torch.bool,device=device)
        ix=np.array([count-1,0,count//2])
        gold=data.batch(ix,device,seq)
        ours=self.batch(ix)
        assert all(torch.equal(ours[k],gold[k]) for k in ('x','mask','y'))

    def batch(self,indices):
        idx=torch.as_tensor(indices,device=self.device)
        x=self.x[idx]
        if self.seq:
            mask=self.mask.expand(len(idx),-1,-1)
        elif self.mask is not None:
            mask=self.mask[idx]
        else:
            values=x[:,self.left,self.ch].bool()
            mask=self.eye.expand(len(idx),-1,-1).clone()
            mask[:,self.left,self.right]=values
            mask[:,self.right,self.left]=values
        return {'x':x,'mask':mask,'y':self.y[idx]}


@torch.no_grad()
def validation(model,data,c,pos):
    model.eval()
    solved=torch.zeros((),device=c.device,dtype=torch.long)
    total_loss=0.
    for start in range(0,data.count,c.batch_size):
        ix=np.arange(start,min(start+c.batch_size,data.count))
        batch=data.batch(ix)
        logits=model(batch)
        solved+=((logits.squeeze(-1)>=0)==batch['y'].bool()).all(1).long().sum()
        total_loss+=len(ix)*float(loss_for(logits,batch,c,pos))
    return int(solved)/data.count,total_loss/data.count


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def train(method,seed,stop_after=None,deadline=None,resume=None,microbatch=64):
    global STOP
    STOP=False
    signal.signal(signal.SIGTERM,stop_requested)
    signal.signal(signal.SIGINT,stop_requested)
    raw=config_for(method,seed,microbatch)
    c=stock_config(raw)
    device=setup(c)
    directory=ROOT/'training'/method/f'seed_{seed}'
    directory.mkdir(parents=True,exist_ok=True)
    cfg_path=directory/'config.json'
    if cfg_path.exists() and raw!=read(cfg_path):
        raise ValueError('Existing training config differs')
    save(cfg_path,raw)
    last=directory/'checkpoint_last.pt'
    best_path=directory/'checkpoint_best.pt'
    if last.exists() and resume is None:
        raise ValueError('Existing training requires explicit --resume')
    seq=method.endswith('-seq')
    pools=[DeviceData(n,count,device,seq) for n,count in raw['train_sets']]
    val=DeviceData('val8',1000,device,seq)
    origin=read(PROTOCOL)['original_data_hash']
    train_spec={'original':origin,'validation_sha256':val.digest,'ordered_pools':[
        {'set':n,'count':count,'file_sha256':p.digest,'selected_ids_sha256':p.ids_digest}
        for (n,count),p in zip(raw['train_sets'],pools)]}
    data_hash=origin if len(pools)==1 and raw['train_sets'][0][0]=='train8' else digest(train_spec)
    save(directory/'data_manifest.json',train_spec)
    source=code_hash()
    pos=read(PROTOCOL)['new_training']['pos_weight']
    model=build(method,c).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=c.lr,weight_decay=c.weight_decay)
    warmup=max(1,round(c.steps*c.warmup_fraction))
    def schedule(step):
        if step<warmup:
            return (step+1)/warmup
        return .5*(1+math.cos(math.pi*min(1,(step-warmup)/max(1,c.steps-warmup))))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,schedule)
    rng=np.random.default_rng(seed+987123)
    step=0
    best=(-1.,-float('inf'))
    best_step=0
    train_seconds=val_seconds=wall_previous=0.
    peak=0
    metrics=directory/'metrics.jsonl'
    if resume:
        state=torch.load(resume,map_location='cpu',weights_only=False)
        if state['config']!=raw or state['source_sha256']!=source or state['data_hash']!=data_hash:
            raise ValueError('Resume source, config or dataset differs')
        model.load_state_dict(state['model'],strict=True)
        opt.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        step,best,best_step=state['step'],tuple(state['best']),state['best_step']
        train_seconds,val_seconds,wall_previous=state['training_seconds'],state['evaluation_seconds'],state['elapsed_seconds']
        peak=state['train_peak_memory_bytes']
        restore_rng(state,rng)
        if metrics.exists():
            lines=[l for l in metrics.read_text().splitlines() if json.loads(l)['step']<=step]
            metrics.write_text(''.join(l+'\n' for l in lines))
        del state
    started=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    def write_state(improved=False):
        state=dict(step=step,best=best,best_step=best_step,config=raw,model=model.state_dict(),
                   optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),data_hash=data_hash,source_sha256=source,
                   torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),
                   cuda_rng=torch.cuda.get_rng_state_all(),data_rng=rng.bit_generator.state,training_seconds=train_seconds,
                   evaluation_seconds=val_seconds,elapsed_seconds=wall_previous+time.perf_counter()-started,train_peak_memory_bytes=peak)
        if improved:
            atomic_checkpoint(best_path,state)
        atomic_checkpoint(last,state)
    target=min(c.steps,stop_after or c.steps)
    sync(device)
    interval=time.perf_counter()
    timed_out=False
    while step<target:
        if STOP or (deadline and time.time()>=deadline-100):
            sync(device)
            train_seconds+=time.perf_counter()-interval
            write_state()
            timed_out=True
            break
        pool=pools[step%len(pools)]
        ix=rng.integers(0,pool.count,size=c.batch_size)
        model.train()
        opt.zero_grad(set_to_none=True)
        update_loss=0.
        for offset in range(0,c.batch_size,microbatch):
            batch=pool.batch(ix[offset:offset+microbatch])
            loss=loss_for(model(batch),batch,c,pos)*(microbatch/c.batch_size)
            loss.backward()
            update_loss=update_loss+loss.detach()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),c.clip,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        step+=1
        official=step==1 or step%c.eval_every==0
        if official or step==target:
            sync(device)
            train_seconds+=time.perf_counter()-interval
            peak=max(peak,torch.cuda.max_memory_allocated())
            improved=False
            if official:
                tick=time.perf_counter()
                solved,val_loss=validation(model,val,c,pos)
                val_seconds+=time.perf_counter()-tick
                rank=(solved,-val_loss)
                if rank>best:
                    best=rank
                    best_step=step
                    improved=True
                row=dict(step=step,validation_solved=solved,validation_loss=val_loss,best_step=best_step,
                    train_loss=float(update_loss),gradient_norm=float(grad),lr=opt.param_groups[0]['lr'],
                    training_seconds=train_seconds,validation_seconds=val_seconds,train_peak_memory_bytes=peak,utc=utc())
                with metrics.open('a') as f:
                    f.write(json.dumps(row,allow_nan=False)+'\n')
            write_state(improved)
            elapsed=wall_previous+time.perf_counter()-started
            progress=dict(method=method,seed=seed,step=step,target=c.steps,best_step=best_step,utc=utc(),
                          elapsed_seconds=elapsed,seconds_per_update=elapsed/step,projected_total_seconds=elapsed*c.steps/step,
                          train_peak_memory_bytes=peak,source_sha256=source)
            save(directory/'progress.json',progress)
            if step==250:
                save(directory/'profile250.json',progress)
            interval=time.perf_counter()
    elapsed=wall_previous+time.perf_counter()-started
    status='completed' if step==c.steps else ('budget_paused' if timed_out else 'paused')
    result=dict(status=status,step=step,config=raw,config_hash=digest(raw)[:16],data_hash=data_hash,source_sha256=source,
                best_checkpoint_rule='max validation solved, min loss, earliest exact tie',best_step=best_step,
                best_validation_solved_rate=best[0],training_seconds=train_seconds,evaluation_seconds=val_seconds,
                elapsed_seconds=elapsed,train_peak_memory_bytes=peak,parameters=model.parameter_count())
    save(directory/'result.json',result)
    if status=='completed':
        best_state=torch.load(best_path,map_location='cpu',weights_only=False)
        assert best_step==best_state['step'] and tuple(best_state['best'])==best
        save(directory/'provenance.json',dict(model=method,seed=seed,source='new-3090',source_sha256=source,
             data_hash=data_hash,config_hash=digest(raw)[:16],checkpoint_step=best_step,checkpoint_sha256=sha(best_path),
             last_sha256=sha(last),protocol_sha256=sha(PROTOCOL)))
    print(json.dumps({k:result[k] for k in ('status','step','best_step','elapsed_seconds')}),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=METHODS,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--stop-after',type=int)
    p.add_argument('--deadline',type=float)
    p.add_argument('--resume',type=Path)
    p.add_argument('--microbatch',type=int,default=64)
    a=p.parse_args()
    train(a.method,a.seed,a.stop_after,a.deadline,a.resume,a.microbatch)
