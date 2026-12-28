from common18 import *
import subprocess,sys
def bench(cfg,d,rank=0,width=1,trial='single'):
    from small22 import getnet,optimizer,update,train_batch,torch,model_size,layer_cost
    torch.set_num_threads(2);m=getnet(cfg,'cuda')
    opt=optimizer(m,cfg['lr'],'cuda')
    data=[train_batch(cfg,i,2,cfg['seed']) for i in range(8)]
    def step(i):update(m,opt,cfg,i,2,data[i%8],'cuda')
    for i in range(6):step(i)
    torch.cuda.synchronize()
    if width>1:
        (d/f'{trial}.{rank}.ready').touch()
        tick=time.monotonic()
        while len(list(d.glob(trial+'.*.ready')))<width:
            if time.monotonic()-tick>160:raise TimeoutError('worker start')
            time.sleep(.1)
    start=time.monotonic()
    for i in range(40):step(i)
    torch.cuda.synchronize()
    elapsed=(time.monotonic()-start)/40
    out=dict(width=width,seconds_step=elapsed,peak_gb=torch.cuda.max_memory_reserved()/1e9,parameters=sum(p.numel() for p in m.parameters()),layers=model_size(cfg))
    if trial!='single':put(d/(trial+'.'+str(rank)+'.json'),out)
    return out
def main():
    cfg=state();d=output()
    if len(sys.argv)>1:
        bench(cfg,d,int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]);return
    if cfg['kind']=='solo':
        t=bench(cfg,d);table(d/'solo.csv',[t]);put(d/'done.json',t);return
    rows=[]
    for n in (1,2,4):
        tag='trial'+os.environ['JOB_ATTEMPT']+'_'+str(n)
        if n>1 and rows[0]['peak_gb']*n>70:continue
        if n==1:
            p=subprocess.run([sys.executable,'-u',__file__,'0','1',tag],env=dict(os.environ,SINGLE_BENCH=tag))
            assert p.returncode==0
        else:
            workers=[subprocess.Popen([sys.executable,'-u',__file__,str(k),str(n),tag]) for k in range(n)]
            codes=[p.wait() for p in workers]
            if any(codes):
                print('failed packing',n,codes,flush=True);continue
        timings=[read(d/(tag+'.'+str(k)+'.json')) for k in range(n)]
        rows.append(dict(width=n,steps_per_second=n/max(t['seconds_step'] for t in timings),peak_gb=sum(t['peak_gb'] for t in timings)))
    winner=max(rows,key=lambda a:a['steps_per_second'])['width']
    table(d/'pack.csv',rows);put(d/'done.json',dict(capacity=winner,results=rows))
if __name__=='__main__':main()
