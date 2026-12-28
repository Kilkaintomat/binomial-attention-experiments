from .base import *
@torch.no_grad()
def probe():
    model,_=load(R,23); ds=MazeSet('dfs8')
    ref=np.load(archive_path(R,23)/'predictions.npz')['predictions']
    alt=copy.deepcopy(model)
    assert model.c.recurrent_steps==64
    adjust(alt,R,64,1)
    diffs=[]
    for i in range(0,len(ds),64):
        batch=ds.batch(np.arange(i,min(len(ds),i+64)),DEV)
        original=model(batch);new=alt(batch)
        assert torch.equal(original,new)
        z=original.squeeze(-1).cpu().numpy()
        for row,col in np.argwhere((z>=0)!=ref[i:i+64]):
            diffs.append(dict(index=int(i+row),cell=int(col),logit=float(z[row,col]),archived=int(ref[i+row,col])))
    result=dict(unmodified_vs_patched_logits_identical=True,seed=23,rows=1000,differences=diffs,torch=torch.__version__)
    put(OUT/'probe23.json',result);print(result)
if __name__=='__main__':probe()
