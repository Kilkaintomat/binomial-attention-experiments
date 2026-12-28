"""Run in a private test output directory, never in the campaign's output."""
from baseS import *
import tempfile
assert os.environ.get('STABILITY_RESULTS') and 'attn_stability'in str(HERE)
import queueS as q
from measureS import measure,Graph,torch
from chartsS import report
from PIL import Image
def main():
    torch.manual_seed(441);torch.set_num_threads(2)
    assert not q.ready()
    OUT.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory()as tmp:
        folder=Path(tmp)
        q.PREVIOUS=folder/'first';q.ROUTES=folder/'second'
        put(q.PREVIOUS/'STATUS.json',dict(status='running'))
        assert not q.ready()
        put(q.PREVIOUS/'STATUS.json',dict(status='finished'))
        assert not q.ready()
        put(q.ROUTES/'results/final.json',dict(at=now()))
        assert q.ready()
        calls=[]
        def fake(name,**spec):
            calls.append(name);d=OUT/name;d.mkdir(exist_ok=True)
            put(d/'spec.json',spec)
            if spec['kind']=='train':(d/'model.pt').touch()
            if spec['kind']=='qwen':
                table(d/'layers.csv',[dict(depth=dep,layer=i,type='full',group=g,cosine=.8+i/200,influence=.2-i/200,n=256)for i in range(24)for dep in (4,8)for g in ('all','question')])
            done(d,ok=True)
        q.job=fake;q.status=lambda x:None;q.HERE=OUT.parent
        q.campaign()
        optional=[row['model'] for row in rows(OUT/'inventory.csv') if row['family']=='optional']
        assert optional==['Ouro-1.4B'],optional
        assert len([z for z in calls if z.startswith('graph_train')])==3
        assert 'qwen17'in calls and 'qwen35'in calls
        print('Start gates, graph fallback and two Qwen controls OK')
        d=OUT/'graphL_11_maze8'
        c=read(d/'spec.json');c['T']=6;put(d/'spec.json',c)
        measure(d,c,'cpu',8,Graph())
        report(OUT,OUT.parent)
        figs=list(OUT.glob('*.png'))
        assert len(figs)>=5
        for file in figs:
            with Image.open(file)as im:im.verify()
        print('CSV, figures and report OK',len(figs))
if __name__=='__main__':main()
