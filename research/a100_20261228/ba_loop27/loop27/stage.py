from .base import *
from .evalmaze import run_group
from .speed import C
from .train import short, B, D, E
from .report import report

def run(stage):
    assert DEV=='cuda' and torch.cuda.is_available()
    assert torch.cuda.device_count()==1 and 'A100' in torch.cuda.get_device_name()
    os.fstat(8);os.fstat(9)
    if stage=='parity':
        put(OUT/'environment.json',dict(torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,
              gpu=torch.cuda.get_device_name(),config_sha=sha('loop27/plan.json'),inputs_sha=sha('inputs.sha256'),code_sha=sha('code.sha256')))
        check(DEV);return
    parity=read(OUT/'parity_cuda.json')
    assert set(map(int,parity['seeds']))==set(S) and all(z['different_bits']==0 for z in parity['seeds'].values())
    if stage=='A':run_group('A',[(m,m,dict.fromkeys(S)) for m in (R,F,M)])
    elif stage=='C':C()
    elif stage=='short':short()
    elif stage=='B':B()
    elif stage=='D':D()
    elif stage=='E':E()
    else:raise ValueError(stage)
    report(stage)
if __name__=='__main__':run(sys.argv[1])
