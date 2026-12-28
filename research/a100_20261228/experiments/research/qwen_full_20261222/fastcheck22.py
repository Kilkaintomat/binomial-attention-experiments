from small22 import *
import small22
from full22 import traincfg
from pathlib import Path
from tempfile import mkdtemp
root=Path(mkdtemp(dir='journal'))
real=evaluate
def reduce(m,cfg,depths,r,l,n,domain=0,observe=None,length=None,device='cpu'):
    depths=list(depths)
    if len(depths)>2:depths=depths[:1]
    return real(m,cfg,depths,r,l,4,domain,observe,length,device='cpu')
small22.evaluate=reduce
for t,methods in [('vt',('V0','B-lin','L','B-MLP','B-ov','T','H','O','E','extra','V0+')),('two',('V0','B-lin')),('masked',('V0','B-lin')),('pronto',('V0',)),('phop',('V0',)),('clutrr',('V0','B-lin')),('fullvt',('V0',))]:
    for method in methods:
        j=traincfg('chk',t,method)
        j.update(dim=32,batch=4,steps=1)
        target=root/f'{t}_{method}';target.mkdir()
        if method!='V0':
            ref=root/f'{t}_V0';j.update(bounds=read(ref/'done.json')['bounds'],reference=str(ref))
        small(j,target,'cpu')
        print('RESULT',t,method)
        if t=='vt' and method=='V0':
            res=read(target/'done.json')
            small(j,target,'cpu')
            assert read(target/'done.json')['stream']==res['stream']
print('PASS')
