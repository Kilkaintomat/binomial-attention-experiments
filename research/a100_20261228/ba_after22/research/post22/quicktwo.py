from two import *
d=Path('smoke/two');d.mkdir(exist_ok=True,parents=True);check(d)
for f,ks in CASES.items():
    for k in ks:
        x,y,*_=val(f,k,'direct')
        if f!='word' or k!=1:assert (y[0::2]!=y[1::2]).all()
print('two units and validation ok')
