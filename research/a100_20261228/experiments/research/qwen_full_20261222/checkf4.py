from f422 import *
for r in (1,16):
    d=Path('journal/f4check'+str(r));d.mkdir(exist_ok=True)
    run(dict(seed=11,steps=2,r=r),d,'cpu')
print('F4 OK')
