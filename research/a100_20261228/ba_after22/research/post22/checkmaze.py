from mazejob import *
for kind in ['graph','masked','free']:
    d=Path('smoke')/kind;d.mkdir(exist_ok=True)
    main(d,dict(kind=kind,steps=1,seed=11,method='B-lin'),'cpu',True)
    print('maze',kind,'ok')
