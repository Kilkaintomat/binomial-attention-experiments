from dispatch18 import *
SRC='../qwen_followup_20261218/results/20261218_2/2b_base_11'
def start():
    reg=read(Path(SRC)/'done.json')
    assert reg['steps']==2000 and reg['candidates']=={'11':[1]}
    a=dict(name='2b_alpha',step='2',script='sweep22.py',estimate=2800,size='2b',kind='sweep',seed=11,bs=16,parent=SRC,heads=reg['candidates'])
    batch([a])
    if not Path('go.ready').exists():
        status('2.3','ожидается проверка продолжения')
    while not Path('go.ready').exists() and remaining()>0:time.sleep(5)
    if remaining()>0:
        from full22 import campaign
        campaign()
if __name__=='__main__':start()
