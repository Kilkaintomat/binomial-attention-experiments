from base import *
if not Path('clock.json').exists():
    t=time.time();put('clock.json',dict(start=t,end=t+96*3600,msk=now()))
for tag in ['new','pilot','frozen']:
    run('A4_'+tag,'core.py',480,tag=tag)
while not Path('continue.ready').exists() and time.time()<stopat():time.sleep(5)
if time.time()<stopat():os.execv(sys.executable,[sys.executable,'-Bu','campaign.py'])
