"""Install the future worker only after checking the exact active revision and all staged inputs."""
import ast, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
from datetime import datetime,timezone,timedelta

D=Path(__file__).resolve().parents[2]
H=D.parent/'ba_links27'
O=H/'results'
stamp=lambda:datetime.now(timezone(timedelta(hours=3))).isoformat(timespec='seconds')
def read(p):return json.loads(p.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def replace(f,raw):
    t=f.with_name(f.name+'.3a.stage')
    with t.open('xb') as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(t,f)
def store(f,data):
    replace(f,(json.dumps(data,ensure_ascii=False,indent=2)+'\n').encode())
def check(manifest,cwd):
    subprocess.run(['sha256sum','-c','--quiet',manifest],cwd=cwd,check=True)
def active():
    d=read(H/'STATUS.json')
    assert d['status']=='running' and d['stage']=='03_links',d
    assert (O/'01_A.done').exists() and (O/'02_R64.done').exists()
    assert not (O/'03_links.done').exists() and not (O/'04_fractions.log').exists()
    pid=d['pid']
    cmd=Path('/proc',str(pid),'cmdline').read_bytes()
    assert b'vt27.py' in cmd and b'03_links' in cmd
    return pid
def activate():
    os.umask(0o077)
    pid=active()
    check('ready.sha256',H)
    for f in ('assets.sha256','data/prepared.sha256','code.sha256'):check(f,D)
    assert (D/'model/.ready').is_file()
    results=read(D/'logs/parity_cpu.json')
    assert len(results['rows'])==16 and all(z['greedy'] and z['relative']<1e-4 for z in results['rows'])
    assert 'CPU suite OK' in (D/'logs/test.log').read_text()
    assert 'fused_recurrent_gated_delta_product_kernel' in (D/'logs/compile.log').read_text()
    assert (D/'PREDICTIONS.md').read_bytes()==(D/'research/dory3a/PREDICTIONS.md').read_bytes()
    path=Path('research/links27/vt27.py')
    old=H/path
    new=D/path
    assert sha(H/'ready.sha256')=='6906f928a87606a1bddcdb08281a737cbbb6f7debf875b3f576332157bf6a80f'
    def manifest(root):return {s[66:]:s[:64] for s in (root/'ready.sha256').read_text().splitlines()}
    before,after=manifest(H),manifest(D)
    assert set(before)==set(after)
    assert [k for k in before if before[k]!=after[k]]==[str(path)]
    assert sha(new)==after[str(path)] and sha(old)==before[str(path)]
    a,b=new.read_text().split("    if stage=='04_fractions':\n")
    assert a+b[b.index("    {'03_links':"):]==old.read_text()
    subprocess.run([sys.executable,'-B',str(D/'research/dory3a/test_order.py'),str(new)],check=True)
    order=next(ast.literal_eval(n.value) for n in ast.parse((old.parent/'dispatch.py').read_text()).body
               if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='ORDER')
    assert order[2:4]==['03_links','04_fractions'] and order[-1]=='12a_ov'
    order.insert(3,'03a_dory')
    files=[O/f for f in ('03a_dory.json','QUEUE_3A.json','17_dory.json')]
    assert all(not f.exists() for f in files)
    backup=D/'before_3a'
    backup.mkdir(exist_ok=True)
    for p in (old,H/'ready.sha256'):
        if (backup/p.name).exists(): assert sha(backup/p.name)==sha(p)
        else:shutil.copy2(p,backup/p.name)
    assert active()==pid
    try:
        replace(old,new.read_bytes())
        replace(H/'ready.sha256',(D/'ready.sha256').read_bytes())
        check('ready.sha256',H)
        store(files[0],dict(status='queued',stage='03a_dory',after='03_links',requires='SHORT_1_3_RU.md',
                            before='04_fractions',budget_s=21600,at=stamp(),branch='exp/dory-transport'))
        store(files[1],dict(order=order,source_pid=pid,installed=stamp(),boundary='04_fractions prelude',
                            note='Live supervisor retains its old stage labels. Use status.py for the effective stage.'))
        store(files[2],dict(model='nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16',include_17_0=True,
                           eligible_17_2_17_3=False,condition='03a positive vs FEWER',status='pending'))
        assert active()==pid
    except Exception:
        for p in (old,H/'ready.sha256'):replace(p,(backup/p.name).read_bytes())
        for p in files:p.unlink(missing_ok=True)
        raise
    print('installed, active pid unchanged',pid,order)
if __name__=='__main__':activate()
