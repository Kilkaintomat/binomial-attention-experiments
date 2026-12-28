"""One-time handoff in the legacy supervisor's existing, post-stage report callback."""
from pathlib import Path
import os,hashlib,sys
D=Path(os.environ['ROUTES'])
def install():
    p=D/'summaryR.py'
    old=p.read_bytes()
    assert hashlib.sha256(old).hexdigest()=='82b0e2e892c5892f71feb8b66944b0262ba5299c02023bb0a7845071e90d9986'
    assert not list((D/'results').glob('20261226_2_*'))
    assert not (D/'results/steps/1.3.json').exists()
    assert (D/'runR.py').read_text().count('import summaryR')==1
    backup=D/'summaryR.before_links27'
    if backup.exists():assert backup.read_bytes()==old
    else:backup.write_bytes(old)
    body=old+b'\n'+Path(__file__).read_bytes().split(b'# CALLBACK'+b' START\n',1)[1]
    compile(body,str(p),'exec')
    tmp=p.with_suffix('.next')
    tmp.write_bytes(body);tmp.replace(p)
if __name__=='__main__':install();sys.exit()
# CALLBACK START
_before_links27 = write_report
def write_report(final):
    import sys,traceback
    if final or Path(sys.argv[0]).name!='runR.py' or not (RUN/'steps/1.3.json').is_file():
        return _before_links27(final)
    try:
        try:_before_links27(False)
        except Exception:append(HOME/'analysis_errors.log',traceback.format_exc())
        controls=[s for s in (11,22,33) if finished('1_controls_'+str(s))]
        state=dict(at=now(),message='Этап 1.3 завершён. Продолжение в ba_links27.',controls=controls,active=None)
        put(HOME/'STATUS.json',state)
        put(RUN/'handoff_links27.json',state)
        append(HOME/'events.log',now()+' передача после 1.3, готовые seed '+str(controls))
        print(state,flush=True)
        (HOME/'summaryR.before_links27').replace(HOME/'summaryR.py')
    finally:
        raise SystemExit(0)
