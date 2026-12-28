"""CPU-only fixture of the live worker boundary. No access to real result directories."""
from pathlib import Path
import tempfile, os, sys, json, ast
from unittest.mock import patch
from types import SimpleNamespace
import subprocess

def check(source):
    tree=ast.parse(source.read_text())
    main=tree.body[-1]
    assert isinstance(main,ast.If)
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        links=base/'ba_links27'
        outputs=links/'results'
        outputs.mkdir(parents=True)
        os.environ['LINKS']=str(links)
        import guard
        guard.D=base/'ba_dory3a'
        guard.OUT=guard.D/'results'
        guard.H=outputs
        guard.STATE=outputs/'03a_dory.json'
        (guard.D/'logs').mkdir(parents=True)
        (guard.D/'model').mkdir()
        (guard.D/'model/.ready').touch()
        trace=[]
        realcwd=Path.cwd()
        def fake(cmd,**kw):
            if cmd[0]=='sha256sum':return
            which=Path(cmd[2]).name
            if which=='guard.py':
                try:guard.run()
                finally:os.chdir(realcwd)
            if which=='evaluate.py':
                assert (outputs/'SHORT_1_3_RU.md').exists()
                assert int(kw['timeout'])<21600
                trace.append('3a')
                (guard.OUT/'worker_status.json').write_text('{"status":"complete"}')
            if which=='summarize.py':
                assert kw['env']['CUDA_VISIBLE_DEVICES']==''
                trace.append('report3a')
                (guard.OUT/'REPORT_DORY_TRANSPORT_RU.md').write_text('test')
            return SimpleNamespace(returncode=0)
        def finish(stage):
            if stage=='03_links':
                trace.append('short')
                (outputs/'SHORT_1_3_RU.md').write_text('test')
                (outputs/'03_links.done').touch()
        def step(stage):
            scope=dict(__name__='__main__',HERE=links,sys=SimpleNamespace(executable=sys.executable,argv=['vt',stage]),report=finish)
            for i in range(1,5):scope['experiment'+str(i)]=lambda i=i:trace.append(i)
            exec(compile(ast.Module(body=[main],type_ignores=[]),'<vt main>','exec'),scope)
        with patch.object(subprocess,'run',side_effect=fake),patch.object(os,'fstat',return_value=None):
            step('03_links')
            step('04_fractions')
            step('04_fractions')
            step('07_gate')
        assert trace==[1,'short','3a','report3a',2,2,3],trace
        assert json.loads((outputs/'17_dory.json').read_text())['include_17_0']
        print('order OK, no duplicate 3a on 04 retry',trace)

if __name__=='__main__':check(Path(sys.argv[1]).resolve())
