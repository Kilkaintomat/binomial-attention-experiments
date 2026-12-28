"""Verify and export portable weights, manifests and object-level evidence."""
import argparse
import hashlib
import io
import os
import stat
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
from .audit import run as audit
from .restore import ROOT,read,sha,save
from .tables import OUT

BASE='12e4d7a97b2170d3a679cbb5d26db905115396d9'


def package(dest,partial=False):
    audit(require_complete=not partial)
    assert read(ROOT/'horizon_extension/verification.json')['all_complete']
    dest.mkdir(parents=True,exist_ok=True)
    bundle=dest/'maze-transfer-source.bundle'
    patch=dest/'maze-transfer.patch'
    subprocess.run(['git','bundle','create',str(bundle.absolute()),'HEAD','^'+BASE],check=True)
    subprocess.run(['git','bundle','verify',str(bundle.absolute())],check=True)
    with patch.open('wb') as f:
        subprocess.run(['git','diff','--binary',BASE,'HEAD'],stdout=f,check=True)
    directories=[ROOT/'origin', ROOT/'stock', ROOT/'data', ROOT/'evaluations', ROOT/'horizon_extension', ROOT/'training',
                 ROOT/'jobs',ROOT/'smoke',ROOT/'environment',ROOT/'rank_source',OUT]
    files={p for d in directories for p in d.rglob('*') if p.is_file() and p.suffix!='.tmp'}
    files.update(p for p in (ROOT/'queue.log',ROOT/'stage1.log',ROOT/'horizons.log',ROOT/'queue_state.json',ROOT/'backup_status.json',
                            ROOT/'forecast.json',ROOT/'billing_status.json',Path('REPORT_MAZE_TRANSFER_RU.md'),Path('MAZE_TRANSFER_RUNBOOK_RU.md')) if p.is_file())
    # A trainer atomically replaces checkpoints and appends to logs while a stage
    # snapshot is being taken. Hash and archive the very same captured bytes.
    manifest={}
    archive=dest/'maze-transfer-evidence.tar.gz'
    with tempfile.NamedTemporaryFile(dir=dest,suffix='.tar.gz',delete=False) as tmp:
        intermediate=Path(tmp.name)
    try:
        with tarfile.open(intermediate,'w:gz',compresslevel=3) as tar:
            for path in sorted(files):
                with path.open('rb') as source:
                    file_stat=os.fstat(source.fileno())
                    data=source.read(file_stat.st_size)
                info=tarfile.TarInfo(str(path))
                info.size=len(data)
                info.mtime=int(file_stat.st_mtime)
                info.mode=stat.S_IMODE(file_stat.st_mode)
                tar.addfile(info,io.BytesIO(data))
                manifest[str(path)]={'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
            manifest_data=(json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode()
            info=tarfile.TarInfo('evidence_contents.json')
            info.size=len(manifest_data)
            tar.addfile(info,io.BytesIO(manifest_data))
        seen=set()
        with tarfile.open(intermediate,'r:gz') as tar:
            for info in tar:
                if info.name=='evidence_contents.json':
                    assert tar.extractfile(info).read()==manifest_data
                    continue
                item=manifest[info.name]
                h=hashlib.sha256()
                with tar.extractfile(info) as source:
                    for chunk in iter(lambda:source.read(1<<20),b''):
                        h.update(chunk)
                if info.size!=item['bytes'] or h.hexdigest()!=item['sha256']:
                    raise ValueError(f'Archive verification failed for {info.name}')
                seen.add(info.name)
        assert seen==manifest.keys()
        intermediate.replace(archive)
        save(dest/'evidence_contents.json',manifest)
    finally:
        intermediate.unlink(missing_ok=True)
    outputs=(archive,bundle,patch,dest/'evidence_contents.json')
    checksum=''.join(f'{sha(p)}  {p.name}\n' for p in outputs)
    (dest/'SHA256SUMS').write_text(checksum)
    print(checksum,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,default=ROOT/'delivery')
    p.add_argument('--partial',action='store_true',help='export every verified item at the rental cutoff')
    args=p.parse_args()
    package(args.dest,args.partial)
