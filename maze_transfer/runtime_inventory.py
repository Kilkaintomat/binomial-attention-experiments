"""Record actual versions, resources and CUDA arithmetic without machine credentials."""
import datetime
import os
import platform
import shutil
import subprocess
from pathlib import Path
import torch
from .restore import ROOT, save, sha

def run():
    device=torch.device('cuda:0')
    a=torch.arange(12,device=device,dtype=torch.float32).reshape(3,4)
    b=torch.arange(8,device=device,dtype=torch.float32).reshape(4,2)
    product=a@b
    assert torch.equal(product.cpu(),a.cpu()@b.cpu())
    free,total=torch.cuda.mem_get_info()
    disk=shutil.disk_usage(ROOT)
    m={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k,v=line.split(':')
        if k in ('MemTotal','MemAvailable'):
            m[k]=int(v.split()[0])*1024
    save(ROOT/'environment/runtime.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
         python=platform.python_version(),torch=torch.__version__,cuda_runtime=torch.version.cuda,gpu=torch.cuda.get_device_name(device),
         device_memory=total,free_device_memory_at_inventory=free,memory_cpu=m,disk_total=disk.total,disk_free=disk.free,
         cuda_product=product.cpu().tolist(),driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),
         base_commit=Path('transfer_runs/environment/base.txt').read_text().strip(),
         pip_freeze_sha256=sha(ROOT/'environment/pip-freeze.txt')))

if __name__=='__main__':
    run()
