"""CPU check against pinned MAGNA/Diffuser DGL blocks at native and Maze horizons."""
import argparse
import ast
import hashlib
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from .models import MazeMAGNA, MazeDiffuser
from .restore import ROOT,save,sha


def definitions(path,names,namespace,replace_hops=None):
    tree=ast.parse(path.read_text())
    for name in names:
        node=next(n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==name)
        if replace_hops is not None:
            matches=[n for n in ast.walk(node) if isinstance(n,ast.For) and isinstance(n.iter,ast.Call)
                     and isinstance(n.iter.func,ast.Name) and n.iter.func.id=='range'
                     and len(n.iter.args)==1 and isinstance(n.iter.args[0],ast.Constant) and n.iter.args[0].value==5]
            assert len(matches)==1
            matches[0].iter.args[0].value=replace_hops
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path), 'exec'),namespace)


def check(upstream):
    import dgl
    import dgl.function as fn
    from dgl.nn.functional import edge_softmax
    assert not torch.cuda.is_available(),'Use CUDA_VISIBLE_DEVICES= for the reference process'
    sys.path.insert(0,str(upstream/'GNN-MAGNA'))
    from MAGNA.MAGNAConv import MAGNALayer
    torch.set_num_threads(1)
    torch.manual_seed(8329)
    mask=torch.eye(7,dtype=torch.bool)
    for target,source in [(1,0),(2,1),(0,2),(4,2),(5,4),(6,5),(3,6)]:
        mask[target,source]=True
    dst,src=mask.nonzero(as_tuple=True)
    g=dgl.graph((src,dst),num_nodes=7)
    results=[]
    for method,native in [('MAGNA',4),('Diffuser',5)]:
        for r in (native,16,32):
            if method=='MAGNA':
                original=MAGNALayer(16,16,4,.15,r,0.,0.).double().eval()
                port=MazeMAGNA(16,4,.15,r).double().eval()
                mapping={k:k for k in port.state_dict()}
            else:
                path=upstream/'Diffuser/models'
                ns=dict(torch=torch,nn=nn,math=math,fn=fn,edge_softmax=edge_softmax,
                        apply_chunking_to_forward=lambda f,chunk,dim,*v:f(*v))
                definitions(path/'utils.py',['mask_attention_score'],ns)
                definitions(path/'diffuser_att.py',['DiffuserSelfAttention'],ns,replace_hops=r if r!=native else None)
                definitions(path/'diffuser_att.py',['DiffuserSelfOutput','DiffuserAttention'],ns)
                definitions(path/'diffuser_utils.py',['DiffuserIntermediate','DiffuserOutput'],ns)
                definitions(path/'diffuser.py',['DiffuserLayer'],ns)
                cfg=SimpleNamespace(hidden_size=16,num_attention_heads=4,attention_probs_dropout_prob=0.,
                        attention_window=[4],hidden_dropout_prob=0.,layer_norm_eps=1e-5,intermediate_size=64,
                        hidden_act=torch.nn.functional.gelu,chunk_size_feed_forward=0)
                original=ns['DiffuserLayer'](cfg,0).double().eval()
                port=MazeDiffuser(16,4,r).double().eval()
                mapping={}
                for k in port.state_dict():
                    prefix,sep,rest=k.partition('.')
                    prefix={'intermediate':'intermediate.dense','output':'output.dense','norm':'output.LayerNorm'}.get(prefix,prefix)
                    mapping[k]=prefix+sep+rest
            port.load_state_dict({k:original.state_dict()[v] for k,v in mapping.items()},strict=True)
            x=torch.randn(1,7,16,dtype=torch.float64,requires_grad=True)
            z=x.detach().clone().requires_grad_()
            a=original(g,x[0])[None] if method=='MAGNA' else original(x,g=g,attention_mask=torch.zeros(1,7))[0]
            b=port(z,mask[None])
            w=torch.randn_like(a)
            (a*w).sum().backward()
            (b*w).sum().backward()
            params=dict(original.named_parameters())
            forward=float((a-b).detach().abs().max())
            grad=max([float((x.grad-z.grad).abs().max())]+[
                float((param.grad-params[mapping[k]].grad).abs().max()) for k,param in port.named_parameters()])
            assert forward<1e-10 and grad<1e-8,(method,r,forward,grad)
            results.append(dict(method=method,hops=r,max_abs_forward=forward,max_abs_gradient=grad,
                         all_parameters_and_inputs=True,upstream_diffuser_hardcoded_five_replaced=(method=='Diffuser' and r!=5)))
    files={str(p.relative_to(upstream)):sha(p) for p in upstream.rglob('*.py')}
    save(ROOT/'environment/upstream_dgl_check.json',dict(checks=results,torch=torch.__version__,dgl=dgl.__version__,
         dtype='float64',device='cpu',inputs='asymmetric directed graph, 7 nodes / 14 edges, nonconstant linear objective',
         files=files,magna_revision='b37162830b5fe2582316390ca7853b4f30bbd129',diffuser_revision='e6ce388a2e80665a62b609627508b91a74b7ca2c'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('upstream',type=Path)
    check(p.parse_args().upstream.resolve())
