"""Opt-in unfused RHT for the pinned A5 MXFP8 stack.

Original parameters remain in original coordinates. F/D/W each quantize their
own operands; no QDQ matmul is used. Imports have no device side effects.
"""
from __future__ import annotations
import atexit
from collections import Counter
import json
import math
import os
from pathlib import Path
import torch
import torch.nn.functional as F

BLOCK=32
_matrices={}
_counts=Counter()

def enabled():
    return os.environ.get('A5_RHT_ENABLE','0')=='1'

def targets():
    result=frozenset(s.strip().lower() for s in os.environ.get('A5_RHT_TARGETS','fprop,dgrad,wgrad').split(',') if s.strip())
    if not result or not result <= {'fprop','dgrad','wgrad'}:
        raise ValueError('Invalid A5_RHT_TARGETS')
    return result

def mark(name):
    _counts[name]+=1
    if _counts[name]==1:
        print(f'A5_RHT_EXEC pid={os.getpid()} branch={name} targets={sorted(targets())}',flush=True)

def _dump():
    directory=os.environ.get('A5_RHT_EVIDENCE_DIR')
    if not directory or not _counts:return
    workspace=os.environ.get('A5_RHT_WORKSPACE')
    if not workspace:return
    root=Path(workspace).resolve()
    path=Path(directory).resolve()
    if not path.is_relative_to(root):return
    path.mkdir(parents=True,exist_ok=True)
    (path/f'rht-{os.getpid()}.json').write_text(json.dumps({'pid':os.getpid(),'targets':sorted(targets()),'seed':int(os.environ.get('A5_RHT_SEED','0')),'counts':dict(_counts)},indent=2))
atexit.register(_dump)

def matrix(device):
    seed=int(os.environ.get('A5_RHT_SEED','0'))%(2**63-1)
    key=(str(device),seed)
    if key not in _matrices:
        h=torch.ones(1,1,dtype=torch.float32)
        while h.shape[0]<BLOCK:
            h=torch.cat((torch.cat((h,h),1),torch.cat((h,-h),1)),0)
        generator=torch.Generator(device='cpu');generator.manual_seed(seed)
        signs=torch.randint(0,2,(BLOCK,),generator=generator,dtype=torch.int8).float().mul_(2).sub_(1)
        _matrices[key]=(h*(1/math.sqrt(BLOCK))*signs).to(device)
    return _matrices[key]

def rotate(x, target='fprop', *, transpose=False, pad=False):
    if x.dtype not in (torch.float16,torch.bfloat16,torch.float32,torch.float64):
        raise TypeError(f'RHT must precede quantization, got {x.dtype}')
    extra=(-x.shape[-1])%BLOCK
    if extra:
        if not pad:raise ValueError(f'RHT feature dimension is not divisible by 32: {tuple(x.shape)}')
        x=F.pad(x,(0,extra))
    if target not in targets():return x
    if x.numel()==0:return x
    r=matrix(x.device)
    if transpose:r=r.t()
    mark('rotate_'+target)
    return (x.float().reshape(-1,BLOCK)@r).reshape(x.shape).to(x.dtype)

def quant(x, axis=-1):
    import torch_npu
    return torch_npu.npu_dynamic_mx_quant(x.contiguous(),axis=axis,dst_type=torch.float8_e4m3fn,scale_alg=0,block_size=BLOCK)

def qmm(a,b,sa,sb,dtype):
    import torch_npu
    return torch_npu.npu_quant_matmul(a,b,sb,pertoken_scale=sa,
        scale_dtype=torch_npu.float8_e8m0fnu,pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=dtype,group_sizes=[1,1,BLOCK])

def _dense_forward(x,w):
    xq,sx=quant(rotate(x))
    wq,sw=quant(rotate(w))
    return qmm(xq,wq.t(),sx,sw.transpose(0,1),x.dtype)

class _Dense(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w):
        shape=x.shape
        x=x.reshape(-1,shape[-1]).contiguous()
        if x.dtype==torch.float32:x=x.bfloat16()
        w=w.to(x.dtype).contiguous()
        ctx.shape=shape;ctx.out_dtype=x.dtype
        # Prepare backward operands now: no stale FSDP all-gathered HP weight is saved.
        wt,sw=quant(rotate(w.t(),'dgrad'))
        xt,sx=quant(rotate(x.t(),'wgrad',pad=True))
        ctx.save_for_backward(wt,sw,xt,sx)
        mark('dense_forward')
        return _dense_forward(x,w).reshape(*shape[:-1],w.shape[0])

    @staticmethod
    def backward(ctx,g):
        wt,sw,xt,sx=ctx.saved_tensors
        g=g.reshape(-1,g.shape[-1]).to(ctx.out_dtype).contiguous()
        dx=dw=None
        if ctx.needs_input_grad[0]:
            gq,sg=quant(rotate(g,'dgrad'))
            dx=qmm(gq,wt.t(),sg,sw.transpose(0,1),ctx.out_dtype).reshape(ctx.shape)
            mark('dense_dgrad')
        if ctx.needs_input_grad[1]:
            gt,sg=quant(rotate(g.t(),'wgrad',pad=True))
            dw=qmm(gt,xt.t(),sg,sx.transpose(0,1),ctx.out_dtype)
            mark('dense_wgrad')
        return dx,dw

def dense(x,w):
    if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad):return _Dense.apply(x,w)
    shape=x.shape
    x=x.reshape(-1,shape[-1]).contiguous()
    if x.dtype==torch.float32:x=x.bfloat16()
    mark('dense_inference')
    return _dense_forward(x,w.to(x.dtype)).reshape(*shape[:-1],w.shape[0])

def _gmm(x,w,sx,sw,groups,dtype,group_type=0):
    import torch_npu
    return torch_npu.npu_grouped_matmul([x],[w],scale=[sw],per_token_scale=[sx],
        group_list=groups,group_list_type=0,group_type=group_type,split_item=3,
        scale_dtype=torch_npu.float8_e8m0fnu,per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=dtype)[0]

def _gmm_fwd(x,w,groups):
    xq,sx=quant(rotate(x))
    # GMM stores [E,K,N], so the forward K rotation acts on the penultimate axis.
    wr=rotate(w.transpose(1,2)).transpose(1,2).contiguous()
    wq,sw=quant(wr,axis=-2)
    return _gmm(xq,wq,sx,sw,groups,x.dtype)

class _Grouped(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,groups):
        if x.dtype==torch.float32:x=x.bfloat16()
        w=w.to(x.dtype).contiguous()
        wb,sb=quant(rotate(w,'dgrad'),axis=-1)
        ctx.save_for_backward(x,groups,wb.transpose(1,2).contiguous(),sb.transpose(1,2).contiguous())
        ctx.weight_shape=w.shape
        mark('moe_forward')
        return _gmm_fwd(x,w,groups)

    @staticmethod
    def backward(ctx,g):
        import torch_npu
        x,groups,wb,sb=ctx.saved_tensors
        g=g.to(x.dtype).contiguous();dx=dw=None
        if ctx.needs_input_grad[0]:
            gq,sg=quant(rotate(g,'dgrad'))
            dx=_gmm(gq,wb,sg,sb,groups,x.dtype)
            mark('moe_dgrad')
        if ctx.needs_input_grad[1]:
            if 'wgrad' in targets():
                ends=groups.cpu().tolist();start=0;xs=[];gs=[];padded_ends=[];total=0
                for end in ends:
                    n=int(end)-start
                    if n:
                        # Rotate only tokens from the same expert; retain padded reduction entries.
                        xr=rotate(x[start:end].t(),'wgrad',pad=True).t().contiguous()
                        gr=rotate(g[start:end].t(),'wgrad',pad=True).t().contiguous()
                        xs.append(xr);gs.append(gr);total+=xr.shape[0]
                    padded_ends.append(total);start=int(end)
                if start!=x.shape[0]:raise ValueError('Expert cumsum does not cover routed tokens')
                xw=torch.cat(xs,0) if xs else x
                gw=torch.cat(gs,0) if gs else g
                wg=torch.tensor(padded_ends,device=x.device,dtype=torch.int64)
            else:xw,gw,wg=x,g,groups
            if xw.shape[0]==0:dw=torch.zeros(ctx.weight_shape,device=x.device,dtype=x.dtype)
            else:
                xq,sx=torch_npu.npu_grouped_dynamic_mx_quant(xw,wg.int(),dst_type=torch.float8_e4m3fn,round_mode='rint',blocksize=BLOCK)
                gq,sg=torch_npu.npu_grouped_dynamic_mx_quant(gw,wg.int(),dst_type=torch.float8_e4m3fn,round_mode='rint',blocksize=BLOCK)
                dw=_gmm(xq.t(),gq,sx.transpose(0,1),sg,wg,x.dtype,group_type=2)
            mark('moe_wgrad')
        return dx,dw,None

def grouped(x,weight,group_list,config,grad_enabled=True,group_list_type=0,weight_owner=None,weight_attr=None):
    from torchao_npu.features.training.mxfp8.utils import to_gmm_3d
    if config.quant_format!='E4M3':raise ValueError('RHT reference backend currently requires E4M3')
    if config.enable_fsdp_low_precision_all_gather:raise ValueError('RHT reference backend requires LP-AG disabled')
    if group_list_type!=0:raise ValueError('RHT reference backend expects cumsum group_list')
    w=weight.to_local() if hasattr(weight,'to_local') else weight
    w3=to_gmm_3d(w,len(group_list),k=x.shape[1])
    if grad_enabled:return _Grouped.apply(x,w3,group_list)
    mark('moe_inference')
    if x.dtype==torch.float32:x=x.bfloat16()
    return _gmm_fwd(x,w3.to(x.dtype),group_list)

def export_weight(weight):
    mark('export_weight')
    return rotate(weight)

def rollout_input(x,branch):
    mark(branch)
    return rotate(x)
