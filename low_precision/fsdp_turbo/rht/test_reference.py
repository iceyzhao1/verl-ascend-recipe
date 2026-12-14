"""Independent CPU algebra and real-NPU integration checks; no model loading."""
import argparse,json,os
from pathlib import Path
import torch
import a5_rht as r

def relative(a,b):
 return float((a.detach().float()-b.detach().float()).norm()/b.detach().float().norm().clamp_min(1e-8))

def cpu_checks():
 torch.manual_seed(4)
 for selected in ['fprop','dgrad','wgrad','fprop,dgrad,wgrad']:
  os.environ['A5_RHT_TARGETS']=selected
  x=torch.randn(35,64,dtype=torch.float64);w=torch.randn(96,64,dtype=torch.float64);g=torch.randn(35,96,dtype=torch.float64)
  # Mock only numeric quantization/QMM: validate the actual custom backward's coordinate logic.
  original_q,original_mm=r.quant,r.qmm
  try:
   r.quant=lambda x,axis=-1:(x,torch.empty(1,1))
   r.qmm=lambda a,b,sa,sb,dtype:a@b
   xx=x.clone().requires_grad_();ww=w.clone().requires_grad_()
   y=r.dense(xx,ww);y.backward(g)
   assert relative(y,x@w.t())<1e-6
   assert relative(xx.grad,g@w)<1e-6
   assert relative(ww.grad,g.t()@x)<1e-6
  finally:r.quant,r.qmm=original_q,original_mm
  print('CPU_COORDINATES_PASS',selected,flush=True)
 os.environ['A5_RHT_TARGETS']='fprop,dgrad,wgrad'
 assert not torch.allclose(r.matrix('cpu'),r.matrix('cpu').t())
 try:r.rotate(torch.randn(2,35))
 except ValueError:pass
 else:raise AssertionError('Unaligned feature dimension must fail explicitly')

def dequant(q,s):
 scales=torch.pow(2.,s.reshape(q.shape[0],-1)[:,:((q.shape[1]+31)//32)].float()-127)
 return q.float()*scales.repeat_interleave(32,dim=1)[:,:q.shape[1]]

def npu_checks(device):
 import torch_npu
 torch.npu.set_device(device);torch.manual_seed(7)
 x=torch.randn(67,64,device=device,dtype=torch.bfloat16,requires_grad=True)
 w=torch.randn(96,64,device=device,dtype=torch.bfloat16,requires_grad=True)
 original=w.detach().clone();g=torch.randn(67,96,device=device,dtype=torch.bfloat16)
 y=r.dense(x,w);y.backward(g)
 xq,sx=r.quant(r.rotate(x.detach()));wq,sw=r.quant(r.rotate(w.detach()))
 expected=dequant(xq,sx)@dequant(wq,sw).t()
 errors={'dense_forward':relative(y,expected)}
 assert errors['dense_forward']<0.015,errors
 # Backward QDQ references are formed independently from original operands.
 gq,sg=r.quant(r.rotate(g,'dgrad'));wt,swt=r.quant(r.rotate(w.detach().t(),'dgrad'))
 expected_dx=dequant(gq,sg)@dequant(wt,swt).t()
 gt,sgt=r.quant(r.rotate(g.t(),'wgrad',pad=True));xt,sxt=r.quant(r.rotate(x.detach().t(),'wgrad',pad=True))
 expected_dw=dequant(gt,sgt)@dequant(xt,sxt).t()
 errors['dense_dgrad']=relative(x.grad,expected_dx);errors['dense_wgrad']=relative(w.grad,expected_dw)
 assert max(errors.values())<0.015,errors
 assert torch.equal(w.detach(),original),'Original Parameter was mutated'
 from types import SimpleNamespace
 from torchao_npu.features.training.mxfp8.mx_gmm import mx_quant_group_gemm
 config=SimpleNamespace(quant_format='E4M3',enable_fsdp_low_precision_all_gather=False)
 groups=torch.tensor([31,31,67],device=device,dtype=torch.int64)
 wx=torch.randn(3,64,96,device=device,dtype=torch.bfloat16,requires_grad=True)
 xx=x.detach().clone().requires_grad_();wg=wx.detach().clone().requires_grad_();xr=xx.detach().clone().requires_grad_()
 yy=mx_quant_group_gemm(xx,wx,groups,config)
 pieces=[r.dense(xr[:31],wg[0].t()),r.dense(xr[31:],wg[2].t())]
 ref=torch.cat(pieces,0);yy.backward(g);ref.backward(g)
 errors.update(moe_forward=relative(yy,ref),moe_dgrad=relative(xx.grad,xr.grad),moe_wgrad=relative(wx.grad,wg.grad))
 assert max(errors.values())<0.04,errors
 assert torch.count_nonzero(wx.grad[1])==0
 from torchao_npu.features.training.mxfp8.config import MXFP8LinearConfig,_mx_linear_transform
 layer=torch.nn.Linear(64,96,bias=True,device=device,dtype=torch.bfloat16)
 _mx_linear_transform(layer,MXFP8LinearConfig(quant_format='E4M3',quant_mode='jit_quant',enable_fsdp_low_precision_all_gather=False))
 layer(x.detach()).float().sum().backward();assert torch.isfinite(layer.weight.grad).all()
 from verl.utils.qat.ascend_modelslim import ModelSlimMxfp8WeightExporter
 name='model.layers.0.self_attn.q_proj.weight'
 exported=dict(ModelSlimMxfp8WeightExporter({name:'W8A8_MXFP8'})([(name,w.detach())]))
 assert torch.equal(exported[name].view(torch.uint8),wq.view(torch.uint8))
 assert torch.equal(exported[name+'_scale'],sw.flatten(-2,-1)[:,:2])
 from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod,AscendW8A8MXFP8DynamicFusedMoEMethod
 method=object.__new__(AscendW8A8MXFP8DynamicLinearMethod);method.dynamic_mx_quant_scale_alg=0
 aq,ss=method._quantize_input(torch.nn.Module(),x.detach())
 assert torch.equal(aq.view(torch.uint8),xq.view(torch.uint8))
 assert torch.equal(ss,sx)
 moe=object.__new__(AscendW8A8MXFP8DynamicFusedMoEMethod)
 intermediate=torch.randn(5,128,device=device,dtype=torch.bfloat16)
 moe.apply_gmm1=lambda _:intermediate
 # Supply the scale-policy config that a real vLLM forward normally provides.
 from unittest.mock import patch
 with patch('vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_dynamic_mx_quant_scale_alg',return_value=0):
  oq,oscale=moe.apply_gmm1_act_quant(SimpleNamespace())
 eq,es=r.quant(r.rotate(torch_npu.npu_swiglu(intermediate,dim=-1)))
 assert torch.equal(oq.view(torch.uint8),eq.view(torch.uint8)) and torch.equal(oscale,es)
 torch.npu.synchronize()
 print('NPU_NUMERICAL_AND_HOOKS_PASS',json.dumps(errors),flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--device');args=parser.parse_args()
 cpu_checks()
 if args.device:npu_checks(args.device)
 print('RHT_REFERENCE_TESTS_PASS',flush=True)
