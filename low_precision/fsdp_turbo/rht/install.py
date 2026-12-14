"""Apply opt-in hooks to an existing pinned, user-owned workspace.

No dependencies are installed. All paths, backups and .pth files stay inside
the explicitly supplied workspace. Refuse unknown source rather than guessing.
"""
import argparse,ast,hashlib,json,os,shutil,sysconfig,time
from pathlib import Path

SOURCES={
 'torchao-ascend/torchao_npu/features/training/mxfp8/config.py':'da2ccbad7d1a178d0994d8a7817f28a44299dec43db43ce2f2404ccffb161db7',
 'torchao-ascend/torchao_npu/features/training/mxfp8/mx_gmm.py':'78d50d7fd6d642707c0234a0821cec868f46421188b2bffc3e76bbe7845ebce0',
 'verl/verl/utils/qat/ascend_modelslim.py':'0ed79382e6d13718ea28e845bbec66fee0b04fbedb556b76edbb392aed3a7838',
 'vllm-ascend/vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py':'51ece928e77420a7f6600e2d87c46e9397a5140b6acee324aa75fdb97266d009',
}
GATE="__import__('os').environ.get('A5_RHT_ENABLE') == '1'"
def once(s,old,new):
 if s.count(old)!=1:raise RuntimeError('Expected one patch anchor: '+old[:90])
 return s.replace(old,new,1)

def transform(name,s):
 if name.endswith('/config.py'):
  start=s.index('        y = mxfp8_linear_mod.mx_mm.apply(')
  end=s.index('        if module.bias is not None:',start)
  old=s[start:end]
  new=f"        if {GATE}:\n            from a5_rht import dense\n            if quant_mode != 'jit_quant':\n                raise ValueError('RHT currently requires jit_quant')\n            y = dense(x, w)\n        else:\n"+''.join('    '+l if l.strip() else l for l in old.splitlines(keepends=True))
  return once(s,old,new)
 if name.endswith('/mx_gmm.py'):
  anchor='    x_fp8, x_scale = dynamic_mx_quant(x, axis=-1, dst_type=config.get_key_dtype("inputs"))'
  return once(s,anchor,f"    if {GATE}:\n        from a5_rht import grouped\n        return grouped(x, weight, group_list, config, grad_enabled, group_list_type, weight_owner, weight_attr)\n"+anchor)
 if name.endswith('/ascend_modelslim.py'):
  anchor='        quantized, scale = torch_npu.npu_dynamic_mx_quant(weight, axis=-1, dst_type=torch.float8_e4m3fn)'
  return once(s,anchor,f"        if {GATE}:\n            from a5_rht import export_weight\n            weight = export_weight(weight)\n"+anchor)
 if name.endswith('/w8a8_mxfp8.py'):
  anchor='        return torch_npu.npu_dynamic_mx_quant(\n            x,'
  s=once(s,anchor,f"        if {GATE}:\n            from a5_rht import rollout_input\n            x = rollout_input(x, 'rollout_linear')\n"+anchor)
  anchor='            quantized_x, pertoken_scale = torch_npu.npu_dynamic_mx_quant(\n                x,'
  s=once(s,anchor,f"            if {GATE}:\n                from a5_rht import rollout_input\n                x = rollout_input(x, 'rollout_single_group')\n"+anchor)
  anchor='        moe_comm_method = _EXTRA_CTX.moe_comm_method'
  s=once(s,anchor,f"        if {GATE}:\n            from a5_rht import rollout_input\n            x = rollout_input(x, 'rollout_moe_input')\n"+anchor)
  anchor='    def apply_gmm1_act_quant(self, mlp_compute_input: MoEMlpComputeInput):\n'
  s=once(s,anchor,anchor+f"        if {GATE}:\n            from a5_rht import mark\n            mark('rollout_unfused_swiglu')\n            intermediate = self.apply_gmm1(mlp_compute_input)\n            activation = torch_npu.npu_swiglu(intermediate, dim=-1)\n            return self.apply_act_quant(mlp_compute_input, activation)\n")
  anchor='    def apply_act_quant(self, mlp_compute_input: MoEMlpComputeInput, hidden_states: torch.Tensor):\n'
  s=once(s,anchor,anchor+f"        if {GATE}:\n            from a5_rht import rollout_input\n            hidden_states = rollout_input(hidden_states, 'rollout_moe_down')\n")
  return s
 raise RuntimeError(name)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--workspace',required=True);parser.add_argument('--restore',action='store_true');args=parser.parse_args()
 root=Path(args.workspace)
 if root.resolve()!=root:raise RuntimeError('Workspace must be an absolute canonical path')
 def checked(p):
  p=p.resolve()
  if not p.is_relative_to(root):raise RuntimeError('Path escapes workspace: '+str(p))
  return p
 manifest=checked(root/'artifacts/rht-install.json')
 if args.restore:
  state=json.loads(manifest.read_text())
  for r in state['files']:
   p=checked(root/r['name']);backup=checked(Path(r['backup']))
   if hashlib.sha256(p.read_bytes()).hexdigest()!=r['after']:raise RuntimeError('Modified after RHT install: '+str(p))
   if hashlib.sha256(backup.read_bytes()).hexdigest()!=r['before']:raise RuntimeError('Backup mismatch')
  for r in state['files']:shutil.copyfile(r['backup'],checked(root/r['name']))
  manifest.rename(manifest.with_name('rht-install.restored-'+time.strftime('%Y%m%d-%H%M%S')+'.json'))
  print('RHT_HOOKS_RESTORED');return
 if manifest.exists():
  state=json.loads(manifest.read_text())
  if all(hashlib.sha256(checked(root/r['name']).read_bytes()).hexdigest()==r['after'] for r in state['files']):
   runtime_file=checked(root/'rht-runtime/a5_rht.py')
   incoming=Path(__file__).with_name('a5_rht.py').read_bytes()
   desired=hashlib.sha256(incoming).hexdigest()
   actual=hashlib.sha256(runtime_file.read_bytes()).hexdigest()
   if actual!=state.get('runtime_sha256',desired):raise RuntimeError('Runtime changed outside installer')
   if actual!=desired:
    backup=checked(root/'artifacts'/('rht-runtime-before-'+time.strftime('%Y%m%d-%H%M%S')+'.py'))
    shutil.copyfile(runtime_file,backup)
    runtime_file.write_bytes(incoming)
   state['runtime_sha256']=desired
   manifest.write_text(json.dumps(state,indent=2))
   print('RHT_HOOKS_ALREADY_INSTALLED');return
  raise RuntimeError('Existing manifest differs; inspect before reinstall')
 edits=[]
 for name,expected in SOURCES.items():
  p=checked(root/name);raw=p.read_bytes()
  if hashlib.sha256(raw).hexdigest()!=expected:raise RuntimeError('Unsupported source hash: '+name)
  new=transform(name,raw.decode());ast.parse(new);edits.append((name,p,raw,new.encode()))
 purelib=checked(Path(sysconfig.get_path('purelib')))
 runtime=checked(root/'rht-runtime');runtime.mkdir(exist_ok=True)
 shutil.copyfile(Path(__file__).with_name('a5_rht.py'),runtime/'a5_rht.py')
 (purelib/'a5-rht-runtime.pth').write_text(str(runtime)+'\n')
 artifacts=checked(root/'artifacts');artifacts.mkdir(exist_ok=True)
 stamp=time.strftime('%Y%m%d-%H%M%S');rows=[]
 for name,p,old,new in edits:
  backup=checked(artifacts/('rht-before-'+stamp+'-'+name.replace('/','__')));backup.write_bytes(old)
  rows.append({'name':name,'before':hashlib.sha256(old).hexdigest(),'after':hashlib.sha256(new).hexdigest(),'backup':str(backup)})
 # All hashes and syntax have been checked before the first source edit.
 for name,p,old,new in edits:
  temp=checked(p.with_name(p.name+'.rht-tmp'));temp.write_bytes(new);temp.chmod(p.stat().st_mode & 0o777);os.replace(temp,p)
 manifest.write_text(json.dumps({'files':rows,'runtime':str(runtime),'runtime_sha256':hashlib.sha256((runtime/'a5_rht.py').read_bytes()).hexdigest(),'format':'original-coordinates-v1'},indent=2))
 print('RHT_HOOKS_INSTALLED',manifest)
if __name__=='__main__':main()
