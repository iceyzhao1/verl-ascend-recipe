"""Apply opt-in hooks to an existing pinned, user-owned workspace.

No dependencies are installed. All paths, backups and .pth files stay inside
the explicitly supplied workspace. Refuse unknown source rather than guessing.
"""
import argparse,ast,hashlib,json,os,sysconfig,time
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
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--restore', action='store_true')
    args = parser.parse_args()
    root = Path(args.workspace)
    if root.resolve() != root or not root.is_absolute():
        raise RuntimeError('Workspace must be an absolute canonical path')

    def checked(path):
        if path.resolve() != path or not path.is_relative_to(root):
            raise RuntimeError('Unexpected path or symlink: ' + str(path))
        return path

    def digest(data):
        return hashlib.sha256(data).hexdigest()

    def replace(path, data):
        import tempfile
        mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(data)
        temp = Path(tmp.name)
        try:
            temp.chmod(mode)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    runtime = checked(root/'code/verl-ascend-recipe/low_precision/fsdp_turbo/rht')
    if Path(__file__).resolve().parent != runtime:
        raise RuntimeError('Run the installer from the workspace recipe checkout')
    module = checked(runtime/'a5_rht.py')
    purelib = checked(Path(sysconfig.get_path('purelib')))
    if not purelib.is_relative_to(root/'.venv'):
        raise RuntimeError('Use the workspace virtual environment')
    pth = checked(purelib/'a5-rht-runtime.pth')
    artifacts = checked(root/'artifacts')
    manifest = checked(artifacts/'rht-install.json')
    sources = {'code/'+name: value for name, value in SOURCES.items()}
    edits = []
    if manifest.exists():
        state = json.loads(manifest.read_text())
        rows = state['files']
        if len(rows) != len(sources) or {row['name'] for row in rows} != set(sources):
            raise RuntimeError('Unexpected hook paths in manifest')
        for row in rows:
            path = checked(root/row['name'])
            backup = checked(Path(row['backup']))
            original = backup.read_bytes()
            if backup.parent != artifacts or digest(original) != sources[row['name']] or digest(original) != row['before']:
                raise RuntimeError('Backup mismatch: ' + str(backup))
            if digest(path.read_bytes()) != row['after']:
                raise RuntimeError('Installed source changed: ' + str(path))
            edits.append((path, original))
        if args.restore:
            for path, original in edits:
                replace(path, original)
            manifest.rename(artifacts/f'rht-install.restored-{time.time_ns()}.json')
            print('RHT_HOOKS_RESTORED')
            return
        edits.clear()
        status = 'RHT_HOOKS_ALREADY_INSTALLED'
    else:
        if args.restore:
            raise RuntimeError('No RHT installation manifest')
        rows = []
        stamp = time.time_ns()
        for name, expected in sources.items():
            path = checked(root/name)
            raw = path.read_bytes()
            if digest(raw) != expected:
                raise RuntimeError('Unsupported source hash: ' + name)
            new = transform(name, raw.decode()).encode()
            ast.parse(new)
            backup = artifacts/('rht-before-'+str(stamp)+'-'+name.replace('/', '__'))
            rows.append(dict(name=name, before=expected, after=digest(new), backup=str(backup)))
            edits.append((path, new))
        status = 'RHT_HOOKS_INSTALLED'

    module_bytes = module.read_bytes()
    ast.parse(module_bytes)
    link = (str(runtime)+'\n').encode()
    if pth.exists() and pth.read_bytes() != link:
        raise RuntimeError('Inspect existing module search path: ' + str(pth))
    state = dict(files=rows, runtime=str(runtime), runtime_sha256=digest(module_bytes),
                 format='original-coordinates-v1')
    artifacts.mkdir(exist_ok=True)
    if edits:
        for row, (path, _) in zip(rows, edits):
            with Path(row['backup']).open('xb') as backup:
                backup.write(path.read_bytes())
        for path, new in edits:
            replace(path, new)
    if not pth.exists():
        replace(pth, link)
    if not manifest.exists() or json.loads(manifest.read_text()) != state:
        replace(manifest, json.dumps(state, indent=2).encode())
    print(status, module)

if __name__ == '__main__':
    main()
