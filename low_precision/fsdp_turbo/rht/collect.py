"""Collect smoke evidence without importing torch or executing devices."""
import argparse,collections,json,math,re
from pathlib import Path

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--case',required=True);parser.add_argument('--ray-log-dir');args=parser.parse_args()
 case=Path(args.case).resolve()
 if (case/'supervisor.exit').exists():
  logs=list(case.glob('logs/*/console.log'))
  if len(logs)!=1 or logs[0].resolve()!=logs[0]:
   raise RuntimeError('Expected one smoke session log')
  raw=logs[0].read_text(errors='replace')
  run=case
  rc=int((case/'supervisor.exit').read_text())
  if rc==0 and int((case/'exit.code').read_text())!=0:
   raise RuntimeError('Supervisor and training exit status disagree')
 else:
  raw=(case/'console.log').read_text(errors='replace')
  outputs=re.findall(r'^Output: (.+)$',raw,re.M)
  if not outputs:raise RuntimeError('No run Output path found')
  run=Path(outputs[-1].strip()).resolve()
  if run.parent!=case.parent:raise RuntimeError('Run must share supervisor parent')
  rc=int((case/'exit.code').read_text()) if (case/'exit.code').exists() else None
 lines=re.sub(r'\x1b\[[0-9;]*[A-Za-z]','',raw).splitlines()
 metric_lines=[(i+1,l) for i,l in enumerate(lines) if 'training/global_step:' in l]
 metrics={k:float(v) for k,v in re.findall(r'([A-Za-z0-9_/]+):(-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)',metric_lines[-1][1])} if metric_lines else {}
 rows=[]
 for p in sorted((run/'rollouts').glob('*.jsonl')):rows.extend(json.loads(l) for l in p.read_text().splitlines() if l.strip())
 groups=collections.defaultdict(list)
 for row in rows:groups[(row['input'],str(row.get('gts',row.get('ground_truth',''))))].append(float(row['score']))
 branches=collections.Counter(re.findall(r'A5_RHT_EXEC[^\n]*?branch=([a-z_]+)',raw))
 marker_files=[]
 if args.ray_log_dir:
  directory=Path(args.ray_log_dir).resolve()
  for p in directory.glob('worker-*.out'):
   s=p.read_text(errors='replace')
   found=re.findall(r'A5_RHT_EXEC[^\n]*?branch=([a-z_]+)',s)
   if found:branches.update(found);marker_files.append(p.name)
 norm=metrics.get('actor/grad_norm',float('nan'))
 required=['dense_forward','dense_dgrad','dense_wgrad','moe_forward','moe_dgrad','moe_wgrad','export_weight','rollout_linear','rollout_moe_input','rollout_moe_down']
 checks={'exit_zero':rc==0,'step_completed':metrics.get('training/global_step',0)>=1,'finite_nonzero_grad':math.isfinite(norm) and norm>0,'rollout_present':bool(rows),'group_reward_variation':any(max(v)>min(v) for v in groups.values()),'required_branches_seen':all(branches[k]>0 for k in required)}
 selected={k:v for k,v in metrics.items() if k in ['training/global_step','actor/loss','actor/grad_norm','critic/rewards/mean','timing_s/gen','timing_s/update_actor','timing_s/update_weights','timing_s/step']}
 result={'case':str(case),'run':str(run),'exit_code':rc,'metric_line':metric_lines[-1][0] if metric_lines else None,'metrics':selected,'rollout_rows':len(rows),'nonzero_reward_rows':sum(float(row['score'])!=0 for row in rows),'prompt_groups':len(groups),'reward_variation_groups':sum(max(v)>min(v) for v in groups.values()),'branches':dict(branches),'marker_files':marker_files,'checks':checks,'accepted':all(checks.values())}
 (case/'rht-acceptance.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
