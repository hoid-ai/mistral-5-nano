#!/usr/bin/env python3
"""Render sanitized measurement records (engine, users and scalar metrics)."""
import json,sys
from pathlib import Path
rows=json.loads(Path(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name('measured.json')).read_text())
for metric,title in [('speed','P90 interactivity (tok/s/user) / output throughput (tok/s/GPU) / P90 time to first token (s)'),('errors','Errors (per run)')]:
 print('\n'+title+'\n\n| Engine | 1 | 2 | 4 | 8 | 16 | 32 | 64 |\n|---|---:|---:|---:|---:|---:|---:|---:|')
 for e in ('hoid','sglang','vllm','vllm-pr77274'):
  vals=[]
  for u in (1,2,4,8,16,32,64):
   d=next((x for x in rows if x['engine']==e and x['users']==u),None)
   vals.append('—' if d is None else f"{d['p90_intvty']:.0f} / {d['output_tput_tps']:.0f} / {d['p90_ttft_s']:.2f}" if metric=='speed' else f'{d[metric]:.0f}')
  print('| '+e+' | '+' | '.join(vals)+' |')
