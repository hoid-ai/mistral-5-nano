#!/usr/bin/env python3
"""Convert a JSON manifest of {engine, users, directory} into scalar table rows."""
import json,sys
from pathlib import Path
rows=[]
for point in json.loads(Path(sys.argv[1]).read_text()):
 root=Path(point['directory']);d=json.loads((root/'result.json').read_text())
 if d['num_gpus']!=1 or d['tp']!=1 or int(d['conc'])!=point['users']:raise ValueError('Hardware or user count differs')
 req=d['request_metrics'];lat=req['latency']
 if not lat.get('full_response_itl'):raise ValueError('Expected full-response metrics from pinned InferenceX')
 exports=list(root.rglob('profile_export_aiperf.json'))
 if len(exports)!=1:raise ValueError('Expected one profiling export; use fresh output directories')
 profile=json.loads(exports[0].read_text());errors=(profile.get('error_request_count') or {}).get('avg') or 0
 rows.append(dict(engine=point['engine'],users=point['users'],runs=1,p90_intvty=lat['full_response_intvty']['p90'],output_tput_tps=req['throughput']['per_gpu']['output_tput_tps'],p90_ttft_s=lat['ttft']['p90'],errors=errors))
print(json.dumps(rows,indent=2))
