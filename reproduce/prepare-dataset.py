#!/usr/bin/env python3
"""Materialize the pinned train split and verify the replay loader offline."""
import json
import os
from pathlib import Path
import subprocess
import sys

DATASET = 'semianalysisai/cc-traces-weka-062126'
OFFLINE_CHECK = '''
import json,sys
from datasets import load_dataset
expected=json.loads(sys.argv[1])
dataset=load_dataset('semianalysisai/cc-traces-weka-062126',name=None,split='train',trust_remote_code=False,streaming=False)
actual=dict(rows=len(dataset),features=dataset.features.to_dict(),fingerprint=dataset._fingerprint)
if actual != expected:
    raise SystemExit('Offline replay dataset differs from the pinned train split')
print(json.dumps(dict(rows=len(dataset),fingerprint=dataset._fingerprint,offline_verified=True)))
'''

root = Path(os.environ.get('BENCH_ROOT', '/opt/benchmark'))
revision = os.environ.get('DATASET_REVISION', '23f152f6f0f9399a85901b89a6458def0ef16729')
from datasets import load_dataset

dataset = load_dataset(DATASET, revision=revision, split='train', trust_remote_code=False, streaming=False)
expected = dict(rows=len(dataset), features=dataset.features.to_dict(), fingerprint=dataset._fingerprint)
# The production replay requests the dataset by name without a revision argument.
# Test that exact call in a fresh interpreter, with both network paths disabled.
subprocess.run([sys.executable, '-c', OFFLINE_CHECK, json.dumps(expected)],
               env=dict(os.environ, HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1'), check=True)
(root / 'dataset-cache.json').write_text(json.dumps(dict(revision=revision, **expected), indent=2)+'\n')
