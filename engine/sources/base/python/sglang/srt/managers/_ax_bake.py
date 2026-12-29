# Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
# Copyright 2026 Hoid Inc
# SPDX-License-Identifier: Apache-2.0
BASE='7540078bc0cc705ca4152e30e6d7fe3604dc39dbe2fc843cced0634c78975475'
CANDIDATE=['437086c64f8228e3c3ea31d46c4edf43eeffdacc0d87e2c9e79ab5bd96bb528c', 'e93ec608c71b8de59e898a481285d4932aff9d11fc79aea900cdaf8930572e9e']
PLUGIN='1c9b2d8b7e112fee7d9ae5283291793476290adf859a395caced595f33253a60'

import sys, hashlib
from pathlib import Path
from types import SimpleNamespace
from sglang_forward_hot_reload import forward_hot_reload as hot
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import _resolve_transformer_layer_model


def check(ok, why):
    if not ok: raise RuntimeError('Baked forward: ' + why)


class FirstCapture:
    def __init__(self, scheduler):
        check(hashlib.sha256(Path(hot.__file__).read_bytes()).hexdigest()==PLUGIN, 'wrong hot plugin')
        self.draft = scheduler.draft_worker is not None
        self.sha = CANDIDATE[self.draft]
        self.runner = runner = scheduler.tp_worker.model_runner
        check(not runner.is_draft_worker, 'expected target')
        check(getattr(runner,'decode_cuda_graph_runner',None) is None, 'target already captured')
        owner = _resolve_transformer_layer_model(runner.model)
        check(owner is not runner.model, 'prefill owner must be separate')
        self.slot = SimpleNamespace(original=runner.model.forward, layer_owner=owner,
                                    original_layer_forward=owner.forward, layout=hot.parameter_layout(runner.model),
                                    calls=dict(capture=0, eager=0, eager_fallback=0, layer_capture=0, layer_eager=0))
        print('BAKE before first target capture', BASE, self.sha, flush=True)
        self.bind()

    def bind(self):
        slot = self.slot
        path = str(Path(__file__).with_name('_ax_phsgap.py' if self.draft else '_ax_phs.py'))
        # Same source hash check, module naming, factories, argument signatures and counters as SGLang.
        outer = hot.load_make_forward(path, self.sha)(slot.original)
        self.module = sys.modules[hot._module_name(self.sha)]
        inner = self.module.make_layer_forward(slot.original_layer_forward)
        check(callable(outer) and callable(inner), 'invalid factory result')
        hot._check_layout(self.runner, slot)
        self.runner.model.forward = hot._counted(outer, slot, False)
        slot.layer_owner.forward = hot._counted_layer(inner, slot)

    def captured(self, has_draft):
        slot = self.slot
        check(self.runner.prefill_cuda_graph_runner.layer_model is slot.layer_owner, 'wrong prefill owner')
        check(self.runner.decode_cuda_graph_runner is not None, 'decode graphs missing')
        check(slot.calls['capture'] and slot.calls['layer_capture'] and not slot.calls['eager_fallback'],
              'expected both target graphs: ' + repr(slot.calls))
        hot._check_layout(self.runner, slot)
        print('BAKE target captured', self.sha, slot.calls, flush=True)
        if has_draft:
            # A post-start swap cannot have changed draft captures. Undo all global patches
            # during their capture, preserving the existing target graph objects.
            self.module.teardown()
            self.runner.model.forward = slot.original
            slot.layer_owner.forward = slot.original_layer_forward
            sys.modules.pop(hot._module_name(self.sha))
            print('BAKE draft capture unpatched', self.sha, flush=True)

    def ready(self, has_draft):
        if has_draft:
            # Recreate the same eager bindings once draft capture has completed.
            self.bind()
        print('BAKE ready', self.sha, 'draft=', has_draft, flush=True)
