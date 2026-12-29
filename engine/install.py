#!/usr/bin/env python3
# Copyright 2026 Hoid Inc
# SPDX-License-Identifier: Apache-2.0
"""Pinned Mistral 5 Nano installer. Commands: build SOURCE, verify, launch USERS, check USERS LOG."""
from pathlib import Path
import ast, hashlib, json, os, re, shutil, sys, tempfile


def read_source(name):
    """Remove only the separately recorded distribution notice; verify both forms."""
    row = next(row for row in json.loads((Path(__file__).parent / 'source-hashes.json').read_text()) if row['file'] == name)
    data = (Path(__file__).parent / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != row['sha256']:
        raise SystemExit('Distribution source digest mismatch: ' + name)
    notice = row['distribution_notice'].encode()
    if not data.startswith(notice):
        raise SystemExit('Distribution source notice mismatch: ' + name)
    original = data[len(notice):]
    if hashlib.sha256(original).hexdigest() != row['installed_sha256']:
        raise SystemExit('Installed source digest mismatch: ' + name)
    return original.decode()


def require(ok,why):
    if not ok: raise SystemExit(why)
    return ok


def sha(data): return hashlib.sha256(data).hexdigest()


def tree(base):
    h=hashlib.sha256()
    for path in sorted((base/'python/sglang').rglob('*.py')):
        if '__pycache__' not in path.parts and path.is_file():
            h.update(f'{path.relative_to(base)}\0{sha(path.read_bytes())}\n'.encode())
    return h.hexdigest()


def verify_r3(dest):
    require(tree(dest)==BAKED,'Source digest mismatch: '+str(dest))
    for file,data in PAYLOAD.items():
        require((dest/file).read_bytes()==data.encode(),'Modified '+file)
    print('Verified',dest,BAKED,flush=True)


def build(src,dest):
    require(src not in dest.parents and src!=dest,'Run outside the pristine source tree')
    require(tree(src)==BASE,'Expected pristine SGLang 18d1810b87b183902d357d70e200fa4756aca8c8')
    if dest.exists(): return verify_r3(dest)
    with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
        out=Path(stage)/'src'
        shutil.copytree(src,out,symlinks=True,ignore=shutil.ignore_patterns('.git','__pycache__','*.pyc'))
        for name,(before,after,hunks) in EDITS.items():
            path=out/name
            require(path.resolve()==path and sha(path.read_bytes())==before,'Unexpected original '+name)
            lines=path.read_text().splitlines(keepends=True)
            for start,end,text in reversed(hunks): lines[start:end]=[text]
            code=''.join(lines)
            require(sha(code.encode())==after,'Failed to install '+name)
            compile(code,name,'exec');path.write_text(code)
        for file,data in PAYLOAD.items():
            path=out/file
            require(not path.exists() and path.resolve()==path,'File collision: '+file)
            if file.endswith('.py'): compile(data,file,'exec')
            path.write_text(data)
        verify_r3(out)
        out.rename(dest)
    print('Installed',dest)


def verify_variant(dest,tag):
    digest,changes,env=PARTS[tag]
    require(tree(dest)==digest,'Source digest mismatch: '+str(dest))
    for file,data in PAYLOAD.items():
        if file not in changes:require((dest/file).read_bytes()==data.encode(),'Modified '+file)
    for file,(_,h) in changes.items():
        p=dest/file
        require(p.resolve()==p and sha(p.read_bytes())==h,'Modified '+file)
    print('Verified parts='+tag,dest,digest,flush=True)


def install(src,dest,tag):
    require(src not in dest.parents and src!=dest,'Run outside the pristine source tree')
    if dest.exists():
        require(tree(src)==BASE,'Expected pristine SGLang 18d1810b')
        return verify_variant(dest,tag)
    with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
        out=Path(stage)/'src'
        build(src,out)
        for file,(before,h) in PARTS[tag][1].items():
            p=out/file
            require(p.resolve()==p and (not p.exists() if before is None else sha(p.read_bytes())==before),'Unexpected file '+file)
            p.parent.mkdir(parents=True,exist_ok=True)
            text=BLOBS[h]
            if file.endswith('.py'):compile(text,file,'exec')
            p.write_bytes(text.encode())
        verify_variant(out,tag)
        out.rename(dest)
    print('Installed parts='+tag,dest)


def main():
    args=sys.argv[1:]
    if not args or args[0] in ['help','--help']:
        print(__doc__);print('Available --parts choices:',list(PARTS),'default:',DEFAULT);print('NEXTN steps by user count:',STEPS);return
    choices=[x for x in args if x.startswith('--parts=')]
    require(len(choices)<=1,'Use --parts= once')
    tag=DEFAULT
    if choices:
        args.remove(choices[0]);items=choices[0][8:].split(',')
        keys=[key for key in PARTS if sorted(key.split(','))==sorted(items)]
        require(len(keys)==1,'Unknown parts. See --help');tag=keys[0]
    require(args,'See --help');cmd,*args=args
    kit=sha(Path(__file__).read_bytes())[:16]
    def location(key):return Path.cwd()/('ax-m5-'+kit+'-'+key.replace(',','-'))
    builds=['none'] if tag=='none' else ['none',tag]
    if cmd=='build' and len(args)==1:
        for key in builds:install(Path(args[0]).resolve(),location(key),key)
        return
    if cmd=='verify' and not args:
        for key in builds:verify_variant(location(key),key)
        return
    dest=location(tag)
    require(cmd in ('launch','check') and len(args)==(1 if cmd=='launch' else 2),'See --help')
    steps=STEPS.get(args[0]);require(steps is not None,'Unsupported user group')
    require((dest/'engine.py').is_file(),'Run build first in this directory')
    requested=tag
    if steps<3 and 'ptx' not in tag.split(','):tag='none';dest=location(tag)
    marker='AX4 '+kit+' requested='+requested+' parts='+tag+' steps='+str(steps)+' grouped='+str((args[0] in ('32','64') or 'index' in tag.split(',')))+' tree='+PARTS[tag][0]
    if cmd=='launch':
        verify_variant(dest,tag)
        os.environ.pop('M5_MTP',None)
        os.environ.pop('AX_GDP',None)
        for _,_,env in PARTS.values():
            for key in env:os.environ.pop(key,None)
        os.environ.update(PARTS[tag][2])
        os.environ.pop('SGLANG_OPT_USE_FUSED_DRAFT_SAMPLE',None)
        if steps==3 and tag!='none':
            os.environ['SGLANG_OPT_USE_FUSED_DRAFT_SAMPLE']='1'
        print(marker,flush=True)
        os.chdir(dest)
        for key in ('SGLANG_TEKKEN_RENDER','SGLANG_TEKKEN_CACHE_MB','SGLANG_TEKKEN_SPANS','M5_DRAFT_TEK','M5_STATIC','M5_PREFIX','M5_DRAFT_PREFIX','M5_DRAFT_MAX_ASCII','CACHE_REPORT'):
            os.environ.pop(key,None)
        os.environ.update(SGLANG_SRC=str(dest),STEPS=str(steps),
                          M5_GROUP_VERIFY='1' if (args[0] in ('32','64') or 'index' in tag.split(',')) else '0')
        flags=['--hybrid-cache-checkpoints-level','3']
        if steps:
            os.environ.update(SGLANG_TEKKEN_CACHE_MB='2048',M5_DRAFT_TEK='/data/model/tekken.json',M5_STATIC='49152',M5_PREFIX='8192')
            flags+=['--speculative-use-block-verification']
        os.execvp('bash',['bash','serve2.sh',*flags])
    log=Path(args[1]).read_text(errors='replace')
    require(log.count(marker)==1,'Wrong or missing AX4 launch marker')
    if steps: require('M5 dual graph static/full draft capture ready' in log,'Missing dual capture')
    else: require('Capture draft' not in log and 'M5 static draft vocabulary:' not in log,'Unexpected draft')
    print(check(log,BASE,CANDIDATE[bool(steps)],steps))


def check(log,base,sha,steps):
    m='verify' if steps else 'decode'
    calls = ast.literal_eval(require(re.search('BAKE target captured '+sha+r' (\{[^\n]+?\})',log), 'No matching target capture').group(1))
    require(calls['capture']>0 and calls['layer_capture']>0 and calls['eager_fallback']==0,'Missing target captures')
    order=['BAKE before first target capture '+base+' '+sha,
           'Capture target prefill CUDA graph begin. backend=breakable',
           'Capture target prefill CUDA graph end.',
           f'Capture target {m} CUDA graph begin. backend=full, num_tokens_per_req={steps+1},',
           f'Capture target {m} CUDA graph end.',
           'BAKE target captured '+sha]
    if steps:
        order+=['BAKE draft capture unpatched '+sha]
        dual_marker='M5 dual graph static/full draft capture ready'
        dual=dual_marker in log
        for _ in range(2 if dual else 1):
            if steps>1: order+=['Capture draft decode CUDA graph begin.']
            order+=['Capture draft extend CUDA graph end.']
        if dual: order+=[dual_marker]
    order+=['BAKE ready '+sha+' draft= '+str(bool(steps)), 'ready to roll!']
    start=0
    for line in order:
        require(log.count(line)==order.count(line) and log.find(line,start)>=0, 'Missing, repeated, or out of order: '+line)
        start=log.find(line,start)+len(line)
    require('Traceback (most recent call last)' not in log and 'CUDA error:' not in log,'Server exception')
    return calls


BASE='7540078bc0cc705ca4152e30e6d7fe3604dc39dbe2fc843cced0634c78975475'
BAKED='c52fb9e84deae96d45ab5753605c0bb3da9742c21226a9e271c1a23b17261266'
CANDIDATE=['437086c64f8228e3c3ea31d46c4edf43eeffdacc0d87e2c9e79ab5bd96bb528c', 'e93ec608c71b8de59e898a481285d4932aff9d11fc79aea900cdaf8930572e9e']
STEPS={'1': 3, '2': 3, '4': 3, '8': 2, '16': 2, '32': 2, '64': 1}
EDITS={}
PAYLOAD={}

EDITS['python/sglang/srt/hf_transformers/mistral_utils.py'] = ('7de2265210b310f59c25a83be8091388b01773aa220df95e9d66481d2e8593a9', '149588151eef9a6adb08762ee126c930866ba2ad79f787b6c839372caa8cfff5', [
    (1102, 1102, (read_source('sources/patches/python/sglang/srt/hf_transformers/mistral_utils.py.hunk-1.txt'))),
    (1188, 1188, (r'''        budget_mb = int(os.getenv("SGLANG_TEKKEN_CACHE_MB", "0"))
        if budget_mb > 0:
            _enable_tekken_cache(_tek, budget_mb << 20)
''')),
])

EDITS['python/sglang/srt/layers/attention/sparse_mqa_backend.py'] = ('507e6721f986f0df0844d9bc3be11e50c9d5287f3d874f27f53e392fc8163e7f', '65cb06292789e194d7c8924f033fba7d1a9174465bffe289609cf65ae6f33856', [
    (23, 23, (r'''import os
''')),
    (76, 76, (r'''    scan_width: int = 1
''')),
    (99, 100, (r'''def _mqa_schedule(lens: torch.Tensor, num_sms: int, scan_width: int = 1):
''')),
    (104, 105, (r'''    return resolve_paged_mqa_logits_metadata_fn()(lens.view(-1, scan_width), INDEX_PAGE, num_sms)
''')),
    (152, 152, (r'''        self._lex_draft = model_runner.is_draft_worker
        self._group_verify = os.getenv("M5_GROUP_VERIFY") == "1"
''')),
    (218, 218, (read_source('sources/patches/python/sglang/srt/layers/attention/sparse_mqa_backend.py.hunk-1.txt'))),
    (219, 219, (r'''                scan_width=scan_width,
''')),
    (232, 233, (r'''                    _mqa_schedule(rows.context_lens[i : i + chunk], self.num_sms, scan_width)
''')),
    (615, 615, (r'''                    scan_width=decode.scan_width if decode else 1,
''')),
    (627, 627, (read_source('sources/patches/python/sglang/srt/layers/attention/sparse_mqa_backend.py.hunk-2.txt'))),
    (780, 780, (r'''    scan_width: int = 1,
''')),
    (787, 788, (r'''    lens = context_lens.view(-1, scan_width)
''')),
    (789, 790, (r'''        index_q.view(num_rows // scan_width, scan_width, *index_q.shape[1:]) if scan_width > 1 else index_q.unsqueeze(1),
''')),
    (793, 794, (r'''        block_table[::scan_width] if scan_width > 1 else block_table,
''')),
])

EDITS['python/sglang/srt/models/mistral_large_5.py'] = ('1978415ea8e8caeef6c4249fc8c4737fa68fe28ca80e2a834b51687b49c0b73e', '0ff6b70896b59cf0ff89a2feaf342c228a2614fe482d0323c2713b5a021d898f', [
    (432, 432, (read_source('sources/patches/python/sglang/srt/models/mistral_large_5.py.hunk-1.txt'))),
    (465, 466, (r'''        self.logits_processor = M5ProposalProcessor(text_config)
        self.m5_prefill_logits = LogitsProcessor(text_config)
''')),
    (489, 489, (r'''        # EXTEND and MIXED only; DRAFT_EXTEND_V2 is a decode spec step.
''')),
    (490, 491, (r'''            self.m5_prefill_logits if forward_batch.forward_mode.is_extend() else self.logits_processor,
''')),
    (508, 508, (r'''        self.logits_processor.init_proposals(target_lm_head)
''')),
])

EDITS['python/sglang/srt/speculative/eagle_worker_v2.py'] = ('9876eb12cda4fd10c5ee09041fd703892a8f43a3032bbffccbbe712759bd0ed7', '87da083edae4c15d66d89687b22240b90ef2ead5f4a6dd4bc16109acfff73357', [
    (377, 377, (read_source('sources/patches/python/sglang/srt/speculative/eagle_worker_v2.py.hunk-1.txt'))),
    (379, 379, (read_source('sources/patches/python/sglang/srt/speculative/eagle_worker_v2.py.hunk-2.txt'))),
    (1864, 1864, (r'''        self._draft_worker._m5_route(batch)
''')),
])

EDITS['python/sglang/srt/managers/scheduler.py'] = ('41e459b134de4645e0edf4d75cfab345d0c3d77f3af098dec9c0e2d780d36cf6', '64d552791d8ae767b542534dffed2b59265274a784a09347796eb5c435adbf98', [
    (1407, 1407, (r'''        from sglang.srt.managers._ax_bake import FirstCapture
        _ax = FirstCapture(self)
''')),
    (1408, 1408, (r'''        _ax.captured(self.draft_worker is not None)
''')),
    (1420, 1420, (r'''        _ax.ready(self.draft_worker is not None)
        from sglang.srt.managers._prewarm import prewarm_gdp
        prewarm_gdp()
        from sglang.srt.managers._jitwarm import prewarm_other
        prewarm_other(_ax)
''')),
])

PAYLOAD['engine.py'] = (read_source('sources/base/engine.py'))

PAYLOAD['serve2.sh'] = (read_source('sources/base/serve2.sh'))

PAYLOAD['python/sglang/srt/managers/_ax_phs.py'] = (read_source('sources/base/python/sglang/srt/managers/_ax_phs.py'))

PAYLOAD['python/sglang/srt/managers/_ax_phsgap.py'] = (read_source('sources/base/python/sglang/srt/managers/_ax_phsgap.py'))

PAYLOAD['python/sglang/srt/managers/_ax_bake.py'] = (read_source('sources/base/python/sglang/srt/managers/_ax_bake.py'))

PAYLOAD['python/sglang/srt/managers/_prewarm.py'] = (read_source('sources/base/python/sglang/srt/managers/_prewarm.py'))

PAYLOAD['python/sglang/srt/managers/_jitwarm.py'] = (read_source('sources/base/python/sglang/srt/managers/_jitwarm.py'))

DEFAULT='gdp,moe,index,moe8,moe16,hybrid,ptx'
PARTS={'none': ('c52fb9e84deae96d45ab5753605c0bb3da9742c21226a9e271c1a23b17261266', {}, {}), 'gdp,moe,index,moe8,moe16,hybrid': ('2b659254a42890123554677be0a6a1b79e096febd6fb7f8a736dc0fbcb28310c', {'python/sglang/srt/layers/attention/linear/mega_gdp.py': (None, 'e21e08a35dc3134e64f5d9d85092a5f5d3a383a5b1d369c8b68cf16da624a8d2'), 'python/sglang/srt/models/_ax_moe/__init__.py': (None, 'c567a41a670c44b3dcb2e8f09b468a41cf7b7f3ce7ec5db34bc94e2fe95a3dba'), 'python/sglang/srt/models/_ax_moe/build.py': (None, 'a2eab3ac07beca41030c33f450af2542ed4f4758f22b841a4d65f41df2a5523b'), 'python/sglang/srt/models/_ax_moe/dispatch.py': (None, '4a9e690a2d650a127ac2d70041148c550b9a6de3270931dfbb91d4f85cfbaa50'), 'python/sglang/srt/models/_ax_moe/fi_group.cuh': (None, '0256a90e73352274e76cffa95445d8f21895e4c976d69f4147f10cd1c35bbe7c'), 'python/sglang/srt/models/_ax_moe/final.cu': (None, 'e3d0be13dc2ee7be34d6ab8b2d6abeb6a53b67658547f148aaebd6824f2ea554'), 'python/sglang/srt/models/_ax_moe/final.cuh': (None, '1b9f5b4ae311eda5b91ae331fefcda02fb06f6c3f309a579b16ec1b24c81cae3'), 'python/sglang/srt/models/_ax_moe/final.py': (None, '5f0ba2daef8c75f962c68f2e9b50cdd6dbf064b2aab36ec7b1b5041dd7349683'), 'python/sglang/srt/models/_ax_moe/fiopt.py': (None, '96fe6de3365029b873eaec94b5ab39bd7fba61c2cdc93e1220cb70f392fb5b1e'), 'python/sglang/srt/models/_ax_moe/router_grouped.cu': (None, 'e0554bf523ed03b7be490ee5c2f2e5ff573853717bb1df43989d4dc4b80eab23'), 'python/sglang/srt/models/_ax_moe/router_grouped.cuh': (None, '82ddf096e21b8a7206f956fd9135af91313d09b13d845d54753968d9a725f360'), 'python/sglang/srt/models/_ax_moe/router_grouped.py': (None, '3670f0ef1280ec9e7728a706fa5fd456b910b26a7bdb0c10fe06f3ae41d2e0ca'), 'python/sglang/srt/models/_ax_moe/sharedmx.py': (None, '0725cac1476ac78a752d5ca4215731000715d79e6e8eae9a9d3a61e88362cab2'), 'python/sglang/srt/models/nemotron_shortcut.py': ('61b29cf859415b208b0f5027b8b1c4473813c25bf5d70cee7021322cb57125a0', 'bd7538e19caded769f9b3599742b159a4bc92f26d73f40afc589bfd84129ba68'), 'python/sglang/srt/layers/attention/sparse_mqa_backend.py': ('65cb06292789e194d7c8924f033fba7d1a9174465bffe289609cf65ae6f33856', '6f921460837afee6036c23ba11e407c87ab7d37cd4ad3a3e8d6b612544166873')}, {'AX_GDP': '1'}), 'gdp,moe,index,moe8,moe16,hybrid,ptx': ('8174843f46fe16030b5e1c3838937c03e3c55db7b8c818368092f7b8accad3f9', {'python/sglang/srt/layers/attention/linear/mega_gdp.py': (None, 'f07a7f2d93868c924fec190dc3e56d8f2e99a48aa4327d1f3b360866fff2183e'), 'python/sglang/srt/models/_ax_moe/__init__.py': (None, 'c567a41a670c44b3dcb2e8f09b468a41cf7b7f3ce7ec5db34bc94e2fe95a3dba'), 'python/sglang/srt/models/_ax_moe/build.py': (None, 'a2eab3ac07beca41030c33f450af2542ed4f4758f22b841a4d65f41df2a5523b'), 'python/sglang/srt/models/_ax_moe/dispatch.py': (None, '4a9e690a2d650a127ac2d70041148c550b9a6de3270931dfbb91d4f85cfbaa50'), 'python/sglang/srt/models/_ax_moe/fi_group.cuh': (None, '0256a90e73352274e76cffa95445d8f21895e4c976d69f4147f10cd1c35bbe7c'), 'python/sglang/srt/models/_ax_moe/final.cu': (None, 'e3d0be13dc2ee7be34d6ab8b2d6abeb6a53b67658547f148aaebd6824f2ea554'), 'python/sglang/srt/models/_ax_moe/final.cuh': (None, '1b9f5b4ae311eda5b91ae331fefcda02fb06f6c3f309a579b16ec1b24c81cae3'), 'python/sglang/srt/models/_ax_moe/final.py': (None, '5f0ba2daef8c75f962c68f2e9b50cdd6dbf064b2aab36ec7b1b5041dd7349683'), 'python/sglang/srt/models/_ax_moe/fiopt.py': (None, '96fe6de3365029b873eaec94b5ab39bd7fba61c2cdc93e1220cb70f392fb5b1e'), 'python/sglang/srt/models/_ax_moe/router_grouped.cu': (None, 'e0554bf523ed03b7be490ee5c2f2e5ff573853717bb1df43989d4dc4b80eab23'), 'python/sglang/srt/models/_ax_moe/router_grouped.cuh': (None, '82ddf096e21b8a7206f956fd9135af91313d09b13d845d54753968d9a725f360'), 'python/sglang/srt/models/_ax_moe/router_grouped.py': (None, '3670f0ef1280ec9e7728a706fa5fd456b910b26a7bdb0c10fe06f3ae41d2e0ca'), 'python/sglang/srt/models/_ax_moe/sharedmx.py': (None, '0725cac1476ac78a752d5ca4215731000715d79e6e8eae9a9d3a61e88362cab2'), 'python/sglang/srt/models/nemotron_shortcut.py': ('61b29cf859415b208b0f5027b8b1c4473813c25bf5d70cee7021322cb57125a0', '1c59394108e18a60f90e8e1ef45243cd29ed8e05d864ec39e57540ca66f6996a'), 'python/sglang/srt/layers/attention/sparse_mqa_backend.py': ('65cb06292789e194d7c8924f033fba7d1a9174465bffe289609cf65ae6f33856', '6f921460837afee6036c23ba11e407c87ab7d37cd4ad3a3e8d6b612544166873'), 'python/sglang/srt/models/_ptx_ultra/__init__.py': (None, 'd148eb0cd42bc8e5a0dd923044639b788a59caf9fc99f2fd0ae4984650a101db'), 'python/sglang/srt/models/_ptx_ultra/runtime.py': (None, '69bba24fe4f3f9a767b5b0b383c11d97406bac074a4b1d5dfa21979901aec090'), 'python/sglang/srt/models/_ptx_ultra/ptx_mxfp8_mlp_v4.cu': (None, '413c968506e1c671d6f9fb6a9315636797a1a03557841667834ad2cb2ceb9224'), 'python/sglang/srt/models/_ptx_ultra/ptx_wide_quant.cu': (None, '2b900d43f07a08de6a66978f37a2e413222d7f7fe9db5b29fc5ba1809f214b3d'), 'python/sglang/srt/models/_ptx_ultra/ptx_router_64.cu': (None, 'df056f49d886cea5ef9bc97c90bc0645e902e3d75d61983369c5ddb2a369b6f5'), 'python/sglang/srt/models/_ptx_ultra/ptx_final_64.cu': (None, 'f74b4a52d8dcf3740efa5853c10ac70833bd63baa0e02ec048addc7edd4221ff'), 'python/sglang/srt/models/_ptx_ultra/b1_prescan_ptx.cu': (None, 'ec93fa291062f17ecd2766516f1103c8d94e3c61f9087323793b54667c567a77'), 'python/sglang/srt/models/_ptx_ultra/b3_sparse_mqa_ptx.cu': (None, '57f54c11241470ec30dc7429b2793ed603909ba2bddbdf056caba6b3dceac33a')}, {'AX_GDP': '1', 'AX_PTX': '1'})}
BLOBS={
'0256a90e73352274e76cffa95445d8f21895e4c976d69f4147f10cd1c35bbe7c': read_source('sources/variants/python/sglang/srt/models/_ax_moe/fi_group.cuh'),
'0725cac1476ac78a752d5ca4215731000715d79e6e8eae9a9d3a61e88362cab2': read_source('sources/variants/python/sglang/srt/models/_ax_moe/sharedmx.py'),
'1b9f5b4ae311eda5b91ae331fefcda02fb06f6c3f309a579b16ec1b24c81cae3': read_source('sources/variants/python/sglang/srt/models/_ax_moe/final.cuh'),
'1c59394108e18a60f90e8e1ef45243cd29ed8e05d864ec39e57540ca66f6996a': read_source('sources/variants/python/sglang/srt/models/nemotron_shortcut.py'),
'2b900d43f07a08de6a66978f37a2e413222d7f7fe9db5b29fc5ba1809f214b3d': read_source('sources/variants/python/sglang/srt/models/_ptx_ultra/ptx_wide_quant.cu'),
'3670f0ef1280ec9e7728a706fa5fd456b910b26a7bdb0c10fe06f3ae41d2e0ca': read_source('sources/variants/python/sglang/srt/models/_ax_moe/router_grouped.py'),
'413c968506e1c671d6f9fb6a9315636797a1a03557841667834ad2cb2ceb9224': read_source('sources/variants/python/sglang/srt/models/_ptx_ultra/ptx_mxfp8_mlp_v4.cu'),
'4a9e690a2d650a127ac2d70041148c550b9a6de3270931dfbb91d4f85cfbaa50': read_source('sources/variants/python/sglang/srt/models/_ax_moe/dispatch.py'),
'57f54c11241470ec30dc7429b2793ed603909ba2bddbdf056caba6b3dceac33a': read_source('sources/variants/python/sglang/srt/models/_ptx_ultra/b3_sparse_mqa_ptx.cu'),
'5f0ba2daef8c75f962c68f2e9b50cdd6dbf064b2aab36ec7b1b5041dd7349683': read_source('sources/variants/python/sglang/srt/models/_ax_moe/final.py'),
'69bba24fe4f3f9a767b5b0b383c11d97406bac074a4b1d5dfa21979901aec090': read_source('sources/variants/python/sglang/srt/models/_ptx_ultra/runtime.py'),
'6f921460837afee6036c23ba11e407c87ab7d37cd4ad3a3e8d6b612544166873': read_source('sources/variants/python/sglang/srt/layers/attention/sparse_mqa_backend.py'),
'82ddf096e21b8a7206f956fd9135af91313d09b13d845d54753968d9a725f360': read_source('sources/variants/python/sglang/srt/models/_ax_moe/router_grouped.cuh'),
'96fe6de3365029b873eaec94b5ab39bd7fba61c2cdc93e1220cb70f392fb5b1e': read_source('sources/variants/python/sglang/srt/models/_ax_moe/fiopt.py'),
'a2eab3ac07beca41030c33f450af2542ed4f4758f22b841a4d65f41df2a5523b': "import ctypes, subprocess, tempfile\nfrom pathlib import Path\nfrom functools import cache\n\n@cache\ndef load():\n    d=Path(__file__).resolve().parent\n    with tempfile.TemporaryDirectory() as path:\n        out=Path(path)/'kernels.so'\n        subprocess.run(['nvcc','-std=c++17','-O3','-gencode','arch=compute_103a,code=sm_103a',\n                        '-Xcompiler=-fPIC','--shared','-o',str(out),str(d/'router_grouped.cu'),str(d/'final.cu')],check=True)\n        return ctypes.CDLL(str(out))\n",
'bd7538e19caded769f9b3599742b159a4bc92f26d73f40afc589bfd84129ba68': read_source('sources/variants/python/sglang/srt/models/nemotron_shortcut-variant-2.py'),
'c567a41a670c44b3dcb2e8f09b468a41cf7b7f3ce7ec5db34bc94e2fe95a3dba': '"""SM103 TP1 low-row Mistral 5 MoE."""\n',
'd148eb0cd42bc8e5a0dd923044639b788a59caf9fc99f2fd0ae4984650a101db': '"""SM103a PTX Ultrakernel package for Mistral 5 Nano TP1."""\n',
'df056f49d886cea5ef9bc97c90bc0645e902e3d75d61983369c5ddb2a369b6f5': read_source('sources/variants/python/sglang/srt/models/_ptx_ultra/ptx_router_64.cu'),
'e0554bf523ed03b7be490ee5c2f2e5ff573853717bb1df43989d4dc4b80eab23': read_source('sources/variants/python/sglang/srt/models/_ax_moe/router_grouped.cu'),
'e21e08a35dc3134e64f5d9d85092a5f5d3a383a5b1d369c8b68cf16da624a8d2': read_source('sources/variants/python/sglang/srt/layers/attention/linear/mega_gdp.py'),
'e3d0be13dc2ee7be34d6ab8b2d6abeb6a53b67658547f148aaebd6824f2ea554': read_source('sources/variants/python/sglang/srt/models/_ax_moe/final.cu'),
'ec93fa291062f17ecd2766516f1103c8d94e3c61f9087323793b54667c567a77': read_source('sources/variants/python/sglang/srt/models/_ptx_ultra/b1_prescan_ptx.cu'),
'f07a7f2d93868c924fec190dc3e56d8f2e99a48aa4327d1f3b360866fff2183e': read_source('sources/variants/python/sglang/srt/layers/attention/linear/mega_gdp-variant-2.py'),
'f74b4a52d8dcf3740efa5853c10ac70833bd63baa0e02ec048addc7edd4221ff': read_source('sources/variants/python/sglang/srt/models/_ptx_ultra/ptx_final_64.cu'),
}

if __name__ == '__main__':
    main()
