# Modified by Hoid Inc, 2026. Distribution notice; removed during installation.
# Copyright 2026 Hoid Inc
# SPDX-License-Identifier: Apache-2.0
import asyncio, json, os, sys, time
from pathlib import Path
from contextlib import asynccontextmanager

sock = Path.home()/'.sgl-control'/'reload.sock'

async def serve(reader, writer):
    from sglang.srt.managers.io_struct import RpcReqInput
    from sglang.srt.entrypoints import http_server
    from sglang_forward_hot_reload import hot_reload_forward, restore_forward, set_recapture_shapes
    loop=asyncio.get_running_loop()
    class Bridge:
        def collective_rpc(self, method, **kwargs):
            tm=http_server._global_state.tokenizer_manager
            async def invoke():
                return await tm.collective_rpc(RpcReqInput(method=method,parameters=kwargs))
            r=asyncio.run_coroutine_threadsafe(invoke(),loop).result()
            if not r.success: raise RuntimeError(r.message)
    try:
        arg=json.loads(await reader.readline()); t=time.monotonic()
        if arg=='restore': out=await asyncio.to_thread(restore_forward,Bridge())
        elif arg.startswith("shapes:"):out=await asyncio.to_thread(set_recapture_shapes,Bridge(),**json.loads(arg[7:]))
        else: out=await asyncio.to_thread(hot_reload_forward,Bridge(),arg,prefill_graphs=os.getenv('PREFILL','breakable')!='disabled')
        res={'elapsed':time.monotonic()-t,'result':out}
    except Exception as e: res={'error':repr(e)}
    writer.write((json.dumps(res)+'\n').encode());await writer.drain();writer.close()

async def control(arg):
    r,w=await asyncio.open_unix_connection(str(sock));w.write((json.dumps(arg if arg=='restore' or arg.startswith('shapes:') else os.path.realpath(arg))+'\n').encode());await w.drain();v=json.loads(await r.readline());print(json.dumps(v));w.close();return int('error' in v)

if __name__=='__main__':
    if sys.argv[1]=='control':sys.exit(asyncio.run(control(sys.argv[2])))
    from sglang.launch_server import load_plugins, prepare_server_args, run_server, kill_process_tree
    load_plugins();args=prepare_server_args(sys.argv[1:]);args.resolve_once()
    from sglang.srt.entrypoints import http_server
    original=http_server.app.router.lifespan_context
    @asynccontextmanager
    async def lifespan(app):
        async with original(app) as state:
            sock.parent.mkdir(mode=0o700,exist_ok=True);os.chmod(sock.parent,0o700);sock.unlink(missing_ok=True)
            async with await asyncio.start_unix_server(serve,str(sock)):
                yield state
    http_server.app.router.lifespan_context=lifespan
    try: http_server.launch_server(args)
    finally:kill_process_tree(os.getpid(),include_parent=False)
