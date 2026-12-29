#!/usr/bin/env python3
"""One local streaming request; no external dataset. Not the AgentX replay."""
import argparse
import json
import time
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', default='http://127.0.0.1:30000')
    p.add_argument('--tokens', type=int, default=128)
    p.add_argument('--prompt', default='Explain how a compiler optimizes a matrix multiplication, with a short example.')
    args = p.parse_args()
    if args.tokens < 2:
        p.error('--tokens must be at least 2')
    data = json.dumps({'text': args.prompt, 'sampling_params': {'temperature': 0, 'max_new_tokens': args.tokens}, 'stream': True}).encode()
    request = urllib.request.Request(args.url.rstrip('/') + '/generate', data=data, headers={'Content-Type': 'application/json'})
    start = time.perf_counter()
    first = last = None
    count = 0
    cached = None
    with urllib.request.urlopen(request, timeout=60) as response:
        for raw in response:
            if not raw.startswith(b'data: '):
                continue
            payload = raw[6:].strip()
            if payload == b'[DONE]':
                break
            event = json.loads(payload)
            if event.get('error'):
                raise RuntimeError(event['error'])
            meta = event.get('meta_info', {})
            n = meta.get('completion_tokens', 0)
            if n > count:
                now = time.perf_counter()
                if first is None:
                    first = now
                last = now
                count = n
            cached = meta.get('cached_tokens', cached)
    if not count or first is None:
        raise SystemExit('No completion tokens received')
    print(json.dumps({'output_tokens': count, 'cached_prompt_tokens': cached,
        'ttft_s': first - start, 'elapsed_s': time.perf_counter() - start,
        'decode_tok_s': (count-1)/(last-first) if last > first else None}, indent=2))


if __name__ == '__main__':
    main()
