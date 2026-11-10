#!/usr/bin/env python3
"""Bounded asynchronous EA replay; credentials never enter artifacts."""
import argparse
import asyncio
import base64
import copy
import datetime
import json
import os
from pathlib import Path
import signal
import time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import aiohttp

PROCESS_START = time.monotonic()


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def fixture_key(call):
    args = call.get('arguments', {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            pass
    return (call.get('name'), json.dumps(args, sort_keys=True, ensure_ascii=False))


def load_source(case):
    rows = [json.loads(line) for line in open(case['stream_path']) if line.strip()]
    frames = [r['frame'] for r in rows if 'frame' in r]
    init = next(f for f in frames if f.get('type') == 'session.init')
    wanted = {x['input_id'] for x in case['inputs']}
    inputs = [f for f in frames if f.get('type') == 'input.append' and f.get('input', {}).get('input_id') in wanted]
    by_id = {f['input']['input_id']: f for f in inputs}
    inputs = [by_id[x['input_id']] for x in case['inputs']]
    calls = {f.get('tool_call_id'): f.get('call', {}) for f in frames if f.get('type') == 'response.tool_call.done'}
    fixtures = {}
    for f in frames:
        if f.get('type') == 'input.tool_result' and f.get('tool_call_id') in calls:
            fixtures.setdefault(fixture_key(calls[f['tool_call_id']]), []).append(f)
    return init, inputs, fixtures


class ArtifactLog:
    def __init__(self, directory, source_dir, key):
        self.directory, self.source_dir, self.key = directory, Path(source_dir), key
        (directory / 'blob').mkdir(parents=True, exist_ok=True)
        self.fp = (directory / 'client-events.jsonl').open('w')
        self.counter = 0

    def source_ref(self, value):
        source = self.source_dir / value[1:]
        target = self.directory / 'blob' / ('source-' + source.name)
        if not target.exists():
            target.symlink_to(source)
        return '@blob/' + target.name

    def externalize(self, obj, field=''):
        if isinstance(obj, dict):
            return {k: self.externalize(v, k) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.externalize(v, field) for v in obj]
        if isinstance(obj, str):
            if obj.startswith('@blob/'):
                return self.source_ref(obj)
            if len(obj) > 256 and field in ('audio', 'audio_base64', 'data', 'video_frames', 'image_base64', 'audio_data'):
                raw = obj.split(',', 1)[-1] if obj.startswith('data:') else obj
                try:
                    data = base64.b64decode(raw, validate=True)
                except (ValueError, TypeError):
                    return obj
                self.counter += 1
                ext = '.wav' if data[:4] == b'RIFF' else '.jpg' if data[:3] == b'\xff\xd8\xff' else '.png' if data[:4] == b'\x89PNG' else '.bin'
                name = f'received-{self.counter:07d}{ext}'
                (self.directory / 'blob' / name).write_bytes(data)
                return '@blob/' + name
        return obj

    def write(self, kind, frame, **extra):
        event = dict(kind=kind, t_ms=(time.monotonic()-PROCESS_START)*1000,
                     wall_ms=time.time()*1000, frame=self.externalize(frame), **extra)
        text = json.dumps(event, ensure_ascii=False)
        if self.key:
            text = text.replace(self.key, '[REDACTED]')
        self.fp.write(text + '\n')
        self.fp.flush()


def expand(obj, source_dir):
    if isinstance(obj, dict):
        return {k: expand(v, source_dir) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand(v, source_dir) for v in obj]
    if isinstance(obj, str) and obj.startswith('@blob/'):
        return base64.b64encode((Path(source_dir) / obj[1:]).read_bytes()).decode('ascii')
    return obj


async def replay(case, selection, args, http, key):
    directory = Path(args.out_dir) / case['case_id']
    directory.mkdir(parents=True, exist_ok=False)
    log = ArtifactLog(directory, case['session_dir'], key)
    started = time.monotonic()
    service = Path(selection['service_run'])
    result = dict(case_id=case['case_id'], case_dir=str(directory.resolve()),
                  session_id=None, source_session_id=case['session_id'],
                  started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  input_audio_sample_rate=16000, output_audio_sample_rate=24000,
                  gateway_session_dir=None, gateway_trace_dir=str(service/'gateway/traces'),
                  worker_trace_dir=str(service/'worker-traces'), model_trace_dir=str(service/'model-traces'),
                  completed=False, normal_close=False, client_trace_complete=False,
                  expected_inputs=len(case['inputs']), sent_inputs=0, committed_units=0,
                  errors=[], send_lateness_ms=[], fixture_hits=0, fixture_unavailable=0,
                  local_show_card=0,
                  tool_fixture_policy='offline historical name+arguments; no external execution')
    ws = None
    receiver = None
    queue_done, created, closed, committed = (asyncio.Event() for _ in range(4))
    commit_indices = set()
    receiver_done = asyncio.Event()
    send_lock = asyncio.Lock()
    init, inputs, fixtures = None, [], {}

    def error(message):
        message = str(message).replace(key, '[REDACTED]') if key else str(message)
        result['errors'].append(message)
        log.write('error', {'message': message})

    async def send(frame, **metadata):
        wire = await asyncio.to_thread(expand, frame, case['session_dir'])
        async with send_lock:
            if ws.closed:
                raise RuntimeError('websocket closed before send')
            await ws.send_json(wire)
            log.write('send', frame, **metadata)

    async def wait_event(event, timeout):
        waiter = asyncio.create_task(event.wait())
        ended = asyncio.create_task(receiver_done.wait())
        try:
            done, _ = await asyncio.wait([waiter, ended], timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if event.is_set():
                return
            if ended in done:
                raise RuntimeError('receiver ended before expected protocol event')
            raise TimeoutError('protocol event timed out')
        finally:
            waiter.cancel()
            ended.cancel()
            await asyncio.gather(waiter, ended, return_exceptions=True)

    async def receive():
        try:
            async for message in ws:
                if message.type == aiohttp.WSMsgType.TEXT:
                    frame = json.loads(message.data)
                    log.write('receive', frame)
                    kind = frame.get('type')
                    if kind == 'session.queue_done':
                        queue_done.set()
                    elif kind == 'session.created':
                        result['session_id'] = frame.get('session_id')
                        result['gateway_session_dir'] = str(service/'gateway/sessions'/str(frame.get('session_id')))
                        created.set()
                    elif kind == 'response.unit.committed':
                        commit_indices.add(frame.get('unit_index'))
                        result['committed_units'] = len(commit_indices)
                        if all(i in commit_indices for i in range(len(inputs))):
                            committed.set()
                    elif kind == 'response.tool_call.done':
                        call = frame.get('call', {})
                        matches = fixtures.get(fixture_key(call), [])
                        if call.get('name') == 'show_card':
                            response = {'type': 'input.tool_result', 'content': '卡片已展示给用户。'}
                            result['local_show_card'] += 1
                            policy = 'local_show_card'
                        elif matches:
                            response = copy.deepcopy(matches[0])
                            result['fixture_hits'] += 1
                            policy = 'historical_exact_match'
                        else:
                            # A missing fixture is explicit even for a newly generated card.
                            response = {'type': 'input.tool_result', 'content': 'fixture unavailable: offline replay does not execute external tools.'}
                            result['fixture_unavailable'] += 1
                            policy = 'fixture_unavailable'
                        response['tool_call_id'] = frame.get('tool_call_id', frame.get('call_id'))
                        await send(response, fixture_policy=policy, tool_name=call.get('name'))
                    elif kind == 'session.closed':
                        result['normal_close'] = True
                        closed.set()
                        break
                    elif kind == 'error' or (isinstance(kind, str) and kind.endswith('.error')):
                        error('server protocol error: ' + json.dumps(frame, ensure_ascii=False))
                elif message.type == aiohttp.WSMsgType.ERROR:
                    raise RuntimeError('websocket receive error')
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            error(f'{type(exc).__name__}: {exc}')
        finally:
            receiver_done.set()

    try:
        init, inputs, fixtures = await asyncio.to_thread(load_source, case)
        mode = init.get('payload', {}).get('input_mode')
        if mode not in ('audio', 'omni'):
            mode = 'omni' if any(f.get('input', {}).get('video_frames') for f in inputs) else 'audio'
        parts = urlsplit(selection['ea_url'])
        query = dict(parse_qsl(parts.query))
        query.update(model='minicpm-o5', mode=mode)
        url = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))
        ws = await http.ws_connect(url, headers={'Authorization': 'Bearer ' + key},
                                   max_msg_size=128*1024*1024, heartbeat=30, timeout=30)
        receiver = asyncio.create_task(receive())
        await wait_event(queue_done, args.handshake_timeout)
        await send(init)
        await wait_event(created, args.handshake_timeout)
        cadence_start = time.monotonic()
        for index, frame in enumerate(inputs):
            # Resolve each blob ahead of its deadline, keeping file I/O off the loop.
            wire = await asyncio.to_thread(expand, frame, case['session_dir'])
            deadline = cadence_start + index
            await asyncio.sleep(max(0, deadline - time.monotonic()))
            if receiver_done.is_set():
                raise RuntimeError('receiver ended during input cadence')
            async with send_lock:
                lateness = max(0, (time.monotonic()-deadline)*1000)
                await ws.send_json(wire)
                log.write('send', frame, input_index=index, scheduled_t_ms=(deadline-PROCESS_START)*1000,
                          send_lateness_ms=lateness)
                result['sent_inputs'] += 1
                result['send_lateness_ms'].append(lateness)
        if not inputs:
            committed.set()
        try:
            await wait_event(committed, args.drain_timeout)
        except (TimeoutError, RuntimeError) as exc:
            error('incomplete commit drain: ' + str(exc))
        if not ws.closed and not closed.is_set():
            await send({'type': 'session.close', 'reason': 'client_closed'})
            await wait_event(closed, args.close_timeout)
        result['completed'] = (result['sent_inputs'] == len(inputs) and committed.is_set() and result['normal_close'] and not result['errors'])
        result['client_trace_complete'] = result['normal_close']
    except asyncio.CancelledError:
        error('cancelled')
        raise
    except Exception as exc:
        error(f'{type(exc).__name__}: {exc}')
    finally:
        if ws is not None:
            await ws.close()
        if receiver is not None:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)
        result['elapsed_s'] = time.monotonic() - started
        result['committed_unit_indices'] = sorted(x for x in commit_indices if isinstance(x, int))
        log.write('close', {'ws_close_code': ws.close_code if ws is not None else None,
                            'normal_close': result['normal_close']})
        log.fp.close()
        atomic_json(directory/'session.json', result)
    return result


async def main(args):
    selection = json.loads(Path(args.selection).read_text())
    case_ids = selection[args.phase + '_case_ids']
    manifest = {x['case_id']: x for x in (json.loads(l) for l in open(selection['manifest']) if l.strip())}
    missing = [x for x in case_ids if x not in manifest]
    if missing:
        raise ValueError('missing manifest cases: ' + ', '.join(missing))
    key = Path(args.api_key_file).read_text().strip()
    if key.startswith('Bearer '):
        key = key[7:]
    if not key:
        raise ValueError('empty credential file')
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    semaphore = asyncio.Semaphore(args.concurrency)
    tasks = []
    loop = asyncio.get_running_loop()
    def cancel_all():
        for task in tasks:
            task.cancel()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, cancel_all)
    timeout = aiohttp.ClientTimeout(total=None, connect=30, sock_connect=30)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=args.concurrency+2)) as http:
        async def one(case_id):
            async with semaphore:
                result = await replay(manifest[case_id], selection, args, http, key)
                results.append(result)
                atomic_json(out/'progress.json', dict(phase=args.phase, concurrency=args.concurrency,
                            expected_cases=len(case_ids), finished_cases=len(results),
                            completed_cases=sum(r['completed'] for r in results), results=results))
                print(json.dumps({k: result[k] for k in ('case_id', 'completed', 'sent_inputs', 'committed_units', 'elapsed_s')}, ensure_ascii=False), flush=True)
        tasks.extend(asyncio.create_task(one(case_id)) for case_id in case_ids)
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                print(type(outcome).__name__, flush=True)
    return 0 if len(results) == len(case_ids) and all(r['completed'] for r in results) else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', required=True)
    parser.add_argument('--phase', choices=['pilot', 'full'], required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--api-key-file', required=True)
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--handshake-timeout', type=float, default=120)
    parser.add_argument('--drain-timeout', type=float, default=60)
    parser.add_argument('--close-timeout', type=float, default=15)
    cli = parser.parse_args()
    if cli.concurrency < 1:
        parser.error('concurrency must be positive')
    raise SystemExit(asyncio.run(main(cli)))
