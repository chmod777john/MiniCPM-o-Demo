#!/usr/bin/env python3
"""Render API replay evidence with Jemio's cadence analyzer and interactive HTML."""
from __future__ import annotations

import argparse
import base64
import html
import importlib
import io
import json
import math
from pathlib import Path
import sys
import wave

DEFAULT_DIAGNOSTICS = Path('/user/weihongliang/worktrees/jemio-map-switch-session-cadence-report-20261106-1108-pre-merge-lis-default-window-off-20261110-main-features/playground/diagnostics')
RUN = Path('/user/weihongliang/deploy-runs/20261110-a100-split-jobs-reference')
CONTEXT = 'api-predicted-playback'


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def frame_meta(frame):
    nested = frame.get('input') if isinstance(frame.get('input'), dict) else {}
    result = {'frame_type': frame.get('type'), 'frame_kind': frame.get('kind'),
              'input_id': frame.get('input_id', nested.get('input_id')),
              'unit_index': frame.get('unit_index'), 'reason': frame.get('reason')}
    if result['input_id'] is not None:
        result['input_id'] = str(result['input_id'])
    return {k: v for k, v in result.items() if v is not None}


def audio_info(audio, case, session):
    """WAV header or actual float32 bytes; never infer duration from cadence."""
    if not isinstance(audio, str) or not audio:
        raise ValueError('audio must be a nonempty blob reference or base64 string')
    if audio.startswith('@blob/'):
        path = (case / 'blob' / audio[len('@blob/'):]).resolve()
        if not path.is_relative_to((case / 'blob').resolve()):
            raise ValueError('audio blob reference escapes case/blob')
        data = path.read_bytes()
        source = str(path)
    else:
        data = base64.b64decode(audio, validate=True)
        source = 'inline base64 in client-events.jsonl'
    if data[:4] == b'RIFF' and data[8:12] == b'WAVE':
        with wave.open(io.BytesIO(data), 'rb') as wav:
            samples, rate, channels = wav.getnframes(), wav.getframerate(), wav.getnchannels()
            # Check payload exists instead of trusting a truncated header.
            payload = wav.readframes(samples)
            if len(payload) != samples * channels * wav.getsampwidth():
                raise ValueError('truncated WAV audio')
        encoding = 'wav_header_and_payload'
    else:
        rate = session.get('output_audio_sample_rate', session.get('output_sample_rate', 24000))
        channels = 1
        if not isinstance(rate, (int, float)) or rate <= 0 or len(data) % 4:
            raise ValueError('invalid raw float32 audio length or sample rate')
        samples = len(data) // 4
        encoding = 'protocol_float32_mono'
    if not samples:
        raise ValueError('empty audio payload')
    return {'audio_samples': samples, 'sample_rate': rate, 'channels': channels,
            'duration_ms': samples / rate * 1000, 'bytes': len(data),
            'source': source, 'duration_source': encoding}


class PredictedPlayer:
    """Port AudioPlayer beginTurn/playChunk/endTurn/interrupt scheduling only."""
    def __init__(self, emit, delay_ms):
        self.emit = emit
        self.delay = delay_ms
        self.active = False
        self.playing = False
        self.next_ms = 0.0
        self.timer = None
        self.pending = []
        self.segment = 0
        self.chunk_segments = {}
        self.resets = []

    def tick(self, now):
        if self.timer is not None and self.timer <= now:
            self.start(self.timer)

    def start(self, now):
        self.timer = None
        self.playing = True
        self.next_ms = now
        pending, self.pending = self.pending, []
        for item in pending:
            self.schedule(item, now)

    def schedule(self, item, now):
        seq, meta, info = item
        start = max(self.next_ms, now)
        self.next_ms = start + info['duration_ms']
        self.emit('playback_scheduled', now, direction='down', local_frame_seq=seq,
                  audio_context_id=CONTEXT, ctx_s=now / 1000,
                  start_ctx_s=start / 1000, end_ctx_s=self.next_ms / 1000,
                  audio_samples=info['audio_samples'], sample_rate=info['sample_rate'],
                  observation_kind='api_prediction', **meta)
        self.chunk_segments[seq] = self.segment

    def audio(self, seq, meta, info, now):
        if not self.active:
            self.active = True
            self.segment += 1
            # beginTurn preserves the previous turn while it is draining.
            if not (self.playing and self.next_ms > now):
                self.playing = False
                self.pending = []
                self.next_ms = 0
                self.timer = None
        item = seq, meta, info
        if self.playing:
            self.schedule(item, now)
        else:
            self.pending.append(item)
            if self.timer is None:
                self.timer = now + self.delay
                if not self.delay:
                    self.start(now)

    def end(self, now, reason):
        if not self.active:
            return
        if not self.playing and self.pending:
            self.start(now)
        self.active = False
        self.resets.append({'t_ms': now, 'reason': reason, 'clears_audio': False})

    def interrupt(self, now):
        self.emit('playback_timeline_clear', now, audio_context_id=CONTEXT,
                  ctx_s=now / 1000, reason='interrupt', observation_kind='api_prediction')
        self.pending = []
        self.timer = None
        self.next_ms = 0
        self.playing = self.active = False
        self.resets.append({'t_ms': now, 'reason': 'interrupt', 'clears_audio': True})


def adapt(case, session, rows, delay_ms):
    events, audio, errors = [], {}, []
    connection = 'api-replay:' + str(session['session_id'])
    origin_t_ms = rows[0].get('t_ms')
    if not finite(origin_t_ms):
        raise ValueError('first client event lacks a finite t_ms')

    def emit(event, t_ms, **extra):
        e = {'schema': 'network-trace.v1', 'node': 'browser',
             'instance_id': 'api-replay-adapter', 'clock_id': connection,
             'connection_id': connection, 'api_session_id': session['session_id'],
             'event': event, 'mono_ns': round((t_ms + 1000) * 1e6), **extra}
        events.append(e)
        return e

    player = PredictedPlayer(emit, delay_ms)
    emit('audio_context_created', 0, audio_context_id=CONTEXT, ctx_s=0,
         state='running', observation_kind='api_prediction')
    sent_seq, received_seq = 0, 0
    previous = -1
    for row_index, row in enumerate(rows, 1):
        raw_t_ms = row.get('t_ms')
        if not finite(raw_t_ms):
            raise ValueError(f'client row {row_index}: t_ms missing or invalid')
        now = raw_t_ms - origin_t_ms
        if now < previous:
            raise ValueError(f'client row {row_index}: t_ms missing, invalid or decreasing')
        previous = now
        player.tick(now)
        kind = row.get('kind')
        frame = row.get('frame') or {}
        if not isinstance(frame, dict):
            raise ValueError(f'client row {row_index}: frame must be a dict')
        meta = frame_meta(frame)
        if kind == 'send':
            sent_seq += 1
            emit('ws_send_start', now, direction='up', local_frame_seq=sent_seq,
                 observation_kind='client_observed', client_process_t_ms=raw_t_ms,
                 wall_ms=row.get('wall_ms'), **meta)
        elif kind == 'receive':
            received_seq += 1
            emit('ws_message_received', now, direction='down', local_frame_seq=received_seq,
                 observation_kind='client_observed', client_process_t_ms=raw_t_ms,
                 wall_ms=row.get('wall_ms'), **meta)
            if frame.get('type') == 'error':
                errors.append({'row': row_index, 'kind': 'protocol_error', 'error': frame.get('error')})
            if frame.get('audio'):
                try:
                    info = audio_info(frame['audio'], case, session)
                    audio[received_seq] = info
                    emit('audio_decode_done', now, direction='down', local_frame_seq=received_seq,
                         audio_samples=info['audio_samples'], sample_rate=info['sample_rate'],
                         bytes=info['bytes'], observation_kind='payload_measured', **meta)
                    player.audio(received_seq, meta, info, now)
                except (OSError, ValueError, wave.Error) as exc:
                    errors.append({'row': row_index, 'kind': 'audio_measurement_error', 'error': str(exc)})
            if (frame.get('type') == 'response.spoken.end' and frame.get('reason') in {'listen', 'turn_eos'}) or frame.get('type') == 'response.listen' or frame.get('kind') == 'listen':
                player.end(now, frame.get('reason', 'listen'))
            if frame.get('type') in {'response.interrupt', 'response.interrupted'} or frame.get('kind') == 'interrupt':
                player.interrupt(now)
            if frame.get('type') == 'session.closed':
                player.end(now, 'session.closed')
        elif kind == 'close':
            player.end(now, 'client.close')
            emit('ws_closed', now, observation_kind='client_observed')
        elif kind == 'error':
            errors.append({'row': row_index, 'kind': 'client_error', 'error': row.get('error', frame)})
        else:
            errors.append({'row': row_index, 'kind': 'unknown_client_event', 'error': kind})
    # On normal close the frontend drains queued audio, rather than clipping it.
    end_ms = max(previous, player.next_ms, player.timer or 0)
    player.tick(end_ms)
    end_ms = max(end_ms, player.next_ms)
    emit('audio_context_close_settled', end_ms, audio_context_id=CONTEXT,
         ctx_s=end_ms / 1000, state='closed', observation_kind='api_prediction')
    events.sort(key=lambda e: e['mono_ns'])
    for i, e in enumerate(events, 1):
        e['event_seq'] = i
    closed = any(r.get('kind') == 'close' for r in rows)
    integrity = {'source_kind': 'api_replay_client_adapter', 'browser_observed': False,
                 'ordinal_safe': closed and session.get('client_trace_complete', True) and not any(e['kind'] == 'unknown_client_event' for e in errors),
                 'client_close_observed': closed, 'sequence_complete': None,
                 'client_trace_complete': session.get('client_trace_complete'),
                 'playback_evidence': 'API prediction; no WebAudio clock or rendered-output observations',
                 'note': 'client JSONL is the recorder-owned complete prefix; synthetic native events only adapt the report schema'}
    return {'api_session_id': session['session_id'], 'connection_id': connection, 'events': events}, integrity, audio, player, errors


def selected_path(session, key, default):
    value = session.get(key)
    path = Path(value) if value else default
    return path if path.exists() else None


def matching_trace_sources(cadence, path, sid, case, kind):
    """Select complete connection files without parsing every unrelated trace."""
    if path is None or not path.is_dir() or not sid:
        return path
    selected = []
    needle = sid.encode('utf-8')
    for file in cadence.files_at(path):
        with file.open('rb') as fp:
            if any(needle in line for line in fp):
                selected.append(file)
    target = case / 'native-sources' / kind
    target.mkdir(parents=True, exist_ok=True)
    for existing in target.iterdir():
        if not existing.is_symlink():
            raise ValueError('unexpected non-symlink native source artifact')
        existing.unlink()
    for index, source in enumerate(selected):
        (target / f'{index:03d}-{source.name}').symlink_to(source.resolve())
    return target


def model_profile(cadence, path, sid):
    units, sources = [], []
    for file in cadence.files_at(path) if path and sid else []:
        # Model trace filenames contain the API session; avoid loading unrelated payloads.
        if sid not in file.name and file.is_relative_to(path) and path.is_dir():
            continue
        for doc in cadence.documents(file):
            if not isinstance(doc, dict) or doc.get('session_id') != sid:
                continue
            sources.append(cadence.source_info(file))
            for unit in doc.get('units_info', []):
                if not isinstance(unit, dict):
                    continue
                costs = {k: v * 1000 for k, v in unit.items() if k.startswith('cost_') and finite(v)}
                units.append({'unit_index': unit.get('unit'), 'costs_ms': costs,
                              'is_listen': unit.get('is_listen'),
                              'spoken_termination_reason': unit.get('spoken_termination_reason')})
    return {'available': bool(sources), 'sources': sources, 'units': units,
            'note': 'Model cost_* values are per-unit seconds converted to ms. They can overlap (e.g. audio/APM within prefill); never sum them or subtract them from an early output. Worker local stages provide output-clipped timing and explicit queue waits.'}


def classify_gaps(report, player):
    for context in report['contexts']:
        for gap in context['gaps']:
            prev = next((c for c in context['chunks'] if c['input_id'] == gap['previous_input_id'] and abs(c['effective_end_ctx_s'] - gap['start_ctx_s']) < 1e-6), None)
            seq = gap['next_frame_seq']
            same_segment = prev is not None and player.chunk_segments.get(prev['frame_seq']) == player.chunk_segments.get(seq)
            explicit_reset = any(r['clears_audio'] and gap['start_ctx_s'] * 1000 - 1e-4 <= r['t_ms'] <= gap['end_ctx_s'] * 1000 + 1e-4 for r in player.resets)
            if explicit_reset:
                gap.update(category='明确 interrupt 后的预测无音频（不算断裂）', counted_as_underflow=False)
            elif not same_segment:
                gap.update(category='listen/turn 边界后的预测无音频（不算断裂）', counted_as_underflow=False)
            else:
                # AudioPlayer only emits its gap metric for gaps greater than 10 ms.
                gap.update(category='连续 SPEAK 内预测缓冲耗尽' if gap['duration_ms'] > 10 else '连续 SPEAK 内 ≤10 ms 预测间隙', counted_as_underflow=gap['duration_ms'] > 10)


def unavailable_report(cadence, sid, browser, bi, gi, ri, sources, reason):
    """A failed connection or invalid join remains reviewable without invented spans."""
    return {'session_id': sid, 'browser_connection_id': browser['connection_id'],
            'origin_browser_mono_ns': min(e['mono_ns'] for e in browser['events']),
            'sources': sources, 'browser_integrity': bi, 'gateway_integrity': gi,
            'runtime_integrity': ri, 'response_latencies': [], 'inputs': [],
            'audio_chunks': [], 'contexts': [], 'recordings': [],
            'response_count_audit': [], 'unassigned_response_metadata': {},
            'decoded_without_valid_schedule': [], 'issues': [reason],
            'summary': {'inputs': 0, 'scheduled_audio_chunks': 0, 'matched_latency_chunks': 0,
                        'network': cadence.strict.stats([]), 'server': cadence.strict.stats([]),
                        'runtime_matched_responses': 0, 'gap_evidence_complete': False,
                        'internal_schedule_gaps': None, 'schedule_gap_ms': None}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case_dir', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--diagnostics', type=Path, default=DEFAULT_DIAGNOSTICS)
    parser.add_argument('--prebuffer-ms', type=float, default=200)
    args = parser.parse_args()
    case = args.case_dir.resolve()
    out = (args.out or case / 'report.html').resolve()
    if not finite(args.prebuffer_ms) or args.prebuffer_ms < 0:
        parser.error('--prebuffer-ms must be finite and nonnegative')
    sys.path.insert(0, str(args.diagnostics.resolve()))
    cadence = importlib.import_module('session_cadence_report')
    session = json.loads((case / 'session.json').read_text())
    rows = [json.loads(line) for line in (case / 'client-events.jsonl').read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('no client events')
    browser, bi, audio, player, errors = adapt(case, session, rows, args.prebuffer_ms)
    sid = session['session_id']
    gp = selected_path(session, 'gateway_trace_dir', RUN / 'gateway' / 'traces')
    wp = selected_path(session, 'worker_trace_dir', RUN / 'worker-traces')
    mp = selected_path(session, 'model_trace_dir', RUN / 'model-traces')
    if sid:
        gp = matching_trace_sources(cadence, gp, sid, case, 'gateway')
        wp = matching_trace_sources(cadence, wp, sid, case, 'worker')
        try:
            gateway, gi, gs = cadence.load_gateway(gp, sid)
        except (cadence.ReportError, cadence.strict.ReviewError) as exc:
            gateway, gi, gs = [], {'available': True, 'complete': False, 'reason': str(exc)}, []
        try:
            runtime, ri, rs = cadence.load_runtime(wp, sid)
        except (cadence.ReportError, cadence.strict.ReviewError) as exc:
            runtime, ri, rs = [], {'available': True, 'complete': False, 'reason': str(exc)}, []
    else:
        gateway, runtime, gs, rs = [], [], [], []
        gi = {'available': False, 'complete': False, 'reason': 'API session was not created'}
        ri = dict(gi)
    sources = {'client': [cadence.source_info(case / 'client-events.jsonl')],
               'session': [cadence.source_info(case / 'session.json')],
               'gateway': gs, 'worker_runtime': rs,
               'analyzer': [cadence.source_info(args.diagnostics / 'session_cadence_report.py'),
                            cadence.source_info(args.diagnostics / 'session_cadence_runtime.py')],
               'adapter': [cadence.source_info(Path(__file__))]}
    try:
        report = cadence.analyze(sid, browser, gateway, bi, gi, sources, runtime, ri)
    except (cadence.ReportError, cadence.strict.ReviewError) as exc:
        errors.append({'kind': 'analyzer_evidence_unavailable', 'error': str(exc)})
        report = unavailable_report(cadence, sid, browser, bi, gi, ri, sources, str(exc))
    classify_gaps(report, player)
    report['schema'] = 'api-replay-cadence-report.v1'
    report['session'] = session
    report['audio_payload_evidence'] = audio
    report['model_trace_profile'] = model_profile(cadence, mp, sid)
    report['api_prediction'] = {'prebuffer_ms': args.prebuffer_ms, 'decode_overhead_ms': 0,
                                'client_process_origin_t_ms': rows[0]['t_ms'],
                                'web_audio_observed': False, 'policy': 'AudioPlayer beginTurn/playChunk/endTurn/interrupt',
                                'resets': player.resets,
                                'limit': 'Zero decode, timer, resampling, WebAudio scheduling and device latency overhead; prediction uses API receive times and measured payload sample counts.'}
    for c in report['contexts']:
        c['alignment']['note'] = 'API prediction axis equals client monotonic seconds; these are generated anchors, not observed AudioContext.currentTime.'
        c['alignment']['prediction'] = True
    report['issues'].extend(str(e) for e in errors)
    report['limits'] = [
        '本报告是 API 回放预测播放：真实观测仅有 client 单调收发时刻与音频样本长度；没有原生 Browser/WebAudio/耳机播放观测。',
        f'前端策略模拟：首段 {args.prebuffer_ms:g} ms 预缓冲；listen/turn_eos 结束 turn 但保留正在排队的音频；下个 turn 若已耗尽则重新预缓冲；明确 interrupt 才清空。',
        '连续 SPEAK 内大于 10 ms 的预测缓冲耗尽才计为预测断裂。自然 listen/turn 间隔、首次等待、最终结束不计断裂；音频自带静音未检测。',
        'Browser↔Gateway 残差在本报告实际指 API client↔Gateway：client 同响应总跨度减 Gateway 同响应跨度；包含转发、网络与缓冲，非单向延迟。',
        '本轮 API client 位于 Cybertron langfang_train 无 GPU Job；网络结果适用于该客户端经 EA 到 Gateway 的实际线路。',
        '服务端包含排队、转发与推理；Worker 阶段只累积到相应 output 发送边界，显式等待才计排队；模型 trace 每 unit 的 cost_* 单列解释，不冒充纯 GPU 用时。',
        '预测忽略音频解码、浏览器事件循环、采样率转换、WebAudio 定时与输出设备延迟；实际浏览器结果可能不同。',
    ]
    gaps = [g for c in report['contexts'] for g in c['gaps']]
    underflows = [g for g in gaps if g['counted_as_underflow'] is True]
    prediction_complete = bool(report['summary']['gap_evidence_complete'])
    audio_responses = [r for r in report['response_latencies'] if r['has_audio']]
    first_audio = {}
    for response in audio_responses:
        first_audio.setdefault(response['input_id'], response)
    inputs = [r for r in rows if r.get('kind') == 'send' and (r.get('frame') or {}).get('type') == 'input.append']
    deltas = [b['t_ms'] - a['t_ms'] for a, b in zip(inputs, inputs[1:])]
    summary = {**report['summary'], 'schema': 'api-replay-cadence-summary.v1', 'session_id': sid,
               'source_session_id': session.get('source_session_id'), 'case_id': session.get('case_id'),
               'playback_kind': 'api_prediction', 'web_audio_observed': False,
               'audio_payloads_measured': len(audio), 'audio_duration_ms': sum(a['duration_ms'] for a in audio.values()),
               'prediction_complete': prediction_complete,
               'predicted_underflow_count': len(underflows) if prediction_complete else None,
               'predicted_underflow_ms': sum(g['duration_ms'] for g in underflows) if prediction_complete else None,
               'predicted_underflow_max_ms': max((g['duration_ms'] for g in underflows), default=0) if prediction_complete else None,
               'natural_or_reset_gap_count': sum(g['counted_as_underflow'] is False for g in gaps) if prediction_complete else None,
               'natural_or_reset_gap_ms': sum(g['duration_ms'] for g in gaps if g['counted_as_underflow'] is False) if prediction_complete else None,
               'client_send_cadence': cadence.strict.stats(deltas),
               'client_error_count': len(errors), 'client_close_observed': bi['client_close_observed'],
               'session_completed': session.get('completed'),
               'normal_close': session.get('normal_close'),
               'client_trace_complete': session.get('client_trace_complete'),
               'gateway_complete': gi.get('complete'), 'runtime_complete': ri.get('complete'),
               'audio_latency_matched': sum(r['network_ms'] is not None for r in audio_responses),
               'audio_runtime_matched': sum(r.get('runtime') is not None for r in audio_responses),
               'audio_client_total': cadence.strict.stats([r['total_ms'] for r in audio_responses if r['total_ms'] is not None]),
               'first_audio_client_total': cadence.strict.stats([r['total_ms'] for r in first_audio.values() if r['total_ms'] is not None]),
               'audio_inference_to_output': cadence.strict.stats([r['runtime']['inference_to_output_ms'] for r in audio_responses if r.get('runtime')]),
               'audio_queue_to_output': cadence.strict.stats([r['runtime']['queue_to_output_ms'] for r in audio_responses if r.get('runtime') and r['runtime']['queue_to_output_ms'] is not None]),
               'audio_server_other': cadence.strict.stats([r['runtime']['server_other_ms'] for r in audio_responses if r.get('runtime') and r['runtime']['server_other_ms'] is not None]),
               'response_counts_equal': bool(report['response_count_audit']) and all(c['equal'] for c in report['response_count_audit']),
               'model_trace_available': report['model_trace_profile']['available'],
               'model_units': len(report['model_trace_profile']['units'])}
    summary['evidence_ready'] = bool(summary['audio_payloads_measured'] and summary['client_close_observed'] and not errors and session.get('completed', True) and session.get('normal_close', True) and session.get('client_trace_complete', True) and summary['gateway_complete'] and summary['runtime_complete'] and summary['response_counts_equal'] and summary['audio_latency_matched'] == len(audio) and summary['audio_runtime_matched'] == len(audio))
    report['summary'] = summary
    rendered = cadence.render_html(report)
    # This native report template labels observations as Browser/WebAudio by default.
    # Replace visible labels and narrative before inserting the conspicuous provenance panel.
    for old, new in [('实际WebAudio', '预测播放（无 WebAudio 实测）'), ('实际播放', 'API预测播放'),
                     ('实际排程', '预测排程'), ('实际音频', 'payload音频'),
                     ('Browser', 'API client'), ('AudioContext', '预测播放时钟'),
                     ('局部锚点分段近似对齐', 'API预测时轴（client单调时钟）'),
                     ('本地锚点近似对齐', 'API预测时轴（client单调时钟）')]:
        rendered = rendered.replace(old, new)
    rendered = rendered.replace('API client诊断导出', 'API回放客户端收发记录')
    gap_description = (str(len(underflows)) + ' 次 / ' + f'{summary["predicted_underflow_ms"]:.1f}' + ' ms；自然或重置间隔：' + str(summary['natural_or_reset_gap_count']) + ' 次') if prediction_complete else '未知（没有完整可用音频预测证据；失败连接不算流畅样本）'
    notice = '<section class="panel"><h2>API 预测播放 · 非浏览器实测</h2><p>输入为真实 API 收发时间和 payload 样本长度；图中播放、缓冲与断裂均由前端策略模拟。自然 listen/turn 间隔不算断裂。</p><p>预测断裂：' + gap_description + '。</p><details><summary>模型 trace 每 Unit 证据（cost_* 可相互包含，不求和）</summary><pre style="white-space:pre-wrap">' + html.escape(json.dumps(report['model_trace_profile'], ensure_ascii=False, indent=2)) + '</pre></details></section>'
    rendered = rendered.replace('<main>', '<main>' + notice, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    targets = [out, out.with_suffix('.json'), out.with_name(out.stem + '.summary.json')]
    protected = {case / 'session.json', case / 'client-events.jsonl', Path(__file__).resolve()}
    if len(set(targets)) != 3 or any(p in protected for p in targets):
        raise ValueError('output overlaps input or another output')
    targets[0].write_text(rendered)
    targets[1].write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    targets[2].write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'html': str(targets[0]), 'report_json': str(targets[1]), 'summary_json': str(targets[2]), **summary}, ensure_ascii=False))


if __name__ == '__main__':
    main()
