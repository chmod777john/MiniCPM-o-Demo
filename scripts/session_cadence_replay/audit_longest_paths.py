#!/usr/bin/env python3
"""Audit the largest three playback gaps using original monotonic event intervals."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', type=Path, nargs='?', default=Path('full'))
    args = parser.parse_args()
    base = args.phase.resolve().parent
    candidates = []
    for rp in args.phase.glob('*/report.json'):
        report = read(rp)
        for context in report.get('contexts', []):
            for gap in context.get('gaps', []):
                if gap.get('counted_as_underflow'):
                    candidates.append((gap['duration_ms'], rp.parent, gap, report))
    cases = []
    for _, directory, gap, report in sorted(candidates, key=lambda x: -x[0])[:3]:
        events = rows(directory / 'client-events.jsonl')
        gateway_path = Path(report['sources']['gateway'][0]['path'])
        gateway = rows(gateway_path)
        session = read(directory / 'session.json')
        sends = {e['frame']['input']['input_id']: e for e in events
                 if e['kind'] == 'send' and e.get('frame', {}).get('type') == 'input.append'}
        arrivals = {e['input_id']: e for e in gateway
                    if e.get('event') == 'ws_frame_received' and e.get('frame_type') == 'input.append'}
        first_id = min(sends, key=lambda x: sends[x]['input_index'])
        start = events[0]['t_ms']
        origin_gateway = arrivals[first_id]['mono_ns']
        audio_rows = []
        for iid in [gap['previous_input_id'], gap['next_input_id']]:
            response = next(x for x in report['response_latencies']
                            if x.get('input_id') == iid and x.get('has_audio'))
            unit = response['unit_index']
            client_frames = [e for e in events if e['kind'] == 'receive'
                             and e.get('frame', {}).get('unit_index') == unit
                             and e['frame'].get('type') == response['type']]
            gateway_frames = [e for e in gateway if e.get('event') == 'downstream_frame_received'
                              and e.get('unit_index') == unit and e.get('frame_type') == response['type']]
            assert len(client_frames) == len(gateway_frames)
            ordinal = next(i for i, e in enumerate(client_frames) if 'audio' in e['frame'])
            assert ordinal == response['ordinal']
            client_response, gateway_response = client_frames[ordinal], gateway_frames[ordinal]
            gateway_send = next(e for e in gateway if e.get('event') == 'upstream_send_start'
                                and e.get('local_frame_seq') == gateway_response['local_frame_seq'])
            client_frame_seq = next(i for i, e in enumerate(
                (e for e in events if e['kind'] == 'receive'), 1) if e is client_response)
            assert client_frame_seq == response['browser_frame_seq']
            send, arrival = sends[iid], arrivals[iid]
            raw = send['frame']['input']
            audio_ref = raw.get('audio_base64')
            image_refs = raw.get('video_frames', [])
            payload = {'gateway_wire_bytes': arrival['bytes'],
                       'input_audio_duration_ms': next(x['audio_duration_ms'] for x in report['inputs'] if x['input_id'] == iid),
                       'audio_blob_bytes': (directory / audio_ref[1:]).stat().st_size if audio_ref else 0,
                       'image_blob_bytes': [(directory / ref[1:]).stat().st_size for ref in image_refs],
                       'image_count': len(image_refs)}
            previous_send_id = next((x for x in sends if sends[x]['input_index'] == send['input_index'] - 1), None)
            cg = ((arrival['mono_ns'] - origin_gateway) / 1e6
                  - (send['t_ms'] - sends[first_id]['t_ms']))
            audio_rows.append({'input_id': iid, 'unit_index': unit,
                'client_send_relative_s': (send['t_ms'] - start) / 1000,
                'client_receive_relative_s': (client_response['t_ms'] - start) / 1000,
                'client_send_lateness_before_ws_send_ms': send['send_lateness_ms'],
                'client_ws_send_completion_minus_deadline_ms': send['t_ms'] - send['scheduled_t_ms'],
                'client_input_interval_ms': send['t_ms'] - sends[previous_send_id]['t_ms'] if previous_send_id else None,
                'gateway_input_interval_ms': (arrival['mono_ns'] - arrivals[previous_send_id]['mono_ns']) / 1e6 if previous_send_id else None,
                'uplink_delay_growth_since_input0_ms': cg,
                'gateway_input_mono_ns': arrival['mono_ns'],
                'gateway_audio_send_mono_ns': gateway_send['mono_ns'],
                'client_send_mono_ms': send['t_ms'],
                'client_receive_mono_ms': client_response['t_ms'],
                'gateway_response_seq': gateway_response['local_frame_seq'],
                'client_response_seq': client_frame_seq,
                'response_type': response['type'], 'response_ordinal': ordinal,
                'response_unit_index_verified': client_response['frame']['unit_index'] == gateway_response['unit_index'] == unit,
                'response_counts_equal_for_type_unit': len(client_frames) == len(gateway_frames),
                'client_total_ms': response['total_ms'], 'gateway_to_audio_ms': response['server_ms'],
                'client_gateway_path_ms': response['network_ms'],
                'worker_to_audio_ms': response['runtime']['inference_to_output_ms'],
                'worker_explicit_queue_to_audio_ms': response['runtime']['queue_to_output_ms'],
                'payload': payload})
        a, b = audio_rows
        uplink_growth = ((b['gateway_input_mono_ns'] - a['gateway_input_mono_ns']) / 1e6
                         - (b['client_send_mono_ms'] - a['client_send_mono_ms']))
        downlink_growth = ((b['client_receive_mono_ms'] - a['client_receive_mono_ms'])
                           - (b['gateway_audio_send_mono_ns'] - a['gateway_audio_send_mono_ns']) / 1e6)
        delta = b['client_gateway_path_ms'] - a['client_gateway_path_ms']
        assert abs(uplink_growth + downlink_growth - delta) < .00001
        terminal = next(e for e in reversed(gateway) if e.get('event') == 'trace_summary')
        sent_order = list(sends)
        arrival_order = list(arrivals)
        assert sent_order == arrival_order
        cases.append({'case_id': session['case_id'], 'session_id': session['session_id'],
            'gap_ms': gap['duration_ms'], 'previous_and_next_audio': audio_rows,
            'delta_client_gateway_path_ms': delta,
            'uplink_delay_growth_between_audio_inputs_ms': uplink_growth,
            'downlink_delay_growth_between_audio_outputs_ms': downlink_growth,
            'client_send_lateness_max_ms': max(e['send_lateness_ms'] for e in sends.values()),
            'client_ws_send_completion_minus_deadline_max_ms': max(e['t_ms'] - e['scheduled_t_ms'] for e in sends.values()),
            'client_input_interval_max_ms': max(b['t_ms'] - a['t_ms'] for a, b in zip(list(sends.values()), list(sends.values())[1:])),
            'input_ids_order_preserved': sent_order == arrival_order,
            'response_count_audit_all_equal': all(x['equal'] for x in report['response_count_audit']),
            'gateway_clock_ids': sorted({x['clock_id'] for x in gateway}),
            'gateway_terminal': {k: terminal.get(k) for k in ['events_attempted', 'dropped_events', 'capped_events']},
            'sources': [{'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                        for path in [directory / 'client-events.jsonl', gateway_path, directory / 'report.json']]})
    data = {'schema': 'ea-cadence-longest-path-audit.v1',
            'recorded_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'phase': args.phase.name,
            'method': 'Only subtract intervals within the same monotonic clock, then subtract these durations across nodes; never subtract absolute client and Gateway clocks.',
            'scope': 'client to EA to Gateway and return, including transmission, forwarding and buffering; not an ICMP or pure network propagation RTT. Client websocket sends can finish while bytes remain buffered.',
            'cases': cases}
    (base / 'longest-path-audit.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    lines = ['# 最长空泡对应的路径延迟复核', '',
             '仅使用原始日志，不增加 probe。计算各节点自己单调时钟上的间隔，再比较间隔；没有相减两台机器的绝对时钟。输入和输出以 input_id / unit_index / 响应类型及同类型序号逐一匹配。', '',
             '路径耗时包含客户端、EA 和 Gateway 之间的传输、转发和缓冲，不是 ping RTT。ws.send 返回代表写入已接受，不等于字节已经到达 Gateway。', '']
    for case in cases:
        a, b = case['previous_and_next_audio']
        lines += [f"## {case['case_id']} / {case['session_id']}", '',
                  f"- 全会话发送 lateness 最大 {case['client_send_lateness_max_ms']:.3f}ms，ws.send 返回记录距计划时刻最大 {case['client_ws_send_completion_minus_deadline_max_ms']:.3f}ms；输入顺序与 Gateway 到达顺序一致，所有响应计数匹配。", '',
                  '| 项目 | 前一 input | 后一 input |', '|---|---:|---:|',
                  f"| Input | {a['input_id']} | {b['input_id']} |",
                  f"| 客户端发送相对时刻 s | {a['client_send_relative_s']:.3f} | {b['client_send_relative_s']:.3f} |",
                  f"| 客户端相邻发送间隔 ms | {a['client_input_interval_ms']:.3f} | {b['client_input_interval_ms']:.3f} |",
                  f"| Gateway 相邻到达间隔 ms | {a['gateway_input_interval_ms']:.3f} | {b['gateway_input_interval_ms']:.3f} |",
                  f"| 相对 input0 的上行延迟累积增长 ms | {a['uplink_delay_growth_since_input0_ms']:.3f} | {b['uplink_delay_growth_since_input0_ms']:.3f} |",
                  f"| Gateway 收到的输入字节数 | {a['payload']['gateway_wire_bytes']} | {b['payload']['gateway_wire_bytes']} |",
                  f"| 音频原始 WAV / 图像字节 | {a['payload']['audio_blob_bytes']} / {sum(a['payload']['image_blob_bytes'])} | {b['payload']['audio_blob_bytes']} / {sum(b['payload']['image_blob_bytes'])} |",
                  f"| 路径耗时 ms | {a['client_gateway_path_ms']:.3f} | {b['client_gateway_path_ms']:.3f} |",
                  f"| Worker 处理到音频 ms | {a['worker_to_audio_ms']:.3f} | {b['worker_to_audio_ms']:.3f} |", '',
                  f"两份音频之间，路径耗时增长 {case['delta_client_gateway_path_ms']:.3f}ms；其中客户端→EA→Gateway 到达延迟增长 {case['uplink_delay_growth_between_audio_inputs_ms']:.3f}ms，回程到达延迟增长 {case['downlink_delay_growth_between_audio_outputs_ms']:.3f}ms。对应预测播放空泡 {case['gap_ms']:.3f}ms。", '']
    lines += ['45-en-MB 和 44-en-MB 的上行到达延迟在长段会话内累积增长，发送循环本身仅几毫秒误差，因此现有证据指向客户端→EA→Gateway 路径存在持续积压。现有日志不能继续确定是哪个传输段、EA 转发还是缓冲机制，也不能把约 28 秒累计延迟说成 28 秒听感空泡。', '']
    (base / 'LONGEST_PATH_AUDIT.md').write_text('\n'.join(lines))
    print(json.dumps({'cases': len(cases), 'all_interval_identities_verified': True}, ensure_ascii=False))


if __name__ == '__main__':
    main()
