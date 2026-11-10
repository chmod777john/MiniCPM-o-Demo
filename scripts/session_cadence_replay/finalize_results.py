#!/usr/bin/env python3
"""Summarize retained first attempts and finite retries without hiding failures."""
import argparse
import csv
import datetime
import html
import json
from pathlib import Path

from build_index import percentile


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def stats(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return {'n': len(values), 'p50_ms': percentile(values, .5),
            'p95_ms': percentile(values, .95), 'p99_ms': percentile(values, .99),
            'min_ms': min(values) if values else None,
            'max_ms': max(values) if values else None}


def playback_ready(case):
    session, summary = case['session'], case['summary']
    count = summary.get('audio_payloads_measured', 0)
    return bool(session.get('completed') and session.get('normal_close')
        and session.get('client_trace_complete') and summary.get('client_close_observed')
        and summary.get('client_error_count') == 0
        and session.get('sent_inputs') == session.get('expected_inputs')
        and session.get('committed_units') == session.get('expected_inputs')
        and count > 0 and summary.get('prediction_complete')
        and summary.get('scheduled_audio_chunks') == count)


def network_ready(case):
    summary = case['summary']
    return bool(playback_ready(case) and summary.get('gateway_complete')
        and summary.get('response_counts_equal')
        and summary.get('audio_latency_matched') == summary.get('audio_payloads_measured'))


def summarize(cases):
    ready = [x for x in cases if x['summary'].get('evidence_ready')]
    playback_cases = [x for x in cases if playback_ready(x)]
    network_cases = [x for x in cases if network_ready(x)]
    metrics = {k: [] for k in ['network', 'server', 'client_total', 'inference_to_output', 'queue_to_output', 'server_other', 'client_input_interval']}
    gaps, intervals, worker_hosts = [], [], set()
    send_outliers = []
    attempt_starts, client_ends, worker_allocations = [], [], {}
    audio_ms = underflow_ms = 0
    first_audio_latencies = []
    for case in cases:
        session, summary, report = case['session'], case['summary'], case['report']
        events = [json.loads(line) for line in (case['directory'] / 'client-events.jsonl').read_text().splitlines() if line.strip()]
        origin_ms=events[0]['t_ms'] if events else None
        sent_by_id={}
        received_by_seq={}
        received_seq=0
        for event in events:
            frame=event.get('frame') or {}
            if event.get('kind')=='send' and frame.get('type')=='input.append':
                input_id=(frame.get('input') or {}).get('input_id',frame.get('input_id'))
                sent_by_id[str(input_id)]=event
            if event.get('kind')=='receive':
                received_seq+=1
                received_by_seq[received_seq]=event
        if session.get('started_at'):
            attempt_starts.append(datetime.datetime.fromisoformat(session['started_at']).timestamp())
        client_ends.extend(r['wall_ms']/1000 for r in events if r.get('kind')=='close' and isinstance(r.get('wall_ms'),(int,float)))
        start = next((r['wall_ms'] for r in events if r.get('frame', {}).get('type') == 'session.created'), None)
        end = next((r['wall_ms'] for r in events if r.get('frame', {}).get('type') == 'session.closed'), None)
        if start is not None and end is not None:
            intervals.extend([(start, 1), (end, -1)])
        meta = read(Path(session['gateway_session_dir']) / 'meta.json') if session.get('gateway_session_dir') else {}
        if meta.get('worker', {}).get('host'):
            worker_hosts.add(meta['worker']['host'])
            host=meta['worker']['host']
            worker_allocations[host]=worker_allocations.get(host,0)+1
        if not playback_ready(case):
            continue
        audio_ms += summary.get('audio_duration_ms', 0)
        underflow_ms += summary.get('predicted_underflow_ms', 0)
        sent = [r['t_ms'] for r in events if r.get('kind') == 'send' and r.get('frame', {}).get('type') == 'input.append']
        metrics['client_input_interval'].extend(b-a for a,b in zip(sent,sent[1:]))
        sent_events = list(sent_by_id.values())
        for previous_send, following_send in zip(sent_events, sent_events[1:]):
            delta = following_send['t_ms'] - previous_send['t_ms']
            if delta > 1200:
                send_outliers.append({'case_id': session['case_id'], 'session_id': session['session_id'],
                    'previous_input_id': previous_send['frame']['input']['input_id'],
                    'next_input_id': following_send['frame']['input']['input_id'],
                    'interval_ms': delta,
                    'lateness_before_ws_send_ms': following_send.get('send_lateness_ms'),
                    'ws_send_completion_minus_deadline_ms': following_send['t_ms'] - following_send['scheduled_t_ms']})
        first = {}
        responses = {}
        for row in report.get('response_latencies', []):
            if not row.get('has_audio'):
                continue
            responses[row['browser_frame_seq']] = row
            first.setdefault(row['input_id'], row.get('total_ms'))
            metrics['client_total'].append(row.get('total_ms'))
            if network_ready(case):
                for key, field in [('network', 'network_ms'), ('server', 'server_ms')]:
                    metrics[key].append(row.get(field))
            runtime = row.get('runtime') or {}
            if summary.get('evidence_ready'):
                for key in ['inference_to_output', 'queue_to_output', 'server_other']:
                    metrics[key].append(runtime.get(key + '_ms'))
        first_audio_latencies.extend(v for v in first.values() if v is not None)
        for context in report.get('contexts', []):
            for gap in context.get('gaps', []):
                if not gap.get('counted_as_underflow'):
                    continue
                response = responses.get(gap.get('next_frame_seq'), {})
                runtime = response.get('runtime') or {}
                previous = next((chunk for chunk in context.get('chunks', [])
                                 if chunk.get('input_id') == gap.get('previous_input_id')
                                 and abs(chunk.get('effective_end_ctx_s', -1) - gap['start_ctx_s']) < 1e-6), {})
                previous_span = previous.get('span') or {}
                previous_runtime = previous_span.get('runtime') or {}
                story = gap.get('story') or {}
                sent_event=sent_by_id.get(str(gap.get('next_input_id')))
                next_received=received_by_seq.get(gap.get('next_frame_seq'))
                previous_received=received_by_seq.get(previous.get('frame_seq'))
                gaps.append({'case_id': session['case_id'], 'session_id': session['session_id'],
                    'duration_ms': gap['duration_ms'], 'previous_input_id': gap.get('previous_input_id'),
                    'next_input_id': gap.get('next_input_id'), 'next_network_ms': response.get('network_ms'),
                    'next_inference_to_output_ms': runtime.get('inference_to_output_ms'),
                    'next_queue_to_output_ms': runtime.get('queue_to_output_ms'),
                    'previous_network_ms': previous_span.get('network_ms'),
                    'previous_inference_to_output_ms': previous_runtime.get('inference_to_output_ms'),
                    'previous_queue_to_output_ms': previous_runtime.get('queue_to_output_ms'),
                    'next_server_other_ms': runtime.get('server_other_ms'),
                    'previous_server_other_ms': previous_runtime.get('server_other_ms'),
                    'input_sent_s': (sent_event['t_ms']-origin_ms)/1000 if sent_event is not None else None,
                    'received_audio_available_at_input_send_ms': (story.get('remaining_at_send') or {}).get('total_ms'),
                    'previous_audio_received_s': (previous_received['t_ms']-origin_ms)/1000 if previous_received is not None else None,
                    'previous_audio_playback_start_s': previous.get('start_ctx_s'),
                    'previous_audio_duration_ms': previous.get('duration_ms'),
                    'previous_audio_depleted_s': gap['start_ctx_s'],
                    'next_audio_received_s': (next_received['t_ms']-origin_ms)/1000 if next_received is not None else None,
                    'send_receive_time_source': 'original client-events.jsonl monotonic timestamps, normalized to first event',
                    'next_audio_playback_start_s': gap['end_ctx_s'],
                    'next_stages_to_output': runtime.get('stages_to_output'),
                    'report': str(case['directory'] / 'report.html')})
    active = peak = 0
    for at, change in sorted(intervals):
        active += change
        peak = max(peak, active)
    first_start=min(attempt_starts) if attempt_starts else None
    last_end=max(client_ends) if client_ends else None
    def utc(value):return datetime.datetime.fromtimestamp(value,datetime.timezone.utc).isoformat() if value is not None else None
    return {'selected_cases': len(cases), 'completed_cases': sum(x['session'].get('completed', False) for x in cases),
        'first_attempt_started_utc':utc(first_start),'last_client_closed_utc':utc(last_end),
        'elapsed_wall_s':last_end-first_start if first_start is not None and last_end is not None else None,
        'evidence_ready_cases': len(ready),
        'playback_evidence_ready_cases': len(playback_cases),
        'network_evidence_ready_cases': len(network_cases),
        'runtime_evidence_ready_cases': len(ready),
        'failed_cases': sum(not x['session'].get('completed', False) for x in cases),
        'completed_without_audio_cases': sum(x['session'].get('completed', False) and not x['summary'].get('audio_payloads_measured', 0) for x in cases),
        'unknown_underflow_cases': len(cases) - len(playback_cases),
        'sent_inputs': sum(x['session'].get('sent_inputs', 0) for x in cases),
        'committed_units': sum(x['session'].get('committed_units', 0) for x in cases),
        'audio_duration_s': audio_ms / 1000, 'predicted_underflow_count': len(gaps),
        'predicted_underflow_ms': underflow_ms,
        'max_underflow_ms': max((x['duration_ms'] for x in gaps), default=0),
        'cases_with_underflow': sum(bool(x['summary'].get('predicted_underflow_count')) for x in playback_cases),
        'underflows_per_audio_minute': len(gaps) / (audio_ms / 60000) if audio_ms else None,
        'underflow_share_audio_plus_gaps': underflow_ms / (audio_ms + underflow_ms) if audio_ms else None,
        'underflow_share_scope': 'descriptive ratio using generated audio length plus predicted gaps; not a measured user listening proportion, and interrupted audio may never be played',
        'underflow_thresholds': [
            {'at_least_ms': threshold,
             'gap_count': sum(g['duration_ms'] >= threshold for g in gaps),
             'session_count': len({g['session_id'] for g in gaps if g['duration_ms'] >= threshold}),
             'gap_total_ms': sum(g['duration_ms'] for g in gaps if g['duration_ms'] >= threshold)}
            for threshold in [100, 200, 500, 1000]],
        'observed_peak_created_sessions': peak, 'distinct_worker_hosts': sorted(worker_hosts),
        'worker_allocation_counts':worker_allocations,
        'client_send_interval_outliers': {
            'over_1200_ms_count': len(send_outliers),
            'over_2000_ms_count': sum(x['interval_ms'] > 2000 for x in send_outliers),
            'case_ids': sorted({x['case_id'] for x in send_outliers}),
            'intervals': send_outliers,
            'send_timestamp_scope': 'Recorded after awaited ws.send_json returns; this accepts a local write, not arrival at Gateway. Client receive I/O and scheduling may also contribute to the measured path residual.'},
        'metrics': {k: stats(v) for k,v in metrics.items()},
        'metric_scope': {'playback': 'normal client close and all commits; all exact audio samples and complete predicted schedule',
                         'network': 'playback gate plus complete terminal Gateway and all audio response matches',
                         'runtime': 'original strict full-evidence gate, including complete backend runtime; capped runtime excluded from runtime statistics only'},
        'audio_bearing_input_first_audio_over_1s': {'n':len(first_audio_latencies), 'over_1s':sum(x>1000 for x in first_audio_latencies)},
        'fixture_hits': sum(x['session'].get('fixture_hits', 0) for x in cases),
        'fixture_unavailable': sum(x['session'].get('fixture_unavailable', 0) for x in cases),
        'local_show_card': sum(x['session'].get('local_show_card', 0) for x in cases),
        'largest_underflows': sorted(gaps, key=lambda x:x['duration_ms'], reverse=True)[:15]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phases', nargs='+', type=Path)
    parser.add_argument('--run-dir', type=Path, help='artifact root; defaults to the first phase parent')
    args=parser.parse_args()
    base=(args.run_dir or args.phases[0].resolve().parent).resolve()
    selection=read(base/'selection.json')
    wanted=selection['full_case_ids']
    phases=[]
    first_phase_cases=[]
    by_case={}
    attempts=[]
    for phase_index, phase in enumerate(args.phases):
        cases=[]
        for fp in sorted(phase.glob('*/session.json')):
            session=read(fp)
            case={'phase':phase.name,'directory':fp.parent.resolve(),'session':session,
                  'summary':read(fp.with_name('report.summary.json')),'report':read(fp.with_name('report.json'))}
            cases.append(case)
            attempts.append({'phase':phase.name,'case_id':session['case_id'],'session_id':session.get('session_id'),
                             'completed':session.get('completed',False),'evidence_ready':case['summary'].get('evidence_ready',False),
                             'playback_ready':playback_ready(case),'network_ready':network_ready(case),
                             'errors':session.get('errors',[]),'report':str(fp.parent.resolve()/'report.html')})
            previous=by_case.get(session['case_id'])
            if previous is None or case['summary'].get('evidence_ready') or not previous['summary'].get('evidence_ready'):
                by_case[session['case_id']]=case
        phases.append({'phase':phase.name,'summary':summarize(cases)})
        if phase_index == 0:
            first_phase_cases=cases
    final_cases=[by_case[x] for x in wanted if x in by_case]
    reconciled=summarize(final_cases)
    coverage_keys=['selected_cases','completed_cases','playback_evidence_ready_cases','network_evidence_ready_cases','runtime_evidence_ready_cases']
    coverage={key:reconciled[key] for key in coverage_keys}
    coverage['note']='Coverage across distinct attempts only; retry timings are never merged into first-run latency or underflow distributions.'
    final={'schema':'ea-four-worker-cadence-final.v1','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'requested_cases':len(wanted),'missing_case_ids':[x for x in wanted if x not in by_case],
           'archive_commit':read(base/'archive-commit.json').get('commit'),
           'diagnostics_provenance':read(base/'diagnostics-provenance.json'),
           'client_location':'Cybertron langfang_train CPU Job -> EA -> Gateway',
           'playback_scope':'API timing and measured audio lengths; frontend policy prediction, not WebAudio measurement',
           'first_attempt_and_retry_phases':phases,'first_attempt':phases[0]['summary'],
           'reconciled':coverage,'attempts':attempts,
           'longest_path_audit':read(base/'longest-path-audit.json'),
           'pilot_history': [
               {'phase': phase_name, 'cases': [
                   {'case_id': (item:=read(fp))['case_id'], 'session_id': item.get('session_id'),
                    'completed': item.get('completed',False), 'errors':item.get('errors',[])}
                   for fp in sorted((base/phase_name).glob('*/session.json'))]}
               for phase_name in ['pilot','pilot-r2']],
           'credential_restoration':read(base/'concurrency-state.json')}
    final_rows=[]
    for case in first_phase_cases:
        session, summary = case['session'], case['summary']
        playback=playback_ready(case)
        network=network_ready(case)
        final_rows.append({'case_id':session['case_id'],'session_id':session.get('session_id'),
            'source_session_id':session.get('source_session_id'),'chosen_phase':case['phase'],
            'completed':session.get('completed',False),'playback_ready':playback,'network_ready':network,
            'runtime_ready':summary.get('evidence_ready',False),
            'sent_inputs':session.get('sent_inputs',0),'committed_units':session.get('committed_units',0),
            'audio_duration_s':summary.get('audio_duration_ms',0)/1000,
            'underflow_count':summary.get('predicted_underflow_count') if playback else None,
            'underflow_ms':summary.get('predicted_underflow_ms') if playback else None,
            'max_underflow_ms':summary.get('predicted_underflow_max_ms') if playback else None,
            'network_p95_ms':summary.get('network',{}).get('p95_ms') if network else None,
            'inference_p95_ms':summary.get('audio_inference_to_output',{}).get('p95_ms') if summary.get('evidence_ready') else None,
            'fixture_unavailable':session.get('fixture_unavailable',0),
            'runtime_issue':(case['report'].get('runtime_integrity') or {}).get('reason'),
            'gateway_issue':(case['report'].get('gateway_integrity') or {}).get('reason'),
            'report':str((case['directory']/'report.html').relative_to(base)),
            'errors':session.get('errors',[])})
    final['cases']=final_rows
    (base/'final-results.json').write_text(json.dumps(final,ensure_ascii=False,indent=2)+'\n')
    if final_rows:
        with (base/'final-cases.csv').open('w') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(final_rows[0]));writer.writeheader();writer.writerows(final_rows)
    def number(value):return '未知' if value is None else f'{value:.1f}'
    def second(value):return '未知' if value is None else f'{value:.3f}'
    s=final['first_attempt'];m=s['metrics']
    lines=['# EA 四 Worker 100 条回放结果','',
           f"- 首轮完成：{s['completed_cases']}/{len(wanted)} 条；完整播放证据：{s['playback_evidence_ready_cases']} 条；完整网络证据：{s['network_evidence_ready_cases']} 条；严格完整推理细分证据：{s['runtime_evidence_ready_cases']} 条；断裂未知：{s['unknown_underflow_cases']} 条。",
           f"- 实际最大重叠会话：{s['observed_peak_created_sessions']}；实际 Worker 主机：{len(s['distinct_worker_hosts'])}。",
           f"- 首轮开始：{s['first_attempt_started_utc']}；最后客户端闭合：{s['last_client_closed_utc']}；总墙钟 {s['elapsed_wall_s']/60:.2f} 分钟。",
           f"- Worker 会话分配：`{json.dumps(s['worker_allocation_counts'],ensure_ascii=False)}`。",
           f"- 发送/提交：{s['sent_inputs']}/{s['committed_units']} unit；生成音频长度：{s['audio_duration_s']/60:.2f} 分钟（interrupt 时未必全部播出）。",
           f"- 播放证据内预测断裂：{s['predicted_underflow_count']} 次，合计 {s['predicted_underflow_ms']/1000:.3f} 秒，最大 {s['max_underflow_ms']:.1f}ms；{s['cases_with_underflow']} 条会话出现断裂。",
           '', '| 时间项 | 有效样本 n | P50 ms | P95 ms | P99 ms | 最大 ms |','|---|---:|---:|---:|---:|---:|']
    for key,label in [('network','客户端 ↔ Gateway 路径耗时（含 EA/传输/缓冲）'),('inference_to_output','Worker 处理到音频输出'),('queue_to_output','Worker 显式排队到音频输出'),('server_other','其他服务端时间'),('client_total','Input 发送到音频返回'),('client_input_interval','相邻 Input 发送间隔')]:
        t=m[key];lines.append(f"| {label} | {t['n']} | {number(t['p50_ms'])} | {number(t['p95_ms'])} | {number(t['p99_ms'])} | {number(t['max_ms'])} |")
    lines+=['','## 断裂时长分布','',
            '| 单次断裂阈值 | 次数 | 涉及会话 | 这些断裂合计 ms |',
            '|---|---:|---:|---:|',
            f"| >10ms，全部计数 | {s['predicted_underflow_count']} | {s['cases_with_underflow']} | {s['predicted_underflow_ms']:.1f} |"]
    for threshold in s['underflow_thresholds']:
        lines.append(f"| ≥{threshold['at_least_ms']}ms | {threshold['gap_count']} | {threshold['session_count']} | {threshold['gap_total_ms']:.1f} |")
    outliers=s['client_send_interval_outliers']
    lines += ['', '## 路径延迟复核与发送异常', '',
              '最长三处空泡已核对原始 input_id、unit_index、响应类型/序号及两端自己的单调时钟间隔，匹配完整。45-en-MB 的 input75→76 发送间隔 999.406ms，Gateway 到达间隔 4252.158ms；到 input76 时，相对 input0 的上行延迟已经累积增加 27689.654ms，Worker 处理仍约 613ms。该 input 的路径耗时约 28.5 秒，对应预测空泡为 3.814 秒。现有日志指向到达 Gateway 前的持续积压，不能定位具体 hop；完整推导见 `LONGEST_PATH_AUDIT.md` / `longest-path-audit.json`。', '',
              f"全部 {m['client_input_interval']['n']} 个相邻发送间隔中，>1.2 秒 {outliers['over_1200_ms_count']} 处、>2 秒 {outliers['over_2000_ms_count']} 处；涉及 {', '.join(outliers['case_ids']) or '无'}。"]
    for outlier in outliers['intervals']:
        lines.append(f"- {outlier['case_id']} {outlier['previous_input_id']}→{outlier['next_input_id']}：间隔 {outlier['interval_ms']:.3f}ms；调用 ws.send 前迟到 {number(outlier['lateness_before_ws_send_ms'])}ms，返回记录距计划时刻 {number(outlier['ws_send_completion_minus_deadline_ms'])}ms。随后几个输入追赶发送；该处不涉及最长三处空泡。")
    lines += ['', '发送时间在 ws.send 返回后记录，不能精确定位上述发送写入等待的内部原因，也不包含这次写入等待的全部时间。客户端 I/O、接收调度、socket 缓冲与转发等待也可能影响路径残差，因此不能把所有残差直接归为 EA 网络，更不能等同纯 ping RTT。']
    lines+=['','## 首轮与补跑','']
    for phase in phases:
        t=phase['summary'];lines.append(f"- {phase['phase']}：{t['completed_cases']}/{t['selected_cases']} 完成，{t['playback_evidence_ready_cases']} 份完整播放证据、{t['network_evidence_ready_cases']} 份完整网络证据、{t['runtime_evidence_ready_cases']} 份严格完整推理细分证据，{t['failed_cases']} 失败。")
    if len(phases)>1:
        reconciled=final['reconciled']
        lines += ['', f"补跑只确认记录管道。跨不同尝试可以获得播放 {reconciled['playback_evidence_ready_cases']}、网络 {reconciled['network_evidence_ready_cases']}、严格推理细分 {reconciled['runtime_evidence_ready_cases']} 条的覆盖；JSON 的 reconciled 仅存覆盖，不合并时延分布。本报告主表使用完整首轮，不把不同尝试混算成一次并发压测。"]
    lines += ['', '首轮缺口：68-en 的 backend 轨迹触发 8MiB cap，播放和网络完整，推理细分不能严格计入；73-en 的 Gateway 原生轨迹中途停止且缺 terminal summary，播放完整，网络不能严格计入。73-en 独立补跑完整通过，首轮原件保留。', '',
              '前置 pilot 的首次尝试为 3/4 完成，一条在 EA 建立连接阶段失败，无新 session、无 input；pilot-r2 为 4/4 成功并有四个 Worker 共同重叠 47.70 秒，之后才进入这次正式 100 条。失败尝试不计作零空泡，原件在 pilot/；全部前置尝试状态另见 JSON 的 pilot_history。']
    failed=[a for a in attempts if not a['completed']]
    if failed:
        lines+=['','所有失败尝试均保留：','']
        lines += [f"- {a['phase']}/{a['case_id']}：{'；'.join(a['errors'])}" for a in failed]
    lines+=['','## 口径与交付','',
            '客户端在 Cybertron langfang_train 无 GPU Job。网络项是这台客户端经 EA 到 Gateway 的路径残差，含传输、转发及缓冲，不外推其他地区，也不等于纯网络传播 RTT。输入以每秒一个为目标回放，不继承旧网络抖动；实际发送异常见上节。',
            '', '断裂由真实 API 收发和实际音频样本长度，按前端 200ms 预缓冲和 turn/interrupt 策略预测。连续 SPEAK 内大于 10ms 的缓冲耗尽才计断裂，自然停说不计；没有实测 WebAudio/扬声器。',
            '', '分位数从对应证据门通过会话的音频响应样本计算，不平均每条会话的分位数。播放、网络与推理细分各用自己的完整性门；backend 截断不使已经完整的播放/网络证据失效，Gateway 截断不使完整播放证据失效，也不以模型 cost 冒充缺失 runtime。Worker 阶段计算只截到对应音频输出，模型 `cost_*` 可重叠，不求和。',
            '', '生成音频长度按 payload 样本数统计，遇到 interrupt 未必都播放。JSON 中音频长度与空泡的比例仅作描述，不作为精确真实听感占比；主要看绝对空泡时长和各阈值次数。',
            '', f"历史工具 fixture 命中 {s['fixture_hits']} 次，缺失 {s['fixture_unavailable']} 次；卡片本地确认 {s['local_show_card']} 次。缺失工具结果可能改变模型后续行为，因此这是基础设施时序回放，不是完整外部工具质量评测。",
            '', '总数据：`final-results.json`。每轮索引与逐会话 HTML：'+ '、'.join(f'`{x.name}/index.html`' for x in args.phases)+'。首轮失败和后续补跑没有相互覆盖。',
            '', f"回放/适配器归档 commit：`{final['archive_commit']}`。实际 Jemio diagnostics commit：`{final['diagnostics_provenance'].get('git_head')}`，实际导入的三个源码 SHA256 见 `diagnostics-provenance.json`。这与 `service-snapshot.json` 中部署物料 Jemio `129547f` 的记录范围不同。",
            '', f"临时 Key 并发设置恢复状态：`{final['credential_restoration'].get('restored')}`；详情 `concurrency-state.json`。"]
    (base/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n')
    stories=['# 最长三处预测断裂的时间经过', '',
             '以下时间均以各自 case 的客户端时轴为准。可播音频为已经到达、尚未播完的音频；正在网络中传输的旧包不算可播存量。', '']
    for index, gap in enumerate(s['largest_underflows'][:3], 1):
        stories += [f"## {index}. {gap['case_id']} / {gap['session_id']}", '',
                    f"- {second(gap['input_sent_s'])}s：客户端发送 {gap['next_input_id']}，已收到且尚可播放的音频 {number(gap['received_audio_available_at_input_send_ms'])}ms。",
                    f"- 前一份 {gap['previous_input_id']} 音频于 {second(gap['previous_audio_received_s'])}s 到达，{second(gap['previous_audio_playback_start_s'])}s 开始播放，长度 {number(gap['previous_audio_duration_ms'])}ms。",
                    f"- {gap['previous_audio_depleted_s']:.3f}s：上一份音频耗尽。",
                    f"- {second(gap['next_audio_received_s'])}s：{gap['next_input_id']} 的音频到达，恢复播放；中间预测断裂 {gap['duration_ms']:.1f}ms。", '',
                    '| 对应 input 到音频输出的时间项 | 前一份 ms | 后一份 ms | 变化 ms |',
                    '|---|---:|---:|---:|']
        for label, previous, following in [
                ('客户端 ↔ Gateway 路径耗时（含 EA/传输/缓冲）', gap['previous_network_ms'], gap['next_network_ms']),
                ('Worker 处理到音频输出', gap['previous_inference_to_output_ms'], gap['next_inference_to_output_ms']),
                ('Worker 显式排队到音频输出', gap['previous_queue_to_output_ms'], gap['next_queue_to_output_ms']),
                ('其他服务端时间', gap['previous_server_other_ms'], gap['next_server_other_ms'])]:
            change=following-previous if following is not None and previous is not None else None
            stories.append(f'| {label} | {number(previous)} | {number(following)} | {number(change)} |')
        stories += ['', '后一份 Worker 阶段（截到音频输出）：`' + json.dumps(gap['next_stages_to_output'],ensure_ascii=False) + '`。',
                    '', '逐事件图：`'+gap['report']+'`。', '']
    (base/'GAP_STORIES.md').write_text('\n'.join(stories)+'\n')
    table=[]
    for row in sorted(final_rows,key=lambda x: x['max_underflow_ms'] or -1,reverse=True):
        status='完成' if row['runtime_ready'] else '播放/网络完整，推理截断或缺失' if row['network_ready'] else '播放完整，网络证据不完整' if row['playback_ready'] else '证据不完整' if row['completed'] else '失败'
        case_link='<a href="'+html.escape(row['report'],quote=True)+'">'+html.escape(row['case_id'])+'</a>'
        for attempt in attempts:
            if attempt['case_id']==row['case_id'] and attempt['phase']!=row['chosen_phase']:
                retry_path=str(Path(attempt['report']).relative_to(base))
                case_link+=' <a href="'+html.escape(retry_path,quote=True)+'">补跑</a>'
        values=[case_link,
                html.escape(row['session_id'] or '—'),html.escape(status),str(row['committed_units']),
                number(row['audio_duration_s']),str(row['underflow_count']) if row['underflow_count'] is not None else '未知',
                number(row['underflow_ms']),number(row['max_underflow_ms']),number(row['network_p95_ms']),
                number(row['inference_p95_ms']),str(row['fixture_unavailable'])]
        table.append('<tr>'+''.join('<td>'+value+'</td>' for value in values)+'</tr>')
    overview='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>EA 四 Worker 人评回放总览</title>
<style>body{font:15px system-ui;margin:32px;background:#f8fafc;color:#172033}a{color:#2563eb}table{border-collapse:collapse;background:white;width:100%}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}th{cursor:pointer;position:sticky;top:0;background:#eaf0f9}pre{white-space:pre-wrap;background:white;padding:16px}.stats{display:flex;gap:20px;flex-wrap:wrap}.stats div{background:white;padding:18px;border-radius:12px}.stats b{display:block;font-size:26px}h1{font-size:25px}</style>
<h1>EA 四 Worker 人评回放总览 · 首轮</h1><div class="stats">'''
    for value,label in [(f"{s['completed_cases']}/{len(wanted)}",'正常完成'),
                        (str(s['playback_evidence_ready_cases']),'播放完整'),
                        (str(s['network_evidence_ready_cases']),'网络完整'),
                        (str(s['runtime_evidence_ready_cases']),'推理细分完整'),
                        (f"{s['audio_duration_s']/60:.2f} 分钟",'生成音频长度'),
                        (str(s['predicted_underflow_count']),'预测断裂 >10ms'),
                        (f"{s['predicted_underflow_ms']/1000:.2f} 秒",'预测断裂合计')]:
        overview+='<div><b>'+html.escape(value)+'</b>'+label+'</div>'
    overview+='''</div><p>主表保留全部首轮会话，补跑另附链接；按最大断裂时长排序，点击 Case 查看逐秒音频、缓冲、网络和推理图；点击表头可排序。</p>
<p>真实 API 收发和音频样本长度，按前端 200ms 预缓冲策略预测播放。网络为 Cybertron 无 GPU 客户端经 EA 到 Gateway 的路径耗时，含传输、转发、缓冲和客户端收发调度，不等于 ping RTT。自然停说不计断裂；失败不是零断裂。推理轨迹截断的 case 仍可保留完整播放/网络证据。</p>
<p><a href="FINAL_REPORT.md">完整说明</a> · <a href="GAP_STORIES.md">最长三处断裂经过</a> · <a href="LONGEST_PATH_AUDIT.md">路径延迟复核</a> · <a href="final-cases.csv">逐会话 CSV</a> · <a href="final-results.json">完整 JSON</a></p>
<details><summary>分布与覆盖</summary><pre>'''+html.escape(json.dumps({k:v for k,v in s.items() if k!='largest_underflows'},ensure_ascii=False,indent=2))+'''</pre></details>
    <table id="cases"><thead><tr>'''+''.join('<th>'+x+'</th>' for x in ['Case','新 Session ID','状态','提交 Unit','生成音频秒','断裂次数','断裂合计 ms','最大断裂 ms','网络 P95 ms','处理 P95 ms','工具 fixture 缺失'])+'''</tr></thead><tbody>'''+''.join(table)+'''</tbody></table>
<script>document.querySelectorAll('th').forEach((h,i)=>h.onclick=()=>{const b=document.querySelector('tbody');const d=h.dataset.direction==='up'?-1:1;h.dataset.direction=d===1?'up':'down';[...b.rows].sort((a,c)=>{const x=a.cells[i].textContent,y=c.cells[i].textContent;return d*((x.trim()!==''&&y.trim()!==''&&Number.isFinite(+x)&&Number.isFinite(+y))?(+x-+y):x.localeCompare(y))}).forEach(r=>b.append(r))});</script></html>'''
    (base/'final-index.html').write_text(overview)
    print(json.dumps({k:s[k] for k in ['selected_cases','completed_cases','evidence_ready_cases','predicted_underflow_count','predicted_underflow_ms']},ensure_ascii=False))


if __name__=='__main__':main()
