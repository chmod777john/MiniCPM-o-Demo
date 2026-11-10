#!/usr/bin/env python3
"""Collect actual replay results and link each existing cadence HTML."""
import argparse
import csv
import html
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def percentile(values, q):
    values = sorted(float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    if not values:
        return None
    index = (len(values) - 1) * q
    low = int(index)
    return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (index - low)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    rows, network, server, inference, queue, total, other = [], [], [], [], [], [], []
    for case in sorted(directory.iterdir()):
        if not case.is_dir() or not (case / 'session.json').exists():
            continue
        session = read(case / 'session.json')
        summary = read(case / 'report.summary.json')
        report = read(case / 'report.json')
        for response in report.get('response_latencies', []) if summary.get('evidence_ready') else []:
            if not response.get('has_audio'):
                continue
            network.append(response.get('network_ms'))
            server.append(response.get('server_ms'))
            runtime = response.get('runtime') or {}
            inference.append(runtime.get('inference_to_output_ms'))
            queue.append(runtime.get('queue_to_output_ms'))
            total.append(response.get('total_ms'))
            other.append(runtime.get('server_other_ms'))
        rows.append({
            'case_id': session.get('case_id', case.name),
            'session_id': session.get('session_id'),
            'source_session_id': session.get('source_session_id'),
            'completed': session.get('completed', False),
            'evidence_ready': summary.get('evidence_ready', False),
            'sent_inputs': session.get('sent_inputs', 0),
            'committed_units': session.get('committed_units', 0),
            'audio_duration_s': summary.get('audio_duration_ms', 0) / 1000,
            'underflow_count': summary.get('predicted_underflow_count'),
            'underflow_ms': summary.get('predicted_underflow_ms'),
            'max_underflow_ms': summary.get('predicted_underflow_max_ms'),
            'network_p95_ms': (summary.get('network') or {}).get('p95_ms'),
            'inference_p95_ms': (summary.get('audio_inference_to_output') or {}).get('p95_ms'),
            'fixture_hits': session.get('fixture_hits', 0),
            'fixture_unavailable': session.get('fixture_unavailable', 0),
            'audio_payloads_measured': summary.get('audio_payloads_measured', 0),
            'errors': session.get('errors', []),
            'report': f'{case.name}/report.html' if (case / 'report.html').exists() else None,
        })
    valid = [r for r in rows if r['evidence_ready']]
    audio_s = sum(r['audio_duration_s'] for r in valid)
    underflow_ms = sum(r['underflow_ms'] or 0 for r in valid)
    overall = {
        'finished_sessions': len(rows),
        'completed_sessions': sum(r['completed'] for r in rows),
        'reports_with_full_evidence': sum(r['evidence_ready'] for r in rows),
        'failed_sessions': sum(not r['completed'] for r in rows),
        'completed_without_audio': sum(r['completed'] and not r['audio_payloads_measured'] for r in rows),
        'audio_duration_s': audio_s,
        'predicted_underflow_count': sum(r['underflow_count'] or 0 for r in valid),
        'predicted_underflow_ms': underflow_ms,
        'sessions_with_predicted_underflow': sum(bool(r['underflow_count']) for r in valid),
        'max_predicted_underflow_ms': max((r['max_underflow_ms'] or 0 for r in valid), default=None),
        'underflows_per_audio_minute': sum(r['underflow_count'] or 0 for r in valid) / (audio_s / 60) if audio_s else None,
        'underflow_share_audio_plus_gaps': underflow_ms / (audio_s * 1000 + underflow_ms) if audio_s else None,
        'network_p50_ms': percentile(network, .5),
        'network_p95_ms': percentile(network, .95),
        'server_p95_ms': percentile(server, .95),
        'inference_p95_ms': percentile(inference, .95),
        'queue_p95_ms': percentile(queue, .95),
        'client_total_p95_ms': percentile(total, .95),
        'server_other_p95_ms': percentile(other, .95),
        'audio_response_samples': len(total),
        'fixture_hits': sum(r['fixture_hits'] for r in rows),
        'fixture_unavailable': sum(r['fixture_unavailable'] for r in rows),
        'client_location': 'Cybertron langfang_train CPU Job -> EA -> Gateway; not a measurement of every user region',
        'latency_scope': 'full-evidence sessions only; quantiles pool audio-response values, not case percentiles',
        'underflow_scope': 'full-evidence sessions only; failures and missing evidence remain unknown',
    }
    (directory / 'results.json').write_text(json.dumps({'summary': overall, 'cases': rows}, ensure_ascii=False, indent=2) + '\n')
    if rows:
        with (directory / 'results.csv').open('w') as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    def fmt(value):
        return '—' if value is None else f'{value:.1f}'
    cells = []
    for row in rows:
        case = html.escape(str(row['case_id']))
        if row['report']:
            case = '<a href="' + html.escape(row['report'], quote=True) + '">' + case + '</a>'
        status = '完整' if row['evidence_ready'] else '证据不完整' if row['completed'] else '请求失败'
        values = [case, html.escape(str(row['session_id'] or '—')), status,
                  str(row['committed_units']) + '/' + str(row['sent_inputs']), fmt(row['audio_duration_s']),
                  str(row['underflow_count']) if row['underflow_count'] is not None else '—',
                  fmt(row['underflow_ms']), fmt(row['max_underflow_ms']),
                  fmt(row['network_p95_ms']), fmt(row['inference_p95_ms']),
                  html.escape('; '.join(row['errors']))]
        cells.append('<tr>' + ''.join('<td>' + v + '</td>' for v in values) + '</tr>')
    document = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>EA 四 Worker 回放报告</title>
<style>body{font:15px system-ui;margin:32px;background:#f8fafc;color:#172033}a{color:#2563eb}table{border-collapse:collapse;background:white;width:100%}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}td:last-child{max-width:300px;overflow-wrap:anywhere}pre{white-space:pre-wrap;background:white;padding:16px}h1{font-size:25px}</style>
<h1>EA 四 Worker 回放报告</h1><p>真实 API 收发与音频长度，按前端播放策略预测缓冲和断裂。自然停说、首次等待和结束后的空白单列；点击 case 查看时间图。</p>
<p>网络为 Cybertron 无 GPU 客户端经 EA 到 Gateway 的往返残差；推理与排队来自同一会话的服务端轨迹。工具使用历史结果与本地卡片确认。失败和证据不完整的请求不计作零断裂；总指标仅汇总完整证据的会话。</p><pre>''' + html.escape(json.dumps(overall, ensure_ascii=False, indent=2)) + '''</pre>
<table><thead><tr>''' + ''.join('<th>' + x + '</th>' for x in ['Case','新会话 ID','证据','完成/发送 Unit','音频秒','断裂次数','断裂总毫秒','最大断裂毫秒','网络 P95毫秒','推理 P95毫秒','错误']) + '</tr></thead><tbody>' + ''.join(cells) + '</tbody></table></html>'
    (directory / 'index.html').write_text(document)
    print(json.dumps(overall, ensure_ascii=False))


if __name__ == '__main__':
    main()
