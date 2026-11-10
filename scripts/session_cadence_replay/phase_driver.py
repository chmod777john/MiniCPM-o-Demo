#!/usr/bin/env python3
"""Run one bounded replay phase and render completed sessions incrementally."""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', required=True)
    parser.add_argument('--phase', choices=['pilot', 'full'], required=True)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--api-key-file', required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'driver-state.json').exists():
        raise RuntimeError('phase directory already has a driver; use a new directory')
    env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    command = [sys.executable, '-u', str(here / 'replay_benchmark.py'),
               '--selection', args.selection, '--phase', args.phase,
               '--out-dir', str(out), '--api-key-file', args.api_key_file,
               '--concurrency', '4']
    state = {'phase': args.phase, 'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
             'client_location': 'Cybertron CPU Job in langfang_train; measured path is this client -> EA -> Gateway',
             'max_concurrent_sessions': 4, 'reports': {}, 'finished': False}
    with (out / 'replay.log').open('a') as replay_log, (out / 'report-generation.log').open('a') as report_log:
        process = subprocess.Popen(command, env=env, stdout=replay_log, stderr=subprocess.STDOUT)
        state['runner_pid'] = process.pid

        def stop(signum, frame):
            process.send_signal(signum)
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)

        def render(force=False):
            changed = False
            for session_file in sorted(out.glob('*/session.json')):
                case = session_file.parent
                previous = state['reports'].get(case.name, {})
                if previous.get('evidence_ready') or previous.get('terminal_failure'):
                    continue
                if not force and previous.get('attempts', 0):
                    continue
                result = subprocess.run([sys.executable, str(here / 'report_adapter.py'),
                                         str(case), '--out', str(case / 'report.html')],
                                        env=env, stdout=report_log, stderr=subprocess.STDOUT)
                summary_path = case / 'report.summary.json'
                summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
                session = json.loads(session_file.read_text())
                state['reports'][case.name] = {'returncode': result.returncode,
                    'attempts': previous.get('attempts', 0) + 1,
                    'evidence_ready': bool(summary.get('evidence_ready')),
                    'terminal_failure': not session.get('completed', False),
                    'session_id': session.get('session_id')}
                print(json.dumps({'case': case.name, 'report': state['reports'][case.name]}, ensure_ascii=False), flush=True)
                changed = True
            if changed:
                subprocess.run([sys.executable, str(here / 'build_index.py'), str(out)],
                               env=env, stdout=report_log, stderr=subprocess.STDOUT, check=True)
                write_json(out / 'driver-state.json', state)

        write_json(out / 'driver-state.json', state)
        while process.poll() is None:
            render()
            time.sleep(3)
        for attempt in range(4):
            render(force=True)
            pending = [name for name, data in state['reports'].items()
                       if not data.get('evidence_ready') and not data.get('terminal_failure')]
            if not pending:
                break
            if attempt < 3:
                time.sleep(5)
        state.update(finished=True, runner_returncode=process.returncode,
                     finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        write_json(out / 'driver-state.json', state)
        return process.returncode


if __name__ == '__main__':
    raise SystemExit(main())
