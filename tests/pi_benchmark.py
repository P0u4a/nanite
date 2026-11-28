"""One read-only coding-agent task through real Pi; optionally compare two Nanite builds."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess as sp
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'clients'))
from nnt1 import Message, Nanite

PROMPT = ('Use the read tool to open manifest.txt. Then use read on the release config file named by the '
          'manifest. From that config, report the deployment port and release label in one sentence. Do not guess.')
SYSTEM = 'You are a concise coding assistant. Read the requested files in order, then give the user the requested values.'


class RUsage(C.Structure):
    # mach rusage_info_v0, from <sys/resource.h>; includes process physical footprint.
    _fields_ = [('uuid', C.c_uint8 * 16)] + [(s, C.c_uint64) for s in (
        'user', 'system', 'package_wakeups', 'idle_wakeups', 'pageins', 'wired',
        'resident', 'footprint', 'start', 'exit')]


def memory_sampler(pid, stop, samples):
    probe = C.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage
    probe.argtypes = [C.c_int, C.c_int, C.POINTER(RUsage)]
    probe.restype = C.c_int
    while not stop.is_set():
        usage = RUsage()
        if probe(pid, 0, C.byref(usage)) == 0:
            samples.append((usage.resident, usage.footprint))
        stop.wait(0.025)


def run_trial(cfg, binary, directory, trial):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    trace = directory / f'trace-{trial}.jsonl'
    env = dict(os.environ, NANITE_PORT=str(port), NANITE_TRACE_FILE=str(trace))
    common = [cfg.pi, '--mode', 'json', '--no-session', '--no-extensions', '--no-context-files',
              '--no-mcp', '--no-skills', '--no-prompt-templates', '--no-approve',
              '-e', str(ROOT / 'clients/pi/index.ts'), '-e', str(ROOT / 'tests/pi_trace.ts'),
              '--model', f'nanite/{cfg.model_id}', '--tools', 'read', '--thinking', cfg.thinking, '--system-prompt', SYSTEM]
    cmd = [binary, 'serve', '--max-seq', str(cfg.context), '--port', str(port)]
    if cfg.model:
        cmd.extend(['--model', cfg.model])
    with sp.Popen(cmd, stdout=sp.PIPE, stderr=sp.STDOUT, text=True) as server:
        try:
            for line in server.stdout:
                if 'Listening on' in line:
                    break
            else:
                raise RuntimeError('Nanite did not start')
            with Nanite(port, timeout=10) as warm:
                # Warm the GPU pipelines with a different prefix, not the benchmark transcript.
                warm.complete([Message('user', 'Reply with a short greeting.')], max_tokens=16, thinking=False)
            samples = []
            stop = threading.Event()
            collector = threading.Thread(target=memory_sampler, args=(server.pid, stop, samples))
            collector.start()
            start = time.monotonic()
            try:
                run = sp.run([*common, PROMPT], cwd=directory, env=env, capture_output=True, text=True, timeout=90, check=True)
            finally:
                wall_ms = (time.monotonic() - start) * 1000
                stop.set()
                collector.join()
            events = [json.loads(s) for s in run.stdout.split('\n') if s]
            assistant = [e['message'] for e in events if e.get('type') == 'message_end' and e['message']['role'] == 'assistant']
            errors = [m.get('errorMessage') for m in assistant if m['stopReason'] in ('error', 'aborted')]
            if errors or not assistant:
                raise AssertionError((errors, run.stderr))
            reads = [e for e in events if e.get('type') == 'tool_execution_end']
            assert len(reads) == 2 and all(r['toolName'] == 'read' and not r['isError'] for r in reads), reads
            opened = [Path(e['args']['path']) for e in events if e.get('type') == 'tool_execution_start']
            assert len(opened) == 2 and [(directory / p).resolve() for p in opened] == [
                directory / 'manifest.txt', directory / 'deploy/release.ini'], opened
            answer = ''.join(b['text'] for b in assistant[-1]['content'] if b['type'] == 'text')
            assert '4187' in answer and 'cobalt-37' in answer, answer
            timings = [json.loads(line) for line in trace.read_text().splitlines()]
            assert len(timings) == len(assistant) == 3 and timings[0]['cached'] == 0 and timings[-1]['cached'] > 0, timings
            for t, a in zip(timings, assistant):
                u = a['usage']
                assert (t['prompt'], t['cached'], t['generated']) == (u['input'] + u['cacheRead'], u['cacheRead'], u['output'])
                assert t['firstMs'] is not None
            # Exercise Pi's AbortSignal via the adapter, then verify the worker is available.
            abort = sp.run([*common, 'Count from 1 to 1000, one number per line.'], cwd=directory,
                           env=dict(env, NANITE_TRACE_ABORT='1'), capture_output=True, text=True, timeout=20, check=True)
            assert any(e.get('message', {}).get('stopReason') == 'aborted'
                       for e in map(json.loads, filter(None, abort.stdout.split('\n')))), abort.stderr
            start = time.monotonic()
            with Nanite(port, timeout=3) as probe:
                assert probe.count([Message('user', 'Hi')]) > 0
            recovery_ms = (time.monotonic() - start) * 1000
            if not samples:
                raise RuntimeError('Could not sample Nanite memory')
            return {'wallMs': wall_ms, 'turns': timings, 'peakSampledRSSMiB': max(r for r, _ in samples) / 2**20,
                    'peakSampledFootprintMiB': max(f for _, f in samples) / 2**20, 'postAbortProbeMs': recovery_ms,
                    'toolCalls': len(reads), 'passed': True}
        except Exception:
            server.terminate()
            rest, _ = server.communicate(timeout=5)
            if rest:
                print(rest, file=sys.stderr)
            raise
        finally:
            if server.poll() is None:
                server.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=lambda s: Path(s).resolve())
    parser.add_argument('--baseline', type=lambda s: Path(s).resolve())
    parser.add_argument('--model', type=lambda s: Path(s).resolve())
    parser.add_argument('--model-id', default='gemma4-e4b', choices=['gemma4-e4b', 'lfm3-1.7b'])
    parser.add_argument('--context', type=int, default=16384)
    parser.add_argument('--pi', default='pi')
    parser.add_argument('--thinking', default='off', choices=['off', 'low'])
    parser.add_argument('--trials', type=int, default=3)
    cfg = parser.parse_args()
    if cfg.trials < 1:
        parser.error('--trials must be positive')
    builds = {'arena' if cfg.baseline else 'nanite': cfg.binary}
    if cfg.baseline:
        builds['baseline'] = cfg.baseline
    results = {label: [] for label in builds}
    with tempfile.TemporaryDirectory(prefix='nanite-pi-bench-') as path:
        d = Path(path).resolve()
        (d / 'manifest.txt').write_text('release_config=deploy/release.ini\n')
        (d / 'deploy').mkdir()
        (d / 'deploy/release.ini').write_text('[release]\nport=4187\nlabel=cobalt-37\n\n# Build profile defaults\n' +
                                             ''.join(f'profile_{i:03d}=standard\n' for i in range(96)))
        for i in range(cfg.trials):
            order = list(builds) if i % 2 == 0 else list(reversed(builds))
            for label in order:
                result = run_trial(cfg, builds[label], d, f'{label}-{i}')
                results[label].append(result)
                print(json.dumps({'build': label, 'trial': i + 1, **result}), flush=True)
    for label, trials in results.items():
        median = statistics.median
        print(json.dumps({'build': label, 'trialsPassed': len(trials),
                          'medianFirstMsByTurn': [median(t['turns'][i]['firstMs'] for t in trials) for i in range(3)],
                          'medianPrefillMsByTurn': [median(t['turns'][i]['prefillMs'] for t in trials) for i in range(3)],
                          'medianWallMs': median(t['wallMs'] for t in trials),
                          'medianPostAbortProbeMs': median(t['postAbortProbeMs'] for t in trials),
                          'maxSampledFootprintMiB': max(t['peakSampledFootprintMiB'] for t in trials)}), flush=True)


if __name__ == '__main__':
    main()
