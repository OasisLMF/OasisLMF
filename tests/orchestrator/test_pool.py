import contextlib
import csv
import faulthandler
import json
import logging
import os
import shutil
import signal
import site
import subprocess
import sys
import time
import warnings
from multiprocessing.connection import Client, Listener

import numpy as np
import psutil
import pytest

from oasislmf.execution.orchestrator import cli, inline, pool
from oasislmf.execution.orchestrator.chain import Chain, ChainSpec
from oasislmf.execution.orchestrator.chunks import make_chunks
from oasislmf.execution.orchestrator.worker import stage_name
from oasislmf.execution.resource_monitor import ORCHESTRATOR_TOOL, ORCHESTRATOR_WORKER_MODULE, ResourceMonitor

from tests.bash_support import bash_available

from .test_chain import FakeFm, FakeGul, FakeSummary, expected_streams, expected_tree_files, make_spec, make_tree_spec, read_tree_files
from .tools.compare_streams import compare_dirs_bytes
from .tools.reference_streams import DEFAULT_GUL_ARGS

TAPS = ['gul', 'il', 'ri']
THIS = 'tests.orchestrator.test_pool'
FAKE_FACTORIES = {'gul': 'tests.orchestrator.test_chain:FakeGul', 'fm': 'tests.orchestrator.test_chain:FakeFm'}
RAISE_EVENT = 13
CRASH_EVENT = 17
HANG_EVENT = 2
FM_RAISE_EVENT = 22
TIMEOUT = 120
STDERR_EVENT = 5


class RaisingGul(FakeGul):
    """Raises on RAISE_EVENT."""

    def process_event(self, event_id, out):
        if event_id == RAISE_EVENT:
            raise ValueError(f'bad event {event_id}')
        super().process_event(event_id, out)


class CrashingGul(FakeGul):
    """Exits the worker process abruptly on CRASH_EVENT, as a segfault would."""

    def process_event(self, event_id, out):
        if event_id == CRASH_EVENT:
            sys.stderr.write('about to crash\n')
            sys.stderr.flush()
            os._exit(3)
        super().process_event(event_id, out)


class SegfaultGul(FakeGul):
    """Crashes the worker process with a segmentation fault on CRASH_EVENT, as a native kernel can."""

    def process_event(self, event_id, out):
        if event_id == CRASH_EVENT:
            faulthandler._sigsegv()
        super().process_event(event_id, out)


class StderrGul(FakeGul):
    """Writes an error line to stderr on STDERR_EVENT and carries on."""

    def process_event(self, event_id, out):
        if event_id == STDERR_EVENT:
            sys.stderr.write('ERROR: something went wrong\n')
            sys.stderr.flush()
        super().process_event(event_id, out)


class WarningGul(FakeGul):
    """Issues a Python warning on STDERR_EVENT, which the stderr guard ignores."""

    def process_event(self, event_id, out):
        if event_id == STDERR_EVENT:
            warnings.warn('this is only a warning', UserWarning)
            sys.stderr.flush()
        super().process_event(event_id, out)


def deprecated_helper():
    """Warns as library deprecations do, about its caller's line (stacklevel=2)."""
    warnings.warn('this helper is deprecated', FutureWarning, stacklevel=2)


class CallerWarningGul(FakeGul):
    """Calls a helper that warns with stacklevel=2 on STDERR_EVENT, and logs on the gulmc manager's logger."""

    def process_event(self, event_id, out):
        if event_id == STDERR_EVENT:
            deprecated_helper()
            logging.getLogger('oasislmf.pytools.gulmc.manager').info('info record of the gul stage')
            logging.getLogger('oasislmf.pytools.gulmc.manager').warning('warning record of the gul stage')
        super().process_event(event_id, out)


class SlowGul(FakeGul):
    """Takes a little time per event, so that a resource monitor sees the worker."""

    def process_event(self, event_id, out):
        time.sleep(0.05)
        super().process_event(event_id, out)


class FailingSetupGul(FakeGul):
    def __init__(self, run_dir, **kwargs):
        raise OSError('cannot open footprint')


class RaisingFm(FakeFm):
    """Raises in the IL step for FM_RAISE_EVENT."""

    def process_block(self, block, gross_out=None, net_out=None):
        values = np.frombuffer(block.tobytes(), dtype=np.int32)
        if self.static_path == 'input' and values[0] == FM_RAISE_EVENT:
            raise RuntimeError('fm kernel failed')
        super().process_block(block, gross_out, net_out)


class HangOrRaiseGul(FakeGul):
    """On HANG_EVENT starts a grandchild process and hangs; on RAISE_EVENT waits for that grandchild, then raises."""

    def process_event(self, event_id, out):
        pid_file = os.path.join(self.run_dir, 'grandchild.pid')
        if event_id == HANG_EVENT:
            child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])
            with open(pid_file + '.tmp', 'w') as f:
                f.write(str(child.pid))
            os.replace(pid_file + '.tmp', pid_file)
            time.sleep(600)
        if event_id == RAISE_EVENT:
            deadline = time.monotonic() + 60
            while not os.path.exists(pid_file) and time.monotonic() < deadline:
                time.sleep(0.05)
            raise ValueError('raised while another worker hangs')
        super().process_event(event_id, out)


@contextlib.contextmanager
def deadline(seconds=TIMEOUT):
    """Fail with TimeoutError instead of hanging, where SIGALRM exists (a no-op elsewhere)."""
    if not hasattr(signal, 'SIGALRM'):
        yield
        return

    def expire(signum, frame):
        raise TimeoutError(f'no result after {seconds} s')

    previous = signal.signal(signal.SIGALRM, expire)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def run_pool(*args, timeout=TIMEOUT, **kwargs):
    """pool.run_chunks under a deadline."""
    with deadline(timeout):
        return pool.run_chunks(*args, **kwargs)


@pytest.fixture
def run_dir(tmp_path):
    path = tmp_path / 'run'
    (path / 'input').mkdir(parents=True)
    return path


def fake_headers():
    return Chain(make_spec(), factories={'gul': FakeGul, 'fm': FakeFm}).headers


def check_fake_outputs(out_dir, chunks, taps=TAPS):
    headers = fake_headers()
    assert sorted(os.listdir(out_dir)) == sorted(f'{tap}_P{k}.bin' for tap in taps for k in range(1, len(chunks) + 1))
    for k, chunk in enumerate(chunks, 1):
        expected = expected_streams([int(e) for e in chunk])
        for tap in taps:
            assert (out_dir / f'{tap}_P{k}.bin').read_bytes() == headers[tap] + expected[tap], (tap, k)


INTERPRETER_HELPERS = ('multiprocessing.resource_tracker', 'multiprocessing.forkserver')


def descendants():
    """Live descendants of the test process, other than the interpreter's multiprocessing helpers.

    Where multiprocessing does not start processes by fork (spawn on macOS and Windows, forkserver on
    Linux from Python 3.14), the first multiprocessing lock the process makes (tqdm makes one for its
    first progress bar) starts a resource tracker that lives as long as the interpreter. A process that
    exits during the scan (seen on Windows, where a terminated worker can still be listed) is gone.
    """
    alive = []
    for proc in psutil.Process().children(recursive=True):
        try:
            if proc.status() == psutil.STATUS_ZOMBIE or any(helper in ' '.join(proc.cmdline()) for helper in INTERPRETER_HELPERS):
                continue
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except psutil.AccessDenied:
            pass
        alive.append(proc)
    return alive


def check_stats_shape(stats, chunks, n_workers):
    assert stats['executor'] == 'pool'
    assert stats['n_workers'] == n_workers
    assert stats['events'] == sum(len(c) for c in chunks)
    assert stats['wall_seconds'] >= stats['setup_seconds'] > 0
    assert [c['chunk'] for c in stats['chunks']] == list(range(1, len(chunks) + 1))
    assert [c['events'] for c in stats['chunks']] == [len(c) for c in chunks]
    assert all(set(c) == {'chunk', 'events', 'seconds', 'worker'} for c in stats['chunks'])
    assert all(0 <= c['worker'] < n_workers and c['seconds'] >= 0 for c in stats['chunks'])
    assert [w['worker'] for w in stats['workers']] == list(range(n_workers))
    assert all({'worker', 'chunks', 'setup_seconds', 'busy_seconds'} <= set(w) for w in stats['workers'])
    assert sum(w['chunks'] for w in stats['workers']) == len(chunks)
    assert stats['setup_seconds'] == max(w['setup_seconds'] for w in stats['workers'])
    for w in stats['workers']:
        mine = [c for c in stats['chunks'] if c['worker'] == w['worker']]
        assert w['chunks'] == len(mine)
        assert w['busy_seconds'] == pytest.approx(sum(c['seconds'] for c in mine))
    json.dumps(stats)


@pytest.mark.parametrize('n_chunks, n_workers', [(5, 2), (2, 4), (4, 1)])
def test_pool_fake_stages_outputs_and_stats(tmp_path, run_dir, n_chunks, n_workers):
    chunks = make_chunks(np.arange(1, 31, dtype=np.int32), n_chunks)
    out_dir = tmp_path / 'out'
    cwd = os.getcwd()
    stats = run_pool(make_spec(str(run_dir)), chunks, out_dir, TAPS, n_workers, factories=FAKE_FACTORIES)
    assert os.getcwd() == cwd
    check_fake_outputs(out_dir, chunks)
    check_stats_shape(stats, chunks, min(n_workers, n_chunks))
    assert len({w['pid'] for w in stats['workers']}) == len(stats['workers'])
    assert descendants() == []


def test_pool_empty_chunks_relative_paths_and_subset_of_taps(tmp_path, run_dir, monkeypatch):
    monkeypatch.chdir(tmp_path)
    chunks = [np.array([3, 1], dtype=np.int32), np.array([], dtype=np.int32), np.array([5], dtype=np.int32)]
    stats = run_pool(make_spec('run'), chunks, 'out', ['il'], 2, factories=FAKE_FACTORIES)
    check_fake_outputs(tmp_path / 'out', chunks, taps=['il'])
    assert (tmp_path / 'out' / 'il_P2.bin').read_bytes() == fake_headers()['il']
    assert stats['events'] == 3


def test_pool_no_chunks_starts_no_worker(tmp_path, run_dir):
    stats = run_pool(make_spec(str(run_dir)), [], tmp_path / 'out', TAPS, 4, factories=FAKE_FACTORIES)
    assert stats['n_workers'] == 0
    assert stats['chunks'] == [] and stats['workers'] == []


def test_pool_rejects_live_factories_and_bad_worker_count(tmp_path, run_dir):
    with pytest.raises(TypeError, match='strings'):
        run_pool(make_spec(str(run_dir)), [[1]], tmp_path / 'out', TAPS, 1, factories={'gul': FakeGul, 'fm': FakeFm})
    with pytest.raises(ValueError):
        run_pool(make_spec(str(run_dir)), [[1]], tmp_path / 'out', TAPS, 0, factories=FAKE_FACTORIES)


def test_pool_workers_pull_and_policy_can_spawn_and_retire(tmp_path, run_dir):
    chunks = make_chunks(np.arange(1, 31, dtype=np.int32), 10)
    seen = {'spawned': False, 'retired': None}
    progress = []

    def policy(p):
        if not seen['spawned'] and p.chunk_stats:
            p.spawn()
            seen['spawned'] = True
        elif seen['spawned'] and seen['retired'] is None and len(p.chunk_stats) >= 3:
            seen['retired'] = p.retire(p.workers[0]).number

    stats = run_pool(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, 1, factories=FAKE_FACTORIES,
                     policy=policy, progress=lambda done, total: progress.append((done, total)))
    check_fake_outputs(tmp_path / 'out', chunks)
    assert stats['n_workers'] == 2
    assert seen['retired'] == 0
    assert sum(w['chunks'] for w in stats['workers']) == 10
    assert progress[-1] == (30, 30)
    assert [d for d, _ in progress] == sorted(d for d, _ in progress)
    assert descendants() == []


class RecordingConn:
    def __init__(self):
        self.sent = []

    def send(self, message):
        self.sent.append(message)


def parked_pool(tmp_path, run_dir, states):
    """A pool with no process behind its workers, in the given states: 'waiting', 'idle' or 'busy'."""
    p = pool.WorkerPool(make_spec(str(run_dir)), [[1], [2]], str(tmp_path / 'out'), TAPS, output_jobs=[], log_dir=str(tmp_path / 'log'))
    p.pending_jobs.append(0)
    for number, state in enumerate(states):
        worker = pool.Worker(number=number, popen=None, log_path='', err_path='', t_spawn=0.0, conn=RecordingConn())
        worker.waiting = state == 'waiting'
        worker.chunk = 1 if state == 'busy' else None
        p.workers.append(worker)
    return p


@pytest.mark.parametrize('states, expected', [(['busy', 'waiting', 'busy'], 1), (['idle', 'busy', 'busy'], 0),
                                              (['busy', 'idle', 'waiting', 'busy'], 2), (['busy', 'busy'], 1)])
def test_pool_retire_prefers_idle_workers_and_stops_a_waiting_one_at_once(tmp_path, run_dir, states, expected):
    p = parked_pool(tmp_path, run_dir, states)
    try:
        worker = p.retire()
        assert worker.number == expected and worker.retire
        if states[expected] == 'waiting':
            assert worker.conn.sent == [{'type': 'stop'}] and worker.stopped and not worker.waiting
        else:
            assert worker.conn.sent == [] and not worker.stopped
        assert all(w.conn.sent == [] for w in p.workers if w is not worker)
    finally:
        p.workers.clear()
        p.close()


@pytest.mark.parametrize('package_root, prepended', [(site.getsitepackages()[0], False), ('checkout', True)])
@pytest.mark.parametrize('pythonpath', [None, 'other'])
def test_pool_worker_pythonpath_has_the_package_root_only_for_a_checkout(tmp_path, run_dir, monkeypatch, package_root, prepended,
                                                                         pythonpath):
    if package_root == 'checkout':
        package_root = str(tmp_path / 'checkout')
    monkeypatch.setattr(pool, 'PACKAGE_ROOT', package_root)
    env = {'X': '1'} if pythonpath is None else {'X': '1', 'PYTHONPATH': pythonpath}
    p = pool.WorkerPool(make_spec(str(run_dir)), [[1]], str(tmp_path / 'out'), TAPS, env=env, log_dir=str(tmp_path / 'log'))
    try:
        worker_env = p._worker_env()
    finally:
        p.close()
    expected = [package_root] if prepended else []
    if pythonpath is not None:
        expected.append(pythonpath)
    if expected:
        assert worker_env['PYTHONPATH'].split(os.pathsep) == expected
    else:
        assert 'PYTHONPATH' not in worker_env
    assert worker_env['X'] == '1'


LATE_READER = """
import os, sys, time
deadline = time.monotonic() + 600
while not os.path.exists(os.environ['GO_FILE']) and time.monotonic() < deadline:
    time.sleep(0.05)
data = sys.stdin.buffer.read() if os.path.exists(os.environ['GO_FILE']) else b'no go'
with open(os.environ['RECEIVED_FILE'] + '.tmp', 'wb') as f:
    f.write(data)
os.replace(os.environ['RECEIVED_FILE'] + '.tmp', os.environ['RECEIVED_FILE'])
"""


def test_pool_spawn_does_not_wait_for_the_worker_to_read_a_config_larger_than_the_pipe(tmp_path, run_dir, monkeypatch):
    """The worker here reads stdin only once spawn has returned, and still gets the whole configuration."""
    (tmp_path / 'late_reader.py').write_text(LATE_READER)
    monkeypatch.setattr(pool, 'WORKER_MODULE', 'late_reader')
    go_file, received_file = tmp_path / 'go', tmp_path / 'received'
    env = {**os.environ, 'PYTHONPATH': str(tmp_path), 'GO_FILE': str(go_file), 'RECEIVED_FILE': str(received_file)}
    spec = ChainSpec(run_dir=str(run_dir), gul={'pad': 'x' * 4_000_000})
    p = pool.WorkerPool(spec, [[1]], str(tmp_path / 'out'), TAPS, env=env, log_dir=str(tmp_path / 'log'))
    try:
        with deadline():
            worker = p.spawn()
        go_file.touch()
        poll_deadline = time.monotonic() + TIMEOUT
        while not received_file.exists() and time.monotonic() < poll_deadline:
            time.sleep(0.05)
        config = json.loads(received_file.read_bytes())
        assert config['worker'] == worker.number
        assert config['spec']['gul'] == {'pad': 'x' * 4_000_000}
    finally:
        p.close()


def test_pool_retiring_every_worker_with_chunks_left_is_an_error(tmp_path, run_dir):
    def policy(p):
        for w in p.workers:
            p.retire(w)

    with pytest.raises(pool.WorkerError, match='chunks left'):
        run_pool(make_spec(str(run_dir)), make_chunks(np.arange(1, 31, dtype=np.int32), 5), tmp_path / 'out', TAPS, 1,
                 factories=FAKE_FACTORIES, policy=policy)
    assert descendants() == []


@pytest.mark.parametrize('n_workers', [1, 3])
def test_pool_stage_exception_stops_run_with_stage_chunk_event(tmp_path, run_dir, n_workers):
    chunks = make_chunks(np.arange(1, 31, dtype=np.int32), 4)
    k = next(i for i, c in enumerate(chunks, 1) if RAISE_EVENT in c)
    with pytest.raises(pool.WorkerError) as info:
        run_pool(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, n_workers,
                 factories={'gul': f'{THIS}:RaisingGul', 'fm': FAKE_FACTORIES['fm']})
    error = info.value
    assert (error.stage, error.chunk, error.event) == ('gul', k, RAISE_EVENT)
    assert error.returncode is not None and error.returncode != 0
    text = str(error)
    assert f'stage gul, chunk {k}, event {RAISE_EVENT}' in text
    assert f'ValueError: bad event {RAISE_EVENT}' in text
    assert 'RaisingGul' in text or 'process_event' in text
    assert descendants() == []


def test_pool_fm_exception_names_fm_step(tmp_path, run_dir):
    chunks = make_chunks(np.arange(1, 31, dtype=np.int32), 3)
    with pytest.raises(pool.WorkerError) as info:
        run_pool(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, 2,
                 factories={'gul': FAKE_FACTORIES['gul'], 'fm': f'{THIS}:RaisingFm'})
    assert info.value.stage == 'il (fm step 1)'
    assert info.value.event == FM_RAISE_EVENT
    assert 'fm kernel failed' in str(info.value)
    assert descendants() == []


def test_pool_setup_failure(tmp_path, run_dir):
    with pytest.raises(pool.WorkerError) as info:
        run_pool(make_spec(str(run_dir)), [[1], [2]], tmp_path / 'out', TAPS, 2,
                 factories={'gul': f'{THIS}:FailingSetupGul', 'fm': FAKE_FACTORIES['fm']})
    assert info.value.stage == 'setup'
    assert 'cannot open footprint' in str(info.value)
    assert descendants() == []


def test_pool_worker_crash_reports_chunk_exit_code_and_stderr(tmp_path, run_dir):
    chunks = make_chunks(np.arange(1, 31, dtype=np.int32), 3)
    k = next(i for i, c in enumerate(chunks, 1) if CRASH_EVENT in c)
    with pytest.raises(pool.WorkerError) as info:
        run_pool(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, 2,
                 factories={'gul': f'{THIS}:CrashingGul', 'fm': FAKE_FACTORIES['fm']})
    assert info.value.chunk == k
    assert info.value.returncode == 3
    assert 'about to crash' in info.value.stderr_tail
    assert 'about to crash' in str(info.value)
    assert descendants() == []


def test_pool_worker_segfault_leaves_a_python_traceback_in_its_stderr(tmp_path, run_dir):
    chunks = make_chunks(np.arange(1, 31, dtype=np.int32), 3)
    k = next(i for i, c in enumerate(chunks, 1) if CRASH_EVENT in c)
    with pytest.raises(pool.WorkerError) as info:
        run_pool(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, 2,
                 factories={'gul': f'{THIS}:SegfaultGul', 'fm': FAKE_FACTORIES['fm']})
    assert info.value.chunk == k
    assert info.value.returncode != 0
    assert 'in process_event' in info.value.stderr_tail
    assert descendants() == []


def test_stderr_errors_ignores_blank_lines_and_python_warnings():
    text = ('\n   \n/x/y.py:12: UserWarning: careful\n  warnings.warn("careful")\n'
            '/x/z.py:3: NumbaPerformanceWarning: slow\nTraceback (most recent call last):\nERROR here\n')
    assert pool.stderr_errors(text) == ['Traceback (most recent call last):', 'ERROR here']
    assert pool.stderr_errors('') == []


def test_pool_stderr_guard_fails_on_an_error_line(tmp_path, run_dir):
    chunks = make_chunks(np.arange(1, 31, dtype=np.int32), 3)
    factories = {'gul': f'{THIS}:StderrGul', 'fm': FAKE_FACTORIES['fm']}
    with pytest.raises(pool.WorkerError) as info:
        run_pool(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, 2, factories=factories, stderr_guard=True,
                 log_dir=str(tmp_path / 'log'))
    assert 'wrote to stderr: ERROR: something went wrong' in str(info.value)
    assert 'ERROR: something went wrong' in info.value.stderr_tail
    assert descendants() == []
    logs = sorted(os.listdir(tmp_path / 'log'))
    assert 'orchestrator_worker_0.err' in logs and 'orchestrator_worker_0.out' in logs

    stats = run_pool(make_spec(str(run_dir)), chunks, tmp_path / 'out2', TAPS, 2, factories=factories, stderr_guard=False)
    check_fake_outputs(tmp_path / 'out2', chunks)
    assert stats['events'] == 30


def worker_env(log_dir, log_level=None):
    """The workers' environment as ``kernel.run_plan`` sets it, without the test suite's log redirection."""
    env = {k: v for k, v in os.environ.items() if k not in ('OASIS_PYTEST_REDIRECT_LOGS', 'OASIS_PYTOOLS_LOG_LEVEL')}
    env['OASIS_PYTOOLS_LOG_DIR'] = str(log_dir)
    if log_level is not None:
        env['OASIS_PYTOOLS_LOG_LEVEL'] = log_level
    return env


def worker_logs(log_dir):
    """Text of the workers' log files (``orchestrator_worker_<n>_<pid>_<uuid>.log``)."""
    return ''.join(p.read_text() for p in sorted(log_dir.glob('orchestrator_worker_*_*_*.log')))


def test_worker_warning_filters_silence_only_the_windows_import_warning():
    """Workers do not repeat the platform warning importing oasislmf gives on Windows, and keep every other warning."""
    code = ('import warnings\n'
            'warnings.warn("oasislmf is not supported on Windows and may not function correctly.", RuntimeWarning)\n'
            'warnings.warn("another runtime warning", RuntimeWarning)\n')
    proc = subprocess.run([sys.executable, *pool.WORKER_WARNING_FILTERS, '-c', code], capture_output=True, text=True, check=True)
    assert 'not supported on Windows' not in proc.stderr
    assert 'another runtime warning' in proc.stderr


@pytest.mark.parametrize('gul', ['WarningGul', 'CallerWarningGul'])
def test_pool_stderr_guard_ignores_warnings(tmp_path, run_dir, gul):
    chunks = make_chunks(np.arange(1, 31, dtype=np.int32), 3)
    log_dir = tmp_path / 'log'
    run_pool(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, 2, stderr_guard=True, log_dir=str(log_dir),
             factories={'gul': f'{THIS}:{gul}', 'fm': FAKE_FACTORIES['fm']}, env=worker_env(log_dir))
    check_fake_outputs(tmp_path / 'out', chunks)
    stderr = ''.join(p.read_text() for p in log_dir.glob('orchestrator_worker_*.err'))
    assert 'Warning' not in stderr
    logs = worker_logs(log_dir)
    assert 'this is only a warning' in logs or 'FutureWarning: this helper is deprecated' in logs
    assert logs.count('finishing process') == 2


@pytest.mark.parametrize('log_level, info_logged', [(None, False), ('INFO', True)])
def test_pool_worker_log_has_stage_records_at_the_log_level(tmp_path, run_dir, log_level, info_logged):
    chunks = make_chunks(np.arange(1, 31, dtype=np.int32), 3)
    log_dir = tmp_path / 'log'
    run_pool(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, 2, stderr_guard=True, log_dir=str(log_dir),
             factories={'gul': f'{THIS}:CallerWarningGul', 'fm': FAKE_FACTORIES['fm']}, env=worker_env(log_dir, log_level))
    logs = worker_logs(log_dir)
    assert 'oasislmf.pytools.gulmc.manager - WARNING - warning record of the gul stage' in logs
    assert ('info record of the gul stage' in logs) == info_logged


def test_pool_worker_log_has_the_failure(tmp_path, run_dir):
    chunks = make_chunks(np.arange(1, 31, dtype=np.int32), 3)
    log_dir = tmp_path / 'log'
    with pytest.raises(pool.WorkerError):
        run_pool(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, 1, log_dir=str(log_dir),
                 factories={'gul': f'{THIS}:RaisingGul', 'fm': FAKE_FACTORIES['fm']}, env=worker_env(log_dir))
    assert f'ValueError: bad event {RAISE_EVENT}' in worker_logs(log_dir)


def test_resource_monitor_reports_pool_workers(tmp_path, run_dir):
    assert ORCHESTRATOR_WORKER_MODULE == pool.WORKER_MODULE
    chunks = make_chunks(np.arange(1, 41, dtype=np.int32), 2)
    monitor = ResourceMonitor(str(tmp_path / 'monitor'), poll_interval=0.1, generate_report=False)
    monitor.start(os.getpid())
    try:
        stats = run_pool(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, 2,
                         factories={'gul': f'{THIS}:SlowGul', 'fm': FAKE_FACTORIES['fm']})
    finally:
        monitor.stop()
    with open(tmp_path / 'monitor' / 'resource_monitor.csv', newline='') as f:
        rows = [row for row in csv.DictReader(f) if row['tool'] == ORCHESTRATOR_TOOL]
    worker_pids = {str(w['pid']) for w in stats['workers']}
    assert worker_pids <= {row['pid'] for row in rows}


def test_pool_failure_terminates_hanging_workers_and_their_children(tmp_path, run_dir):
    chunks = [np.array([1, HANG_EVENT, 3], dtype=np.int32), np.array([4, RAISE_EVENT], dtype=np.int32)]
    t_start = time.monotonic()
    with pytest.raises(pool.WorkerError) as info:
        run_pool(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, 2,
                 factories={'gul': f'{THIS}:HangOrRaiseGul', 'fm': FAKE_FACTORIES['fm']}, kill_grace=2)
    assert time.monotonic() - t_start < 60
    assert (info.value.chunk, info.value.event) == (2, RAISE_EVENT)
    grandchild = int((run_dir / 'grandchild.pid').read_text())
    deadline = time.monotonic() + 10
    while psutil.pid_exists(grandchild) and psutil.Process(grandchild).status() != psutil.STATUS_ZOMBIE and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not psutil.pid_exists(grandchild) or psutil.Process(grandchild).status() == psutil.STATUS_ZOMBIE
    assert descendants() == []


def test_stage_name():
    chain = Chain(make_spec(n_ri=2), factories={'gul': FakeGul, 'fm': FakeFm})
    assert [stage_name(chain, i) for i in (None, 0, 1, 2)] == ['gul', 'il (fm step 1)', 'ri (fm step 2)', 'ri (fm step 3)']


def test_cli_get_executor_pool():
    assert cli.get_executor('pool') is pool


def kernel_spec(kernel_run):
    args = cli.build_parser().parse_args([
        '--run-dir', str(kernel_run.run_dir), '--out-dir', 'unused', f'-S{kernel_run.samples}', *DEFAULT_GUL_ARGS,
        '--il-alloc-rule', str(kernel_run.il_alloc_rule), '--ri-layers', '1', '--ri-alloc-rule', str(kernel_run.ri_alloc_rule),
    ])
    return cli.spec_from_args(args)


def assert_same_streams(dir_a, dir_b, n_chunks):
    results = compare_dirs_bytes(dir_a, dir_b, taps=TAPS)
    assert len(results) == 3 * n_chunks
    assert all(r.ok for r in results), [str(r) for r in results if not r.ok]


@pytest.mark.parametrize('n_chunks, n_workers', [(1, 1), (3, 1), (3, 2), (2, 4), (5, 3)])
def test_pool_kernel_byte_identical_to_reference_and_inline(kernel_run, request, tmp_path, n_chunks, n_workers):
    """Pool and inline streams are byte-identical, and equal to the pytools pipelines' where those can run."""
    spec = kernel_spec(kernel_run)
    chunks = make_chunks(kernel_run.event_ids, n_chunks)
    stats = run_pool(spec, chunks, tmp_path / 'pool', TAPS, n_workers, timeout=600)
    if bash_available():
        assert_same_streams(tmp_path / 'pool', request.getfixturevalue('kernel_reference')(n_chunks), n_chunks)
    inline.run_chunks(spec, chunks, tmp_path / 'inline', TAPS)
    assert_same_streams(tmp_path / 'pool', tmp_path / 'inline', n_chunks)
    check_stats_shape(stats, chunks, min(n_workers, n_chunks))
    assert descendants() == []


TREE_FACTORY_STRINGS = {**FAKE_FACTORIES, 'summary': 'tests.orchestrator.test_chain:FakeSummary',
                        'elt': 'tests.orchestrator.test_chain:FakeElt', 'plt': 'tests.orchestrator.test_chain:FakePlt'}


class RaisingSummary(FakeSummary):
    def process_block(self, block, outs, idx_outs=None):
        if self.run_type == 'il' and np.frombuffer(block.tobytes(), dtype=np.int32)[0] == 2 * FM_RAISE_EVENT + 2:
            raise ValueError('summary failed')
        super().process_block(block, outs, idx_outs)


@pytest.mark.parametrize('n_chunks, n_workers', [(5, 2), (3, 3)])
def test_pool_tree_writes_chunk_files_and_taps(tmp_path, run_dir, n_chunks, n_workers):
    chunks = make_chunks(np.arange(1, 31, dtype=np.int32), n_chunks)
    out_dir = tmp_path / 'out'
    run_pool(make_tree_spec(str(run_dir), n_ri=1), chunks, out_dir, TAPS, n_workers, factories=TREE_FACTORY_STRINGS)
    check_fake_outputs(out_dir, chunks)
    for k, chunk in enumerate(chunks, 1):
        assert read_tree_files(run_dir, k) == expected_tree_files([int(e) for e in chunk], n_ri=1, k=k), k


def test_pool_summary_exception_names_summary_stage(tmp_path, run_dir):
    chunks = make_chunks(np.arange(1, 31, dtype=np.int32), 3)
    with pytest.raises(pool.WorkerError) as info:
        run_pool(make_tree_spec(str(run_dir)), chunks, tmp_path / 'out', [], 2,
                 factories={**TREE_FACTORY_STRINGS, 'summary': f'{THIS}:RaisingSummary'})
    assert info.value.stage == 'summary il'
    assert info.value.event == FM_RAISE_EVENT
    assert 'summary failed' in str(info.value)
    assert descendants() == []


@pytest.mark.parametrize('executor', ['inline', 'pool'])
def test_chunk_numbers_run_only_those_chunks(tmp_path, run_dir, executor):
    chunks = make_chunks(np.arange(1, 31, dtype=np.int32), 4)
    out_dir = tmp_path / 'out'
    if executor == 'pool':
        stats = run_pool(make_spec(str(run_dir)), chunks, out_dir, TAPS, 4, factories=FAKE_FACTORIES, chunk_numbers=[3, 1])
        assert stats['n_workers'] == 2
        assert descendants() == []
    else:
        stats = inline.run_chunks(make_spec(str(run_dir)), chunks, out_dir, TAPS, factories={'gul': FakeGul, 'fm': FakeFm},
                                  chunk_numbers=[3, 1])
    assert sorted(c['chunk'] for c in stats['chunks']) == [1, 3]
    assert stats['events'] == len(chunks[0]) + len(chunks[2])
    assert sorted(os.listdir(out_dir)) == sorted(f'{tap}_P{k}.bin' for tap in TAPS for k in (1, 3))
    selected = tmp_path / 'selected'
    selected.mkdir()
    for name in os.listdir(out_dir):
        shutil.copy(out_dir / name, selected / name.replace('_P3', '_P2'))
    check_fake_outputs(selected, [chunks[0], chunks[2]])


@pytest.mark.parametrize('chunk_numbers', [[0], [5], [1, 1]])
def test_chunk_numbers_are_checked(tmp_path, run_dir, chunk_numbers):
    chunks = make_chunks(np.arange(1, 9, dtype=np.int32), 4)
    with pytest.raises(ValueError, match='chunk_numbers'):
        run_pool(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, 1, factories=FAKE_FACTORIES, chunk_numbers=chunk_numbers)
    with pytest.raises(ValueError, match='chunk_numbers'):
        inline.run_chunks(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, factories={'gul': FakeGul, 'fm': FakeFm},
                          chunk_numbers=chunk_numbers)


def test_pool_progress_messages_count_every_event_once(tmp_path, run_dir):
    chunks = make_chunks(np.arange(1, 31, dtype=np.int32), 3)
    calls = []
    stats = run_pool(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, 2, factories=FAKE_FACTORIES, progress_interval=0,
                     progress=lambda done, total: calls.append((done, total)), log_dir=str(tmp_path / 'logs'))
    assert calls[-1] == (30, 30)
    assert [d for d, _ in calls] == sorted(d for d, _ in calls)
    assert len(calls) > len(chunks)
    assert sorted(os.listdir(tmp_path / 'logs')) == sorted(f'orchestrator_worker_{w["worker"]}.{ext}'
                                                           for w in stats['workers'] for ext in ('err', 'out'))


class ExitedPopen:
    """Stands for a worker process that has exited with ``returncode``."""

    def __init__(self, returncode):
        self.returncode = returncode
        self.pid = 4242
        self.stdin = None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode


class ResetConnection:
    """A connection whose peer has gone: sending raises as a send to a worker that has just died does."""
    closed = False

    def send(self, message):
        raise ConnectionResetError(104, 'Connection reset by peer')

    def close(self):
        self.closed = True


@contextlib.contextmanager
def bare_pool(tmp_path, run_dir, *workers, **options):
    """A pool with no process started, holding ``workers``; closed afterwards.

    Yields:
        pool.WorkerPool: the pool.
    """
    p = pool.WorkerPool(make_spec(str(run_dir)), [[1], [2]], str(tmp_path / 'out'), TAPS, log_dir=str(tmp_path / 'log'), **options)
    p.workers.extend(workers)
    try:
        yield p
    finally:
        p.workers.clear()
        p.close()


def socket_pair():
    """Two ends of a TCP connection as the pool's listener makes them: ``(accepted, client)``."""
    with Listener(('127.0.0.1', 0), family='AF_INET') as listener:
        client = Client(listener.address, family='AF_INET')
        return listener.accept(), client


def exited_worker(tmp_path, returncode, **state):
    return pool.Worker(number=0, popen=ExitedPopen(returncode), log_path='', err_path=str(tmp_path / 'no.err'), t_spawn=0.0, **state)


@pytest.mark.parametrize('hello', ['eof', 'silent', 'not a dict', {'type': 'ready'}, {'type': 'hello', 'worker': 5},
                                   {'type': 'hello', 'worker': '0'}, 'taken'])
def test_pool_ignores_connections_without_a_valid_hello(tmp_path, run_dir, hello):
    worker = pool.Worker(number=0, popen=None, log_path='', err_path='', t_spawn=0.0)
    taken = object()
    if hello == 'taken':
        worker.conn = taken
        hello = {'type': 'hello', 'worker': 0, 'pid': 1}
    ours, theirs = socket_pair()
    if hello == 'eof':
        theirs.close()
    elif hello != 'silent':
        theirs.send(hello)
    with bare_pool(tmp_path, run_dir, worker, kill_grace=0.1) as p:
        p._register(ours)
        assert ours.closed
        assert worker.conn in (None, taken) and worker.pid is None


def test_pool_registers_a_worker_from_its_hello(tmp_path, run_dir):
    worker = pool.Worker(number=1, popen=None, log_path='', err_path='', t_spawn=0.0)
    ours, theirs = socket_pair()
    theirs.send({'type': 'hello', 'worker': 1, 'pid': 99})
    with bare_pool(tmp_path, run_dir, pool.Worker(number=0, popen=None, log_path='', err_path='', t_spawn=0.0), worker) as p:
        p._register(ours)
        assert worker.conn is ours and worker.pid == 99 and p.workers[0].conn is None
    ours.close()
    theirs.close()


def test_pool_worker_exit_raises_the_error_it_sent_before_registering(tmp_path, run_dir):
    worker = exited_worker(tmp_path, 1, chunk=2)
    ours, theirs = socket_pair()
    theirs.send({'type': 'hello', 'worker': 0, 'pid': 4242})
    theirs.send({'type': 'error', 'stage': 'gul', 'chunk': 2, 'event': 7, 'error': 'ValueError: bad', 'traceback': 'Traceback'})
    with bare_pool(tmp_path, run_dir, worker) as p:
        p._accepted.put(ours)
        with pytest.raises(pool.WorkerError) as info:
            p._check_exits()
    assert (info.value.stage, info.value.chunk, info.value.event, info.value.returncode) == ('gul', 2, 7, 1)
    assert 'ValueError: bad' in str(info.value) and info.value.stderr_tail == ''
    ours.close()
    theirs.close()


@pytest.mark.parametrize('returncode, stopped, killed, error', [(0, False, False, 'exited before it was told to stop'),
                                                                (3, True, False, 'exited'), (0, True, False, None),
                                                                (-9, False, True, None)])
def test_pool_check_exits(tmp_path, run_dir, returncode, stopped, killed, error):
    worker = exited_worker(tmp_path, returncode, stopped=stopped, killed=killed)
    with bare_pool(tmp_path, run_dir, worker) as p:
        if error is None:
            p._check_exits()
        else:
            with pytest.raises(pool.WorkerError, match=error):
                p._check_exits()


@pytest.mark.parametrize('pending, chunk', [(True, 1), (False, None)])
def test_pool_send_to_a_dead_worker_is_a_worker_error(tmp_path, run_dir, pending, chunk):
    (tmp_path / 'dead.err').write_text('Fatal Python error: Segmentation fault\n')
    worker = pool.Worker(number=0, popen=ExitedPopen(-11), log_path='', err_path=str(tmp_path / 'dead.err'), t_spawn=0.0,
                         conn=ResetConnection())
    with bare_pool(tmp_path, run_dir, worker) as p:
        if not pending:
            p.pending.clear()
        with pytest.raises(pool.WorkerError, match='pool worker 0 .* closed its connection') as info:
            p._dispatch(worker)
    assert (info.value.worker, info.value.chunk, info.value.returncode) == (0, chunk, -11)
    assert 'Segmentation fault' in info.value.stderr_tail and worker.conn.closed


def test_pool_unexpected_message_is_a_worker_error(tmp_path, run_dir):
    with bare_pool(tmp_path, run_dir, exited_worker(tmp_path, 0)) as p:
        with pytest.raises(pool.WorkerError, match='unexpected message'):
            p._handle(p.workers[0], {'type': 'bogus'})


def test_pool_terminates_a_stopped_worker_that_does_not_exit(tmp_path, run_dir):
    popen = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])
    worker = pool.Worker(number=0, popen=popen, log_path='', err_path='', t_spawn=0.0, stopped=True,
                         t_stop=time.perf_counter() - pool.STOP_TIMEOUT - 1)
    with bare_pool(tmp_path, run_dir, worker, kill_grace=2.0) as p:
        p._check_exits()
        assert worker.killed and popen.poll() is not None
        p._check_exits()


IGNORE_TERM = 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); '


@pytest.mark.skipif(sys.platform == 'win32', reason='SIGTERM cannot be ignored on Windows')
def test_terminate_kills_processes_that_ignore_sigterm(tmp_path):
    grandchild = IGNORE_TERM + 'print(flush=True); time.sleep(600)'
    child = (IGNORE_TERM + 'import subprocess, sys; '
             f'g = subprocess.Popen([sys.executable, "-c", {grandchild!r}], stdout=subprocess.PIPE); '
             'g.stdout.readline(); print(g.pid, flush=True); time.sleep(600)')
    popen = subprocess.Popen([sys.executable, '-c', child], stdout=subprocess.PIPE)
    grandchild_pid = int(popen.stdout.readline())
    popen.stdout.close()
    t_start = time.monotonic()
    pool._terminate([popen], grace=0.5)
    assert popen.returncode == -signal.SIGKILL
    assert not psutil.pid_exists(grandchild_pid) or psutil.Process(grandchild_pid).status() == psutil.STATUS_ZOMBIE
    assert time.monotonic() - t_start < 10
