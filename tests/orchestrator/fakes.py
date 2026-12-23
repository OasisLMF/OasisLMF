"""Fake stages and helpers shared by the orchestrator tests.

The fake stages compute simple, checkable functions of the event ids (see each class), and the ``expected_*``
functions give what a chain of them writes. Pool workers import the fakes by ``'tests.orchestrator.fakes:<name>'``
strings (``FAKE_FACTORIES``), so this is a plain module rather than a test module.
"""
import contextlib
import csv
import faulthandler
import logging
import os
import signal
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import psutil

from oasislmf.execution.orchestrator import pool
from oasislmf.execution.orchestrator.chain import Chain, build_chain_spec
from oasislmf.execution.resource_monitor import ORCHESTRATOR_TOOL

TAPS = ['gul', 'il', 'ri']
FAKES = 'tests.orchestrator.fakes'
"""This module, as factory import strings name it for the pool's workers."""
FAKE_FACTORIES = {'gul': f'{FAKES}:FakeGul', 'fm': f'{FAKES}:FakeFm'}
RAISE_EVENT = 13
CRASH_EVENT = 17
HANG_EVENT = 2
FM_RAISE_EVENT = 22
TIMEOUT = 120
STDERR_EVENT = 5


EMPTY_GUL_EVENTS = (5, 10)


class FakeGul:
    """Writes the int32 pair (event_id, 10 * event_id) in two writes; nothing for EMPTY_GUL_EVENTS."""

    def __init__(self, run_dir, sample_size=1, **kwargs):
        self.run_dir = run_dir
        self.kwargs = kwargs
        self.header = np.array([1, sample_size], dtype=np.int32).tobytes()
        self.events = []
        self.cwd = []
        self.closed = False

    def process_event(self, event_id, out):
        self.events.append(int(event_id))
        self.cwd.append(os.getcwd())
        if event_id in EMPTY_GUL_EVENTS:
            return
        out.write(np.array([event_id], dtype=np.int32))
        out.write(np.array([10 * event_id], dtype=np.int32).tobytes())

    def close(self):
        self.closed = True


class FakeFm:
    """gross = values * 2 + rule, net = values * 3 + rule; writes nothing for an input whose first value is 7 (mod 100)."""

    def __init__(self, input_header, allocation_rule, static_path='input', gross=True, net=False, **kwargs):
        self.input_header = input_header
        self.allocation_rule = allocation_rule
        self.static_path = static_path
        self.gross = gross
        self.net = net
        self.kwargs = kwargs
        self.header = np.array([2, allocation_rule], dtype=np.int32).tobytes() + static_path.encode()
        self.calls = []
        self.closed = False

    def process_block(self, block, gross_out=None, net_out=None):
        assert block.dtype == np.int8
        assert gross_out is None or self.gross
        assert net_out is None or self.net
        self.calls.append((block.tobytes(), gross_out is not None, net_out is not None))
        values = np.frombuffer(block.tobytes(), dtype=np.int32)
        if values[0] % 100 == 7:
            return
        if gross_out is not None:
            gross_out.write(values * 2 + self.allocation_rule)
        if net_out is not None:
            net_out.write(values * 3 + self.allocation_rule)

    def close(self):
        self.closed = True


FACTORIES = {'gul': FakeGul, 'fm': FakeFm}


def expected_streams(event_ids, il_rule=2, ri_rules=(3,)):
    """Reference implementation of the fake pipeline gul | fm(il) | fm(ri_1) -n | ... for each tap."""
    out = {'gul': b'', 'il': b'', 'ri': b''}
    for e in event_ids:
        if e in EMPTY_GUL_EVENTS:
            continue
        values = np.array([e, 10 * e], dtype=np.int32)
        out['gul'] += values.tobytes()
        if values[0] % 100 == 7:
            continue
        values = values * 2 + il_rule
        out['il'] += values.tobytes()
        ri_bytes = b''
        for rule in ri_rules:
            if values[0] % 100 == 7:
                ri_bytes = b''
                break
            values = values * 3 + rule
            ri_bytes = values.tobytes()
        out['ri'] += ri_bytes
    return out


def ri_path(i):
    """Static path of RI step i, as the cli and the planner build it (os.sep)."""
    return os.path.join('input', f'RI_{i}')


def make_spec(run_dir='.', n_ri=1):
    il = {'allocation_rule': 2, 'static_path': 'input'}
    ri = [{'allocation_rule': 3, 'static_path': ri_path(i)} for i in range(1, n_ri + 1)]
    return build_chain_spec(run_dir, {'sample_size': 10, 'loss_threshold': 0.0}, il=il, ri=ri)


class FakeSummary:
    """headers[n] = b'SUM' + n; set n gets (values + n) as int32, nothing for an input whose first value is 8 (mod 100)."""

    def __init__(self, input_header, static_path, run_type, summary_set_ids, low_memory=False, output_zeros=False, **kwargs):
        self.input_header = input_header
        self.static_path = static_path
        self.run_type = run_type
        self.summary_set_ids = list(summary_set_ids)
        self.low_memory = low_memory
        self.headers = {n: b'SUM' + bytes([n]) for n in self.summary_set_ids}
        self.calls = []
        self.closed = False

    def process_block(self, block, outs, idx_outs=None):
        assert set(outs) == set(self.summary_set_ids)
        assert (idx_outs is not None) == self.low_memory
        values = np.frombuffer(block.tobytes(), dtype=np.int32)
        self.calls.append(values.tolist())
        if values[0] % 100 == 8:
            return
        for n, out in outs.items():
            out.write(values + n)
            if self.low_memory:
                idx_outs[n].write(np.int64(values[0] * 1000 + n).tobytes())

    def close(self):
        self.closed = True


class FakeTable:
    """Writes b'H' + kind + set id at start_chunk, then each block's int32 values * 100 + table flag count, per path."""

    kind = b'T'

    def __init__(self, run_dir, input_header, output_format='bin', noheader=False, **flags):
        self.run_dir = run_dir
        self.input_header = input_header
        self.flags = sorted(name for name, on in flags.items() if on)
        self.files = None
        self.log = []
        self.closed = False

    def reset(self):
        self.log.append('reset')

    def start_chunk(self, paths):
        assert sorted(paths) == self.flags
        self.log.append(('start', dict(paths)))
        self.files = {name: open(path, 'wb') for name, path in paths.items()}
        for f in self.files.values():
            f.write(b'H' + self.kind + self.input_header[3:4])

    def process_block(self, block):
        values = np.frombuffer(block.tobytes(), dtype=np.int32)
        for f in self.files.values():
            f.write(values * 100 + len(self.flags))

    def finish_chunk(self):
        self.log.append('finish')
        for f in self.files.values():
            f.close()
        self.files = None

    def close(self):
        self.closed = True


class FakeElt(FakeTable):
    kind = b'E'


class FakePlt(FakeTable):
    kind = b'P'


TREE_FACTORIES = {**FACTORIES, 'summary': FakeSummary, 'elt': FakeElt, 'plt': FakePlt}


def summary_node(runtype, step, output, set_ids=(1,), elt=True, plt=False, files=('palt',)):
    """A summary node spec writing work/<runtype>_S<n>_* files."""
    sets = []
    for n in set_ids:
        outputs = []
        if plt:
            outputs.append({'kind': 'plt', 'kwargs': {'splt': True}, 'paths': {'splt': f'work/kat/{runtype}_S{n}_plt_sample_P{{k}}'}})
        if elt:
            outputs.append({'kind': 'elt', 'kwargs': {'qelt': True, 'melt': True},
                            'paths': {'qelt': f'work/kat/{runtype}_S{n}_elt_quantile_P{{k}}', 'melt': f'work/kat/{runtype}_S{n}_elt_moment_P{{k}}'}})
        outputs += [{'kind': 'file', 'path': f'work/{runtype}_S{n}_summary_{name}/P{{k}}.bin'} for name in files]
        sets.append({'id': n, 'outputs': outputs})
    return {'runtype': runtype, 'inuring_priority': '', 'source': {'step': step, 'output': output},
            'stage': {'run_type': runtype, 'static_path': 'input', 'summary_set_ids': list(set_ids)}, 'sets': sets}


def make_tree_spec(run_dir='.', n_ri=2, rl=True):
    spec = make_spec(run_dir, n_ri=n_ri)
    spec.summaries = [summary_node('gul', None, None, plt=True), summary_node('il', 0, 'gross', set_ids=(1, 2), files=('palt', 'leccalc')),
                      summary_node('ri', n_ri, 'net', elt=False, plt=True)]
    if rl:
        spec.summaries.append(summary_node('rl', 1, 'gross', files=()))
    return spec


def fake_losses(event_ids, n_ri=2):
    """Per event, the gul, il, ri_<i> net and ri_<i> gross int32 values of the fake chain, None where nothing is written."""
    out = []
    for e in event_ids:
        streams = {}
        if e not in EMPTY_GUL_EVENTS:
            values = np.array([e, 10 * e], dtype=np.int32)
            streams['gul'] = values
            if values[0] % 100 != 7:
                values = values * 2 + 2
                streams['il'] = values
                for i in range(1, n_ri + 1):
                    if values[0] % 100 == 7:
                        break
                    streams[f'rl{i}'] = values * 2 + 3
                    values = values * 3 + 3
                    streams[f'ri{i}'] = values
        out.append(streams)
    return out


def expected_tree_files(event_ids, n_ri=2, k=1):
    """Bytes of every file chunk k of make_tree_spec writes for event_ids."""
    files = {}
    losses = fake_losses(event_ids, n_ri)
    nodes = [('gul', 'gul', (1,), True, True, ('palt',)), ('il', 'il', (1, 2), True, False, ('palt', 'leccalc')),
             ('ri', f'ri{n_ri}', (1,), False, True, ('palt',)), ('rl', 'rl1', (1,), True, False, ())]
    for runtype, key, set_ids, elt, plt, names in nodes:
        for n in set_ids:
            blocks = b''.join((s[key] + n).tobytes() for s in losses if key in s and s[key][0] % 100 != 8)
            values = np.frombuffer(blocks, dtype=np.int32)
            if plt:
                files[f'work/kat/{runtype}_S{n}_plt_sample_P{k}'] = b'HP' + bytes([n]) + (values * 100 + 1).tobytes()
            if elt:
                for table in ('quantile', 'moment'):
                    files[f'work/kat/{runtype}_S{n}_elt_{table}_P{k}'] = b'HE' + bytes([n]) + (values * 100 + 2).tobytes()
            for name in names:
                files[f'work/{runtype}_S{n}_summary_{name}/P{k}.bin'] = b'SUM' + bytes([n]) + blocks
    return files


def read_tree_files(root, k=1):
    """Chunk k's files under ``<root>/work``, keyed by their POSIX path relative to root."""
    root = Path(root)
    found = {}
    for path in (root / 'work').rglob('*'):
        rel = path.relative_to(root).as_posix()
        if path.is_file() and (rel.endswith(f'_P{k}') or rel.endswith(f'/P{k}.bin')):
            found[rel] = path.read_bytes()
    return found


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


class MonitoredGul(FakeGul):
    """Builds only once the resource monitor's CSV (``monitor_csv``) lists this worker, so the monitor sees every worker.

    The wait is bounded only so that a monitor that never sees the worker fails the test instead of hanging it.
    """

    def __init__(self, run_dir, monitor_csv=None, **kwargs):
        super().__init__(run_dir, **kwargs)
        deadline = time.monotonic() + TIMEOUT
        while not monitor_lists(monitor_csv, os.getpid()) and time.monotonic() < deadline:
            time.sleep(0.05)


def monitor_lists(csv_path, pid):
    """True when the resource monitor's CSV has a row of the orchestrator worker ``pid``."""
    try:
        with open(csv_path, newline='') as f:
            return any(row.get('tool') == ORCHESTRATOR_TOOL and row.get('pid') == str(pid) for row in csv.DictReader(f))
    except OSError:
        return False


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


TREE_FACTORY_STRINGS = {**FAKE_FACTORIES, 'summary': f'{FAKES}:FakeSummary', 'elt': f'{FAKES}:FakeElt', 'plt': f'{FAKES}:FakePlt'}


class RaisingSummary(FakeSummary):
    def process_block(self, block, outs, idx_outs=None):
        if self.run_type == 'il' and np.frombuffer(block.tobytes(), dtype=np.int32)[0] == 2 * FM_RAISE_EVENT + 2:
            raise ValueError('summary failed')
        super().process_block(block, outs, idx_outs)


class CountingGul(FakeGul):
    """FakeGul that appends its process id to ``gul_built.txt`` in the working directory (the run directory)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        with open('gul_built.txt', 'a') as f:
            f.write(f'{os.getpid()}\n')


WORKER_WAITING_FILE = 'worker_waiting'


SECOND_CHUNK_FIRST_EVENT = 6


MARKER_TIMEOUT = 120


class BlockedSecondChunkGul(FakeGul):
    """FakeGul that starts the second chunk only once the policy has seen a worker waiting for it.

    So whichever worker runs the second chunk, the other is waiting for the last chunk at some point. The wait is
    bounded only so that a broken policy fails the test instead of hanging it.
    """

    def process_event(self, event_id, out):
        if event_id == SECOND_CHUNK_FIRST_EVENT:
            marker = os.path.join(self.run_dir, WORKER_WAITING_FILE)
            deadline = time.monotonic() + MARKER_TIMEOUT
            while not os.path.exists(marker) and time.monotonic() < deadline:
                time.sleep(0.05)
        super().process_event(event_id, out)


HELD_FILE_PREFIX = 'held_'
RELEASE_FILE = 'release'


class HeldGul(FakeGul):
    """FakeGul whose worker, on its first event, writes ``held_<pid>`` in the run directory and waits there, inside its
    chunk, until ``release`` exists. The wait is bounded only so that a broken test cannot leave a worker behind."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.held = False

    def process_event(self, event_id, out):
        if not self.held:
            self.held = True
            Path(self.run_dir, f'{HELD_FILE_PREFIX}{os.getpid()}').touch()
            deadline = time.monotonic() + MARKER_TIMEOUT
            while not os.path.exists(os.path.join(self.run_dir, RELEASE_FILE)) and time.monotonic() < deadline:
                time.sleep(0.05)
        super().process_event(event_id, out)
