"""Tests of the JIT warmup's process pool and Numba cache lock that do not need Numba to compile anything."""
import functools
import os
import multiprocessing
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import pytest
from numba.core.caching import IndexDataCacheFile

from oasislmf import warmup
from oasislmf.pytools.common import numba_cache
from oasislmf.pytools.utils import pytool_logging

N_WORKERS = 6
N_SAVES = 30
# Only there to stop a hung test: each spawned process imports numba and oasislmf before it does anything.
PROCESS_TIMEOUT = 600
SPAWN = multiprocessing.get_context('spawn')


def _save_entries(cache_dir, worker):
    cache_file = IndexDataCacheFile(cache_dir, 'func', 'stamp')
    for i in range(N_SAVES):
        cache_file.save((worker, i), (worker, i))


def test_concurrent_cache_saves_in_warmup_workers_keep_each_variant_with_its_own_data(tmp_path):
    """Workers adding variants of one function at once must neither drop one nor map it to another's data.

    Without the warmup's lock, Numba's save gives two processes the same data file name, so most entries
    are lost and some signatures load code compiled for another one.
    """
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=SPAWN, initializer=warmup.lock_cache_saves) as pool:
        for future in [pool.submit(_save_entries, str(tmp_path), worker) for worker in range(N_WORKERS)]:
            future.result(timeout=PROCESS_TIMEOUT)

    cache_file = IndexDataCacheFile(str(tmp_path), 'func', 'stamp')
    index = cache_file._load_index()
    assert len(index) == N_WORKERS * N_SAVES
    assert all(cache_file.load(key) == key for key in index)


def _save_entries_file_locked(cache_dir, worker):
    warmup.lock_cache_saves()
    _save_entries(cache_dir, worker)


def test_concurrent_cache_saves_with_file_locks_keep_each_variant_with_its_own_data(tmp_path):
    """Processes sharing no lock object (as the orchestrator's pool workers) keep every variant with lock_cache_saves."""
    processes = [SPAWN.Process(target=_save_entries_file_locked, args=(str(tmp_path), worker)) for worker in range(N_WORKERS)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(PROCESS_TIMEOUT)
        assert process.exitcode == 0

    cache_file = IndexDataCacheFile(str(tmp_path), 'func', 'stamp')
    index = cache_file._load_index()
    assert len(index) == N_WORKERS * N_SAVES
    assert all(cache_file.load(key) == key for key in index)


@pytest.mark.parametrize('value, locked', [(None, False), ('0', False), ('1', True)])
def test_pytool_logging_locks_cache_saves_when_the_environment_asks(tmp_path, monkeypatch, value, locked):
    monkeypatch.setattr(IndexDataCacheFile, 'save', numba_cache._unlocked_cache_save)
    if value is None:
        monkeypatch.delenv(numba_cache.CACHE_LOCK_ENV, raising=False)
    else:
        monkeypatch.setenv(numba_cache.CACHE_LOCK_ENV, value)
    with pytool_logging('probe', str(tmp_path)):
        pass
    assert (IndexDataCacheFile.save is numba_cache._file_locked_cache_save) == locked


PYTOOL_PROBE = """
import sys
from numba.core.caching import IndexDataCacheFile
from oasislmf.pytools.common import numba_cache
from oasislmf.pytools.utils import pytool_logging
with pytool_logging('probe', sys.argv[1]):
    sys.exit(0 if IndexDataCacheFile.save is numba_cache._file_locked_cache_save else 1)
"""


def _probe_cache_lock(log_dir):
    """A warmup task: fails unless this worker, and a pytool it starts as a command, lock their cache saves."""
    if IndexDataCacheFile.save is not numba_cache._file_locked_cache_save:
        raise AssertionError('the warmup worker does not lock its cache saves')
    if subprocess.run([sys.executable, '-c', PYTOOL_PROBE, log_dir], timeout=PROCESS_TIMEOUT).returncode != 0:
        raise AssertionError('a pytool started by a warmup worker does not lock its cache saves')


def test_warmup_workers_and_the_pytools_they_start_lock_cache_saves(tmp_path, monkeypatch):
    monkeypatch.delenv(numba_cache.CACHE_LOCK_ENV, raising=False)
    monkeypatch.setattr(warmup, 'ALL_SILENT_TASKS', {'probe': functools.partial(_probe_cache_lock, str(tmp_path))})
    monkeypatch.setattr(warmup, 'ProcessPoolExecutor', functools.partial(ProcessPoolExecutor, mp_context=SPAWN))
    assert warmup.warmup(max_workers=1) == {}
    assert numba_cache.CACHE_LOCK_ENV not in os.environ
