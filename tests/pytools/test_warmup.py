"""Tests of the JIT warmup's process pool and Numba cache lock that do not need Numba to compile anything."""
import errno
import functools
import os
import multiprocessing
import subprocess
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from unittest import mock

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


class FakeLocks:
    """``fcntl`` and ``msvcrt`` in one: each lock attempt fails with the next errno of ``errors`` (None: it succeeds),
    and every attempt and release is recorded in ``calls``.

    The Windows errnos to give are those the C runtime sets for ``msvcrt.locking`` with ``LK_NBLCK``: ``EACCES`` while
    another process holds the lock (``ERROR_LOCK_VIOLATION``), ``EINVAL`` where the file system cannot lock.
    """
    LOCK_EX, LOCK_UN = 'LOCK_EX', 'LOCK_UN'
    LK_LOCK, LK_NBLCK, LK_UNLCK = 'LK_LOCK', 'LK_NBLCK', 'LK_UNLCK'

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = []

    def _call(self, operation):
        self.calls.append(operation)
        error = self.errors.pop(0) if operation in (self.LOCK_EX, self.LK_LOCK, self.LK_NBLCK) and self.errors else None
        if error is not None:
            raise OSError(error, os.strerror(error))

    def flock(self, lock_file, operation):
        self._call(operation)

    def locking(self, fd, mode, nbytes):
        self._call(mode)


@pytest.fixture
def fake_locks(monkeypatch):
    """Make numba_cache lock with a ``FakeLocks`` as on the platform given, with its warning not yet logged."""
    logger = mock.Mock()
    monkeypatch.setattr(numba_cache, 'logger', logger)
    monkeypatch.setattr(numba_cache, '_unlocked_save_warned', False)
    monkeypatch.setattr(numba_cache, 'WINDOWS_LOCK_POLL', 0)

    def use(platform, *errors):
        locks = FakeLocks(*errors)
        monkeypatch.setattr(numba_cache, 'os', types.SimpleNamespace(name=platform))
        monkeypatch.setattr(numba_cache, 'fcntl' if platform == 'posix' else 'msvcrt', locks, raising=False)
        return locks, logger
    return use


def _save_locked(cache_dir, keys):
    cache_file = IndexDataCacheFile(str(cache_dir), 'func', 'stamp')
    for key in keys:
        numba_cache._file_locked_cache_save(cache_file, key, key)
    return cache_file


def _saved(cache_file):
    return {key: cache_file.load(key) for key in cache_file._load_index()}


@pytest.mark.parametrize('platform, error', [('posix', errno.ENOLCK), ('nt', errno.EINVAL)])
def test_cache_saves_go_ahead_unlocked_with_one_warning_when_the_file_system_has_no_locks(tmp_path, fake_locks, platform, error):
    locks, logger = fake_locks(platform, error, error, error)
    cache_file = _save_locked(tmp_path, ['a', 'b', 'c'])
    assert _saved(cache_file) == {'a': 'a', 'b': 'b', 'c': 'c'}
    assert locks.calls == [locks.LOCK_EX if platform == 'posix' else locks.LK_NBLCK] * 3
    logger.warning.assert_called_once()
    assert os.strerror(error) in str(logger.warning.call_args)


def test_cache_saves_go_ahead_unlocked_when_the_lock_file_cannot_be_opened(tmp_path, monkeypatch):
    logger = mock.Mock()
    monkeypatch.setattr(numba_cache, 'logger', logger)
    monkeypatch.setattr(numba_cache, '_unlocked_save_warned', False)
    (tmp_path / 'func.nbi.lock').mkdir()
    cache_file = _save_locked(tmp_path, ['a', 'b'])
    assert _saved(cache_file) == {'a': 'a', 'b': 'b'}
    logger.warning.assert_called_once()


def test_cache_saves_on_windows_wait_while_another_process_holds_the_lock(tmp_path, fake_locks):
    locks, logger = fake_locks('nt', errno.EACCES, errno.EACCES)
    cache_file = _save_locked(tmp_path, ['a'])
    assert cache_file.load('a') == 'a'
    assert locks.calls == [locks.LK_NBLCK] * 3 + [locks.LK_UNLCK]
    logger.warning.assert_not_called()


def test_cache_saves_on_windows_go_ahead_unlocked_when_another_process_keeps_the_lock(tmp_path, fake_locks, monkeypatch):
    monkeypatch.setattr(numba_cache, 'WINDOWS_LOCK_TIMEOUT', 0)
    locks, logger = fake_locks('nt', *[errno.EACCES] * 2)
    cache_file = _save_locked(tmp_path, ['a', 'b'])
    assert _saved(cache_file) == {'a': 'a', 'b': 'b'}
    assert locks.calls == [locks.LK_NBLCK] * 2
    logger.warning.assert_called_once()
    assert 'still held the lock' in str(logger.warning.call_args)


@pytest.mark.parametrize('platform', ['posix', 'nt'])
def test_an_error_of_the_cache_save_itself_is_raised_and_releases_the_lock(tmp_path, fake_locks, monkeypatch, platform):
    locks, logger = fake_locks(platform)
    saves = []

    def failing_save(self, key, data):
        saves.append(key)
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(numba_cache, '_unlocked_cache_save', failing_save)
    with pytest.raises(OSError, match=os.strerror(errno.ENOSPC)):
        _save_locked(tmp_path, ['a'])
    assert saves == ['a']
    assert locks.calls == ([locks.LOCK_EX, locks.LOCK_UN] if platform == 'posix' else [locks.LK_NBLCK, locks.LK_UNLCK])
    logger.warning.assert_not_called()


def test_an_error_releasing_the_lock_does_not_fail_a_cache_save(tmp_path, monkeypatch):
    released = []

    def failing_unlock(lock_file):
        released.append(lock_file)
        raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))

    monkeypatch.setattr(numba_cache, '_unlock', failing_unlock)
    cache_file = _save_locked(tmp_path, ['a', 'b'])
    assert _saved(cache_file) == {'a': 'a', 'b': 'b'}
    assert len(released) == 2 and all(lock_file.closed for lock_file in released)
