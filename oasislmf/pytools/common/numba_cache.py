"""A file lock around Numba's on-disk cache saves, for processes that compile the same functions at the same time.

Numba saves a new compiled variant by loading the function's ``.nbi`` index, taking the first unused ``.<n>.nbc``
data file name, writing the index back and then the data file. Two processes adding different variants of the same
function at once pick the same name: one variant's data overwrites the other's, and the index then maps a signature
to code compiled for another one (e.g. ``mv_read`` returning a float32 where an int32 was asked for).

``lock_cache_saves`` makes every save of the calling process hold an exclusive lock on ``<index>.lock``, next to the
function's index, so it excludes any other process doing the same, whatever started it. Processes that need it call
it themselves (the orchestrator's pool workers, the warmup's pool workers); a pytool started as a command takes it
when ``CACHE_LOCK_ENV`` is ``1`` in its environment (``lock_cache_saves_if_requested``, called by
``pytools.utils.pytool_logging``), which ``oasislmf warmup`` sets for every process it starts.

The lock is released if its holder dies (``flock`` on POSIX, ``msvcrt.locking`` on Windows). A process that loads a
function while another saves it sees at worst a cache miss: Numba writes data files to a temporary file and
renames it. When the lock cannot be taken (the lock file cannot be opened, the file system has no locks, as an NFS
mount without lock support, or on Windows another process holds it for longer than ``WINDOWS_LOCK_TIMEOUT``), the
save is made without it, as without ``lock_cache_saves``, and a warning is logged once per process.
"""
import contextlib
import errno
import logging
import os
import time

from numba.core.caching import IndexDataCacheFile

if os.name == 'nt':
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)

CACHE_LOCK_ENV = 'OASIS_NUMBA_CACHE_LOCK'

_unlocked_cache_save = IndexDataCacheFile.save

WINDOWS_LOCK_TIMEOUT = 120
"""Seconds a save waits on Windows for a lock another process holds, before it is made without the lock."""

WINDOWS_LOCK_POLL = 0.01
"""Seconds between two attempts at the lock on Windows."""

_unlocked_save_warned = False


def _lock(lock_file):
    """Block until this process holds an exclusive lock on the open ``lock_file``.

    On Windows the lock is polled with ``LK_NBLCK``, which reports a lock held by another process as ``EACCES``
    (``ERROR_LOCK_VIOLATION``) and a file system that cannot lock as another error (``EINVAL`` for an unsupported
    operation). ``LK_LOCK`` cannot tell them apart: after its 10 one-second retries it sets ``EDEADLOCK`` whatever the
    failure, so retrying it would wait forever where locks never work.

    Raises:
        OSError: the lock cannot be taken, for example ``ENOLCK`` on a file system without locks (an NFS mount without
            lock support).
        TimeoutError: on Windows, another process still held the lock after ``WINDOWS_LOCK_TIMEOUT`` seconds.
    """
    if os.name == 'nt':
        lock_file.seek(0)
        deadline = time.monotonic() + WINDOWS_LOCK_TIMEOUT
        while True:
            try:
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError as exc:
                if exc.errno != errno.EACCES:
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'another process still held the lock after {WINDOWS_LOCK_TIMEOUT} s') from exc
            time.sleep(WINDOWS_LOCK_POLL)
    else:
        fcntl.flock(lock_file, fcntl.LOCK_EX)


def _unlock(lock_file):
    """Release the lock ``_lock`` took on ``lock_file``."""
    if os.name == 'nt':
        lock_file.seek(0)
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(lock_file, fcntl.LOCK_UN)


def _open_locked(index_path):
    """Open ``<index_path>.lock`` and hold an exclusive lock on it, across processes that share nothing but the file
    system.

    Returns:
        file: the open lock file; ``_close_locked`` releases it.

    Raises:
        OSError: the lock file cannot be opened or locked; nothing is left open.
    """
    lock_file = open(f'{index_path}.lock', 'a+b')
    try:
        _lock(lock_file)
    except BaseException:
        lock_file.close()
        raise
    return lock_file


def _close_locked(lock_file):
    """Release the lock of a file ``_open_locked`` returned, and close it.

    An error releasing the lock is ignored: closing the file releases it too, and the save itself is done.
    """
    with lock_file, contextlib.suppress(OSError):
        _unlock(lock_file)


def _warn_unlocked_save(index_path, exc):
    """Log, once per process, that a cache save goes ahead without the lock."""
    global _unlocked_save_warned
    if not _unlocked_save_warned:
        _unlocked_save_warned = True
        logger.warning('Cannot lock %s.lock (%s): saving Numba cache entries without the lock. Processes compiling the '
                       'same functions at the same time may then corrupt the cache (oasislmf clearcache resets it).',
                       index_path, exc)


def _file_locked_cache_save(self, key, data):
    """``IndexDataCacheFile.save`` holding a lock file next to the function's index.

    When the lock cannot be taken (an ``OSError`` opening or locking the file), the save is made without it, as
    without ``lock_cache_saves``, and a warning is logged the first time.
    """
    try:
        lock_file = _open_locked(self._index_path)
    except OSError as exc:
        _warn_unlocked_save(self._index_path, exc)
        _unlocked_cache_save(self, key, data)
        return
    try:
        _unlocked_cache_save(self, key, data)
    finally:
        _close_locked(lock_file)


def lock_cache_saves():
    """Make this process's Numba cache saves take a lock file next to each function's ``.nbi`` index.

    Idempotent; also usable as a ``ProcessPoolExecutor`` initializer.
    """
    IndexDataCacheFile.save = _file_locked_cache_save


def lock_cache_saves_if_requested():
    """Call ``lock_cache_saves`` when the environment variable ``CACHE_LOCK_ENV`` is ``1``."""
    if os.environ.get(CACHE_LOCK_ENV) == '1':
        lock_cache_saves()
